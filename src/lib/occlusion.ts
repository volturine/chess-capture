import type { Homography } from './geometry.js';

/**
 * What the camera sees of each square, with pieces as solids standing on the board.
 *
 * Seen from the side, a tall piece covers the squares behind it in the picture, and
 * pieces in front hide the squares behind them. Reading moves square by square then
 * confuses a queen on c7 with one on c8, or misses a pawn leaving a square hidden
 * behind the king. This model recovers the camera position from the board outline
 * and predicts, for any change of position, which part of each square's sampled
 * area changes appearance: the front-most object along each viewing ray changed.
 */

type Vec = [number, number, number];
export type Code = string; // colour + type, e.g. 'wq'
export type Position = Map<number, Code>; // square index (a1 = 0, rank-major) -> piece

/** Height and base/top radius in squares, roughly a tournament Staunton set. */
const PROFILE: Record<string, { h: number; rb: number; rt: number }> = {
	p: { h: 0.85, rb: 0.3, rt: 0.15 },
	n: { h: 1.05, rb: 0.32, rt: 0.22 },
	b: { h: 1.2, rb: 0.31, rt: 0.14 },
	r: { h: 0.9, rb: 0.32, rt: 0.26 },
	q: { h: 1.45, rb: 0.34, rt: 0.17 },
	k: { h: 1.65, rb: 0.35, rt: 0.18 }
};

/** Sample points per square side, spread over the area the features read (vision.ts MARGIN). */
const GRID = 4;
const LO = 0.2;
const HI = 0.8;
const PER = GRID * GRID;
const STILL = [0, 0] as const;
const POINTS = 64 * PER;
const STEPS = 10;

type Hit = { p: number; s: number }; // sample point, and how close to the camera the ray meets the piece (0..1)

export class View {
	/** Camera centre in board coordinates: squares along files (x) and ranks (y), height z. */
	readonly camera: Vec;
	/** Piece size relative to a tournament set: width (radius) and height factors. */
	readonly size: { r: number; h: number };
	private readonly px = new Float32Array(POINTS);
	private readonly py = new Float32Array(POINTS);
	private readonly cache = new Map<string, Hit[]>();
	private before: { key: string; hits: { sq: number; code: Code; s: number }[][] } | null = null;

	constructor(camera: Vec, size: { r: number; h: number } = { r: 1, h: 1 }) {
		this.camera = camera;
		this.size = size;
		for (let sq = 0; sq < 64; sq++) {
			for (let k = 0; k < PER; k++) {
				const p = sq * PER + k;
				this.px[p] = (sq % 8) + LO + ((k % GRID) + 0.5) * ((HI - LO) / GRID);
				this.py[p] = (sq >> 3) + LO + (Math.floor(k / GRID) + 0.5) * ((HI - LO) / GRID);
			}
		}
	}

	/** Looking straight down from far away: every piece covers only its own square. */
	static overhead(): View {
		return new View([4, 4, 1e4]);
	}

	/**
	 * Camera position from the board homography (unit square -> image pixels) of an
	 * image `width` x `height` with the principal point at its centre. The focal length
	 * follows from the two orthogonality constraints of a planar homography; when the
	 * view is too frontal to tell, a typical phone focal length is assumed.
	 */
	static fromHomography(H: Homography, width: number, height: number): View {
		const cx = width / 2;
		const cy = height / 2;
		// Board squares instead of the unit square, image centred on the principal point.
		const col = (j: number, s: number): Vec => [
			(H[j] - cx * H[6 + j]) * s,
			(H[3 + j] - cy * H[6 + j]) * s,
			H[6 + j] * s
		];
		const h1 = col(0, 1 / 8);
		const h2 = col(1, 1 / 8);
		const h3 = col(2, 1);
		const a1 = h1[0] * h2[0] + h1[1] * h2[1];
		const b1 = h1[2] * h2[2];
		const a2 = h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2;
		const b2 = h1[2] ** 2 - h2[2] ** 2;
		const u = -(a1 * b1 + a2 * b2) / (a1 * a1 + a2 * a2 || 1);
		const size = Math.max(width, height);
		let f = u > 0 ? 1 / Math.sqrt(u) : 0;
		if (!(f > 0.4 * size && f < 3 * size)) f = 0.8 * size;
		const k = (h: Vec): Vec => [h[0] / f, h[1] / f, h[2]];
		const k1 = k(h1);
		const k2 = k(h2);
		const k3 = k(h3);
		let lambda = 2 / (Math.hypot(...k1) + Math.hypot(...k2));
		if (k3[2] * lambda < 0) lambda = -lambda;
		const r1 = k1.map((v) => v * lambda) as Vec;
		const r2 = k2.map((v) => v * lambda) as Vec;
		const t = k3.map((v) => v * lambda) as Vec;
		const r3 = cross(r1, r2);
		const n = Math.hypot(...r3) || 1;
		const r3n = r3.map((v) => v / n) as Vec;
		const c: Vec = [-dot(r1, t), -dot(r2, t), Math.abs(dot(r3n, t))];
		if (!c.every(Number.isFinite) || c[2] < 0.5) return View.overhead();
		return new View(c);
	}

	/** The same camera with pieces of another size. */
	sized(size: { r: number; h: number }): View {
		return new View(this.camera, size);
	}

	/** Sample points whose viewing ray meets a piece of `type` standing on `sq`, and where. */
	private hits(sq: number, type: string, nudge: readonly [number, number] = STILL): Hit[] {
		const key = `${sq}${type}${nudge[0]},${nudge[1]}`;
		const cached = this.cache.get(key);
		if (cached) return cached;
		const base = PROFILE[type] ?? PROFILE.p;
		const h = base.h * this.size.h;
		const rb = base.rb * this.size.r;
		const rt = base.rt * this.size.r;
		const ax = (sq % 8) + 0.5 + nudge[0];
		const ay = (sq >> 3) + 0.5 + nudge[1];
		const [cxw, cyw, czw] = this.camera;
		const top = Math.min(1, h / czw); // ray parameter at the piece's height
		const out: Hit[] = [];
		for (let p = 0; p < POINTS; p++) {
			const x = this.px[p];
			const y = this.py[p];
			const dx = (cxw - x) * top;
			const dy = (cyw - y) * top;
			// Quick reject: the ray's footprint up to the piece's height passes too far from its axis.
			const len2 = dx * dx + dy * dy;
			const t0 = len2 > 0 ? Math.max(0, Math.min(1, ((ax - x) * dx + (ay - y) * dy) / len2)) : 0;
			if (Math.hypot(x + dx * t0 - ax, y + dy * t0 - ay) > rb) continue;
			let best = -1;
			for (let i = 0; i <= STEPS; i++) {
				const f = i / STEPS;
				const d = Math.hypot(x + dx * f - ax, y + dy * f - ay);
				if (d <= rb + (rt - rb) * f) best = f * top;
			}
			if (best >= 0) out.push({ p, s: best });
		}
		this.cache.set(key, out);
		return out;
	}

	/** Per sample point, every piece of `pos` its ray meets. Cached for the last position. */
	private layers(pos: Position): { sq: number; code: Code; s: number }[][] {
		const key = [...pos].map(([sq, code]) => `${sq}${code}`).join();
		if (this.before?.key === key) return this.before.hits;
		const hits: { sq: number; code: Code; s: number }[][] = Array.from({ length: POINTS }, () => []);
		for (const [sq, code] of pos) for (const { p, s } of this.hits(sq, code[1])) hits[p].push({ sq, code, s });
		this.before = { key, hits };
		return hits;
	}

	/**
	 * Visible share of each class per square, as `classes x 64` (light square, dark square,
	 * white piece, black piece): what the sampled area of each square shows.
	 */
	fractions(pos: Position): Float32Array {
		const out = new Float32Array(64 * CLASSES);
		const layers = this.layers(pos);
		for (let p = 0; p < POINTS; p++) {
			let front: { sq: number; code: Code; s: number } | null = null;
			for (const l of layers[p]) if (!front || l.s > front.s) front = l;
			const sq = Math.floor(p / PER);
			out[sq * CLASSES + (front ? piece(front.code) : board(sq))] += 1 / PER;
		}
		return out;
	}

	/**
	 * What changes between `before` and `after` as the camera sees it: per square, the
	 * share of the sampled area whose front-most object differs (`changed`), and the
	 * change in each class's visible share (`shift`, `classes x 64`), and the share where one
	 * object gives way to another of the same class (`same`). `nudge` sets down
	 * the pieces arriving on `after`'s changed squares off-centre by (files, ranks);
	 * squares in `adjusted` count as changed even when they hold the same piece, so a
	 * piece pushed off-centre on its own square can be described too.
	 */
	difference(
		before: Position,
		after: Position,
		nudge: readonly [number, number] = STILL,
		adjusted: readonly number[] = []
	): { changed: Float32Array; shift: Float32Array; same: Float32Array } {
		const changed = new Float32Array(64);
		const shift = new Float32Array(64 * CLASSES);
		const same = new Float32Array(64);
		const moved: number[] = [];
		for (const sq of new Set([...before.keys(), ...after.keys()])) if (before.get(sq) !== after.get(sq) || adjusted.includes(sq)) moved.push(sq);
		if (moved.length === 0) return { changed, shift, same };
		const layers = this.layers(before);
		const added: Map<number, { sq: number; code: Code; s: number }[]> = new Map();
		const points = new Set<number>();
		for (const sq of moved) {
			const old = before.get(sq);
			if (old) for (const { p } of this.hits(sq, old[1])) points.add(p);
			const code = after.get(sq);
			if (code) {
				for (const { p, s } of this.hits(sq, code[1], nudge)) {
					points.add(p);
					const list = added.get(p);
					if (list) list.push({ sq, code, s });
					else added.set(p, [{ sq, code, s }]);
				}
			}
		}
		const gone = new Set(moved);
		for (const p of points) {
			let front: { sq: number; code: Code; s: number } | null = null;
			let next: { sq: number; code: Code; s: number } | null = null;
			for (const l of layers[p]) {
				if (!front || l.s > front.s) front = l;
				if (!gone.has(l.sq) && (!next || l.s > next.s)) next = l;
			}
			for (const l of added.get(p) ?? []) if (!next || l.s > next.s) next = l;
			if (front?.sq === next?.sq && front?.code === next?.code) continue;
			const sq = Math.floor(p / PER);
			changed[sq] += 1 / PER;
			const from = front ? piece(front.code) : board(sq);
			const to = next ? piece(next.code) : board(sq);
			shift[sq * CLASSES + from] -= 1 / PER;
			shift[sq * CLASSES + to] += 1 / PER;
			if (from === to) same[sq] += 1 / PER;
		}
		return { changed, shift, same };
	}
}

/** Classes of visible surface: light square, dark square, white piece, black piece. */
export const CLASSES = 4;

/** a1 is a dark square. */
function board(sq: number): number {
	return ((sq % 8) + (sq >> 3)) % 2 === 0 ? 1 : 0;
}

function piece(code: Code): number {
	return code[0] === 'w' ? 2 : 3;
}

function dot(a: Vec, b: Vec): number {
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a: Vec, b: Vec): Vec {
	return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
