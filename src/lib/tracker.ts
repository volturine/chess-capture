import type { Mat } from '@techstark/opencv-js';
import type { Cv } from './cv.js';
import { homography, project, type Point } from './geometry.js';
import { anchored, block, invert, lattices, realign, saddles, trim, type Lattice, type Saddle } from './lattice.js';
import { Placement } from './placement.js';
import { XCorner } from './xcorner.js';

export type Track = {
	corners: Point[];
	/** Grid quality of the final corners (ratio of edge energy on the grid lines to the mean). */
	quality: number;
	/** Mean displacement of inlier points in pixels; large values mean the camera is moving fast. */
	moved: number;
	ok: boolean;
};

export type Detection = { corners: Point[]; quality: number };

export type Search = {
	total: number;
	done: number;
	result: Detection | null;
	step(budgetMs: number): { done: boolean };
	cancel(): void;
};

const MIN_POINTS = 12;
const MAX_POINTS = 120;
const RESEED_BELOW = 30;
/** Grid quality needed to trust a quad. */
export const GOOD = 0.45;

function centroid(points: Point[]): Point {
	const n = points.length;
	return {
		x: points.reduce((s, p) => s + p.x, 0) / n,
		y: points.reduce((s, p) => s + p.y, 0) / n
	};
}

/** Longest side of a quad in pixels. */
export function side(q: Point[]): number {
	return Math.max(...q.map((p, i) => Math.hypot(p.x - q[(i + 1) % 4].x, p.y - q[(i + 1) % 4].y)));
}

/** Polygon area (shoelace). */
export function area(q: Point[]): number {
	let sum = 0;
	for (let i = 0; i < q.length; i++) {
		const a = q[i];
		const b = q[(i + 1) % q.length];
		sum += a.x * b.y - b.x * a.y;
	}
	return Math.abs(sum) / 2;
}

/** True when `next` is a modest deformation of `prev`: area and every side within range. */
export function similar(prev: Point[], next: Point[]): boolean {
	const ratio = area(next) / area(prev);
	if (!(ratio > 0.5 && ratio < 2)) return false;
	for (let i = 0; i < 4; i++) {
		const a = Math.hypot(prev[i].x - prev[(i + 1) % 4].x, prev[i].y - prev[(i + 1) % 4].y);
		const b = Math.hypot(next[i].x - next[(i + 1) % 4].x, next[i].y - next[(i + 1) % 4].y);
		const r = b / a;
		if (!(r > 0.6 && r < 1.6)) return false;
	}
	return true;
}

export function shift(a: Point[], b: Point[]): number {
	return Math.max(...a.map((p, i) => Math.hypot(p.x - b[i].x, p.y - b[i].y)));
}

/**
 * Order a quad counterclockwise as seen on screen, starting at the corner
 * nearest the bottom-left. Tapping a1, h1, h8, a8 always walks the board
 * counterclockwise on screen (the rear camera is not mirrored), so this
 * is the right walking direction; which corner is a1 remains a user choice.
 */
/** Largest corner distance between two quads, minimised over the four ways of labelling `b`. */
export function apart(a: Point[], b: Point[]): number {
	let best = Infinity;
	for (let k = 0; k < 4; k++) best = Math.min(best, shift(a, [...b.slice(k), ...b.slice(0, k)]));
	return best;
}

export function order(points: Point[]): Point[] {
	const c = centroid(points);
	const sorted = [...points].sort(
		(p, q) => Math.atan2(q.y - c.y, q.x - c.x) - Math.atan2(p.y - c.y, p.x - c.x)
	);
	const start = sorted.reduce((best, p, i) => (p.y - p.x > sorted[best].y - sorted[best].x ? i : best), 0);
	return [...sorted.slice(start), ...sorted.slice(0, start)];
}

export function convex(q: Point[]): boolean {
	let sign = 0;
	for (let i = 0; i < 4; i++) {
		const a = q[i];
		const b = q[(i + 1) % 4];
		const c = q[(i + 2) % 4];
		const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
		if (cross === 0) continue;
		if (sign === 0) sign = Math.sign(cross);
		else if (Math.sign(cross) !== sign) return false;
	}
	return sign !== 0;
}

/** Point-in-convex-polygon test; edges count as inside. */
export function inside(p: Point, poly: Point[]): boolean {
	let sign = 0;
	for (let i = 0; i < poly.length; i++) {
		const a = poly[i];
		const b = poly[(i + 1) % poly.length];
		const cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
		if (cross === 0) continue;
		if (sign === 0) sign = Math.sign(cross);
		else if (Math.sign(cross) !== sign) return false;
	}
	return true;
}

/** Intersection of the lines through (a, b) and (c, d). */
export function intersect(a: Point, b: Point, c: Point, d: Point): Point {
	const det = (a.x - b.x) * (c.y - d.y) - (a.y - b.y) * (c.x - d.x);
	const t = ((a.x - c.x) * (c.y - d.y) - (a.y - c.y) * (c.x - d.x)) / det;
	return { x: a.x + t * (b.x - a.x), y: a.y + t * (b.y - a.y) };
}

export type Comb = { start: number; end: number; period: number; ratio: number; beyond: number };

/**
 * Find nine evenly spaced peaks in an edge-energy profile. The comb with the most
 * energy wins; `ratio` then compares its third-weakest line with the mean energy
 * inside the comb, so two strong edges with nothing between score low while a
 * grid, even with a few lines hidden by pieces, scores high. An optional `near`
 * comb restricts the search to small deviations from it.
 */
export function fit(
	profile: ArrayLike<number>,
	minPeriod: number,
	maxPeriod: number,
	near?: Comb,
	coarse = false,
	tight = false,
	partial = false
): Comb {
	const S = profile.length;
	// Peak-tolerant lookup, precomputed once: the max over a pixel and its neighbours.
	const peak = new Float64Array(S);
	for (let i = 0; i < S; i++) {
		peak[i] = Math.max(profile[Math.max(0, i - 1)], profile[i], profile[Math.min(S - 1, i + 1)]);
	}
	const at = (x: number) => {
		const i = Math.round(x);
		return i < 0 || i >= S ? 0 : peak[i];
	};
	// Loose bounds let a rectangle bend into a perspective trapezoid on the first pass;
	// tight bounds keep later passes from hopping to a neighbouring line.
	const give = tight ? 0.08 : 0.2;
	const lo = near ? Math.max(minPeriod, near.period * (1 - give)) : minPeriod;
	const hi = near ? Math.min(maxPeriod, near.period * (1 + give)) : maxPeriod;
	const pStep = coarse ? 0.5 : 0.25;
	const sStep = 1;
	// Square roots stop one or two very strong edges from dominating; the energy one
	// cell beyond each end counts against the comb, so it prefers exactly nine lines.
	let best = { score: -Infinity, start: 0, period: (lo + hi) / 2 };
	for (let period = lo; period <= hi; period += pStep) {
		const span = period * 8;
		const slack = near ? Math.max(tight ? 6 : 12, span * give) : 0;
		const from = near ? Math.max(-span * 0.15, near.start - slack) : 0;
		const to = near ? Math.min(S - span * 0.85, near.start + slack) : S - span;
		for (let start = from; start <= to; start += sStep) {
			let score = 0;
			for (let k = 0; k <= 8; k++) score += Math.sqrt(at(start + k * period));
			score -= Math.sqrt(at(start - period)) + Math.sqrt(at(start + span + period));
			if (score > best.score) best = { score, start, period };
		}
	}
	// Refine: locate each line's actual peak near its comb position, then fit
	// position = start + k * period by least squares over the strong lines. This
	// recovers the true period even when the comb's quarter-pixel grid and a few
	// weak lines under pieces left it slightly off.
	const reach = Math.max(2, Math.round(best.period * 0.15));
	const peaks: { k: number; x: number; v: number }[] = [];
	for (let k = 0; k <= 8; k++) {
		const guess = Math.round(best.start + k * best.period);
		let px = guess;
		let pv = -1;
		for (let x = guess - reach; x <= guess + reach; x++) {
			if (x < 0 || x >= S) continue;
			if (profile[x] > pv) {
				pv = profile[x];
				px = x;
			}
		}
		peaks.push({ k, x: px, v: Math.max(pv, 0) });
	}
	const median = [...peaks].sort((a, b) => a.v - b.v)[4].v;
	const strong = peaks.filter((p) => p.v >= median * 0.4);
	let start = best.start;
	let period = best.period;
	if (strong.length >= 5) {
		const n = strong.length;
		const sk = strong.reduce((a, p) => a + p.k, 0);
		const sx = strong.reduce((a, p) => a + p.x, 0);
		const skk = strong.reduce((a, p) => a + p.k * p.k, 0);
		const skx = strong.reduce((a, p) => a + p.k * p.x, 0);
		const det = n * skk - sk * sk;
		if (det !== 0) {
			const b = (n * skx - sk * sx) / det;
			const a = (sx - b * sk) / n;
			if (Math.abs(b - best.period) < best.period * 0.1) {
				start = a;
				period = b;
			}
		}
	}
	const end = start + period * 8;
	let inner = 0;
	let count = 0;
	for (let i = Math.max(0, Math.floor(start)); i <= Math.min(S - 1, Math.ceil(end)); i++) {
		inner += profile[i];
		count++;
	}
	const span = count > 0 ? inner / count : 1e-9;
	const lines = Array.from({ length: 9 }, (_, k) => at(start + k * period)).sort((a, b) => a - b);
	// Energy one cell outside either end relative to a typical grid line: a board has
	// none there, while a comb shifted by a cell still has a real line on one side.
	const typical = lines[4] || 1e-9;
	const beyond = Math.max(at(start - period), at(end + period)) / typical;
	// With pieces hiding the far part of the board, judge by the median line instead.
	return { start, end, period, ratio: (partial ? lines[4] : lines[2]) / (span || 1e-9), beyond };
}

/** Tracks the four board corners across frames: optical flow predicts, the grid lines refine. */
export class Tracker {
	private prev: Mat | null = null;
	private points: Float32Array = new Float32Array(0);
	private frames = 0;
	private quality = 0;

	constructor(
		private cv: Cv,
		/** Learned corner classifier; without it the hand-written saddle test is used. */
		public xcorner: XCorner | null = null,
		/** Learned placement ranker; without it the edge-energy block search decides. */
		public placement: Placement | null = null
	) {}

	/** Start tracking from `gray` (ownership is taken) around the given corners. */
	reset(gray: Mat, corners: Point[]): void {
		this.prev?.delete();
		this.prev = gray;
		this.points = this.seed(gray, corners);
		this.frames = 0;
	}

	dispose(): void {
		this.prev?.delete();
		this.prev = null;
		this.points = new Float32Array(0);
	}

	/** Advance to `gray` (ownership is taken) and return the corners moved along with the scene. */
	update(gray: Mat, corners: Point[]): Track {
		// Optical flow alone moves the board with the camera. There is deliberately no
		// per-frame grid snap: it is biased toward the frame's edge and, applied frame
		// after frame, walks the board outward. Drift is corrected by periodic full
		// searches in the session instead.
		const flow = this.prev ? this.flow(gray, corners) : null;
		// Sub-pixel jitter of a steady camera is not motion: keep the corners exactly.
		const next = flow && flow.moved >= 0.4 ? flow.corners : corners;
		this.prev?.delete();
		this.prev = gray;
		this.frames++;
		this.points =
			!flow || flow.inliers < RESEED_BELOW || this.frames % 30 === 0
				? this.seed(gray, next)
				: flow.kept;
		return { corners: next, quality: this.quality, moved: flow?.moved ?? 0, ok: flow !== null };
	}

	/** Remember the quality of the board being tracked (from the last full search). */
	hold(quality: number): void {
		this.quality = quality;
	}

	/** Rotate `found`'s labels so each corner is nearest the same corner of `prior`. */
	static labels(found: Point[], prior: Point[]): Point[] {
		let best = { q: found, cost: Infinity };
		for (const q of [found, [...found].reverse()]) {
			for (let k = 0; k < 4; k++) {
				const r = [...q.slice(k), ...q.slice(0, k)];
				const cost = r.reduce((t, p, i) => t + Math.hypot(p.x - prior[i].x, p.y - prior[i].y), 0);
				if (cost < best.cost) best = { q: r, cost };
			}
		}
		return best.q;
	}

	/** Lucas–Kanade flow of the seeded points plus a RANSAC homography; null when the motion is not trustworthy. */
	private flow(gray: Mat, corners: Point[]): { corners: Point[]; inliers: number; moved: number; kept: Float32Array } | null {
		const cv = this.cv;
		if (this.points.length / 2 < MIN_POINTS) this.points = this.seed(this.prev!, corners);
		const count = this.points.length / 2;
		if (count < MIN_POINTS) return null;

		const prevPts = cv.matFromArray(count, 1, cv.CV_32FC2, this.points);
		const nextPts = new cv.Mat();
		const status = new cv.Mat();
		const err = new cv.Mat();
		cv.calcOpticalFlowPyrLK(
			this.prev!,
			gray,
			prevPts,
			nextPts,
			status,
			err,
			new cv.Size(21, 21),
			3,
			new cv.TermCriteria(cv.TermCriteria_EPS | cv.TermCriteria_COUNT, 30, 0.01)
		);
		const src: number[] = [];
		const dst: number[] = [];
		// Each .data / .data32F access builds a new typed-array view in OpenCV.js: read them once.
		const ok = status.data;
		const from = prevPts.data32F;
		const to = nextPts.data32F;
		for (let i = 0; i < count; i++) {
			if (ok[i] !== 1) continue;
			src.push(from[i * 2], from[i * 2 + 1]);
			dst.push(to[i * 2], to[i * 2 + 1]);
		}
		prevPts.delete();
		nextPts.delete();
		status.delete();
		err.delete();
		if (src.length / 2 < MIN_POINTS) return null;

		const srcMat = cv.matFromArray(src.length / 2, 1, cv.CV_32FC2, src);
		const dstMat = cv.matFromArray(dst.length / 2, 1, cv.CV_32FC2, dst);
		const mask = new cv.Mat();
		const H = cv.findHomography(srcMat, dstMat, cv.RANSAC, 3, mask);
		const kept: number[] = [];
		let moved = 0;
		let inliers = 0;
		const flags = mask.data;
		for (let i = 0; i < mask.rows; i++) {
			if (flags[i] !== 1) continue;
			inliers++;
			kept.push(dst[i * 2], dst[i * 2 + 1]);
			moved += Math.hypot(dst[i * 2] - src[i * 2], dst[i * 2 + 1] - src[i * 2 + 1]);
		}
		srcMat.delete();
		dstMat.delete();
		mask.delete();
		if (H.empty() || inliers < MIN_POINTS) {
			H.delete();
			return null;
		}
		const h = H.data64F;
		H.delete();
		const next = corners.map((p) => {
			const w = h[6] * p.x + h[7] * p.y + h[8];
			return { x: (h[0] * p.x + h[1] * p.y + h[2]) / w, y: (h[3] * p.x + h[4] * p.y + h[5]) / w };
		});
		const bounded = next.every(
			(p) => p.x > -gray.cols * 0.3 && p.x < gray.cols * 1.3 && p.y > -gray.rows * 0.3 && p.y < gray.rows * 1.3
		);
		// A hand or a bad frame can yield a degenerate homography; insist on a sane shape.
		if (!bounded || !convex(next) || inliers < src.length / 4 || !similar(corners, next)) return null;
		return { corners: next, inliers, moved: moved / inliers, kept: new Float32Array(kept) };
	}

	/**
	 * Corner-like features inside the board quad grown by 20%, so the frame edge is included.
	 * This OpenCV.js build lacks goodFeaturesToTrack, so the Shi–Tomasi response is
	 * computed with cornerMinEigenVal and thinned by hand with a minimum spacing.
	 */
	private seed(gray: Mat, corners: Point[]): Float32Array {
		const cv = this.cv;
		const c = centroid(corners);
		const grown = corners.map((p) => ({ x: c.x + (p.x - c.x) * 1.2, y: c.y + (p.y - c.y) * 1.2 }));
		const eig = new cv.Mat();
		cv.cornerMinEigenVal(gray, eig, 3, 3);
		const data = eig.data32F;
		const w = gray.cols;
		const h = gray.rows;
		let max = 0;
		for (let i = 0; i < data.length; i++) if (data[i] > max) max = data[i];
		const floor = max * 0.01;
		const candidates: { x: number; y: number; v: number }[] = [];
		for (let y = 1; y < h - 1; y++) {
			for (let x = 1; x < w - 1; x++) {
				const v = data[y * w + x];
				if (v < floor) continue;
				if (
					v < data[(y - 1) * w + x - 1] || v < data[(y - 1) * w + x] || v < data[(y - 1) * w + x + 1] ||
					v < data[y * w + x - 1] || v < data[y * w + x + 1] ||
					v < data[(y + 1) * w + x - 1] || v < data[(y + 1) * w + x] || v < data[(y + 1) * w + x + 1]
				)
					continue;
				if (!inside({ x, y }, grown)) continue;
				candidates.push({ x, y, v });
			}
		}
		eig.delete();
		candidates.sort((p, q) => q.v - p.v);
		const spacing = 8;
		const taken = new Set<string>();
		const out: number[] = [];
		for (const p of candidates) {
			if (out.length / 2 >= MAX_POINTS) break;
			const key = `${Math.floor(p.x / spacing)}:${Math.floor(p.y / spacing)}`;
			if (taken.has(key)) continue;
			taken.add(key);
			out.push(p.x, p.y);
		}
		return new Float32Array(out);
	}

	/**
	 * Find the board. Candidate quads come from edge contours (and an optional prior,
	 * such as the previous corners); each is snapped to the grid lines and scored by
	 * how strongly those lines show up, so a chessboard beats a larger table edge.
	 */
	detect(gray: Mat, prior?: Point[]): Detection | null {
		const job = this.search(gray, prior);
		while (!job.step(Infinity).done);
		return job.result;
	}

	/**
	 * Incremental full-frame search: call `step(budgetMs)` once per frame until it
	 * reports done, then read `result`. The frame is copied so later frames may be
	 * fed to tracking meanwhile. Coarse snaps at low resolution rank every
	 * candidate; the most promising few are then refined at full resolution.
	 */
	search(gray: Mat, prior?: Point[]): Search {
		const copy = gray.clone();
		// Stage 0 (with the learned classifier): score the corner candidates in chunks,
		// spread over frames. The lattice and the board candidates are built from them.
		const pool = this.xcorner ? this.xcorner.candidates(copy) : null;
		const probs = pool ? new Float32Array(pool.length) : null;
		let scoredUpTo = 0;
		let prepared = false;
		let candidates: Point[][] = [];
		// Lattice candidates and the prior skip the coarse ranking: they are few and
		// already shaped for perspective, which the coarse pass cannot score fairly.
		let priority: (Detection & { score?: number; anchored?: boolean; neighbour?: boolean; pinned?: boolean; span?: number })[] = [];
		const prepare = () => {
			// The saddle-point lattice gives candidates that already have the right
			// rotation and perspective; the window sweep remains as a fallback for boards
			// whose inner corners are mostly hidden.
			const corners = pool && probs ? XCorner.select(pool, probs) : undefined;
			const lattice = this.fromLattice(copy, corners);
			candidates = [...this.quads(copy).slice(0, 8), ...this.windows(copy)];
			priority = [
				...(prior && prior.length === 4 ? [{ corners: prior, quality: 0 }] : []),
				...lattice.map((c) => ({ corners: c.quad, quality: 0, score: c.score, anchored: c.anchored, neighbour: c.neighbour, pinned: c.pinned, span: c.span }))
			];
			job.total = (pool?.length ?? 0) + candidates.length + SHORTLIST + priority.length;
			prepared = true;
		};
		const coarse: (Detection & { score?: number; anchored?: boolean; neighbour?: boolean })[] = [];
		let index = 0;
		let best: Detection | null = null;
		let bestAnchored: Detection | null = null;
		let anchoredScore = 0;
		let stage: 'coarse' | 'refine' | 'done' = 'coarse';
		let refined = 0;
		const SHORTLIST = 14;
		const complete = () => {
			// Low-angle gate: if the best fully confirmed board does not actually show
			// its far half (pieces hide it), the near-edge anchored estimate is the one
			// that is right about depth, so it takes over.
			// The anchored estimate is a fallback for boards whose far half is hidden:
			// it is used only when nothing passed the full grid confirmation.
			void anchoredScore;
			// Agreement between the winning confirmation and the corner lattice's own
			// placement is strong evidence; dense pieces can drag the raw score below the
			// bar, so such a board is accepted regardless.
			if (best) {
				const b = best;
				if (this.blockQuads.some((q) => shift(b.corners, q) < side(q) * 0.06)) {
					best = { corners: b.corners, quality: Math.max(b.quality, GOOD + 0.02) };
				}
			}
			if (!best || best.quality < GOOD) best = bestAnchored ?? best;
			if (best && best !== bestAnchored) best = this.polish(copy, best);
			// The best guess is returned even when weak; callers compare `quality` with GOOD.
			const result = best && { corners: this.orient(copy, order(best.corners)), quality: best.quality };
			copy.delete();
			stage = 'done';
			return result;
		};
		// Lattice candidates are refined before any window is looked at: when one is
		// confirmed convincingly the sweep is skipped, which is the common case.
		let early = 0;
		const job: Search = {
			total: (pool?.length ?? 0) + 1,
			done: 0,
			result: null,
			step: (budgetMs: number) => {
				if (stage === 'done') return { done: true };
				const until = performance.now() + budgetMs;
				if (!prepared) {
					while (pool && probs && scoredUpTo < pool.length && performance.now() < until) {
						const to = Math.min(pool.length, scoredUpTo + XCorner.chunk);
						this.xcorner!.score(copy, pool, scoredUpTo, to, probs);
						scoredUpTo = to;
					}
					job.done = scoredUpTo;
					if (pool && scoredUpTo < pool.length) return { done: false };
					prepare();
					return { done: false };
				}
				while (stage === 'coarse' && early < priority.length && performance.now() < until) {
					const start = priority[early++];
					if (start.pinned) {
						// Placement decided by the learned corners. A grid snap may only polish it;
						// it must not slide it onto the border.
						const snapped = this.refine(copy, start.corners);
						const close = snapped && shift(snapped.corners, start.corners) < side(start.corners) / 40;
						const corners = close ? snapped!.corners : start.corners;
						// Quality grows with how much of the board the corners cover.
						const quality = GOOD + 0.2 + Math.min(1, (start.score ?? 0) / 49) * 0.6;
						if (!best || quality > best.quality) best = { corners, quality };
						if ((start.span ?? 0) >= 5 && (start.score ?? 0) >= 24) {
							// Strong lattice: no need for the window sweep.
							index = candidates.length;
							coarse.length = 0;
							early = priority.length;
							stage = 'refine';
							refined = 0;
						}
						continue;
					}
					const found = this.refineLattice(copy, { quad: start.corners, score: start.score ?? 0, anchored: start.anchored });
					if (!found || !this.consistent(found.corners)) continue;
					if (start.anchored) {
						if (!bestAnchored || (start.score ?? 0) > anchoredScore) {
							bestAnchored = found;
							anchoredScore = start.score ?? 0;
						}
					} else if (!best || found.quality > best.quality) best = found;
					// Only the lattice's primary placement (index 4 of the 3×3 set) may end the search early.
					const primary = this.blockQuads[4];
					const onGrid = primary !== undefined && shift(found.corners, primary) < side(primary) * 0.06;
					if (!start.anchored && !start.neighbour && onGrid && found.quality >= GOOD + 0.35) {
						// Confirmed on the lattice's own placement with margin: done.
						index = candidates.length;
						coarse.length = 0;
						early = priority.length;
						stage = 'refine';
						refined = 0;
					}
				}
				if (stage === 'coarse' && early < priority.length) return { done: false };
				while (stage === 'coarse' && index < candidates.length && performance.now() < until) {
					const d = this.snap(copy, candidates[index++], 160);
					if (d) coarse.push(d);
				}
				if (stage === 'coarse' && index >= candidates.length) {
					coarse.sort((a, b) => b.quality - a.quality);
					coarse.splice(SHORTLIST);
					stage = 'refine';
				}
				// Full-resolution refinement of the shortlist, one candidate per call at most.
				while (stage === 'refine' && refined < coarse.length && performance.now() < until) {
					const start = coarse[refined++] as Detection & { score?: number; anchored?: boolean; neighbour?: boolean };
					const found =
						start.score !== undefined
							? this.refineLattice(copy, { quad: start.corners, score: start.score, anchored: start.anchored })
							: this.refine(copy, start.corners);
					if (!found || !this.consistent(found.corners)) continue;
					let r = start.neighbour ? { corners: found.corners, quality: found.quality * 0.75 } : found;
					// A full confirmation that lands on the lattice's own block placement is
					// backed by two independent cues; dense pieces can drag the raw score
					// down, so such a quad always clears the acceptance bar.
					if (!start.neighbour && !start.anchored && (start.score ?? 0) >= 8 && shift(found.corners, start.corners) < side(start.corners) * 0.06) {
						r = { corners: r.corners, quality: Math.max(r.quality, GOOD + 0.02) };
					}
					if (start.anchored) {
						if (!bestAnchored || (start.score ?? 0) > anchoredScore) {
							bestAnchored = r;
							anchoredScore = start.score ?? 0;
						}
					} else if (!best || r.quality > best.quality) best = r;
				}
				job.done = (pool?.length ?? 0) + early + index + refined;
				if (stage === 'refine' && refined >= coarse.length) {
					job.result = complete();
					return { done: true };
				}
				return { done: false };
			},
			cancel: () => {
				if (stage !== 'done') copy.delete();
				stage = 'done';
			}
		};
		return job;
	}

	/**
	 * Re-acquire a board whose labels are already known: run a full detection and
	 * rotate the result so each corner is nearest its previous position. Returns null
	 * when nothing is found or the board moved so far that the labels cannot be kept.
	 */
	reacquire(gray: Mat, prior: Point[]): Detection | null {
		const found = this.detect(gray);
		if (!found || found.quality < GOOD) return null;
		let best = { k: 0, cost: Infinity };
		for (let k = 0; k < 4; k++) {
			const rotated = [...found.corners.slice(k), ...found.corners.slice(0, k)];
			const cost = rotated.reduce((sum, p, i) => sum + Math.hypot(p.x - prior[i].x, p.y - prior[i].y), 0);
			if (cost < best.cost) best = { k, cost };
		}
		if (best.cost > side(prior) * 2) return null;
		return { corners: [...found.corners.slice(best.k), ...found.corners.slice(0, best.k)], quality: found.quality };
	}

	/**
	 * Guess which edge is white's: at the start of a game the two ranks nearest
	 * white are the brightest (light pieces on both colours of square). The quad is
	 * rotated so that edge comes first, which makes corner 0 a1 and corner 1 h1
	 * because the corners already run counterclockwise on screen.
	 */
	orient(gray: Mat, quad: Point[]): Point[] {
		const cv = this.cv;
		const S = 64;
		const src = cv.matFromArray(4, 1, cv.CV_32FC2, quad.flatMap((p) => [p.x, p.y]));
		const dst = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, S, 0, S, S, 0, S]);
		const m = cv.getPerspectiveTransform(src, dst);
		const square = new cv.Mat();
		cv.warpPerspective(gray, square, m, new cv.Size(S, S));
		const d = square.data;
		const band = S / 4;
		const sums = [0, 0, 0, 0];
		for (let y = 0; y < S; y++) {
			for (let x = 0; x < S; x++) {
				const v = d[y * S + x];
				if (y < band) sums[0] += v;
				if (x >= S - band) sums[1] += v;
				if (y >= S - band) sums[2] += v;
				if (x < band) sums[3] += v;
			}
		}
		src.delete();
		dst.delete();
		m.delete();
		square.delete();
		// Compare each edge with the opposite one; the largest surplus is white's side.
		const surplus = sums.map((v, i) => v - sums[(i + 2) % 4]);
		const k = surplus.indexOf(Math.max(...surplus));
		return [...quad.slice(k), ...quad.slice(0, k)];
	}

	/**
	 * Square windows at several scales and positions. The grid snap pulls any window
	 * that overlaps the board well onto it, so no clean outline contour is needed.
	 */
	private windows(gray: Mat): Point[][] {
		const out: Point[][] = [];
		const h = gray.rows;
		const w = gray.cols;
		for (const f of [0.4, 0.6, 0.85]) {
			const sh = h * f;
			const step = sh / 2;
			for (const aspect of [1, 1.5]) {
				const sw = sh * aspect;
				for (let y = 0; y + sh <= h + 1; y += step) {
					for (let x = 0; x + sw <= w + 1; x += step) {
						// A camera looking from the side sees the far edge shorter; the
						// top-narrow trapezoid gets such boards within the snap's reach.
						for (const narrow of [1, 0.6]) {
							const inset = (sw * (1 - narrow)) / 2;
							out.push([
								{ x: x + inset, y },
								{ x: x + sw - inset, y },
								{ x: x + sw, y: y + sh },
								{ x, y: y + sh }
							]);
						}
					}
				}
			}
		}
		return out;
	}

	/**
	 * Board candidates from the saddle-point lattice. The lattice homography
	 * rectifies a generous region around the found corners so that one cell is a
	 * known number of pixels; a nine-line comb with that period then finds the
	 * board's outer lines in each direction, and the corners map back to the image.
	 * Several plausible extents are returned so the normal scoring picks the best.
	 */
	/**
	 * Which 8×8 block of the lattice is the board. The placements that enclose every
	 * found corner are the candidates, widened by one cell in case an outer line of false
	 * corners survived trimming; the learned ranker picks among them.
	 */
	private place(gray: Mat, lat: Lattice): { i0: number; j0: number } | null {
		if (!this.placement) return block(gray, lat, true);
		const cands: { i0: number; j0: number }[] = [];
		for (let i0 = lat.imax - 8; i0 <= lat.imin; i0++) {
			for (let j0 = lat.jmax - 8; j0 <= lat.jmin; j0++) cands.push({ i0, j0 });
		}
		if (cands.length === 0) return block(gray, lat, true);
		const scores = this.placement.rank(gray, lat.H, cands);
		const ranked = cands.map((c, k) => ({ c, s: scores[k] })).sort((a, b) => b.s - a.s);
		// A confident network decides. When its top two are close, the edge evidence of
		// those two decides instead: the network is sensitive to sub-cell framing on some
		// low-angle frames, the edge test is not.
		if (ranked.length < 2 || ranked[0].s - ranked[1].s >= 3) return ranked[0].c;
		const edge = (c: { i0: number; j0: number }) => block(gray, lat, true, c)?.score ?? -Infinity;
		return edge(ranked[0].c) >= edge(ranked[1].c) ? ranked[0].c : ranked[1].c;
	}

	/** One-shot classifier scores for the current candidate pool. */
	private scoreAll(gray: Mat): Float32Array {
		return this.xcorner!.scoreAll(gray, this.xcorner!.candidates(gray));
	}

	/** The strongest lattice of the last search, used to reject quads with a wrong scale. */
	private reference: Lattice | null = null;
	/** The lattice's block placement and its eight neighbours from the last search, when its score was decent. */
	private blockQuads: Point[][] = [];

	/**
	 * True when `quad` has the same cell size as the reference lattice at its centre
	 * (within 15%). Without a trustworthy lattice every quad is accepted.
	 */
	consistent(quad: Point[]): boolean {
		const lat = this.reference;
		if (!lat || lat.points.length < 20) return true;
		const inv = invert(lat.H);
		if (!inv) return true;
		const m = homography(quad);
		const c = project(m, 0.5, 0.5);
		const l = { x: (inv[0] * c.x + inv[1] * c.y + inv[2]) / (inv[6] * c.x + inv[7] * c.y + inv[8]), y: (inv[3] * c.x + inv[4] * c.y + inv[5]) / (inv[6] * c.x + inv[7] * c.y + inv[8]) };
		const H = lat.H;
		const at = (i: number, j: number): Point => {
			const w = H[6] * i + H[7] * j + H[8];
			return { x: (H[0] * i + H[1] * j + H[2]) / w, y: (H[3] * i + H[4] * j + H[5]) / w };
		};
		const lu = at(l.x + 1, l.y);
		const lv = at(l.x, l.y + 1);
		const lo = at(l.x, l.y);
		const latU = Math.hypot(lu.x - lo.x, lu.y - lo.y);
		const latV = Math.hypot(lv.x - lo.x, lv.y - lo.y);
		const qu = project(m, 0.5 + 1 / 8, 0.5);
		const qv = project(m, 0.5, 0.5 + 1 / 8);
		const quadU = Math.hypot(qu.x - c.x, qu.y - c.y);
		const quadV = Math.hypot(qv.x - c.x, qv.y - c.y);
		// The lattice axes may be swapped relative to the quad's; compare as a set.
		const a = [quadU, quadV].sort((x, y) => x - y);
		const b = [latU, latV].sort((x, y) => x - y);
		const ok = (x: number, y: number) => x / y > 0.85 && x / y < 1.18;
		return ok(a[0], b[0]) && ok(a[1], b[1]);
	}

	fromLattice(gray: Mat, corners?: Saddle[]): { quad: Point[]; score: number; anchored?: boolean; neighbour?: boolean; pinned?: boolean; span?: number }[] {
		const cv = this.cv;
		const learned = corners !== undefined || this.xcorner !== null;
		const points = corners ?? (this.xcorner ? XCorner.select(this.xcorner.candidates(gray), this.scoreAll(gray)) : saddles(cv, gray));
		const found = lattices(cv, points);
		this.reference = null;
		// With learned corners, a lattice of many points pins the board: the placement
		// must enclose every corner, so it is decided by the corners, not by edges.
		if (learned) {
			const pinned: { quad: Point[]; score: number; pinned: boolean; span: number }[] = [];
			for (const raw of found) {
				if (raw.points.length < 16) continue;
				const lat = trim(cv, gray, realign(cv, gray, raw, points));
				if (lat.points.length < 12) continue;
				const b = this.place(gray, lat);
				if (!b) continue;
				const H = lat.H;
				const at = (i: number, j: number): Point => {
					const w = H[6] * i + H[7] * j + H[8];
					return { x: (H[0] * i + H[1] * j + H[2]) / w, y: (H[3] * i + H[4] * j + H[5]) / w };
				};
				const span = Math.min(lat.imax - lat.imin, lat.jmax - lat.jmin);
				pinned.push({ quad: [at(b.i0, b.j0), at(b.i0 + 8, b.j0), at(b.i0 + 8, b.j0 + 8), at(b.i0, b.j0 + 8)], score: lat.points.length, pinned: true, span });
				this.reference ??= lat;
			}
			if (pinned.length) {
				this.blockQuads = [];
				return pinned.sort((a, b) => b.score - a.score);
			}
		}
		this.reference = found[0] ?? null;
		this.blockQuads = [];
		const scored = found
			.map((lat) => ({ lat, b: block(gray, lat) }))
			.filter((x): x is { lat: (typeof found)[number]; b: NonNullable<ReturnType<typeof block>> } => x.b !== null)
			.sort((u, v) => v.b.score - u.b.score)
			.slice(0, 2);
		const out: { quad: Point[]; score: number; anchored?: boolean; neighbour?: boolean }[] = [];
		// Low-angle placement first: when pieces hide the far half, the anchored
		// estimate is the only one that can be right. A strongly anchored board also
		// suppresses the block placements, which are blind to the depth ambiguity.
		for (const lat of found) {
			// Only lattices with many corners pin the homography well enough to extrapolate an edge.
			if (lat.points.length < 20) continue;
			const a = anchored(gray, lat);
			if (!a) continue;
			const H = lat.H;
			const at = (i: number, j: number): Point => {
				const w = H[6] * i + H[7] * j + H[8];
				return { x: (H[0] * i + H[1] * j + H[2]) / w, y: (H[3] * i + H[4] * j + H[5]) / w };
			};
			out.push({ quad: [at(a.i0, a.j0), at(a.i0 + 8, a.j0), at(a.i0 + 8, a.j0 + 8), at(a.i0, a.j0 + 8)], score: a.score, anchored: true });
		}
		for (const { lat, b } of scored) {
			const H = lat.H;
			const at = (i: number, j: number): Point => {
				const w = H[6] * i + H[7] * j + H[8];
				return { x: (H[0] * i + H[1] * j + H[2]) / w, y: (H[3] * i + H[4] * j + H[5]) / w };
			};
			const quad = (i0: number, j0: number) => [at(i0, j0), at(i0 + 8, j0), at(i0 + 8, j0 + 8), at(i0, j0 + 8)];
			out.push({ quad: quad(b.i0, b.j0), score: b.score });
			if (this.blockQuads.length === 0 && b.score >= 8) {
				for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) this.blockQuads.push(quad(b.i0 + di, b.j0 + dj));
			}
			// Neighbouring placements too, in case a strong border edge won the block
			// search; they are discounted so they only win when clearly better.
			for (const di of [-1, 0, 1]) {
				for (const dj of [-1, 0, 1]) {
					if (di || dj) out.push({ quad: quad(b.i0 + di, b.j0 + dj), score: b.score * 0.5, neighbour: true });
				}
			}
			// When the block score is weak (few visible corners, poorly constrained
			// homography), also try placements centred on the corner cluster itself.
			if (b.score < 10) {
				const ci = Math.round((lat.imin + lat.imax) / 2 - 4);
				const cj = Math.round((lat.jmin + lat.jmax) / 2 - 4);
				for (let di = -3; di <= 3; di++) {
					for (let dj = -3; dj <= 3; dj++) {
						if (ci + di !== b.i0 || cj + dj !== b.j0) out.push({ quad: quad(ci + di, cj + dj), score: 0, neighbour: true });
					}
				}
			}
		}
		return out;
	}

	/**
	 * Refinement for a lattice candidate. The normal snap comes first; if the far
	 * part of the board is hidden behind pieces it fails, so a tight snap judged on
	 * the visible half follows; and a strongly supported block is accepted as is.
	 */
	private refineLattice(gray: Mat, cand: { quad: Point[]; score: number; anchored?: boolean }): Detection | null {
		const full = this.refine(gray, cand.quad);
		// Block placements must pass the full grid confirmation: when the far half of
		// the board is hidden they are blind to depth and a shifted quad would pass a
		// weaker check.
		if (!cand.anchored) return full;
		// An anchored board is right about depth by construction. A confirmation is
		// used only if it stays close; otherwise the anchored quad itself is accepted
		// at a modest quality, so any fully confirmed candidate still wins.
		if (full && shift(full.corners, cand.quad) < side(cand.quad) * 0.05) return { corners: full.corners, quality: GOOD + 0.05 };
		const half = this.snap(gray, cand.quad, 256, true, true);
		if (half && shift(half.corners, cand.quad) < side(cand.quad) * 0.05) return { corners: half.corners, quality: GOOD + 0.03 };
		const visible = this.checker(gray, cand.quad, true);
		if (cand.score >= 25 && visible >= 0.2) return { corners: cand.quad, quality: GOOD + 0.02 };
		return null;
	}

	/** Convex quadrilaterals from the edge map, largest first. */
	private quads(gray: Mat): Point[][] {
		const cv = this.cv;
		const blur = new cv.Mat();
		cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0);
		const edges = new cv.Mat();
		cv.Canny(blur, edges, 40, 120);
		const kernel = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3));
		cv.dilate(edges, edges, kernel);
		const contours = new cv.MatVector();
		const hierarchy = new cv.Mat();
		cv.findContours(edges, contours, hierarchy, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
		const minArea = gray.rows * gray.cols * 0.02;
		const out: { pts: Point[]; area: number }[] = [];
		for (let i = 0; i < contours.size(); i++) {
			const contour = contours.get(i);
			const approx = new cv.Mat();
			cv.approxPolyDP(contour, approx, 0.03 * cv.arcLength(contour, true), true);
			if (approx.rows === 4 && cv.isContourConvex(approx)) {
				const area = cv.contourArea(approx);
				const pts = Array.from({ length: 4 }, (_, k) => ({
					x: approx.data32S[k * 2],
					y: approx.data32S[k * 2 + 1]
				}));
				const sides = pts.map((p, k) => Math.hypot(p.x - pts[(k + 1) % 4].x, p.y - pts[(k + 1) % 4].y));
				if (area > minArea && Math.max(...sides) / Math.min(...sides) < 3) out.push({ pts, area });
			}
			approx.delete();
			contour.delete();
		}
		blur.delete();
		edges.delete();
		kernel.delete();
		contours.delete();
		hierarchy.delete();
		return out.sort((a, b) => b.area - a.area).map((q) => q.pts);
	}

	/**
	 * Local search around a solution: nudge each edge by a third of a cell in both
	 * directions and re-snap tightly, keeping any improvement. This escapes the
	 * common local optimum where one edge sits on the board's border instead of the
	 * last grid line.
	 */
	private polish(gray: Mat, start: Detection): Detection {
		let best = start;
		for (let round = 0; round < 3; round++) {
			const before = best.quality;
			const q = best.corners;
			const nudge = side(q) / 24;
			const edges: [number, number][] = [
				[0, 1],
				[1, 2],
				[2, 3],
				[3, 0]
			];
			for (const [a, b] of edges) {
				// Outward normal of edge a-b (pointing away from the quad centre).
				const c = centroid(q);
				const mx = (q[a].x + q[b].x) / 2 - c.x;
				const my = (q[a].y + q[b].y) / 2 - c.y;
				const len = Math.hypot(mx, my) || 1;
				for (const dir of [1, -1]) {
					const moved = q.map((p, i) =>
						i === a || i === b ? { x: p.x + (mx / len) * nudge * dir, y: p.y + (my / len) * nudge * dir } : p
					);
					const next = this.snap(gray, moved, 256, true);
					if (next && next.quality > best.quality && this.consistent(next.corners)) best = next;
				}
			}
			if (best.quality <= before + 1e-6) break;
		}
		return best;
	}

	/** Up to five passes of grid snapping, each starting from the previous result. */
	refine(gray: Mat, quad: Point[]): Detection | null {
		let current = this.snap(gray, quad);
		if (!current) return null;
		let best = current;
		for (let i = 0; i < 4; i++) {
			const next = this.snap(gray, current.corners, 256, i >= 1);
			if (!next) break;
			const settled = shift(next.corners, current.corners) < 1;
			current = next;
			if (next.quality > best.quality) best = next;
			if (settled) break;
		}
		// A later pass can slide onto a neighbouring edge; keep the strongest pass.
		return best;
	}

	/**
	 * Snap a quad to the 8×8 grid around it. The quad is warped to a square with a
	 * margin, the edge energy is summed per column in the top and bottom halves and
	 * per row in the left and right halves, and a nine-line comb is fitted to each
	 * profile. The two combs per direction give the outer grid lines with their
	 * slope, so a quad that is rotated, shifted or scaled against the board is pulled
	 * onto it. Returns null when no clear grid exists.
	 */
	private snap(gray: Mat, quad: Point[], S = 256, tight = false, partial = false): Detection | null {
		const cv = this.cv;
		const M = Math.round(S * 0.16);
		const inner = S - 2 * M;
		const src = cv.matFromArray(4, 1, cv.CV_32FC2, quad.flatMap((p) => [p.x, p.y]));
		const dst = cv.matFromArray(4, 1, cv.CV_32FC2, [M, M, S - M, M, S - M, S - M, M, S - M]);
		const forward = cv.getPerspectiveTransform(src, dst);
		const back = cv.getPerspectiveTransform(dst, src);
		const square = new cv.Mat();
		cv.warpPerspective(gray, square, forward, new cv.Size(S, S));
		const gx = new cv.Mat();
		const gy = new cv.Mat();
		cv.Sobel(square, gx, cv.CV_32F, 1, 0, 3);
		cv.Sobel(square, gy, cv.CV_32F, 0, 1, 3);
		const cols = new Float64Array(S);
		const rows = new Float64Array(S);
		const colsTop = new Float64Array(S);
		const colsBottom = new Float64Array(S);
		const rowsLeft = new Float64Array(S);
		const rowsRight = new Float64Array(S);
		const half = S / 2;
		const dx = gx.data32F;
		const dy = gy.data32F;
		for (let y = 0; y < S; y++) {
			for (let x = 0; x < S; x++) {
				const ax = Math.abs(dx[y * S + x]);
				const ay = Math.abs(dy[y * S + x]);
				cols[x] += ax;
				rows[y] += ay;
				if (y < half) colsTop[x] += ax;
				else colsBottom[x] += ax;
				if (x < half) rowsLeft[y] += ay;
				else rowsRight[y] += ay;
			}
		}
		const b = Float64Array.from(back.data64F);
		src.delete();
		dst.delete();
		forward.delete();
		back.delete();
		square.delete();
		gx.delete();
		gy.delete();

		const cell = inner / 8;
		const coarse = S < 200;
		const x = fit(cols, cell * 0.5, cell * 1.4, undefined, coarse, false, partial);
		const y = fit(rows, cell * 0.5, cell * 1.4, undefined, coarse, false, partial);
		const grid = Math.min(x.ratio, y.ratio);
		if (grid < 1.2) return null;
		// The coarse pass only ranks candidates, so it skips the slope fits.
		const top = coarse ? x : fit(colsTop, cell * 0.5, cell * 1.4, x, false, tight);
		const bottom = coarse ? x : fit(colsBottom, cell * 0.5, cell * 1.4, x, false, tight);
		const left = coarse ? y : fit(rowsLeft, cell * 0.5, cell * 1.4, y, false, tight);
		const right = coarse ? y : fit(rowsRight, cell * 0.5, cell * 1.4, y, false, tight);

		const q1 = S / 4;
		const q3 = (3 * S) / 4;
		const leftLine = [{ x: top.start, y: q1 }, { x: bottom.start, y: q3 }];
		const rightLine = [{ x: top.end, y: q1 }, { x: bottom.end, y: q3 }];
		const topLine = [{ x: q1, y: left.start }, { x: q3, y: right.start }];
		const bottomLine = [{ x: q1, y: left.end }, { x: q3, y: right.end }];
		const warped = [
			intersect(leftLine[0], leftLine[1], topLine[0], topLine[1]),
			intersect(rightLine[0], rightLine[1], topLine[0], topLine[1]),
			intersect(rightLine[0], rightLine[1], bottomLine[0], bottomLine[1]),
			intersect(leftLine[0], leftLine[1], bottomLine[0], bottomLine[1])
		];
		const corners = warped.map((p) => {
			const w = b[6] * p.x + b[7] * p.y + b[8];
			return { x: (b[0] * p.x + b[1] * p.y + b[2]) / w, y: (b[3] * p.x + b[4] * p.y + b[5]) / w };
		});
		if (!convex(corners)) return null;
		// Squaring the checker term separates the board from a grid-like quad shifted by
		// whole cells; the exclusivity term punishes grid lines just outside the quad.
		const exclusive = Math.min(1, Math.max(0.15, 1.2 - Math.max(x.beyond, y.beyond)));
		return { corners, quality: grid * this.checker(gray, corners, partial) ** 2 * exclusive };
	}

	/**
	 * How well the cells alternate light and dark: the fraction of cells whose
	 * brightness relative to their rank's mean matches a checkerboard, mapped so
	 * that chance (one half) gives 0 and a perfect pattern gives 1. Pieces spoil a
	 * few cells; a quad that is off by a cell or not on a board scores near 0.
	 */
	/** Index of the quad side nearest the camera (lowest on screen): 0 a1-h1, 1 h1-h8, 2 h8-a8, 3 a8-a1. */
	static near(quad: Point[]): number {
		const ys = quad.map((p, k) => (p.y + quad[(k + 1) % 4].y) / 2);
		return ys.indexOf(Math.max(...ys));
	}

	checker(gray: Mat, quad: Point[], half: boolean | 'near' | 'far' = false): number {
		const cv = this.cv;
		const C = 8;
		const S = C * 8;
		const src = cv.matFromArray(4, 1, cv.CV_32FC2, quad.flatMap((p) => [p.x, p.y]));
		const dst = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, S, 0, S, S, 0, S]);
		const m = cv.getPerspectiveTransform(src, dst);
		const square = new cv.Mat();
		cv.warpPerspective(gray, square, m, new cv.Size(S, S));
		const means: number[] = [];
		const pixels = square.data;
		for (let r = 0; r < 8; r++) {
			for (let f = 0; f < 8; f++) {
				let sum = 0;
				for (let yy = 2; yy < C - 2; yy++) {
					for (let xx = 2; xx < C - 2; xx++) sum += pixels[(r * C + yy) * S + f * C + xx];
				}
				means.push(sum / ((C - 4) * (C - 4)));
			}
		}
		src.delete();
		dst.delete();
		m.delete();
		square.delete();
		// Optionally judge only the half nearest the camera, where pieces do not hide the squares.
		const side = half ? Tracker.near(quad) : -1;
		const near = half === 'far' ? (side + 2) % 4 : side;
		const keep = (r: number, f: number) =>
			near === 0 ? r < 4 : near === 2 ? r >= 4 : near === 1 ? f >= 4 : near === 3 ? f < 4 : true;
		let agree = 0;
		let total = 0;
		for (let r = 0; r < 8; r++) {
			const row = means.slice(r * 8, r * 8 + 8);
			const mean = row.reduce((a, v) => a + v, 0) / 8;
			for (let f = 0; f < 8; f++) {
				if (!keep(r, f)) continue;
				total++;
				const expected = (r + f) % 2 === 0 ? 1 : -1;
				if (Math.sign(row[f] - mean) === expected) agree++;
			}
		}
		const fraction = total ? Math.max(agree, total - agree) / total : 0.5;
		return Math.max(0, (fraction - 0.5) * 2);
	}
}
