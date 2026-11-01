import type { Mat } from '@techstark/opencv-js';
import type { Cv } from './cv.js';
import type { Point } from './geometry.js';

/** A detected saddle point (chessboard inner corner candidate). */
export type Saddle = Point & { s: number };

export type Lattice = {
	/** Row-major 3×3 homography from lattice coordinates (i, j) to image pixels. */
	H: Float64Array;
	/** Assigned points with their integer lattice coordinates. */
	points: { i: number; j: number; x: number; y: number }[];
	imin: number;
	imax: number;
	jmin: number;
	jmax: number;
};

const MAX_SADDLES = 220;

/**
 * Saddle points of the image: where the Hessian determinant is strongly negative.
 * Square corners of a chessboard are the strongest saddles in a typical scene, and
 * the response does not depend on the board's rotation.
 */
export function saddles(cv: Cv, gray: Mat): Saddle[] {
	const blur = new cv.Mat();
	cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 1.2);
	const ixx = new cv.Mat();
	const iyy = new cv.Mat();
	const ixy = new cv.Mat();
	cv.Sobel(blur, ixx, cv.CV_32F, 2, 0, 3);
	cv.Sobel(blur, iyy, cv.CV_32F, 0, 2, 3);
	cv.Sobel(blur, ixy, cv.CV_32F, 1, 1, 3);
	const w = gray.cols;
	const h = gray.rows;
	const r = new Float32Array(w * h);
	let max = 0;
	// Each .data32F access builds a new typed-array view in OpenCV.js: read them once.
	const xy = ixy.data32F;
	const xx = ixx.data32F;
	const yy = iyy.data32F;
	for (let k = 0; k < w * h; k++) {
		const v = xy[k] * xy[k] - xx[k] * yy[k];
		if (v > 0) {
			r[k] = v;
			if (v > max) max = v;
		}
	}
	blur.delete();
	ixx.delete();
	iyy.delete();
	ixy.delete();
	const floor = max * 0.02;
	const out: Saddle[] = [];
	const R = 3;
	const img = gray.data;
	const ring = 4;
	const cs = Array.from({ length: 8 }, (_, k) => Math.round(Math.cos((k * Math.PI) / 4) * ring));
	const sn = Array.from({ length: 8 }, (_, k) => Math.round(Math.sin((k * Math.PI) / 4) * ring));
	for (let y = R + ring; y < h - R - ring; y++) {
		for (let x = R + ring; x < w - R - ring; x++) {
			const v = r[y * w + x];
			if (v < floor) continue;
			let peak = true;
			for (let dy = -R; dy <= R && peak; dy++) {
				for (let dx = -R; dx <= R; dx++) {
					if ((dx || dy) && r[(y + dy) * w + x + dx] > v) {
						peak = false;
						break;
					}
				}
			}
			if (!peak) continue;
			// Ring test: around an x-corner, samples a quarter turn apart differ while
			// samples half a turn apart match. Edges and T-junctions fail this.
			const I = cs.map((c, k) => img[(y + sn[k]) * w + x + c]);
			let quarter = 0;
			let half = 0;
			for (let k = 0; k < 8; k++) {
				quarter += Math.abs(I[k] - I[(k + 2) % 8]);
				half += Math.abs(I[k] - I[(k + 4) % 8]);
			}
			if (quarter < 80 || quarter - half < quarter * 0.45) continue;
			out.push({ x, y, s: v * (quarter - half) });
		}
	}
	out.sort((a, b) => b.s - a.s);
	return out.slice(0, MAX_SADDLES);
}

/**
 * Edge strength across the lattice segment from (i, j) to (i + di, j + dj): the
 * mean absolute intensity difference between the two sides of the segment,
 * sampled along it. Pieces leave gaps, so callers should use robust statistics.
 */
export function segment(gray: Mat, H: ArrayLike<number>, i: number, j: number, di: number, dj: number, adaptive = false): number {
	const a = apply(H, i, j);
	const b = apply(H, i + di, j + dj);
	const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
	// Optionally sample either side of the line at a distance that scales with the
	// local cell size: near, large cells have blurrier edges than far, small ones.
	const c = apply(H, i + dj, j + di);
	const across = Math.hypot(c.x - a.x, c.y - a.y) || len;
	const off = adaptive ? Math.min(6, Math.max(2, across * 0.12)) : 2.5;
	const nx = (-(b.y - a.y) / len) * off;
	const ny = ((b.x - a.x) / len) * off;
	const w = gray.cols;
	const h = gray.rows;
	const d = gray.data;
	let sum = 0;
	let n = 0;
	for (let k = 1; k < 12; k++) {
		const t = k / 12;
		const x = a.x + (b.x - a.x) * t;
		const y = a.y + (b.y - a.y) * t;
		const x1 = Math.round(x + nx);
		const y1 = Math.round(y + ny);
		const x2 = Math.round(x - nx);
		const y2 = Math.round(y - ny);
		if (x1 < 0 || x2 < 0 || y1 < 0 || y2 < 0 || x1 >= w || x2 >= w || y1 >= h || y2 >= h) continue;
		sum += Math.abs(d[y1 * w + x1] - d[y2 * w + x2]);
		n++;
	}
	return n > 0 ? sum / n : 0;
}

/**
 * The 8×8 block of lattice cells whose grid segments carry the most edge energy
 * (25th percentile over the 144 segments, so pieces hiding a few do not matter),
 * minus the energy of the ring of segments one cell outside, which a board does
 * not have. Returns the block's origin in lattice coordinates and its score.
 */
export type Block = { i0: number; j0: number; score: number };

/**
 * The 8×8 block of lattice cells whose grid segments carry the most edge energy
 * (25th percentile over the 144 segments, so pieces hiding a few do not matter),
 * minus the strongest side of the ring of segments one cell outside: a block
 * shifted by a cell still has one side on the real grid, a board has none.
 */
export function block(gray: Mat, lat: Lattice, enclose = false, only?: { i0: number; j0: number }): Block | null {
	const reach = 9;
	// With trustworthy corners (from the learned classifier) every found corner is an
	// inner corner, so the board must enclose them all with one cell of margin:
	// i0 + 1 <= imin and imax <= i0 + 7. A full 7-corner span pins the placement.
	const i0min = enclose ? lat.imax - 7 : lat.imin - reach;
	const i0max = enclose ? lat.imin - 1 : lat.imax + 1;
	const j0min = enclose ? lat.jmax - 7 : lat.jmin - reach;
	const j0max = enclose ? lat.jmin - 1 : lat.jmax + 1;
	const w = gray.cols;
	const h = gray.rows;
	const inside = (i: number, j: number) => {
		const p = apply(lat.H, i, j);
		return p.x >= 0 && p.y >= 0 && p.x < w && p.y < h;
	};
	const cacheH = new Map<string, number>();
	const cacheV = new Map<string, number>();
	const eh = (i: number, j: number) => {
		const key = `${i},${j}`;
		let v = cacheH.get(key);
		if (v === undefined) {
			v = inside(i, j) && inside(i + 1, j) ? segment(gray, lat.H, i, j, 1, 0) : -1;
			cacheH.set(key, v);
		}
		return v;
	};
	const ev = (i: number, j: number) => {
		const key = `${i},${j}`;
		let v = cacheV.get(key);
		if (v === undefined) {
			v = inside(i, j) && inside(i, j + 1) ? segment(gray, lat.H, i, j, 0, 1) : -1;
			cacheV.set(key, v);
		}
		return v;
	};
	let best: Block | null = null;
	for (let i0 = only ? only.i0 : i0min; i0 <= (only ? only.i0 : i0max); i0++) {
		for (let j0 = only ? only.j0 : j0min; j0 <= (only ? only.j0 : j0max); j0++) {
			const values: number[] = [];
			let missing = 0;
			for (let i = i0; i < i0 + 8; i++) {
				for (let j = j0; j <= j0 + 8; j++) {
					const v = eh(i, j);
					if (v < 0) missing++;
					else values.push(v);
				}
			}
			for (let i = i0; i <= i0 + 8; i++) {
				for (let j = j0; j < j0 + 8; j++) {
					const v = ev(i, j);
					if (v < 0) missing++;
					else values.push(v);
				}
			}
			// Placements forced by the corners are kept even when part of the board is out
			// of frame; free placements need nearly all their segments in view.
			if (!enclose && (missing > 20 || values.length < 100)) continue;
			if (enclose && values.length < 20) {
				if (!best) best = { i0, j0, score: 0 };
				continue;
			}
			values.sort((a, b) => a - b);
			const inner = values[Math.floor(values.length * 0.25)];
			const sides = [
				Array.from({ length: 8 }, (_, k) => eh(i0 + k, j0 - 1)),
				Array.from({ length: 8 }, (_, k) => eh(i0 + k, j0 + 9)),
				Array.from({ length: 8 }, (_, k) => ev(i0 - 1, j0 + k)),
				Array.from({ length: 8 }, (_, k) => ev(i0 + 9, j0 + k))
			].map((side) => {
				const v = side.filter((x) => x >= 0).sort((a, b) => a - b);
				return v.length > 0 ? v[Math.floor(v.length * 0.5)] : 0;
			});
			const beyond = Math.max(...sides);
			const score = inner - beyond * 0.8;
			if (!best || score > best.score) best = { i0, j0, score };
		}
	}
	return best;
}

/**
 * Board placement for boards seen from a low angle, where pieces hide the far
 * half. The lattice axis whose lines converge most is the depth axis. The lateral
 * extent is measured on the rows where corners were actually found (so they are
 * visible), and the near edge is the strongest integer-lattice line toward the
 * camera with nothing one cell beyond it. The far edge is inferred as eight cells
 * from the near edge rather than searched. Returns null without a clear near edge.
 */
export function anchored(gray: Mat, lat: Lattice): Block | null {
	const H = lat.H;
	const w = gray.cols;
	const h = gray.rows;
	const inside = (i: number, j: number) => {
		const p = apply(H, i, j);
		return p.x >= 0 && p.y >= 0 && p.x < w && p.y < h;
	};
	// Depth axis: the one whose lines converge more (larger projective term).
	const convI = Math.abs(H[6]) / (Math.hypot(H[0], H[3]) || 1);
	const convJ = Math.abs(H[7]) / (Math.hypot(H[1], H[4]) || 1);
	const depthIsI = convI >= convJ;
	const ci = (lat.imin + lat.imax) / 2;
	const cj = (lat.jmin + lat.jmax) / 2;
	// Direction along the depth axis that moves toward the camera (down the image).
	const toward = depthIsI
		? Math.sign(apply(H, ci + 1, cj).y - apply(H, ci - 1, cj).y) || 1
		: Math.sign(apply(H, ci, cj + 1).y - apply(H, ci, cj - 1).y) || 1;
	// Segment from (depth a, lateral b): along the depth axis when alongDepth, else lateral.
	const seg = (a: number, b: number, alongDepth: boolean) => {
		const i = depthIsI ? a : b;
		const j = depthIsI ? b : a;
		const di = alongDepth === depthIsI ? 1 : 0;
		const dj = alongDepth === depthIsI ? 0 : 1;
		if (!inside(i, j) || !inside(i + di, j + dj)) return -1;
		return segment(gray, H, i, j, di, dj, true);
	};
	const amin = depthIsI ? lat.imin : lat.jmin;
	const amax = depthIsI ? lat.imax : lat.jmax;
	const bmin = depthIsI ? lat.jmin : lat.imin;
	const bmax = depthIsI ? lat.jmax : lat.imax;
	// Depth lines of constant a, measured across the lateral range where corners were
	// found. `pct` picks the percentile: inner lines are strong along their whole
	// length, but the board's outer edge alternates (dark square against the border
	// is faint, light square is clear), so edges are judged by a high percentile.
	const depth = (a: number, pct = 0.5) => {
		const v: number[] = [];
		for (let b = bmin - 1; b <= bmax; b++) {
			const e = seg(a, b, false);
			if (e >= 0) v.push(e);
		}
		if (v.length < 3) return -1;
		v.sort((x, y) => x - y);
		return v[Math.min(v.length - 1, Math.floor(v.length * pct))];
	};
	const innerLines: number[] = [];
	for (let a = amin; a <= amax; a++) {
		const e = depth(a);
		if (e >= 0) innerLines.push(e);
	}
	if (innerLines.length === 0) return null;
	innerLines.sort((x, y) => x - y);
	const typical = innerLines[Math.floor(innerLines.length / 2)];
	// Cell brightness and lateral alternation of a row of cells: squares alternate
	// light and dark, the wooden border and the table do not.
	const d = gray.data;
	const cellMean = (a: number, b: number): number => {
		let sum = 0;
		let n = 0;
		for (const [fa, fb] of [[0.3, 0.3], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7], [0.5, 0.5]]) {
			const i = depthIsI ? a + fa : b + fb;
			const j = depthIsI ? b + fb : a + fa;
			const p = apply(H, i, j);
			const x = Math.round(p.x);
			const y = Math.round(p.y);
			if (x < 0 || y < 0 || x >= w || y >= h) continue;
			sum += d[y * w + x];
			n++;
		}
		return n ? sum / n : NaN;
	};
	const strip = (row: number): number => {
		let total = 0;
		let n = 0;
		for (let b = bmin; b < bmax; b++) {
			const m = cellMean(row, b);
			const l = cellMean(row, b - 1);
			const r = cellMean(row, b + 1);
			if (Number.isNaN(m) || Number.isNaN(l) || Number.isNaN(r)) continue;
			total += Math.abs(m - (l + r) / 2);
			n++;
		}
		return n ? total / n : -1;
	};
	const strips: number[] = [];
	for (let row = amin; row < amax; row++) {
		const v = strip(row);
		if (v >= 0) strips.push(v);
	}
	if (strips.length === 0) return null;
	strips.sort((x, y) => x - y);
	const typicalStrip = strips[Math.floor(strips.length / 2)];
	// Walk toward the camera from the nearest found row. The near edge is the farthest
	// strong line whose inside row of cells still alternates while the row beyond it
	// (border or table) does not; this separates the playing surface from the wood.
	// File lines run along the depth axis and stop at the board's edge: in the row
	// of cells just inside the edge they are strong, in the strip beyond (border or
	// table) they are gone. Unlike square alternation this holds with pieces present.
	const crossing = (row: number) => {
		const v: number[] = [];
		for (let b = bmin; b <= bmax; b++) {
			const e = seg(row, b, true);
			if (e >= 0) v.push(e);
		}
		if (v.length < 3) return -1;
		v.sort((x, y) => x - y);
		return v[Math.floor(v.length / 2)];
	};
	const crossings: number[] = [];
	for (let row = amin; row < amax; row++) {
		const v = crossing(row);
		if (v >= 0) crossings.push(v);
	}
	crossings.sort((x, y) => x - y);
	const typicalCrossing = crossings.length ? crossings[Math.floor(crossings.length / 2)] : 0;
	// A saddle at a lattice line usually means the cells on both sides are board
	// cells, but an outer corner can slip through the corner filter, so the edge may
	// also coincide with the outermost found row.
	const start = toward > 0 ? amax : amin;
	const candidates: number[] = [];
	for (let k = 0; k <= 8; k++) {
		const a = start + toward * k;
		const line = depth(a, 0.7);
		if (line < 0) break;
		if (line < typical * 0.5) continue;
		const inRow = Math.min(a, a - toward);
		const outRow = Math.min(a, a + toward);
		const inside = crossing(inRow);
		const outside = crossing(outRow);
		const insideAlt = strip(inRow);
		const outsideAlt = strip(outRow);
		// Both must hold: pieces on the last rank break the alternation test alone,
		// while clutter beyond the board can imitate stopping lines alone.
		const linesStop = inside >= typicalCrossing * 0.5 && (outside < 0 || outside < inside * 0.5);
		const patternStops = insideAlt >= typicalStrip * 0.5 && (outsideAlt < 0 || outsideAlt < insideAlt * 0.6);
		if (linesStop && patternStops) candidates.push(a);
	}
	if (candidates.length === 0) return null;
	// Along the near edge the segments alternate: a light square against the border
	// is a clear edge, a dark one is faint. The eight board segments therefore show
	// four strong ones, and the segments just beyond the corners are weak.
	const place = (edge: number): { b0: number; score: number } | null => {
		const along = (b: number) => seg(edge, b, false);
		let best: { b0: number; score: number } | null = null;
		// A saddle at a lattice line means the cells on both sides are board cells:
		// cells bmin-1 .. bmax exist, so b0 <= bmin-1 and b0+7 >= bmax.
		for (let b0 = bmax - 7; b0 <= bmin - 1; b0++) {
			const run: number[] = [];
			for (let k = 0; k < 8; k++) {
				const e = along(b0 + k);
				if (e >= 0) run.push(e);
			}
			if (run.length < 6) continue;
			run.sort((x, y) => y - x);
			const strong = run.slice(0, 4).reduce((t, v) => t + v, 0) / 4;
			const outside = Math.max(along(b0 - 1), along(b0 + 8), 0);
			const score = strong - outside * 0.6;
			if (strong >= typical * 0.5 && (!best || score > best.score)) best = { b0, score };
		}
		return best;
	};
	// Farthest edge candidate toward the camera that also has a convincing lateral run.
	let edge: number | null = null;
	let lateral: { b0: number; score: number } | null = null;
	for (const a of [...candidates].reverse()) {
		const farEdge = a - toward * 8;
		if (toward > 0 ? farEdge > amin : farEdge < amax) continue;
		const p = place(a);
		if (p && p.score > 0) {
			edge = a;
			lateral = p;
			break;
		}
	}
	if (edge === null || !lateral) return null;
	const farEdge = edge - toward * 8;
	const a0 = Math.min(edge, farEdge);
	const b0 = lateral.b0;
	const i0 = depthIsI ? a0 : b0;
	const j0 = depthIsI ? b0 : a0;
	return { i0, j0, score: depth(edge, 0.7) };
}

/** Inverse of a 3×3 row-major matrix, or null when singular. */
export function invert(m: ArrayLike<number>): Float64Array | null {
	const [a, b, c, d, e, f, g, h, i] = Array.from(m);
	const A = e * i - f * h;
	const B = -(d * i - f * g);
	const C = d * h - e * g;
	const det = a * A + b * B + c * C;
	if (Math.abs(det) < 1e-12) return null;
	return new Float64Array([
		A / det,
		-(b * i - c * h) / det,
		(b * f - c * e) / det,
		B / det,
		(a * i - c * g) / det,
		-(a * f - c * d) / det,
		C / det,
		-(a * h - b * g) / det,
		(a * e - b * d) / det
	]);
}

function apply(H: ArrayLike<number>, i: number, j: number): Point {
	const w = H[6] * i + H[7] * j + H[8];
	return { x: (H[0] * i + H[1] * j + H[2]) / w, y: (H[3] * i + H[4] * j + H[5]) / w };
}

/** Index of the point nearest to (x, y) within `tol`, skipping used ones; -1 if none. */
function nearest(pts: Saddle[], used: Uint8Array, x: number, y: number, tol: number): number {
	let best = -1;
	let bd = tol * tol;
	for (let k = 0; k < pts.length; k++) {
		if (used[k]) continue;
		const dx = pts[k].x - x;
		const dy = pts[k].y - y;
		const d = dx * dx + dy * dy;
		if (d < bd) {
			bd = d;
			best = k;
		}
	}
	return best;
}

function homography(cv: Cv, pts: { i: number; j: number; x: number; y: number }[]): { H: Float64Array; inliers: number[] } | null {
	if (pts.length < 5) return null;
	return homographyInner(cv, pts);
}

function homographyInner(cv: Cv, pts: { i: number; j: number; x: number; y: number }[]): { H: Float64Array; inliers: number[] } | null {
	const src = cv.matFromArray(pts.length, 1, cv.CV_32FC2, pts.flatMap((p) => [p.i, p.j]));
	const dst = cv.matFromArray(pts.length, 1, cv.CV_32FC2, pts.flatMap((p) => [p.x, p.y]));
	const mask = new cv.Mat();
	const M = cv.findHomography(src, dst, cv.RANSAC, 4, mask);
	const inliers: number[] = [];
	const flags = mask.data;
	for (let k = 0; k < mask.rows; k++) if (flags[k] === 1) inliers.push(k);
	src.delete();
	dst.delete();
	mask.delete();
	if (M.empty()) {
		M.delete();
		return null;
	}
	const H = Float64Array.from(M.data64F);
	M.delete();
	return { H, inliers };
}

/** The best lattice, or null. */
export function grow(cv: Cv, pts: Saddle[]): Lattice | null {
	return lattices(cv, pts)[0] ?? null;
}

/**
 * Grow integer lattices over the saddle points. A seed is a point with four
 * roughly perpendicular neighbours at similar distances; from it, neighbours are
 * predicted by local extrapolation and snapped to nearby saddles. Once enough
 * points are assigned, a RANSAC homography re-predicts every cell, which handles
 * perspective. Diagonal bases are re-expressed in the finer axis lattice, each
 * lattice is refit on its densest 7×7 window, and the largest few are returned.
 */
export function lattices(cv: Cv, pts: Saddle[]): Lattice[] {
	// Near-square cells (top and moderate views) and strongly foreshortened cells
	// (low viewpoints) are grown separately; the largest lattices of both are kept.
	const all = [...latticesWith(cv, pts, 1.55), ...latticesWith(cv, pts, 3.3)];
	const kept: Lattice[] = [];
	for (const lat of all.sort((a, b) => b.points.length - a.points.length)) {
		const dup = kept.some((r) => lat.points.filter((p) => r.points.some((q) => q.x === p.x && q.y === p.y)).length > lat.points.length * 0.6);
		if (!dup) kept.push(lat);
	}
	return kept.slice(0, 4);
}


function latticesWith(cv: Cv, pts: Saddle[], maxRatio: number): Lattice[] {
	const n = pts.length;
	if (n < 8) return [];
	const near: number[][] = pts.map((p, a) =>
		pts
			.map((q, b) => ({ b, d: a === b ? Infinity : Math.hypot(q.x - p.x, q.y - p.y) }))
			.sort((u, v) => u.d - v.d)
			.slice(0, 8)
			.map((e) => e.b)
	);
	type Seed = { p: number; a: number; b: number; c: number; d: number; size: number };
	const seeds: Seed[] = [];
	const used0 = new Uint8Array(n);
	for (let p = 0; p < n; p++) {
		const P = pts[p];
		for (const a of near[p]) {
			const ua = { x: pts[a].x - P.x, y: pts[a].y - P.y };
			const la = Math.hypot(ua.x, ua.y);
			if (la < 8) continue;
			for (const b of near[p]) {
				if (b === a) continue;
				const ub = { x: pts[b].x - P.x, y: pts[b].y - P.y };
				const lb = Math.hypot(ub.x, ub.y);
				const cos = (ua.x * ub.x + ua.y * ub.y) / (la * lb);
				const cross = ua.x * ub.y - ua.y * ub.x;
				// Foreshortening can make cells three times longer than wide, so the two
				// basis vectors may differ a lot in length; they must still be near-perpendicular.
				if (Math.abs(cos) > 0.35 || cross <= 0 || lb / la < 1 / maxRatio || lb / la > maxRatio) continue;
				const c = nearest(pts, used0, P.x - ua.x, P.y - ua.y, la * 0.3);
				const d = nearest(pts, used0, P.x - ub.x, P.y - ub.y, lb * 0.3);
				if (c < 0 || d < 0) continue;
				// Near-square passes rank seeds by average spacing; foreshortened passes by
				// the short side, which is the spacing the nearest-neighbour unit reflects.
				seeds.push({ p, a, b, c, d, size: maxRatio > 2 ? Math.min(la, lb) : (la + lb) / 2 });
			}
		}
	}
	if (seeds.length === 0) return [];
	// Typical spacing between neighbouring saddles; a basis much longer than this is
	// a diagonal one (corner to corner across a cell) and is tried last.
	const nn = pts.map((p, a) => Math.hypot(pts[near[a][0]].x - p.x, pts[near[a][0]].y - p.y)).sort((u, v) => u - v);
	const unit = nn[Math.floor(nn.length / 2)];
	const density = (s: Seed) => pts.filter((q) => Math.hypot(q.x - pts[s.p].x, q.y - pts[s.p].y) < unit * 3.5).length;
	const dens = new Map(seeds.map((s) => [s, density(s)]));
	seeds.sort((u, v) => {
		const du = u.size <= unit * 1.35 ? 0 : 1;
		const dv = v.size <= unit * 1.35 ? 0 : 1;
		return du - dv || dens.get(v)! - dens.get(u)! || u.size - v.size;
	});
	const picked: Seed[] = [];
	for (const s of seeds) {
		if (picked.length >= 8) break;
		if (picked.every((t) => Math.hypot(pts[t.p].x - pts[s.p].x, pts[t.p].y - pts[s.p].y) > unit * 1.5)) picked.push(s);
	}

	const results: Lattice[] = [];
	for (const seed of picked) {
		const used = new Uint8Array(n);
		const coord = new Map<string, number>();
		const at = (i: number, j: number) => coord.get(`${i},${j}`);
		const assign = (i: number, j: number, k: number) => {
			coord.set(`${i},${j}`, k);
			used[k] = 1;
		};
		assign(0, 0, seed.p);
		assign(1, 0, seed.a);
		assign(0, 1, seed.b);
		assign(-1, 0, seed.c);
		assign(0, -1, seed.d);
		const queue: [number, number][] = [
			[0, 0],
			[1, 0],
			[0, 1],
			[-1, 0],
			[0, -1]
		];
		const dirs: [number, number][] = [
			[1, 0],
			[-1, 0],
			[0, 1],
			[0, -1]
		];
		// Pass 1: local extrapolation.
		while (queue.length) {
			const [i, j] = queue.shift()!;
			const k = at(i, j)!;
			for (const [di, dj] of dirs) {
				if (at(i + di, j + dj) !== undefined) continue;
				const back = at(i - di, j - dj);
				if (back === undefined) continue;
				const px = 2 * pts[k].x - pts[back].x;
				const py = 2 * pts[k].y - pts[back].y;
				const step = Math.hypot(pts[k].x - pts[back].x, pts[k].y - pts[back].y);
				if (Math.abs(i + di) > 9 || Math.abs(j + dj) > 9) continue;
				const m = nearest(pts, used, px, py, step * 0.3);
				if (m < 0) continue;
				assign(i + di, j + dj, m);
				queue.push([i + di, j + dj]);
			}
		}
		const collect = () =>
			[...coord.entries()].map(([key, k]) => {
				const [i, j] = key.split(',').map(Number);
				return { i, j, x: pts[k].x, y: pts[k].y };
			});
		let fit = homography(cv, collect());
		if (!fit) continue;
		// Pass 2: re-predict every lattice cell near the found extent with the homography.
		for (let round = 0; round < 2; round++) {
			const cur = collect();
			const is = cur.map((p) => p.i);
			const js = cur.map((p) => p.j);
			const imin = Math.max(-9, Math.min(...is) - 2);
			const imax = Math.min(9, Math.max(...is) + 2);
			const jmin = Math.max(-9, Math.min(...js) - 2);
			const jmax = Math.min(9, Math.max(...js) + 2);
			let added = 0;
			for (let i = imin; i <= imax; i++) {
				for (let j = jmin; j <= jmax; j++) {
					if (at(i, j) !== undefined) continue;
					const p = apply(fit.H, i, j);
					const q = apply(fit.H, i + 1, j);
					const step = Math.hypot(q.x - p.x, q.y - p.y);
					const m = nearest(pts, used, p.x, p.y, step * 0.25);
					if (m < 0) continue;
					assign(i, j, m);
					added++;
				}
			}
			const refit = homography(cv, collect());
			if (!refit) break;
			fit = refit;
			if (added === 0) break;
		}
		// A diagonal basis leaves the true axis neighbours at half-integer positions.
		// If many unused saddles sit there, re-express everything in the finer lattice.
		{
			const inv = invert(fit.H);
			if (inv) {
				const halves: { i: number; j: number; k: number }[] = [];
				for (let k = 0; k < n; k++) {
					if (used[k]) continue;
					const l = apply(inv, pts[k].x, pts[k].y);
					const fi = l.x - Math.floor(l.x);
					const fj = l.y - Math.floor(l.y);
					if (Math.abs(fi - 0.5) < 0.15 && Math.abs(fj - 0.5) < 0.15 && Math.abs(l.x) <= 9 && Math.abs(l.y) <= 9) {
						halves.push({ i: Math.floor(l.x), j: Math.floor(l.y), k });
					}
				}
				// Only rebase when the finer lattice is clearly real: many half-integer
				// points, and a new cell no smaller than the typical saddle spacing (a true
				// axis lattice already has the smallest spacing, so it never shrinks further).
				const o = apply(fit.H, 0, 0);
				const u = apply(fit.H, 1, 0);
				const v = apply(fit.H, 0, 1);
				const cellNow = Math.min(Math.hypot(u.x - o.x, u.y - o.y), Math.hypot(v.x - o.x, v.y - o.y));
				if (halves.length >= coord.size * 0.3 && cellNow / Math.SQRT2 >= unit * 0.8) {
					const entries = [...coord.entries()].map(([key, k]) => {
						const [i, j] = key.split(',').map(Number);
						return { i, j, k };
					});
					const before = new Map(coord);
					coord.clear();
					for (const e of entries) assign(e.i + e.j, e.i - e.j, e.k);
					for (const hpt of halves) {
						const i2 = hpt.i + hpt.j + 1;
						const j2 = hpt.i - hpt.j;
						if (at(i2, j2) === undefined) assign(i2, j2, hpt.k);
					}
					const refit = homography(cv, collect());
					if (refit && refit.inliers.length >= fit.inliers.length * 1.3) fit = refit;
					else {
						coord.clear();
						for (const [key, k] of before) coord.set(key, k);
						for (const hpt of halves) used[hpt.k] = 0;
					}
				}
			}
		}
		const all = collect();
		let inl = fit.inliers.map((k) => all[k]);
		if (inl.length < 8) continue;
		// A chessboard has at most 7×7 inner corners: keep the densest 7×7 window of
		// points and refit, so clutter picked up further away cannot bend the homography.
		const is = inl.map((p) => p.i);
		const js = inl.map((p) => p.j);
		const iLo = Math.min(...is);
		const jLo = Math.min(...js);
		const iN = Math.max(...is) - iLo + 1;
		const jN = Math.max(...js) - jLo + 1;
		if (iN > 40 || jN > 40) continue; // runaway lattice over clutter
		const grid = new Int32Array((iN + 1) * (jN + 1));
		for (const p of inl) grid[(p.i - iLo + 1) * (jN + 1) + (p.j - jLo + 1)]++;
		for (let a = 1; a <= iN; a++) {
			for (let b = 1; b <= jN; b++) {
				grid[a * (jN + 1) + b] += grid[(a - 1) * (jN + 1) + b] + grid[a * (jN + 1) + b - 1] - grid[(a - 1) * (jN + 1) + b - 1];
			}
		}
		const sum = (a0: number, b0: number, a1: number, b1: number) =>
			grid[a1 * (jN + 1) + b1] - grid[(a0 - 1) * (jN + 1) + b1] - grid[a1 * (jN + 1) + b0 - 1] + grid[(a0 - 1) * (jN + 1) + b0 - 1];
		let win = { i0: iLo, j0: jLo, count: -1 };
		for (let a = 1; a <= Math.max(1, iN - 6); a++) {
			for (let b = 1; b <= Math.max(1, jN - 6); b++) {
				const count = sum(a, b, Math.min(iN, a + 6), Math.min(jN, b + 6));
				if (count > win.count) win = { i0: a - 1 + iLo, j0: b - 1 + jLo, count };
			}
		}
		if (win.count >= 0) {
			const kept = inl.filter((p) => p.i >= win.i0 && p.i <= win.i0 + 6 && p.j >= win.j0 && p.j <= win.j0 + 6);
			const refit = homography(cv, kept);
			if (refit && refit.inliers.length >= 8) {
				fit = refit;
				inl = refit.inliers.map((k) => kept[k]);
			}
		}
		if (inl.length < 8) continue;
		// Inner corners of one board never span more than six cells; anything wider is
		// a runaway fit over clutter and would also make the block search enormous.
		if (Math.max(...inl.map((p) => p.i)) - Math.min(...inl.map((p) => p.i)) > 8) continue;
		if (Math.max(...inl.map((p) => p.j)) - Math.min(...inl.map((p) => p.j)) > 8) continue;
		const lat: Lattice = {
			H: fit.H,
			points: inl,
			imin: Math.min(...inl.map((p) => p.i)),
			imax: Math.max(...inl.map((p) => p.i)),
			jmin: Math.min(...inl.map((p) => p.j)),
			jmax: Math.max(...inl.map((p) => p.j))
		};
		// Skip near-duplicates of an already found lattice (mostly the same points).
		if (results.some((r) => lat.points.filter((p) => r.points.some((q) => q.x === p.x && q.y === p.y)).length > lat.points.length * 0.6)) {
			continue;
		}
		results.push(lat);
	}
	return results.sort((a, b) => b.points.length - a.points.length).slice(0, 4);
}

function median(v: number[]): number {
	if (v.length === 0) return 0;
	const s = [...v].sort((a, b) => a - b);
	return s[Math.floor(s.length / 2)];
}

function withExtent(H: Float64Array, points: Lattice['points']): Lattice {
	return {
		H,
		points,
		imin: Math.min(...points.map((p) => p.i)),
		imax: Math.max(...points.map((p) => p.i)),
		jmin: Math.min(...points.map((p) => p.j)),
		jmax: Math.max(...points.map((p) => p.j))
	};
}

/**
 * Fix the lattice's basis. Growth can pick neighbours that are real corners but not
 * along the board's axes: across a square's diagonal, or sheared (one step along an
 * edge, one diagonal), which perspective can make look perpendicular. Square edges run
 * along the true axes only, so the edge energy along each candidate direction tells
 * which pair of directions is the board's. Coordinates are then re-expressed in that
 * basis (exactly, since the candidates form integer or half-integer bases) and the
 * corners the old growth skipped are filled in from `pool`.
 */
export function realign(cv: Cv, gray: Mat, lat: Lattice, pool: Saddle[]): Lattice {
	const H = lat.H;
	const dirs: [number, number][] = [
		[1, 0], [0, 1], [1, 1], [1, -1], [2, 1], [1, 2], [2, -1], [1, -2], [0.5, 0.5], [0.5, -0.5]
	];
	const energy = dirs.map(([di, dj]) => median(lat.points.map((p) => segment(gray, H, p.i, p.j, di, dj))));
	// A true step lands on another corner; a half step along an edge lands mid-edge,
	// which has edge energy too. Count how often a step ends on a detected corner.
	const lands = dirs.map(([di, dj]) => {
		let hit = 0;
		let seen = 0;
		for (const p of lat.points) {
			const q = apply(H, p.i + di, p.j + dj);
			const o = apply(H, p.i, p.j);
			if (q.x < 0 || q.y < 0 || q.x >= gray.cols || q.y >= gray.rows) continue;
			seen++;
			const tol = Math.hypot(q.x - o.x, q.y - o.y) * 0.2 / Math.hypot(di, dj);
			if (pool.some((c) => Math.hypot(c.x - q.x, c.y - q.y) < tol)) hit++;
		}
		return seen ? hit / seen : 0;
	});
	const usable = dirs.map((_, k) => lands[k] >= 0.25);
	let best = { a: 0, b: 1, e: Math.min(energy[0], energy[1]) };
	for (let a = 0; a < dirs.length; a++) {
		if (!usable[a]) continue;
		for (let b = a + 1; b < dirs.length; b++) {
			if (!usable[b]) continue;
			const det = dirs[a][0] * dirs[b][1] - dirs[a][1] * dirs[b][0];
			if (Math.abs(Math.abs(det) - 1) > 1e-9 && Math.abs(Math.abs(det) - 0.5) > 1e-9) continue;
			const e = Math.min(energy[a], energy[b]);
			if (e > best.e) best = { a, b, e };
		}
	}
	// Keep the current basis unless another pair is clearly stronger.
	if (best.a === 0 && best.b === 1) return lat;
	if (best.e <= Math.min(energy[0], energy[1]) * 1.25) return lat;
	const [d1, d2] = [dirs[best.a], dirs[best.b]];
	const det = d1[0] * d2[1] - d1[1] * d2[0];
	// (i, j) = I·d1 + J·d2  =>  (I, J) = inverse([d1 d2]) · (i, j)
	const convert = (i: number, j: number) => ({ I: Math.round((d2[1] * i - d2[0] * j) / det), J: Math.round((-d1[1] * i + d1[0] * j) / det) });
	let points = lat.points.map((p) => {
		const c = convert(p.i, p.j);
		return { i: c.I, j: c.J, x: p.x, y: p.y };
	});
	let fit = homography(cv, points);
	if (!fit) return lat;
	const taken = new Set(points.map((p) => `${p.x},${p.y}`));
	const ext = withExtent(fit.H, points);
	if (ext.imax - ext.imin > 14 || ext.jmax - ext.jmin > 14) return lat;
	for (let i = ext.imin - 1; i <= ext.imax + 1; i++) {
		for (let j = ext.jmin - 1; j <= ext.jmax + 1; j++) {
			if (points.some((p) => p.i === i && p.j === j)) continue;
			const p = apply(fit.H, i, j);
			const q = apply(fit.H, i + 1, j);
			const tol = Math.hypot(q.x - p.x, q.y - p.y) * 0.25;
			let near: Saddle | null = null;
			let bd = tol;
			for (const c of pool) {
				if (taken.has(`${c.x},${c.y}`)) continue;
				const dd = Math.hypot(c.x - p.x, c.y - p.y);
				if (dd < bd) {
					bd = dd;
					near = c;
				}
			}
			if (near) {
				taken.add(`${near.x},${near.y}`);
				points.push({ i, j, x: near.x, y: near.y });
			}
		}
	}
	fit = homography(cv, points) ?? fit;
	points = fit.inliers.map((k) => points[k]);
	// A board has at most 7×7 inner corners: keep the densest 7×7 block, so a few
	// points picked up beyond the board cannot void the correction.
	let win = { i0: 0, j0: 0, n: -1 };
	const is = points.map((p) => p.i);
	const js = points.map((p) => p.j);
	for (let i0 = Math.min(...is); i0 <= Math.max(Math.min(...is), Math.max(...is) - 6); i0++) {
		for (let j0 = Math.min(...js); j0 <= Math.max(Math.min(...js), Math.max(...js) - 6); j0++) {
			const n = points.filter((p) => p.i >= i0 && p.i <= i0 + 6 && p.j >= j0 && p.j <= j0 + 6).length;
			if (n > win.n) win = { i0, j0, n };
		}
	}
	points = points.filter((p) => p.i >= win.i0 && p.i <= win.i0 + 6 && p.j >= win.j0 && p.j <= win.j0 + 6);
	if (points.length < 8) return lat;
	fit = homography(cv, points) ?? fit;
	points = fit.inliers.map((k) => points[k]);
	return points.length >= 8 ? withExtent(fit.H, points) : lat;
}

/**
 * Remove outer lines of corners that are not on the board. Between two neighbouring
 * lines of a board the squares alternate light and dark; beyond the board (border,
 * table, piece tops seen from a low angle) they do not. A real line has alternation
 * on at least one side, so outer lines failing on both sides are trimmed, then the
 * homography is refit on what remains.
 */
export function trim(cv: Cv, gray: Mat, lat: Lattice): Lattice {
	let cur = lat;
	const w = gray.cols;
	const h = gray.rows;
	const d = gray.data;
	for (let round = 0; round < 6; round++) {
		const H = cur.H;
		const cell = (i: number, j: number): number => {
			let s = 0;
			let n = 0;
			for (const [a, b] of [[0.3, 0.3], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7], [0.5, 0.5]]) {
				const p = apply(H, i + a, j + b);
				const x = Math.round(p.x);
				const y = Math.round(p.y);
				if (x < 0 || y < 0 || x >= w || y >= h) continue;
				s += d[y * w + x];
				n++;
			}
			return n ? s / n : NaN;
		};
		// Alternation of the strip of cells between line `a` and `a + 1` of one axis.
		const strip = (alongI: boolean, a: number): number => {
			let t = 0;
			let n = 0;
			const lo = alongI ? cur.jmin - 1 : cur.imin - 1;
			const hi = alongI ? cur.jmax : cur.imax;
			for (let b = lo; b <= hi; b++) {
				const m = alongI ? cell(a, b) : cell(b, a);
				const l = alongI ? cell(a, b - 1) : cell(b - 1, a);
				const r = alongI ? cell(a, b + 1) : cell(b + 1, a);
				if (Number.isNaN(m) || Number.isNaN(l) || Number.isNaN(r)) continue;
				t += Math.abs(m - (l + r) / 2);
				n++;
			}
			return n ? t / n : -1;
		};
		const strips = [
			...Array.from({ length: cur.imax - cur.imin + 2 }, (_, k) => strip(true, cur.imin - 1 + k)),
			...Array.from({ length: cur.jmax - cur.jmin + 2 }, (_, k) => strip(false, cur.jmin - 1 + k))
		].filter((v) => v >= 0);
		const typical = median(strips);
		const weak = (v: number) => v >= 0 && v < typical * 0.4;
		// How far a line's points sit from their grid positions, in cells. Real corners
		// lie on the grid; piece tops seen from a low angle only land near it.
		const residual = (key: 'i' | 'j', v: number): { n: number; res: number } => {
			const pts = cur.points.filter((p) => p[key] === v);
			let sum = 0;
			for (const p of pts) {
				const a = apply(H, p.i, p.j);
				const u = apply(H, p.i + 1, p.j);
				const q = apply(H, p.i, p.j + 1);
				const c = Math.sqrt(Math.hypot(u.x - a.x, u.y - a.y) * Math.hypot(q.x - a.x, q.y - a.y)) || 1;
				sum += Math.hypot(p.x - a.x, p.y - a.y) / c;
			}
			return { n: pts.length, res: pts.length ? sum / pts.length : 0 };
		};
		// Pieces on both sides also kill the alternation of real starting-position lines,
		// so a weak strip alone is not enough: the line must also fit the grid badly.
		const off = (key: 'i' | 'j', v: number) => {
			const r = residual(key, v);
			return r.res > 0.08 || (r.n <= 4 && r.res > 0.04);
		};
		const drop: ((p: Lattice['points'][number]) => boolean)[] = [];
		if (weak(strip(true, cur.imin - 1)) && weak(strip(true, cur.imin)) && off('i', cur.imin)) drop.push((p) => p.i === cur.imin);
		if (weak(strip(true, cur.imax - 1)) && weak(strip(true, cur.imax)) && off('i', cur.imax)) drop.push((p) => p.i === cur.imax);
		if (weak(strip(false, cur.jmin - 1)) && weak(strip(false, cur.jmin)) && off('j', cur.jmin)) drop.push((p) => p.j === cur.jmin);
		if (weak(strip(false, cur.jmax - 1)) && weak(strip(false, cur.jmax)) && off('j', cur.jmax)) drop.push((p) => p.j === cur.jmax);
		if (drop.length === 0) break;
		const kept = cur.points.filter((p) => !drop.some((f) => f(p)));
		if (kept.length < 8) break;
		const fit = homography(cv, kept);
		if (!fit) break;
		cur = withExtent(fit.H, kept);
	}
	return cur;
}
