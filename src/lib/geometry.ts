export type Point = { x: number; y: number };

/** Row-major 3x3 matrix mapping board coordinates (u, v, 1) to image pixels (x, y, w). */
export type Homography = Float64Array;

/**
 * Homography from the unit square to an arbitrary quad.
 * Corner order: (0,0) -> corners[0], (1,0) -> corners[1], (1,1) -> corners[2], (0,1) -> corners[3].
 * Heckbert's closed form, so no linear solver is needed.
 */
export function homography(corners: Point[]): Homography {
	const [p0, p1, p2, p3] = corners;
	const dx1 = p1.x - p2.x;
	const dx2 = p3.x - p2.x;
	const dx3 = p0.x - p1.x + p2.x - p3.x;
	const dy1 = p1.y - p2.y;
	const dy2 = p3.y - p2.y;
	const dy3 = p0.y - p1.y + p2.y - p3.y;
	const det = dx1 * dy2 - dx2 * dy1;
	const g = det === 0 ? 0 : (dx3 * dy2 - dx2 * dy3) / det;
	const h = det === 0 ? 0 : (dx1 * dy3 - dx3 * dy1) / det;
	const a = p1.x - p0.x + g * p1.x;
	const b = p3.x - p0.x + h * p3.x;
	const d = p1.y - p0.y + g * p1.y;
	const e = p3.y - p0.y + h * p3.y;
	return new Float64Array([a, b, p0.x, d, e, p0.y, g, h, 1]);
}

export function project(m: Homography, u: number, v: number): Point {
	const w = m[6] * u + m[7] * v + m[8];
	return { x: (m[0] * u + m[1] * v + m[2]) / w, y: (m[3] * u + m[4] * v + m[5]) / w };
}

export function scale(corners: Point[], factor: number): Point[] {
	return corners.map((p) => ({ x: p.x * factor, y: p.y * factor }));
}

/**
 * Resample the board region of `src` into a square `size` x `size` RGBA buffer
 * so that files run left to right and ranks run top to bottom (rank 1 at the top).
 */
export function warp(src: ImageData, m: Homography, size: number, out: Uint8ClampedArray): void {
	const data = src.data;
	const w = src.width;
	const h = src.height;
	const step = 1 / size;
	for (let row = 0; row < size; row++) {
		const v = (row + 0.5) * step;
		for (let col = 0; col < size; col++) {
			const u = (col + 0.5) * step;
			const z = m[6] * u + m[7] * v + m[8];
			const x = Math.floor((m[0] * u + m[1] * v + m[2]) / z);
			const y = Math.floor((m[3] * u + m[4] * v + m[5]) / z);
			const o = (row * size + col) * 4;
			if (x < 0 || y < 0 || x >= w || y >= h) {
				out[o] = out[o + 1] = out[o + 2] = 0;
				out[o + 3] = 255;
				continue;
			}
			const i = (y * w + x) * 4;
			out[o] = data[i];
			out[o + 1] = data[i + 1];
			out[o + 2] = data[i + 2];
			out[o + 3] = 255;
		}
	}
}
