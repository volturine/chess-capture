import type { Mat } from '@techstark/opencv-js';
import type { Cv } from './cv.js';

/**
 * Learned board-placement ranker (trained in `training/placement.py`).
 *
 * The corner lattice fixes the grid but can leave the board's extent ambiguous by whole
 * rows or columns: corners next to pieces are hidden, and a wooden frame looks like one
 * more line. Each candidate 8×8 placement is rectified with one cell of margin (10×10
 * cells, 8 px each) and scored; the highest score wins. Sampling mirrors `rectify` in
 * training/placement.py.
 */

const CELL = 8;
const SIZE = CELL * 10;

let files = 0;

export class Placement {
	private net: ReturnType<Cv['readNetFromONNX']>;

	constructor(
		private cv: Cv,
		bytes: Uint8Array
	) {
		const name = `placement-${files++}.onnx`;
		(cv as unknown as { FS_createDataFile(p: string, n: string, d: Uint8Array, r: boolean, w: boolean, o: boolean): void }).FS_createDataFile('/', name, bytes, true, false, false);
		this.net = cv.readNetFromONNX(name);
	}

	/**
	 * Score each candidate origin (i0, j0) of the lattice homography H; higher is better.
	 * Each candidate is scored in all eight rotations and mirror images and the scores
	 * averaged: the network is only approximately invariant, and the lattice's axes may
	 * be turned or mirrored relative to anything it saw in training.
	 */
	rank(gray: Mat, H: ArrayLike<number>, candidates: { i0: number; j0: number }[]): Float32Array {
		const cv = this.cv;
		const n = candidates.length;
		const out = new Float32Array(n);
		if (n === 0) return out;
		const V = 8;
		const data = new Float32Array(n * V * SIZE * SIZE);
		const base = new Float32Array(SIZE * SIZE);
		const rect = new cv.Mat();
		for (let k = 0; k < n; k++) {
			const { i0, j0 } = candidates[k];
			// Rectified pixel (x, y) -> lattice (i0 - 1 + x / 8, j0 - 1 + y / 8) -> image.
			const T = [1 / CELL, 0, i0 - 1, 0, 1 / CELL, j0 - 1, 0, 0, 1];
			const M: number[] = [];
			for (let r = 0; r < 3; r++) {
				for (let c = 0; c < 3; c++) M.push(H[r * 3] * T[c] + H[r * 3 + 1] * T[3 + c] + H[r * 3 + 2] * T[6 + c]);
			}
			const m = cv.matFromArray(3, 3, cv.CV_64F, M);
			cv.warpPerspective(gray, rect, m, new cv.Size(SIZE, SIZE), cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, cv.BORDER_REPLICATE);
			m.delete();
			let sum = 0;
			const pixels = rect.data;
			for (let q = 0; q < SIZE * SIZE; q++) {
				base[q] = pixels[q];
				sum += pixels[q];
			}
			const mean = sum / (SIZE * SIZE);
			let sq = 0;
			for (let q = 0; q < SIZE * SIZE; q++) {
				base[q] -= mean;
				sq += base[q] * base[q];
			}
			const scale = 1 / (Math.sqrt(sq / (SIZE * SIZE)) + 4);
			for (let q = 0; q < SIZE * SIZE; q++) base[q] *= scale;
			// The eight symmetries of the square: optional transpose, then flips of x and y.
			for (let v = 0; v < V; v++) {
				const o = (k * V + v) * SIZE * SIZE;
				const swap = (v & 4) !== 0;
				const fx = (v & 1) !== 0;
				const fy = (v & 2) !== 0;
				for (let y = 0; y < SIZE; y++) {
					for (let x = 0; x < SIZE; x++) {
						let sx = swap ? y : x;
						let sy = swap ? x : y;
						if (fx) sx = SIZE - 1 - sx;
						if (fy) sy = SIZE - 1 - sy;
						data[o + y * SIZE + x] = base[sy * SIZE + sx];
					}
				}
			}
		}
		rect.delete();
		const rows = n * V * SIZE;
		const img = cv.matFromArray(rows, SIZE, cv.CV_32F, data);
		const blob = cv.blobFromImage(img, 1, new cv.Size(SIZE, rows), new cv.Scalar(0), false, false);
		this.net.setInput(blob);
		const result = this.net.forward();
		const scores = result.data32F;
		for (let k = 0; k < n; k++) {
			let total = 0;
			for (let v = 0; v < V; v++) total += scores[k * V + v];
			out[k] = total / V;
		}
		img.delete();
		blob.delete();
		result.delete();
		return out;
	}
}
