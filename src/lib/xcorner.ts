import type { Mat } from '@techstark/opencv-js';
import type { Cv } from './cv.js';
import type { Point } from './geometry.js';
import type { Saddle } from './lattice.js';

/**
 * Learned x-corner classifier: a small CNN (trained in `training/`) that decides from a
 * 21×21 patch whether a candidate point is a place where four squares meet. It replaces the
 * hand-written ring test, which wood grain, pieces, shadows and clutter fooled.
 *
 * Candidate detection and patch sampling mirror `training/common.py` exactly; change both
 * together and retrain.
 */

const PATCH = 21;
/** Window sizes in pixels at 640-px frame width; together they cover cells of 10..70 px. */
const SCALES = [16, 26, 42];
const LIMIT = 1000;
const FLOOR = 0.003;
const RADIUS = 3;
/** Patches per forward pass: small enough that one pass fits a frame's time budget on a phone. */
const CHUNK = 360;

let files = 0;

export class XCorner {
	private net: ReturnType<Cv['readNetFromONNX']>;

	constructor(
		private cv: Cv,
		bytes: Uint8Array
	) {
		const name = `xcorner-${files++}.onnx`;
		(cv as unknown as { FS_createDataFile(p: string, n: string, d: Uint8Array, r: boolean, w: boolean, o: boolean): void }).FS_createDataFile('/', name, bytes, true, false, false);
		this.net = cv.readNetFromONNX(name);
	}

	/** Strongest saddle-response peaks, strongest first (matches `candidates` in training/common.py). */
	candidates(gray: Mat): Point[] {
		const cv = this.cv;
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
		const floor = max * FLOOR;
		const margin = RADIUS + 4;
		const found: { x: number; y: number; v: number }[] = [];
		for (let y = margin; y < h - margin; y++) {
			for (let x = margin; x < w - margin; x++) {
				const v = r[y * w + x];
				if (v <= 0 || v < floor) continue;
				let peak = true;
				for (let dy = -RADIUS; dy <= RADIUS && peak; dy++) {
					const row = (y + dy) * w;
					for (let dx = -RADIUS; dx <= RADIUS; dx++) {
						if (r[row + x + dx] > v) {
							peak = false;
							break;
						}
					}
				}
				if (peak) found.push({ x, y, v });
			}
		}
		found.sort((a, b) => b.v - a.v);
		return found.slice(0, LIMIT).map((p) => ({ x: p.x, y: p.y }));
	}

	/**
	 * Probability of being an x-corner for points[from..to), the maximum over the patch sizes.
	 * Written into `out`; call repeatedly with consecutive ranges to spread the work over frames.
	 */
	score(gray: Mat, points: Point[], from: number, to: number, out: Float32Array): void {
		const cv = this.cv;
		const n = (to - from) * SCALES.length;
		if (n <= 0) return;
		const data = new Float32Array(n * PATCH * PATCH);
		const src = gray.data;
		const w = gray.cols;
		const h = gray.rows;
		let o = 0;
		for (let k = from; k < to; k++) {
			const { x, y } = points[k];
			for (const window of SCALES) {
				const step = window / PATCH;
				const start = o;
				let sum = 0;
				for (let v = 0; v < PATCH; v++) {
					const sy = y + (v - (PATCH - 1) / 2) * step;
					for (let u = 0; u < PATCH; u++) {
						const sx = x + (u - (PATCH - 1) / 2) * step;
						// Bilinear with replicated border, like cv2.remap(INTER_LINEAR, BORDER_REPLICATE).
						const cx = Math.min(w - 1, Math.max(0, sx));
						const cy = Math.min(h - 1, Math.max(0, sy));
						const x0 = Math.floor(cx);
						const y0 = Math.floor(cy);
						const x1 = Math.min(w - 1, x0 + 1);
						const y1 = Math.min(h - 1, y0 + 1);
						const fx = cx - x0;
						const fy = cy - y0;
						const a = src[y0 * w + x0] * (1 - fx) + src[y0 * w + x1] * fx;
						const b = src[y1 * w + x0] * (1 - fx) + src[y1 * w + x1] * fx;
						const val = a * (1 - fy) + b * fy;
						data[o++] = val;
						sum += val;
					}
				}
				const mean = sum / (PATCH * PATCH);
				let sq = 0;
				for (let q = start; q < o; q++) {
					data[q] -= mean;
					sq += data[q] * data[q];
				}
				const scale = 1 / (Math.sqrt(sq / (PATCH * PATCH)) + 4);
				for (let q = start; q < o; q++) data[q] *= scale;
			}
		}
		const img = cv.matFromArray(n * PATCH, PATCH, cv.CV_32F, data);
		const blob = cv.blobFromImage(img, 1, new cv.Size(PATCH, n * PATCH), new cv.Scalar(0), false, false);
		this.net.setInput(blob);
		const result = this.net.forward();
		const p = result.data32F;
		for (let k = from; k < to; k++) {
			let best = 0;
			for (let s = 0; s < SCALES.length; s++) best = Math.max(best, p[(k - from) * SCALES.length + s]);
			out[k] = best;
		}
		img.delete();
		blob.delete();
		result.delete();
	}

	/** Score every point in one go (tests and one-shot detection). */
	scoreAll(gray: Mat, points: Point[]): Float32Array {
		const out = new Float32Array(points.length);
		for (let k = 0; k < points.length; k += CHUNK / SCALES.length) {
			this.score(gray, points, k, Math.min(points.length, k + CHUNK / SCALES.length), out);
		}
		return out;
	}

	/** Points the network accepts, most confident first, capped like the old saddle list. */
	static select(points: Point[], p: Float32Array, threshold = 0.5, cap = 220): Saddle[] {
		const out: Saddle[] = [];
		for (let k = 0; k < points.length; k++) if (p[k] >= threshold) out.push({ x: points[k].x, y: points[k].y, s: p[k] });
		out.sort((a, b) => b.s - a.s);
		return out.slice(0, cap);
	}

	static readonly chunk = CHUNK / SCALES.length;
}
