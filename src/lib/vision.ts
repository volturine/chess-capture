/** Per-square appearance: mean R, G, B and luminance standard deviation. */
export type Features = Float32Array;

export const SQUARES = 64;
const STRIDE = 4;
/** Fraction of each square's edge that is ignored, so neighbouring pieces leaning in matter less. */
const MARGIN = 0.2;

export function features(rgba: Uint8ClampedArray, size: number): Features {
	const out = new Float32Array(SQUARES * STRIDE);
	const cell = size / 8;
	const lo = Math.floor(cell * MARGIN);
	const hi = Math.ceil(cell * (1 - MARGIN));
	for (let rank = 0; rank < 8; rank++) {
		for (let file = 0; file < 8; file++) {
			let r = 0;
			let g = 0;
			let b = 0;
			let l = 0;
			let l2 = 0;
			let n = 0;
			const y0 = Math.floor(rank * cell);
			const x0 = Math.floor(file * cell);
			for (let y = y0 + lo; y < y0 + hi; y++) {
				for (let x = x0 + lo; x < x0 + hi; x++) {
					const i = (y * size + x) * 4;
					const pr = rgba[i];
					const pg = rgba[i + 1];
					const pb = rgba[i + 2];
					const lum = 0.299 * pr + 0.587 * pg + 0.114 * pb;
					r += pr;
					g += pg;
					b += pb;
					l += lum;
					l2 += lum * lum;
					n++;
				}
			}
			const o = (rank * 8 + file) * STRIDE;
			out[o] = r / n;
			out[o + 1] = g / n;
			out[o + 2] = b / n;
			out[o + 3] = Math.sqrt(Math.max(0, l2 / n - (l / n) ** 2));
		}
	}
	return out;
}

/** Raw per-square distance in [0, ~1.4]. */
export function distance(a: Features, b: Features): Float32Array {
	const out = new Float32Array(SQUARES);
	for (let s = 0; s < SQUARES; s++) {
		const o = s * STRIDE;
		const dr = a[o] - b[o];
		const dg = a[o + 1] - b[o + 1];
		const db = a[o + 2] - b[o + 2];
		const ds = a[o + 3] - b[o + 3];
		out[s] = Math.sqrt((dr * dr + dg * dg + db * db) / 3) / 255 + Math.abs(ds) / 255;
	}
	return out;
}

/** Largest per-square distance; used to decide whether consecutive frames are still. */
export function motion(a: Features, b: Features): number {
	const d = distance(a, b);
	let max = 0;
	for (let s = 0; s < SQUARES; s++) if (d[s] > max) max = d[s];
	return max;
}

/**
 * `current` with its exposure matched to `reference`: per colour channel, the gain and
 * offset that map the reference onto the current frame are fitted to the squares that
 * did not change (trimmed least squares) and undone. A camera adjusting its exposure
 * when a hand enters, or light changing, then does not look like a move.
 */
export function exposure(current: Features, reference: Features, hidden?: Uint8Array): Features {
	const out = Float32Array.from(current);
	const open = Array.from({ length: SQUARES }, (_, s) => s).filter((s) => !hidden?.[s]);
	const keep = Math.max(8, Math.round(open.length * 0.75));
	const gains: number[] = [];
	for (let ch = 0; ch < 3; ch++) {
		let use = open;
		let gain = 1;
		let offset = 0;
		for (let pass = 0; pass < 3; pass++) {
			let sx = 0;
			let sy = 0;
			let sxx = 0;
			let sxy = 0;
			for (const s of use) {
				const x = reference[s * STRIDE + ch];
				const y = current[s * STRIDE + ch];
				sx += x;
				sy += y;
				sxx += x * x;
				sxy += x * y;
			}
			const n = use.length;
			const den = n * sxx - sx * sx;
			gain = den > 1e-6 ? (n * sxy - sx * sy) / den : 1;
			// A board seen through any real exposure change keeps its contrast roughly; beyond
			// that range the fit is chasing a change on the board, not the light.
			gain = Math.min(1.6, Math.max(0.6, gain));
			offset = (sy - gain * sx) / n;
			const residual = (s: number) => Math.abs(current[s * STRIDE + ch] - (gain * reference[s * STRIDE + ch] + offset));
			use = [...open].sort((p, q) => residual(p) - residual(q)).slice(0, keep);
		}
		for (let s = 0; s < SQUARES; s++) out[s * STRIDE + ch] = (current[s * STRIDE + ch] - offset) / gain;
		gains.push(gain);
	}
	const spread = (gains[0] + gains[1] + gains[2]) / 3;
	for (let s = 0; s < SQUARES; s++) out[s * STRIDE + 3] = current[s * STRIDE + 3] / spread;
	return out;
}

/**
 * Per-square change relative to the committed position, after matching the exposure
 * and with the median distance subtracted, so global lighting changes do not look like a move.
 * Squares in `hidden` (covered by a hand, or with no clean reference yet) report no change.
 */
export function change(current: Features, reference: Features, hidden?: Uint8Array): Float32Array {
	const d = distance(exposure(current, reference, hidden), reference);
	const open = Array.from(d).filter((_, s) => !hidden?.[s]).sort((p, q) => p - q);
	const median = open[open.length >> 1] ?? 0;
	for (let s = 0; s < SQUARES; s++) d[s] = hidden?.[s] ? 0 : Math.max(0, d[s] - median);
	return d;
}
