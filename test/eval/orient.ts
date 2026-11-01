import { homography, warp, type Point } from '../../src/lib/geometry.js';
import { features } from '../../src/lib/vision.js';

const BOARD = 192;

/** Corners in picture order (TL, TR, BL, BR) to a1, h1, h8, a8, with white's side from the opening photo. */
export function orient(frame: { data: Uint8ClampedArray; width: number; height: number }, quad: Point[]): Point[] {
	const [tl, tr, bl, br] = quad;
	const ring = [bl, br, tr, tl]; // counterclockwise on screen
	let best = { score: -Infinity, corners: ring };
	const out = new Uint8ClampedArray(BOARD * BOARD * 4);
	for (const reverse of [false, true]) {
		for (let r = 0; r < 4; r++) {
			const base = reverse ? [...ring].reverse() : ring;
			const corners = [...base.slice(r), ...base.slice(0, r)];
			warp(frame as ImageData, homography(corners), BOARD, out);
			const f = features(out, BOARD);
			// Ranks 1-2 hold the white pieces (bright), ranks 7-8 the black ones.
			let score = 0;
			for (let s = 0; s < 64; s++) {
				const lum = (f[s * 4] + f[s * 4 + 1] + f[s * 4 + 2]) / 3;
				score += s < 16 ? lum : s >= 48 ? -lum : 0;
			}
			// Files must run a -> h: white's king on e1 is taller than the queen... cannot tell; prefer the
			// orientation whose a1 is a dark square in the picture (bottom-left as white sees it).
			const a1 = (f[0] + f[1] + f[2]) / 3;
			const h1 = (f[7 * 4] + f[7 * 4 + 1] + f[7 * 4 + 2]) / 3;
			score += (h1 - a1) * 0.01;
			if (score > best.score) best = { score, corners };
		}
	}
	return best.corners;
}

