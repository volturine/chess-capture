import type { Homography } from './geometry.js';

/** Where people are in the picture: 1 on a person (hair, skin, clothes), `width` x `height` over the whole frame. */
export type Mask = { data: Uint8Array; width: number; height: number };

export type PersonFinder = { find(frame: ImageData, time: number): Mask | null };

/**
 * Squares a person covers in the picture: a head leaning over the board, an arm resting on
 * it, a sleeve. The hand detector misses all of these, and from the side they hide squares
 * as surely as a hand. A square counts as covered when any of nine points of its area falls
 * on the mask.
 */
export function people(mask: Mask, H: Homography, width: number, height: number): Uint8Array {
	const out = new Uint8Array(64);
	const sx = mask.width / width;
	const sy = mask.height / height;
	for (let sq = 0; sq < 64; sq++) {
		const file = sq % 8;
		const rank = sq >> 3;
		search: for (const u of [1 / 6, 1 / 2, 5 / 6]) {
			for (const v of [1 / 6, 1 / 2, 5 / 6]) {
				const U = (file + u) / 8;
				const V = (rank + v) / 8;
				const w = H[6] * U + H[7] * V + H[8];
				const x = Math.floor(((H[0] * U + H[1] * V + H[2]) / w) * sx);
				const y = Math.floor(((H[3] * U + H[4] * V + H[5]) / w) * sy);
				if (x >= 0 && y >= 0 && x < mask.width && y < mask.height && mask.data[y * mask.width + x]) {
					out[sq] = 1;
					break search;
				}
			}
		}
	}
	return out;
}

/** Least time between two masks: a person moves slowly next to a hand, and each mask costs tens of ms. */
const EVERY = 150;

/**
 * MediaPipe's multiclass selfie segmenter in the browser (Apache-2.0), loaded on demand like the
 * hand landmarker; any class but background counts as a person. Null if it cannot load.
 */
export async function personFinder(model: string): Promise<PersonFinder | null> {
	try {
		const [{ ImageSegmenter }, loader, binary] = await Promise.all([
			import('@mediapipe/tasks-vision'),
			import('@mediapipe/tasks-vision/vision_wasm_internal.js?url'),
			import('@mediapipe/tasks-vision/vision_wasm_internal.wasm?url')
		]);
		const segmenter = await ImageSegmenter.createFromOptions(
			{ wasmLoaderPath: loader.default, wasmBinaryPath: binary.default },
			{ baseOptions: { modelAssetPath: model, delegate: 'GPU' }, runningMode: 'VIDEO', outputCategoryMask: true, outputConfidenceMasks: false }
		);
		// The first run compiles the GPU programs (seconds on some devices): do it now, while loading
		// behind the camera, not on the first frame that needs a mask.
		segmenter.segmentForVideo(new ImageData(64, 36), 0).close();
		let last = 0;
		let mask: Mask | null = null;
		let failures = 0;
		return {
			find(frame, time) {
				if (failures >= 3) return null;
				if (mask && time - last < EVERY) return mask;
				// The segmenter needs strictly increasing timestamps.
				last = Math.max(time, last + 1);
				let result: ReturnType<typeof segmenter.segmentForVideo> | undefined;
				try {
					result = segmenter.segmentForVideo(frame, last);
					const m = result.categoryMask;
					mask = m ? { data: m.getAsUint8Array().map((c) => (c > 0 ? 1 : 0)), width: m.width, height: m.height } : null;
				} catch {
					// A failing segmenter (a lost GPU context) must not stop reading: go on without it.
					mask = null;
					failures++;
				} finally {
					result?.close();
				}
				return mask;
			}
		};
	} catch {
		return null;
	}
}
