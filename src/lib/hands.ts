import type { Homography, Point } from './geometry.js';

/** One hand: the 21 MediaPipe landmarks in frame pixels (0 wrist, 5/9/17 the knuckles). */
export type Hand = Point[];

export type HandFinder = { find(frame: ImageData, time: number): Hand[] };

/**
 * Squares a hand or the arm behind it covers in the picture. The hand is the hull of its
 * landmarks, grown by a quarter; the forearm runs from the wrist away from the fingers to
 * the edge of the picture, about as wide as the palm. A square counts as covered when any
 * of five points of its sampled area (centre and the inner corners) falls inside.
 */
export function covered(hands: Hand[], H: Homography, width: number, height: number): Uint8Array {
	const out = new Uint8Array(64);
	if (hands.length === 0) return out;
	const shapes: Point[][] = [];
	for (const hand of hands) {
		const hull = convex(hand);
		const cx = hull.reduce((t, p) => t + p.x, 0) / hull.length;
		const cy = hull.reduce((t, p) => t + p.y, 0) / hull.length;
		shapes.push(hull.map((p) => ({ x: cx + (p.x - cx) * 1.25, y: cy + (p.y - cy) * 1.25 })));
		const wrist = hand[0];
		const knuckle = hand[9];
		const palm = Math.hypot(hand[5].x - hand[17].x, hand[5].y - hand[17].y);
		const len = Math.hypot(wrist.x - knuckle.x, wrist.y - knuckle.y) || 1;
		const dx = (wrist.x - knuckle.x) / len;
		const dy = (wrist.y - knuckle.y) / len;
		const reach = Math.hypot(width, height);
		const half = Math.max(palm * 0.7, 8);
		const far = { x: wrist.x + dx * reach, y: wrist.y + dy * reach };
		shapes.push([
			{ x: wrist.x - dy * half, y: wrist.y + dx * half },
			{ x: wrist.x + dy * half, y: wrist.y - dx * half },
			{ x: far.x + dy * half * 1.4, y: far.y - dx * half * 1.4 },
			{ x: far.x - dy * half * 1.4, y: far.y + dx * half * 1.4 }
		]);
	}
	for (let sq = 0; sq < 64; sq++) {
		const file = sq % 8;
		const rank = sq >> 3;
		for (const [u, v] of [
			[0.5, 0.5],
			[0.2, 0.2],
			[0.8, 0.2],
			[0.2, 0.8],
			[0.8, 0.8]
		]) {
			const p = map(H, (file + u) / 8, (rank + v) / 8);
			if (shapes.some((shape) => inside(p, shape))) {
				out[sq] = 1;
				break;
			}
		}
	}
	return out;
}

function map(H: Homography, u: number, v: number): Point {
	const w = H[6] * u + H[7] * v + H[8];
	return { x: (H[0] * u + H[1] * v + H[2]) / w, y: (H[3] * u + H[4] * v + H[5]) / w };
}

function inside(p: Point, poly: Point[]): boolean {
	let hit = false;
	for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
		const a = poly[i];
		const b = poly[j];
		if (a.y > p.y !== b.y > p.y && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x) hit = !hit;
	}
	return hit;
}

/** Convex hull (monotone chain). */
function convex(points: Point[]): Point[] {
	const pts = [...points].sort((a, b) => a.x - b.x || a.y - b.y);
	const cross = (o: Point, a: Point, b: Point) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
	const lower: Point[] = [];
	for (const p of pts) {
		while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
		lower.push(p);
	}
	const upper: Point[] = [];
	for (const p of pts.reverse()) {
		while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
		upper.push(p);
	}
	return [...lower.slice(0, -1), ...upper.slice(0, -1)];
}

/**
 * MediaPipe's hand landmarker in the browser (Apache-2.0), loaded on demand: the runtime and
 * model are large, and only needed once a board is being followed. Null if it cannot load.
 */
export async function handFinder(model: string): Promise<HandFinder | null> {
	try {
		const [{ FilesetResolver, HandLandmarker }, loader, binary] = await Promise.all([
			import('@mediapipe/tasks-vision'),
			import('@mediapipe/tasks-vision/vision_wasm_internal.js?url'),
			import('@mediapipe/tasks-vision/vision_wasm_internal.wasm?url')
		]);
		void FilesetResolver;
		const landmarker = await HandLandmarker.createFromOptions(
			{ wasmLoaderPath: loader.default, wasmBinaryPath: binary.default },
			{
				baseOptions: { modelAssetPath: model, delegate: 'GPU' },
				runningMode: 'VIDEO',
				numHands: 2,
				minHandDetectionConfidence: 0.3,
				minHandPresenceConfidence: 0.3,
				minTrackingConfidence: 0.3
			}
		);
		let last = -1;
		return {
			find(frame, time) {
				// The landmarker needs strictly increasing timestamps.
				last = Math.max(time, last + 1);
				const result = landmarker.detectForVideo(frame, last);
				return result.landmarks.map((hand) => hand.map((p) => ({ x: p.x * frame.width, y: p.y * frame.height })));
			}
		};
	} catch {
		return null;
	}
}
