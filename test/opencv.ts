import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import type { Mat } from '@techstark/opencv-js';
import type { Cv } from '../src/lib/cv.js';
import { Placement } from '../src/lib/placement.js';
import { XCorner } from '../src/lib/xcorner.js';

type Pending = Cv & { onRuntimeInitialized?: () => void; Mat?: unknown; then?: unknown };

let loading: Promise<Cv> | null = null;

/** Load OpenCV.js inside Node for tests; the UMD bundle exports a promise of the runtime. */
export function opencv(): Promise<Cv> {
	loading ??= (async () => {
		// require() returns the bundle's real promise; ESM interop wraps it in a module object.
		const candidate = createRequire(import.meta.url)('@techstark/opencv-js') as Pending;
		const cv = (typeof candidate.then === 'function' ? await candidate : candidate) as Pending;
		if (!cv.Mat) await new Promise<void>((done) => (cv.onRuntimeInitialized = done));
		return cv as Cv;
	})();
	return loading;
}

/** Grayscale fixture written by the crop script: `<name>.gray` raw bytes plus `<name>.json` dims. */
export function fixture(cv: Cv, name: string): Mat {
	const dims = JSON.parse(readFileSync(new URL(`./fixtures/${name}.json`, import.meta.url), 'utf8')) as {
		width: number;
		height: number;
	};
	const bytes = readFileSync(new URL(`./fixtures/${name}.gray`, import.meta.url));
	return cv.matFromArray(dims.height, dims.width, cv.CV_8UC1, bytes);
}

let model: Promise<XCorner> | null = null;

/** The learned corner classifier, loaded once from static/models. */
export function xcorner(): Promise<XCorner> {
	model ??= opencv().then((cv) => new XCorner(cv, new Uint8Array(readFileSync(new URL('../static/models/xcorner.onnx', import.meta.url)))));
	return model;
}

let ranker: Promise<Placement> | null = null;

/** The learned placement ranker, loaded once from static/models. */
export function placement(): Promise<Placement> {
	ranker ??= opencv().then((cv) => new Placement(cv, new Uint8Array(readFileSync(new URL('../static/models/placement.onnx', import.meta.url)))));
	return ranker;
}
