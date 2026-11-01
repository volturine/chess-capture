import { readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import jpeg from 'jpeg-js';
import type { Cv } from '../../src/lib/cv.js';

/** Where the datasets live: `CHESS_DATA`, or ~/data/chess. */
export const ROOT = process.env.CHESS_DATA ?? `${homedir()}/data/chess`;

export type Frame = { data: Uint8ClampedArray; width: number; height: number };

/** Decode a JPEG and scale it to `width` pixels across, as the app's analysed frame. */
export function load(cv: Cv, path: string, width = 640): { frame: Frame; scale: number } {
	const raw = jpeg.decode(readFileSync(path), { useTArray: true, formatAsRGBA: true, maxMemoryUsageInMB: 2048 });
	const scale = width / raw.width;
	const height = Math.round(raw.height * scale);
	const src = cv.matFromArray(raw.height, raw.width, cv.CV_8UC4, raw.data);
	const dst = new cv.Mat();
	cv.resize(src, dst, new cv.Size(width, height), 0, 0, cv.INTER_AREA);
	const data = new Uint8ClampedArray(dst.data);
	src.delete();
	dst.delete();
	return { frame: { data, width, height }, scale };
}

/** Grayscale Mat of a frame, the tracker's input. */
export function gray(cv: Cv, frame: Frame) {
	const rgba = cv.matFromArray(frame.height, frame.width, cv.CV_8UC4, frame.data);
	const out = new cv.Mat();
	cv.cvtColor(rgba, out, cv.COLOR_RGBA2GRAY);
	rgba.delete();
	return out;
}

/** Share of a list that satisfies `test`, as a percentage string. */
export function pct(n: number, of: number): string {
	return of ? `${((100 * n) / of).toFixed(1)}%` : '-';
}
