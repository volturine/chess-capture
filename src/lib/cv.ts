import type * as CV from '@techstark/opencv-js';
import url from '@techstark/opencv-js/dist/opencv.js?url';

export type Cv = typeof CV;

type Pending = Cv & { onRuntimeInitialized?: () => void; Mat?: unknown; then?: unknown };

let loading: Promise<Cv> | null = null;

/**
 * Lazily load OpenCV.js (≈13 MB) once as a classic script. The UMD bundle sets
 * `window.cv` to a promise of the runtime; bundler interop of that file breaks
 * the promise, so it is served as an immutable asset instead of being imported.
 */
export function opencv(): Promise<Cv> {
	loading ??= new Promise<Cv>((resolve, reject) => {
		const script = document.createElement('script');
		script.src = url;
		script.async = true;
		script.onload = async () => {
			const global = (window as unknown as { cv?: Pending | Promise<Pending> }).cv;
			const cv = (typeof (global as Pending)?.then === 'function' ? await global : global) as Pending | undefined;
			if (!cv) return reject(new Error('OpenCV did not initialise'));
			if (!cv.Mat) await new Promise<void>((done) => (cv.onRuntimeInitialized = done));
			resolve(cv as Cv);
		};
		script.onerror = () => reject(new Error('failed to download OpenCV'));
		document.head.append(script);
	});
	return loading;
}
