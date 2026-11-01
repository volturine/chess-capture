import { describe, expect, it } from 'vitest';
import { homography, type Point } from './geometry.js';
import { index } from './moves.js';
import { View, type Position } from './occlusion.js';

type Vec = [number, number, number];

/** Board corners a1, h1, h8, a8 seen by a pinhole camera looking at the board centre. */
export function look(elevation: number, azimuth: number, distance = 15, f = 470, w = 640, h = 480): { corners: Point[]; camera: Vec } {
	const el = (elevation * Math.PI) / 180;
	const az = (azimuth * Math.PI) / 180;
	const camera: Vec = [4 + distance * Math.cos(el) * Math.sin(az), 4 - distance * Math.cos(el) * Math.cos(az), distance * Math.sin(el)];
	const norm = (v: Vec): Vec => {
		const l = Math.hypot(...v);
		return [v[0] / l, v[1] / l, v[2] / l];
	};
	const cross = (a: Vec, b: Vec): Vec => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
	const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
	const forward = norm([4 - camera[0], 4 - camera[1], -camera[2]]);
	const right = norm(cross(forward, [0, 0, 1]));
	const up = cross(right, forward);
	const project = (p: Vec): Point => {
		const d: Vec = [p[0] - camera[0], p[1] - camera[1], p[2] - camera[2]];
		const z = dot(d, forward);
		return { x: w / 2 + (f * dot(d, right)) / z, y: h / 2 - (f * dot(d, up)) / z };
	};
	return { corners: [project([0, 0, 0]), project([8, 0, 0]), project([8, 8, 0]), project([0, 8, 0])], camera };
}

const at = (entries: [string, string][]): Position => new Map(entries.map(([sq, code]) => [index(sq as never), code]));

describe('camera position', () => {
	it('is recovered from the board outline at any angle', () => {
		for (const [el, az] of [
			[25, 90],
			[45, 0],
			[60, 30],
			[88, 0]
		]) {
			const { corners, camera } = look(el, az);
			const view = View.fromHomography(homography(corners), 640, 480);
			for (let k = 0; k < 3; k++) expect(view.camera[k]).toBeCloseTo(camera[k], 1);
		}
	});
});

describe('what the camera sees', () => {
	it('lets a tall piece cover the square behind it when seen from the side', () => {
		const view = View.fromHomography(homography(look(45, 0).corners), 640, 480);
		const { changed } = view.difference(new Map(), at([['c7', 'wq']]));
		expect(changed[index('c7')]).toBeGreaterThan(0.9);
		expect(changed[index('c8')]).toBeGreaterThan(0.5);
		expect(changed[index('c6')]).toBe(0);
	});

	it('keeps every piece on its own square from straight above', () => {
		const { changed } = View.overhead().difference(new Map(), at([['c7', 'wq']]));
		expect(changed[index('c7')]).toBeGreaterThan(0.5);
		expect(changed.reduce((a, b) => a + b, 0)).toBeCloseTo(changed[index('c7')], 5);
	});

	it('hides most of a square behind a taller piece in front of it', () => {
		const view = View.fromHomography(homography(look(45, 0).corners), 640, 480);
		const alone = view.difference(at([['e2', 'wp']]), new Map()).changed[index('e2')];
		const hidden = view.difference(at([['e1', 'wk'], ['e2', 'wp']]), at([['e1', 'wk']])).changed[index('e2')];
		expect(hidden).toBeLessThan(alone / 2);
	});
});
