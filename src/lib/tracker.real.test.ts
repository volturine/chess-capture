import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { fixture, opencv, placement, xcorner } from '../../test/opencv.js';
import { apart, GOOD, side, Tracker } from './tracker.js';

const load = (file: string) => JSON.parse(readFileSync(new URL(`../../test/fixtures/${file}`, import.meta.url), 'utf8'));

/** Verified board outlines (a1, h1, h8, a8) in 640-px frames, checked by eye on zoomed grids. */
const boards: Record<string, number[][]> = {
	'board-far': [[481, 272], [447, 77], [226, 80], [204, 276]],
	'board-side': load('board-side-640.truth.json').corners,
	...load('angles.truth.json')
};

async function tracker(): Promise<Tracker> {
	return new Tracker(await opencv(), await xcorner(), await placement());
}

describe('board detection on real photos', () => {
	for (const [name, outline] of Object.entries(boards)) {
		it(
			`finds the board in ${name}`,
			async () => {
				const cv = await opencv();
				const gray = fixture(cv, `${name}-640`);
				const found = (await tracker()).detect(gray);
				gray.delete();
				expect(found).not.toBeNull();
				expect(found!.quality).toBeGreaterThan(GOOD);
				const truth = outline.map(([x, y]) => ({ x, y }));
				// Every corner within half a square of the verified outline.
				expect(apart(found!.corners, truth) / (side(truth) / 8)).toBeLessThan(0.5);
			},
			60000
		);
	}
});

describe('learned models', () => {
	it('classifies a synthetic x-corner above a plain edge', async () => {
		const cv = await opencv();
		const model = await xcorner();
		const size = 64;
		const data = new Uint8Array(size * size);
		for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) data[y * size + x] = (x < 32) !== (y < 32) ? 220 : 40;
		const corner = cv.matFromArray(size, size, cv.CV_8UC1, data);
		for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) data[y * size + x] = x < 32 ? 220 : 40;
		const edge = cv.matFromArray(size, size, cv.CV_8UC1, data);
		const p = model.scoreAll(corner, [{ x: 32, y: 32 }]);
		const q = model.scoreAll(edge, [{ x: 32, y: 32 }]);
		corner.delete();
		edge.delete();
		expect(p[0]).toBeGreaterThan(0.5);
		expect(q[0]).toBeLessThan(0.5);
	});
});
