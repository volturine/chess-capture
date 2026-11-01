import { describe, expect, it } from 'vitest';
import { homography } from './geometry.js';
import { index } from './moves.js';
import { people } from './persons.js';

// The board fills 800 x 800 px seen from above, a1 at the bottom left (rank 1 at the bottom).
const H = homography([
	{ x: 0, y: 800 },
	{ x: 800, y: 800 },
	{ x: 800, y: 0 },
	{ x: 0, y: 0 }
]);

describe('squares under a person', () => {
	it('covers the squares the mask falls on, at the mask resolution', () => {
		// A 100 x 100 mask over the 800 px picture (8 px per mask pixel); a head over e4 and f4.
		const data = new Uint8Array(100 * 100);
		for (let y = 52; y < 61; y++) for (let x = 54; x < 70; x++) data[y * 100 + x] = 1;
		const under = people({ data, width: 100, height: 100 }, H, 800, 800);
		for (const sq of ['e4', 'f4'] as const) expect(under[index(sq)]).toBe(1);
		expect(under.reduce((t, v) => t + v, 0)).toBe(2);
	});

	it('covers nothing on an empty mask', () => {
		expect(people({ data: new Uint8Array(16), width: 4, height: 4 }, H, 800, 800).every((v) => v === 0)).toBe(true);
	});
});
