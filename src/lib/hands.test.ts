import { describe, expect, it } from 'vitest';
import { homography } from './geometry.js';
import { covered, type Hand } from './hands.js';
import { index } from './moves.js';

// The board fills 800 x 800 px seen from above, a1 at the bottom left (rank 1 at the bottom).
const H = homography([
	{ x: 0, y: 800 },
	{ x: 800, y: 800 },
	{ x: 800, y: 0 },
	{ x: 0, y: 0 }
]);

/** A hand pointing down at (x, y) with its wrist above, arm reaching up off the picture. */
function hand(x: number, y: number): Hand {
	const out: Hand = [];
	for (let k = 0; k < 21; k++) out.push({ x: x + ((k % 5) - 2) * 15, y: y - 40 + Math.floor(k / 5) * 18 });
	out[0] = { x, y: y - 70 }; // wrist
	out[9] = { x, y: y - 10 }; // middle knuckle
	out[5] = { x: x - 30, y: y - 20 };
	out[17] = { x: x + 30, y: y - 20 };
	return out;
}

describe('squares under a hand', () => {
	it('covers nothing without hands', () => {
		expect(covered([], H, 800, 800).every((v) => v === 0)).toBe(true);
	});

	it('covers the squares under the hand and along the arm to the edge', () => {
		const under = covered([hand(450, 450)], H, 800, 800);
		// e4/e5 under the hand; e7/e8 under the arm towards the top edge; the far corners stay clear.
		for (const sq of ['e4', 'e5', 'e7', 'e8'] as const) expect(under[index(sq)]).toBe(1);
		for (const sq of ['a1', 'h1', 'a8'] as const) expect(under[index(sq)]).toBe(0);
	});
});
