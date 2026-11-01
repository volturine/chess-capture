import { describe, expect, it } from 'vitest';
import { SQUARES, change, distance, features, motion } from './vision.js';

const SIZE = 16;

/** RGBA board where every square is a flat colour chosen by `colour(rank, file)`. */
function board(colour: (rank: number, file: number) => [number, number, number]): Uint8ClampedArray {
	const out = new Uint8ClampedArray(SIZE * SIZE * 4);
	const cell = SIZE / 8;
	for (let y = 0; y < SIZE; y++) {
		for (let x = 0; x < SIZE; x++) {
			const [r, g, b] = colour(Math.floor(y / cell), Math.floor(x / cell));
			out.set([r, g, b, 255], (y * SIZE + x) * 4);
		}
	}
	return out;
}

const BLACK: [number, number, number] = [0, 0, 0];
const WHITE: [number, number, number] = [255, 255, 255];

describe('features', () => {
	it('reports the flat colour and zero deviation for a uniform grey board', () => {
		const f = features(board(() => [128, 128, 128]), SIZE);
		expect(f.length).toBe(SQUARES * 4);
		for (let s = 0; s < SQUARES; s++) {
			expect(f[s * 4]).toBe(128);
			expect(f[s * 4 + 1]).toBe(128);
			expect(f[s * 4 + 2]).toBe(128);
			expect(f[s * 4 + 3]).toBeCloseTo(0, 3);
		}
	});

	it('places a painted square at rank-major index rank * 8 + file', () => {
		// Rank index 0 (top rows), file index 3 (columns 6-7 at size 16).
		const f = features(board((rank, file) => (rank === 0 && file === 3 ? WHITE : BLACK)), SIZE);
		expect(f[3 * 4]).toBe(255);
		expect(f[3 * 4 + 1]).toBe(255);
		expect(f[3 * 4 + 2]).toBe(255);
		expect(f[0]).toBe(0);
		expect(f[0 * 4 + 1]).toBe(0);
		expect(f[0 * 4 + 2]).toBe(0);
	});
});

describe('distance', () => {
	it('is all zeros for identical features', () => {
		const f = features(board((rank, file) => [rank * 30, file * 30, 90]), SIZE);
		expect(distance(f, f)).toEqual(new Float32Array(SQUARES));
	});

	it('is 1 for a square that went from black to white and 0 elsewhere', () => {
		const before = features(board(() => BLACK), SIZE);
		const after = features(board((rank, file) => (rank === 0 && file === 3 ? WHITE : BLACK)), SIZE);
		const d = distance(before, after);
		expect(d[3]).toBeCloseTo(Math.sqrt(255 * 255) / 255, 5);
		expect(d[3]).toBeCloseTo(1, 5);
		for (let s = 0; s < SQUARES; s++) {
			if (s !== 3) expect(d[s]).toBeCloseTo(0, 5);
		}
	});
});

describe('motion', () => {
	it('returns the largest per-square distance', () => {
		const before = features(board(() => BLACK), SIZE);
		// Square 3 goes fully white (distance 1); square 10 goes to grey 51 (distance 0.2).
		const after = features(
			board((rank, file) => {
				if (rank === 0 && file === 3) return WHITE;
				if (rank === 1 && file === 2) return [51, 51, 51];
				return BLACK;
			}),
			SIZE
		);
		expect(motion(before, after)).toBeCloseTo(1, 5);
		expect(motion(before, after)).toBe(Math.max(...distance(before, after)));
	});

	it('is zero for identical features', () => {
		const f = features(board(() => BLACK), SIZE);
		expect(motion(f, f)).toBe(0);
	});
});

describe('change', () => {
	it('subtracts the median so a global shift of every square gives all zeros', () => {
		const reference = features(board(() => [100, 100, 100]), SIZE);
		const current = features(board(() => [150, 150, 150]), SIZE);
		expect(change(current, reference)).toEqual(new Float32Array(SQUARES));
	});

	it('keeps the distance of a single changed square and zeroes the rest', () => {
		const reference = features(board(() => BLACK), SIZE);
		const current = features(board((rank, file) => (rank === 0 && file === 3 ? WHITE : BLACK)), SIZE);
		const c = change(current, reference);
		expect(c[3]).toBeCloseTo(1, 5);
		for (let s = 0; s < SQUARES; s++) {
			if (s !== 3) expect(c[s]).toBeCloseTo(0, 5);
		}
	});
});
