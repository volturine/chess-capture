import { describe, expect, it } from 'vitest';
import { fit, inside, intersect, order } from './tracker.js';

describe('order', () => {
	it('walks counterclockwise on screen starting bottom-left', () => {
		const quad = [
			{ x: 100, y: 20 },
			{ x: 10, y: 20 },
			{ x: 110, y: 120 },
			{ x: 0, y: 120 }
		];
		expect(order(quad)).toEqual([
			{ x: 0, y: 120 },
			{ x: 110, y: 120 },
			{ x: 100, y: 20 },
			{ x: 10, y: 20 }
		]);
	});

	it('is independent of the input order', () => {
		const quad = [
			{ x: 0, y: 120 },
			{ x: 110, y: 120 },
			{ x: 100, y: 20 },
			{ x: 10, y: 20 }
		];
		expect(order([...quad].reverse())).toEqual(quad);
	});
});

describe('inside', () => {
	const square = [
		{ x: 0, y: 0 },
		{ x: 10, y: 0 },
		{ x: 10, y: 10 },
		{ x: 0, y: 10 }
	];
	it('accepts interior and edge points', () => {
		expect(inside({ x: 5, y: 5 }, square)).toBe(true);
		expect(inside({ x: 10, y: 5 }, square)).toBe(true);
	});
	it('rejects exterior points', () => {
		expect(inside({ x: 11, y: 5 }, square)).toBe(false);
		expect(inside({ x: -1, y: -1 }, square)).toBe(false);
	});
});

describe('intersect', () => {
	it('finds the crossing of two lines', () => {
		const p = intersect({ x: 0, y: 0 }, { x: 10, y: 10 }, { x: 0, y: 10 }, { x: 10, y: 0 });
		expect(p.x).toBeCloseTo(5);
		expect(p.y).toBeCloseTo(5);
	});
});

describe('fit', () => {
	it('finds nine evenly spaced peaks inside a border', () => {
		const profile = new Float64Array(256).fill(1);
		for (let k = 0; k <= 8; k++) profile[Math.round(24 + k * 26)] = 200;
		const found = fit(profile, 11, 31);
		expect(Math.abs(found.start - 24)).toBeLessThanOrEqual(1.5);
		expect(Math.abs(found.end - (24 + 8 * 26))).toBeLessThanOrEqual(1.5);
		expect(found.ratio).toBeGreaterThan(10);
	});

	it('reports a low ratio for a flat profile', () => {
		expect(fit(new Float64Array(256).fill(3), 11, 31).ratio).toBeLessThan(1.5);
	});
});

describe('similar', () => {
	const square = [
		{ x: 0, y: 0 },
		{ x: 100, y: 0 },
		{ x: 100, y: 100 },
		{ x: 0, y: 100 }
	];
	it('accepts a slightly moved and scaled quad', async () => {
		const { similar } = await import('./tracker.js');
		expect(similar(square, square.map((p) => ({ x: p.x * 1.1 + 5, y: p.y * 1.1 + 3 })))).toBe(true);
	});
	it('rejects a collapsed quad', async () => {
		const { similar } = await import('./tracker.js');
		expect(similar(square, square.map((p) => ({ x: -1, y: p.y })))).toBe(false);
	});
});
