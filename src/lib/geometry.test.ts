import { describe, expect, it } from 'vitest';
import { homography, project, scale, warp, type Point } from './geometry.js';

const UNIT_SQUARE: Point[] = [
	{ x: 0, y: 0 },
	{ x: 1, y: 0 },
	{ x: 1, y: 1 },
	{ x: 0, y: 1 }
];

const FULL_IMAGE_4X4: Point[] = [
	{ x: 0, y: 0 },
	{ x: 4, y: 0 },
	{ x: 4, y: 4 },
	{ x: 0, y: 4 }
];

/** True when `p` lies strictly inside a convex quad given in consistent winding order. */
function insideConvex(quad: Point[], p: Point): boolean {
	const cross = quad.map((a, i) => {
		const b = quad[(i + 1) % quad.length];
		return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
	});
	return cross.every((c) => c > 0) || cross.every((c) => c < 0);
}

describe('homography', () => {
	it('maps the unit square onto itself', () => {
		const m = homography(UNIT_SQUARE);
		const centre = project(m, 0.5, 0.5);
		expect(centre.x).toBeCloseTo(0.5, 6);
		expect(centre.y).toBeCloseTo(0.5, 6);
		const corner = project(m, 0, 1);
		expect(corner.x).toBeCloseTo(0, 6);
		expect(corner.y).toBeCloseTo(1, 6);
	});

	it('maps an axis-aligned rectangle with a linear scale and offset', () => {
		const m = homography([
			{ x: 10, y: 20 },
			{ x: 110, y: 20 },
			{ x: 110, y: 220 },
			{ x: 10, y: 220 }
		]);
		const far = project(m, 1, 1);
		expect(far.x).toBeCloseTo(110, 6);
		expect(far.y).toBeCloseTo(220, 6);
		const top = project(m, 0.5, 0);
		expect(top.x).toBeCloseTo(60, 6);
		expect(top.y).toBeCloseTo(20, 6);
	});

	it('maps every unit-square corner back onto a perspective quad', () => {
		const quad: Point[] = [
			{ x: 100, y: 300 },
			{ x: 500, y: 300 },
			{ x: 400, y: 100 },
			{ x: 200, y: 100 }
		];
		const m = homography(quad);
		UNIT_SQUARE.forEach((uv, i) => {
			const p = project(m, uv.x, uv.y);
			expect(p.x).toBeCloseTo(quad[i].x, 6);
			expect(p.y).toBeCloseTo(quad[i].y, 6);
		});
	});

	it('maps the centre of a perspective quad strictly inside it', () => {
		const quad: Point[] = [
			{ x: 100, y: 300 },
			{ x: 500, y: 300 },
			{ x: 400, y: 100 },
			{ x: 200, y: 100 }
		];
		const centre = project(homography(quad), 0.5, 0.5);
		expect(insideConvex(quad, centre)).toBe(true);
	});
});

describe('scale', () => {
	it('multiplies every corner by the factor without mutating the input', () => {
		const input = [{ x: 1, y: 2 }, { x: 3, y: 4 }];
		expect(scale(input, 2)).toEqual([{ x: 2, y: 4 }, { x: 6, y: 8 }]);
		expect(input).toEqual([{ x: 1, y: 2 }, { x: 3, y: 4 }]);
	});
});

describe('warp', () => {
	/** Minimal stand-in for ImageData: the node test environment has no DOM. */
	function image(width: number, height: number, pixel: (x: number, y: number) => number): ImageData {
		const data = new Uint8ClampedArray(width * height * 4);
		for (let y = 0; y < height; y++) {
			for (let x = 0; x < width; x++) {
				const v = pixel(x, y);
				data.set([v * 16, 255 - v * 16, 128 + v, 255], (y * width + x) * 4);
			}
		}
		return { width, height, data } as unknown as ImageData;
	}

	it('reproduces the source pixels when the quad covers the whole image', () => {
		const src = image(4, 4, (x, y) => y * 4 + x);
		const out = new Uint8ClampedArray(4 * 4 * 4);
		warp(src, homography(FULL_IMAGE_4X4), 4, out);
		expect(out).toEqual(src.data);
	});

	it('writes opaque black for samples that fall outside the image', () => {
		const src = image(4, 4, () => 7);
		const size = 4;
		const out = new Uint8ClampedArray(size * size * 4);
		// The quad spans x in [-4, 4], so the left half of the output samples outside the image.
		const quad: Point[] = [
			{ x: -4, y: 0 },
			{ x: 4, y: 0 },
			{ x: 4, y: 4 },
			{ x: -4, y: 4 }
		];
		warp(src, homography(quad), size, out);
		for (let row = 0; row < size; row++) {
			for (let col = 0; col < 2; col++) {
				const o = (row * size + col) * 4;
				expect([out[o], out[o + 1], out[o + 2], out[o + 3]]).toEqual([0, 0, 0, 255]);
			}
		}
	});
});
