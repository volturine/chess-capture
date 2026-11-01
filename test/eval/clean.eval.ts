/** How badly the worst squares of clean frames fit their true position, to set the "something is over the board" bar. */
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { Chess } from 'chess.js';
import { it } from 'vitest';
import { homography, warp } from '../../src/lib/geometry.js';
import { appearance, position } from '../../src/lib/moves.js';
import { View } from '../../src/lib/occlusion.js';
import { features } from '../../src/lib/vision.js';
import { opencv } from '../opencv.js';
import { load, ROOT } from './data.js';
import { orient } from './orient.js';

const DIR = `${ROOT}/obsu/Test Images/Chess Games`;

it('measures clean-frame residuals', async () => {
	const cv = await opencv();
	const ratios: number[] = [];
	const worst: number[] = [];
	for (const game of readdirSync(DIR).filter((d) => d.startsWith('Game'))) {
		const lines = readFileSync(`${DIR}/${game}/moves.txt`, 'utf8').split('\n');
		const c = lines[2].trim().split(/\s+/).map(Number);
		const chess = new Chess();
		chess.loadPgn(lines.slice(3).join('\n'));
		const sans = chess.history();
		const photos = readdirSync(`${DIR}/${game}`).filter((f) => f.endsWith('.jpg')).sort();
		const first = load(cv, `${DIR}/${game}/${photos[0]}`);
		const H = homography(orient(first.frame, [0, 2, 4, 6].map((k) => ({ x: c[k] * first.scale, y: c[k + 1] * first.scale }))));
		const view = View.fromHomography(H, first.frame.width, first.frame.height);
		const board = new Chess();
		const out = new Uint8ClampedArray(192 * 192 * 4);
		for (let k = 0; k <= Math.min(sans.length, photos.length - 1); k += 4) {
			while (board.history().length < k) board.move(sans[board.history().length]);
			warp(load(cv, `${DIR}/${game}/${photos[k]}`).frame as ImageData, H, 192, out);
			const r = Array.from(appearance(view, position(board), features(out, 192))).sort((a, b) => a - b);
			const median = r[32];
			ratios.push(r[63] / Math.max(median, 1));
			worst.push(Math.sqrt(r[63] / 3));
		}
	}
	const q = (a: number[], p: number) => [...a].sort((x, y) => x - y)[Math.floor(p * (a.length - 1))].toFixed(1);
	const report = `clean frames ${ratios.length}: worst/median residual p50 ${q(ratios, 0.5)} p95 ${q(ratios, 0.95)} p99 ${q(ratios, 0.99)} max ${q(ratios, 1)}; worst-square rms colour error p50 ${q(worst, 0.5)} p95 ${q(worst, 0.95)} p99 ${q(worst, 0.99)} max ${q(worst, 1)}`;
	writeFileSync('test/eval/clean.report.txt', report + '\n');
});
