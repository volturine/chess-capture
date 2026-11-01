/**
 * Can one frame tell positions apart, with no reference? For every photo of the fixed-camera
 * games, the true position is compared with every position one legal move away from the
 * previous one, by how well the frame fits each (`appearance`).
 */
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { Chess } from 'chess.js';
import { it } from 'vitest';
import { homography, warp } from '../../src/lib/geometry.js';
import { appearance, position } from '../../src/lib/moves.js';
import { View } from '../../src/lib/occlusion.js';
import { features } from '../../src/lib/vision.js';
import { opencv } from '../opencv.js';
import { load, pct, ROOT } from './data.js';
import { orient } from './orient.js';

const DIR = `${ROOT}/obsu/Test Images/Chess Games`;
const BOARD = 192;
const total = (r: Float64Array) => r.reduce((a, b) => a + b, 0);

it('tells positions apart from a single frame', async () => {
	const cv = await opencv();
	const games = readdirSync(DIR).filter((d) => d.startsWith('Game'));
	let n = 0;
	let top1 = 0;
	const margins: number[] = [];
	for (const game of games) {
		const lines = readFileSync(`${DIR}/${game}/moves.txt`, 'utf8').split('\n');
		const c = lines[2].trim().split(/\s+/).map(Number);
		const chess = new Chess();
		chess.loadPgn(lines.slice(3).join('\n'));
		const sans = chess.history();
		const photos = readdirSync(`${DIR}/${game}`).filter((f) => f.endsWith('.jpg')).sort();
		const first = load(cv, `${DIR}/${game}/${photos[0]}`);
		const corners = orient(first.frame, [0, 2, 4, 6].map((k) => ({ x: c[k] * first.scale, y: c[k + 1] * first.scale })));
		const H = homography(corners);
		const view = View.fromHomography(H, first.frame.width, first.frame.height);
		const board = new Chess();
		const out = new Uint8ClampedArray(BOARD * BOARD * 4);
		for (let k = 0; k < Math.min(sans.length, photos.length - 1); k++) {
			warp(load(cv, `${DIR}/${game}/${photos[k + 1]}`).frame as ImageData, H, BOARD, out);
			const frame = features(out, BOARD);
			const scores = board.moves({ verbose: true }).map((m) => {
				board.move(m);
				const r = total(appearance(view, position(board), frame));
				board.undo();
				return { san: m.san, r };
			});
			scores.sort((a, b) => a.r - b.r);
			n++;
			if (scores[0].san === sans[k]) top1++;
			const truth = scores.find((x) => x.san === sans[k]);
			if (!truth) throw new Error(`${game} ply ${k + 1}: ${sans[k]} not in ${scores.map((x) => x.san).join(',')} fen ${board.fen()}`);
			const rival = scores.find((x) => x.san !== sans[k]);
			if (rival) margins.push(rival.r / truth.r);
			board.move(sans[k]);
		}
	}
	margins.sort((a, b) => a - b);
	const report = `positions ${n}: true position fits best ${top1} (${pct(top1, n)}); rival/true residual ratio p5 ${margins[Math.floor(margins.length * 0.05)].toFixed(2)} p50 ${margins[Math.floor(margins.length * 0.5)].toFixed(2)}`;
	writeFileSync('test/eval/absolute.report.txt', report + '\n');
	console.log(report);
});
