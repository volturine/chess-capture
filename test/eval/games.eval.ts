/**
 * Move reading on real photos from a fixed camera: the Realtime-Chess-Digitizer games
 * (Kaggle oliverbutlersu/chess-pieces-and-board-recognition, CC0), one webcam photo
 * per ply with the board corners and the move list. Every consecutive pair of photos
 * is read like the app does (warp, features, infer against the committed position).
 */
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { Chess } from 'chess.js';
import { it } from 'vitest';
import { homography, warp, type Point } from '../../src/lib/geometry.js';
import { explain, infer, meaning, measure } from '../../src/lib/moves.js';
import { View } from '../../src/lib/occlusion.js';
import { change, features } from '../../src/lib/vision.js';
import { opencv } from '../opencv.js';
import { load, pct, ROOT } from './data.js';
import { orient } from './orient.js';

const DIR = `${ROOT}/obsu/Test Images/Chess Games`;
const BOARD = 192;

it('reads moves from fixed-camera photo sequences', async () => {
	const cv = await opencv();
	const games = readdirSync(DIR).filter((d) => d.startsWith('Game')).sort((a, b) => Number(a.split(' ')[1]) - Number(b.split(' ')[1]));
	const rows: string[] = [];
	let total = 0;
	let right = 0;
	let wrong = 0;
	let unknown = 0;
	let guessed = 0;
	const failures: string[] = [];
	for (const game of games) {
		const lines = readFileSync(`${DIR}/${game}/moves.txt`, 'utf8').split('\n');
		const c = lines[2].trim().split(/\s+/).map(Number);
		const chess = new Chess();
		chess.loadPgn(lines.slice(3).join('\n'));
		const sans = chess.history();
		const photos = readdirSync(`${DIR}/${game}`).filter((f) => f.endsWith('.jpg')).sort();
		const first = load(cv, `${DIR}/${game}/${photos[0]}`);
		const quad = [0, 2, 4, 6].map((k) => ({ x: c[k] * first.scale, y: c[k + 1] * first.scale }));
		const corners = orient(first.frame, quad);
		const H = homography(corners);
		const out0 = new Uint8ClampedArray(BOARD * BOARD * 4);
		warp(first.frame as ImageData, H, BOARD, out0);
		const view = process.env.NOSIZE ? View.fromHomography(H, first.frame.width, first.frame.height) : measure(View.fromHomography(H, first.frame.width, first.frame.height), new Chess(), features(out0, BOARD));
		if (process.env.DIAG) failures.push(`${game}: piece size r ${view.size.r} h ${view.size.h}`);
		const board = new Chess();
		const out = new Uint8ClampedArray(BOARD * BOARD * 4);
		const read = (path: string) => {
			warp(load(cv, path).frame as ImageData, H, BOARD, out);
			return features(out, BOARD);
		};
		let reference = read(`${DIR}/${game}/${photos[0]}`);
		let ok = 0;
		const n = Math.min(sans.length, photos.length - 1);
		for (let k = 0; k < n; k++) {
			const current = read(`${DIR}/${game}/${photos[k + 1]}`);
			const r = infer(board, change(current, reference), 0.12, view, { current, reference });
			const got = r.kind === 'move' ? r.move.san : r.kind === 'unknown' && r.guess ? r.guess.map((m) => m.san).join(' ') : meaning(r);
			total++;
			if (got === sans[k]) {
				ok++;
				right++;
				if (r.kind === 'unknown') guessed++;
			} else if (r.kind === 'move') {
				wrong++;
				failures.push(`${game} ply ${k + 1}: ${sans[k]} read as ${got}`);
			} else {
				unknown++;
				failures.push(`${game} ply ${k + 1}: ${sans[k]} read as ${got}`);
			}
			if (process.env.DIAG && got !== sans[k]) {
				const delta = change(current, reference);
				const d = [...delta].map((x, i) => (x >= 0.04 ? `${'abcdefgh'[i % 8]}${(i >> 3) + 1}:${x.toFixed(2)}` : '')).filter(Boolean).join(' ');
				const ex = explain(board, delta, 0.04, view, { current, reference });
				const label = (o: any) => (o.result.kind === 'move' ? o.result.move.san : o.result.kind === 'pair' ? o.result.moves.map((m: any) => m.san).join('+') : o.result.kind);
				failures.push(`    delta ${d}`);
				if (ex) failures.push(`    top ${ex.options.slice(0, 4).map((o) => `${label(o)} e=${o.explained.toFixed(2)} s=${o.score.toFixed(2)}`).join(' ; ')} | held ${ex.held.toFixed(2)}`);
			}
			board.move(sans[k]); // keep in step with the truth so one miss does not cascade
			reference = current;
		}
		rows.push(`${game.padEnd(8)} ${ok}/${n}`);
	}
	const report = [
		`plies ${total}: right ${right} (${pct(right, total)}, ${guessed} by tie-break), wrong ${wrong} (${pct(wrong, total)}), unread ${unknown} (${pct(unknown, total)})`,
		...rows,
		'',
		...failures
	].join('\n');
	writeFileSync('test/eval/games.report.txt', report + '\n');
	console.log(report.split('\n').slice(0, 24).join('\n'));
});
