/**
 * Board detection on ChessReD2K: real phone photos from every side and height (player, corner,
 * low and top views), with the four board corners labelled. Measures how often the found
 * outline is within half a square, the typical error, and whether a1 is the right corner.
 * SPLIT=test|val|train|all (ChessReD2K split; default test+val), LIMIT=n images.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { apart, side, Tracker } from '../../src/lib/tracker.js';
import { opencv, placement, xcorner } from '../opencv.js';
import { gray, load, pct, ROOT } from './data.js';

type Ann = {
	images: { id: number; path: string; width: number; game_id: number; move_id: number }[];
	annotations: { corners: { image_id: number; corners: Record<'top_left' | 'top_right' | 'bottom_right' | 'bottom_left', [number, number]> }[] };
	splits: { chessred2k: Record<string, { image_ids: number[] }> };
};

it('finds boards in ChessReD2K photos', async () => {
	const cv = await opencv();
	const tracker = new Tracker(cv, await xcorner(), await placement());
	const ann = JSON.parse(readFileSync(`${ROOT}/annotations.json`, 'utf8')) as Ann;
	const split = process.env.SPLIT ?? 'test,val';
	const ids = new Set(
		split === 'all'
			? ann.annotations.corners.map((c) => c.image_id)
			: split.split(',').flatMap((k) => ann.splits.chessred2k[k].image_ids)
	);
	const images = new Map(ann.images.map((i) => [i.id, i]));
	const rows = ann.annotations.corners.filter((c) => ids.has(c.image_id)).slice(0, Number(process.env.LIMIT ?? 1e9));
	let found = 0;
	let within = 0;
	let a1 = 0;
	const errors: number[] = [];
	const times: number[] = [];
	const fails: string[] = [];
	for (const row of rows) {
		const info = images.get(row.image_id)!;
		const { frame, scale } = load(cv, `${ROOT}/chessred1024/${info.path}`);
		const k = scale * (1024 / info.width); // original pixels -> 1024 preprocessed -> 640
		const c = row.corners;
		const truth = [c.bottom_left, c.bottom_right, c.top_right, c.top_left].map(([x, y]) => ({ x: x * k, y: y * k }));
		const g = gray(cv, frame);
		const t0 = performance.now();
		const det = tracker.detect(g);
		times.push(performance.now() - t0);
		g.delete();
		if (!det) {
			fails.push(`${info.path}: none`);
			continue;
		}
		found++;
		const err = apart(det.corners, truth) / (side(truth) / 8);
		errors.push(err);
		if (err < 0.5) within++;
		else fails.push(`${info.path}: off by ${err.toFixed(2)} squares`);
		const cell = side(truth) / 8;
		if (Math.hypot(det.corners[0].x - truth[0].x, det.corners[0].y - truth[0].y) < cell) a1++;
	}
	const q = (a: number[], p: number) => ([...a].sort((x, y) => x - y)[Math.floor(p * (a.length - 1))] ?? NaN).toFixed(2);
	const report = [
		`images ${rows.length} (${split}): found ${found}, within half a square ${within} (${pct(within, rows.length)}); error median ${q(errors, 0.5)} p90 ${q(errors, 0.9)} squares; a1 right ${a1} (${pct(a1, rows.length)}); time median ${q(times, 0.5)} ms`,
		...fails
	].join('\n');
	writeFileSync(`test/eval/boards.report.txt`, report + '\n');
});
