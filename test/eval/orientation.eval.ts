/**
 * Which corner is a1, from the position alone: on ChessReD2K photos with the true outline,
 * each of the four rotations is scored by how well the known position fits the picture.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { Chess } from 'chess.js';
import { it } from 'vitest';
import { homography, warp } from '../../src/lib/geometry.js';
import { appearance, measure, position } from '../../src/lib/moves.js';
import { View } from '../../src/lib/occlusion.js';
import { features } from '../../src/lib/vision.js';
import { opencv } from '../opencv.js';
import { load, pct, ROOT } from './data.js';

it('tells a1 from the position', async () => {
	const cv = await opencv();
	const ann = JSON.parse(readFileSync(`${ROOT}/annotations.json`, 'utf8'));
	const fens = new Map<number, string>();
	for (const line of readFileSync(`${ROOT}/chessred_image_fen.csv`, 'utf8').split(/\r?\n/).slice(1)) {
		const p = line.split(',');
		if (p.length > 8) fens.set(Number(p[0]), p[8]);
	}
	const ids = new Set((process.env.SPLIT ?? 'test,val').split(',').flatMap((k: string) => ann.splits.chessred2k[k].image_ids));
	const images = new Map(ann.images.map((i: any) => [i.id, i]));
	let n = 0;
	let right = 0;
	const out = new Uint8ClampedArray(192 * 192 * 4);
	for (const row of ann.annotations.corners.filter((c: any) => ids.has(c.image_id))) {
		const info: any = images.get(row.image_id);
		const { frame, scale } = load(cv, `${ROOT}/chessred1024/${info.path}`);
		const k = scale * (1024 / info.width);
		const c = row.corners;
		const ring = [c.bottom_left, c.bottom_right, c.top_right, c.top_left].map(([x, y]: number[]) => ({ x: x * k, y: y * k }));
		const chess = new Chess(fens.get(row.image_id));
		const pos = position(chess);
		const scores = [0, 1, 2, 3].map((r) => {
			const corners = [...ring.slice(r), ...ring.slice(0, r)];
			const H = homography(corners);
			warp(frame as ImageData, H, 192, out);
			const f = features(out, 192);
			const view = measure(View.fromHomography(H, frame.width, frame.height), chess, f);
			return Array.from(appearance(view, pos, f)).reduce((t, v) => t + Math.min(v, 140 * 140 * 3), 0);
		});
		n++;
		if (scores.indexOf(Math.min(...scores)) === 0) right++;
	}
	writeFileSync('test/eval/orientation.report.txt', `photos ${n}: a1 chosen right from the position ${right} (${pct(right, n)})\n`);
});
