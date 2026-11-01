import { Chess, type Move, type Square } from 'chess.js';
import { describe, expect, it } from 'vitest';
import { footprint, index, infer, name, type Inference } from './moves.js';
import { SQUARES } from './vision.js';

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const CASTLING_FEN = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1';
const EN_PASSANT_FEN = 'rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3';
const PROMOTION_FEN = '8/P7/8/8/8/8/8/k6K w - - 0 1';

const ALL_SQUARES: Square[] = [];
for (const rank of '12345678') {
	for (const file of 'abcdefgh') ALL_SQUARES.push(`${file}${rank}` as Square);
}

/** Build a 64-entry change map from square names, e.g. { e2: 0.5, e4: 0.5 }. */
function delta(map: Record<string, number>): Float32Array {
	const out = new Float32Array(SQUARES);
	for (const [sq, value] of Object.entries(map)) out[index(sq as Square)] = value;
	return out;
}

function moveOf(result: Inference): Move {
	if (result.kind !== 'move') throw new Error(`expected a move, got ${result.kind}`);
	return result.move;
}

describe('index and name', () => {
	it('numbers squares from a1 (0) to h8 (63), rank-major', () => {
		expect(index('a1')).toBe(0);
		expect(index('h1')).toBe(7);
		expect(index('a2')).toBe(8);
		expect(index('h8')).toBe(63);
	});

	it('round-trips every square', () => {
		expect(ALL_SQUARES).toHaveLength(64);
		for (let i = 0; i < 64; i++) expect(index(name(i))).toBe(i);
		for (const sq of ALL_SQUARES) expect(name(index(sq))).toBe(sq);
	});
});

describe('footprint', () => {
	it('is the origin and destination for a normal move', () => {
		const chess = new Chess(START_FEN);
		expect(footprint(chess.move({ from: 'e2', to: 'e4' }))).toEqual(['e2', 'e4']);
	});

	it('includes the rook squares for white kingside castling', () => {
		const chess = new Chess(CASTLING_FEN);
		expect(footprint(chess.move('O-O'))).toEqual(['e1', 'g1', 'h1', 'f1']);
	});

	it('includes the rook squares for black queenside castling', () => {
		const chess = new Chess(CASTLING_FEN.replace(' w ', ' b '));
		expect(footprint(chess.move('O-O-O'))).toEqual(['e8', 'c8', 'a8', 'd8']);
	});

	it('includes the captured pawn square for en passant', () => {
		const chess = new Chess(EN_PASSANT_FEN);
		expect(footprint(chess.move('exf6'))).toEqual(['e5', 'f6', 'f5']);
	});
});

describe('infer', () => {
	it('recognises a pawn push from the start position', () => {
		const result = infer(new Chess(START_FEN), delta({ e2: 0.5, e4: 0.5 }), 0.12);
		expect(result.kind).toBe('move');
		expect(moveOf(result).san).toBe('e4');
	});

	it('returns none when nothing changed', () => {
		expect(infer(new Chess(START_FEN), new Float32Array(SQUARES), 0.12)).toEqual({ kind: 'none' });
	});

	it('returns unknown when only the origin square changed', () => {
		const result = infer(new Chess(START_FEN), delta({ e2: 0.5 }), 0.12);
		expect(result).toEqual({ kind: 'unknown', squares: ['e2'] });
	});

	it('prefers castling over the lone rook move when the king and both rook squares changed', () => {
		const chess = new Chess(CASTLING_FEN);
		const result = infer(chess, delta({ e1: 0.4, g1: 0.4, h1: 0.4, f1: 0.4 }), 0.12);
		expect(moveOf(result).san).toBe('O-O');
	});

	it('picks the rook move when only the rook squares changed', () => {
		const chess = new Chess(CASTLING_FEN);
		const result = infer(chess, delta({ h1: 0.4, f1: 0.4 }), 0.12);
		expect(moveOf(result).san).toBe('Rf1');
	});

	it('defaults a promotion to queen and lists the other promotions as alternatives', () => {
		const result = infer(new Chess(PROMOTION_FEN), delta({ a7: 0.5, a8: 0.5 }), 0.12);
		const move = moveOf(result);
		expect(move.promotion).toBe('q');
		expect(result.kind === 'move' && result.alternatives.map((m) => m.promotion).sort()).toEqual([
			'b',
			'n',
			'r'
		]);
	});

});

describe('spill tolerance', () => {
	it('accepts a move whose destination spills into a neighbouring square', async () => {
		const { Chess } = await import('chess.js');
		const { infer, index } = await import('./moves.js');
		const chess = new Chess();
		chess.move('e4');
		const delta = new Float32Array(64);
		delta[index('e7')] = 0.24;
		delta[index('e5')] = 0.24;
		delta[index('d5')] = 0.24;
		delta[index('d7')] = 0.14;
		const result = infer(chess, delta, 0.12);
		expect(result.kind).toBe('move');
		if (result.kind === 'move') expect(result.move.san).toBe('e5');
	});

	it('still prefers castling over a rook move when all four squares change', async () => {
		const { Chess } = await import('chess.js');
		const { infer, index } = await import('./moves.js');
		const chess = new Chess('r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1');
		const delta = new Float32Array(64);
		for (const s of ['e1', 'f1', 'g1', 'h1'] as const) delta[index(s)] = 0.4;
		const result = infer(chess, delta, 0.12);
		expect(result.kind).toBe('move');
		if (result.kind === 'move') expect(result.move.san).toBe('O-O');
	});
});

describe('fast play and take-backs', () => {
	it('explains two plies at once', async () => {
		const { Chess } = await import('chess.js');
		const { infer, index } = await import('./moves.js');
		const chess = new Chess();
		const delta = new Float32Array(64);
		for (const s of ['e2', 'e4', 'e7', 'e5'] as const) delta[index(s)] = 0.3;
		const result = infer(chess, delta, 0.12);
		expect(result.kind).toBe('pair');
		if (result.kind === 'pair') expect(result.moves.map((m) => m.san)).toEqual(['e4', 'e5']);
	});

	it('guesses the first move alone when a pair barely beats it with a reply next to it', () => {
		// Bxc5 seen from the side: b4 empties, c5 changes, and the squares beside them change a
		// little (a mis-sized piece's residue). "Bxc5 Bd5" fits slightly better, but not clearly.
		const chess = new Chess();
		for (const m of 'd4 Nf6 c4 e6 Nf3 d5 Nc3 Bb4 Bg5 h6 Bxf6 Qxf6 e3 O-O Rc1 dxc4 Bxc4 c5 dxc5'.split(' ')) chess.move(m);
		const result = infer(chess, delta({ b4: 0.5, c5: 0.5, c4: 0.27, d5: 0.27 }), 0.12);
		expect(result.kind).toBe('unknown');
		if (result.kind === 'unknown') expect(result.guess?.map((m) => m.san)).toEqual(['Bxc5']);
	});

	it('still guesses a pair whose reply is elsewhere on the board', () => {
		// A real fast reply on a low-contrast square: dropping it would lose the ply for good.
		const result = infer(new Chess(START_FEN), delta({ g1: 0.5, f3: 0.5, b8: 0.27, c6: 0.27 }), 0.12);
		expect(result.kind).toBe('unknown');
		if (result.kind === 'unknown') expect(result.guess?.map((m) => m.san)).toEqual(['Nf3', 'Nc6']);
	});

	it('recognises the last move being taken back', async () => {
		const { Chess } = await import('chess.js');
		const { infer, index } = await import('./moves.js');
		const chess = new Chess();
		chess.move('Nf3');
		const delta = new Float32Array(64);
		delta[index('g1')] = 0.3;
		delta[index('f3')] = 0.3;
		// Black has no legal move touching only g1 and f3, so this can only be a take-back.
		const result = infer(chess, delta, 0.12);
		expect(result.kind).toBe('takeback');
	});
});

describe('reading from the side', async () => {
	const { homography } = await import('./geometry.js');
	const { View, CLASSES } = await import('./occlusion.js');
	const { look } = await import('./occlusion.test.js');
	const { foreign, position, review } = await import('./moves.js');
	// Light square, dark square, white piece, black piece.
	const PALETTE = [
		[222, 196, 160],
		[140, 86, 52],
		[232, 222, 200],
		[52, 46, 42]
	];
	/** Per-square features of a position as `view` sees it, from the palette alone. */
	function render(view: InstanceType<typeof View>, chess: Chess): Float32Array {
		const seen = view.fractions(position(chess));
		const out = new Float32Array(SQUARES * 4);
		for (let s = 0; s < SQUARES; s++) {
			for (let ch = 0; ch < 3; ch++) {
				for (let c = 0; c < CLASSES; c++) out[s * 4 + ch] += seen[s * CLASSES + c] * PALETTE[c][ch];
			}
		}
		return out;
	}
	function change(current: Float32Array, reference: Float32Array): Float32Array {
		const out = new Float32Array(SQUARES);
		for (let s = 0; s < SQUARES; s++) {
			const d = [0, 1, 2].map((ch) => current[s * 4 + ch] - reference[s * 4 + ch]);
			out[s] = Math.hypot(...d) / Math.sqrt(3) / 255;
		}
		return out;
	}
	const side = View.fromHomography(homography(look(45, 0).corners), 640, 480);
	/** Read `after` against `before` (both given as move lists from the start). */
	function read(before: string[], after: string[]): Inference {
		const chess = new Chess();
		before.forEach((m) => chess.move(m));
		const reference = render(side, chess);
		const board = new Chess();
		after.forEach((m) => board.move(m));
		const current = render(side, board);
		return infer(chess, change(current, reference), 0.12, side, { current, reference });
	}

	it('reads a queen on c7 whose head covers c8 as Qc7, not Qc8', () => {
		const before = ['d4', 'c5', 'dxc5', 'e6', 'Nf3'];
		expect(moveOf(read(before, [...before, 'Qc7'])).san).toBe('Qc7');
	});

	it('reads a pawn leaving a square hidden behind the king', () => {
		expect(moveOf(read([], ['e4'])).san).toBe('e4');
	});

	it('reads castling from the king alone, and from king and rook', () => {
		const before = ['e4', 'e5', 'Nf3', 'Nc6', 'Bc4', 'Bc5'];
		const chess = new Chess();
		before.forEach((m) => chess.move(m));
		const reference = render(side, chess);
		const half = new Chess(chess.fen());
		half.remove('e1');
		half.put({ type: 'k', color: 'w' }, 'g1');
		const current = render(side, half);
		// The rook can only follow, so the half-done castle already means O-O.
		expect(moveOf(infer(chess, change(current, reference), 0.12, side, { current, reference })).san).toBe('O-O');
		expect(moveOf(read(before, [...before, 'O-O'])).san).toBe('O-O');
	});

	it('finds that nothing was played when a commit is re-read on an unchanged board', () => {
		const chess = new Chess();
		const reference = render(side, chess);
		chess.move('Nf3'); // committed by mistake
		const result = review(chess, 1, new Float32Array(SQUARES), 0.12, side, { current: reference, reference });
		expect(result.kind).toBe('none');
		expect(chess.history()).toEqual(['Nf3']);
	});

	it('reads a quick exchange that leaves a black piece where one stood (Bxf6 Qxf6)', () => {
		const before = ['d4', 'Nf6', 'c4', 'e6', 'Nf3', 'd5', 'Nc3', 'Bb4', 'Bg5', 'h6'];
		const result = read(before, [...before, 'Bxf6', 'Qxf6']);
		expect(result.kind).toBe('pair');
		if (result.kind === 'pair') expect(result.moves.map((m) => m.san)).toEqual(['Bxf6', 'Qxf6']);
	});

	it('settles on the knight move the picture barely shows', () => {
		// A white knight landing on a light square hardly changes it; Nf3, Ne2 and Nh3 look alike.
		const result = read(['e4', 'e5'], ['e4', 'e5', 'Nf3']);
		const san = result.kind === 'move' ? result.move.san : result.kind === 'unknown' ? result.guess?.map((m) => m.san).join(' ') : undefined;
		expect(san).toBe('Nf3');
	});

	it('does not read a shadow lifting off the edge squares as a rook move', () => {
		// A player leaning in shaded a1-c1 when the reference was taken; sitting back, the squares
		// brighten much as if the rook on d1 had moved along them (R3 at 3064 s).
		const chess = new Chess();
		'd4 Nf6 c4 e6 Nc3 Bb4 Qc2 d5 a3 Bxc3+ Qxc3 O-O Bg5 dxc4 Qxc4 b6 Rd1 Bb7 f3 Nbd7 e4 Qc8 Ne2 c5'.split(' ').forEach((m) => chess.move(m));
		for (const [tilt, turn] of [[45, 270], [35, 90]]) {
			const view = View.fromHomography(homography(look(tilt, turn).corners), 640, 480);
			const current = render(view, chess);
			const reference = Float32Array.from(current);
			for (const sq of ['a1', 'b1', 'c1'] as const) for (let ch = 0; ch < 3; ch++) reference[index(sq) * 4 + ch] *= ch === 0 ? 0.9 : 0.8;
			const result = infer(chess, change(current, reference), 0.12, view, { current, reference });
			expect(result.kind === 'unknown' && !result.guess).toBe(true);
		}
	});

	it('leaves a sleeve resting on hidden squares out of the colours a move is checked against', () => {
		const chess = new Chess('6k1/5ppp/8/8/8/8/3N1PPP/6K1 w - - 0 1');
		const reference = render(side, chess);
		const board = new Chess(chess.fen());
		board.move('Nf3');
		const current = render(side, board);
		const hidden = new Uint8Array(SQUARES);
		for (const sq of ['g1', 'h1', 'h2'] as Square[]) {
			hidden[index(sq)] = 1;
			current.set([40, 40, 60], index(sq) * 4);
		}
		const result = infer(chess, change(current, reference), 0.12, side, { current, reference, hidden });
		expect(moveOf(result).san).toBe('Nf3');
	});

	it('offers no single move whose destination should change and does not', async () => {
		const { explain } = await import('./moves.js');
		const chess = new Chess();
		['e4', 'e5', 'Nf3', 'd6', 'd4'].forEach((m) => chess.move(m));
		const reference = render(side, chess);
		const board = new Chess(chess.fen());
		board.move('Bg4');
		const current = render(side, board);
		// d7, e6, f5 and h3 should all have shown a black bishop set down on a light square; only g4 did.
		const ranked = explain(chess, change(current, reference), 0.12, side, { current, reference });
		const moves = ranked!.options.flatMap((o) => (o.result.kind === 'move' ? [o.result.move.san] : []));
		expect(moves.filter((san) => san.startsWith('B'))).toEqual(['Bg4']);
	});


	it('fits the last few white pieces as well as the board', () => {
		const chess = new Chess('r4rk1/pp3ppp/2n1b3/8/8/8/5PPP/6K1 w - - 0 1');
		const frame = render(side, chess);
		// Real pieces vary more than the board: shade the white ones a little, square by square.
		const seen = side.fractions(position(chess));
		for (let s = 0; s < SQUARES; s++) if (seen[s * CLASSES + 2] > 0) for (let ch = 0; ch < 3; ch++) frame[s * 4 + ch] += ((s * 7 + ch * 5) % 11) - 5;
		expect(foreign(side, position(chess), frame)).toEqual([]);
	});
});
