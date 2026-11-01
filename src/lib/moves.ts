import { Chess, type Move, type Square } from 'chess.js';
import { CLASSES, View, type Position } from './occlusion.js';
import { exposure, SQUARES, type Features } from './vision.js';

/** Index into the 64-entry change array: rank 1 is row 0, file a is column 0. */
export function index(square: Square): number {
	return (square.charCodeAt(1) - 49) * 8 + (square.charCodeAt(0) - 97);
}

export function name(i: number): Square {
	return (String.fromCharCode(97 + (i % 8)) + String.fromCharCode(49 + (i >> 3))) as Square;
}

/** Every square whose appearance must change when `m` is played. */
export function footprint(m: Move): Square[] {
	const out: Square[] = [m.from, m.to];
	const rank = m.color === 'w' ? '1' : '8';
	if (m.isKingsideCastle()) out.push(`h${rank}`, `f${rank}`);
	if (m.isQueensideCastle()) out.push(`a${rank}`, `d${rank}`);
	if (m.isEnPassant()) out.push(`${m.to[0]}${m.from[1]}` as Square);
	return out;
}

export type Inference =
	| { kind: 'none' }
	/**
	 * Unexplained, or several moves (or move pairs) fit equally well: `guess` is the most
	 * plausible of those, one or two plies.
	 */
	| { kind: 'unknown'; squares: Square[]; guess?: Move[] }
	| { kind: 'move'; move: Move; score: number; alternatives: Move[]; squares: Square[]; sure?: boolean }
	/** Two plies happened between readings (fast play): a move and the reply. */
	| { kind: 'pair'; moves: [Move, Move]; score: number; squares: Square[]; sure?: boolean }
	/** The change undoes the last recorded move: the players took it back. */
	| { kind: 'takeback'; squares: Square[] }
	/** A piece was straightened on its square (j'adoube): nothing was played. */
	| { kind: 'adjusted'; squares: Square[] };

/** True when squares `a` and `b` touch (including diagonally). */
export function adjacent(a: number, b: number): boolean {
	return Math.abs((a >> 3) - (b >> 3)) <= 1 && Math.abs((a % 8) - (b % 8)) <= 1;
}

/** True when every square `b` changes touches one `a` changes: a reply that stays beside the first move. */
function beside(a: Move, b: Move): boolean {
	return footprint(b).every((sq) => footprint(a).some((f) => adjacent(index(f), index(sq))));
}

const OVERHEAD = View.overhead();
/** Change below this is treated as sensor noise before fitting. */
const FLOOR = 0.03;
/** Change the colour model must expect at a square before its showing none counts against a move. */
const SHOWN = 0.1;
/** Share of the change the chosen explanation must account for. */
const FIT = 0.2;
/**
 * How much better than the runner-up the chosen explanation must fit, as a share of
 * what it leaves unexplained: near-perfect fits may be close, rough ones must stand out.
 */
const MARGIN = 0.15;
const MARGIN_MIN = 0.03;
/** Extra fit a second ply or a take-back must bring, so a simple move wins ties. */
const PAIR_COST = 0.1;
const TAKEBACK_COST = 0.05;
const ADJUST_COST = 0.05;
/** A reading this good, this far ahead of the runner-up, need not be seen twice. */
const SURE = 0.85;
const SURE_MARGIN = 0.3;

/** The pieces of a position by square index. */
export function position(chess: Chess): Position {
	const out: Position = new Map();
	for (const row of chess.board()) for (const c of row) if (c) out.set(index(c.square), c.color + c.type);
	return out;
}

/** The position after `m`, without asking chess.js to play it. */
function play(pos: Position, m: Move): Position {
	const next = new Map(pos);
	next.delete(index(m.from));
	if (m.isEnPassant()) next.delete(index(`${m.to[0]}${m.from[1]}` as Square));
	next.set(index(m.to), m.color + (m.promotion ?? m.piece));
	const rank = m.color === 'w' ? '1' : '8';
	const rook = m.isKingsideCastle() ? ['h', 'f'] : m.isQueensideCastle() ? ['a', 'd'] : null;
	if (rook) {
		next.delete(index(`${rook[0]}${rank}` as Square));
		next.set(index(`${rook[1]}${rank}` as Square), `${m.color}r`);
	}
	return next;
}

/** `amplitude`: the change a fully covered square shows, when fitted from magnitudes alone. */
/** `shown`: the change the colour model expects at each probed square, in `change()` units. */
type Fit = { explained: number; amplitude?: number; shown?: number[] };

/**
 * The current frame's and the committed position's per-square features; `hidden` marks
 * squares not to read (a hand passing over them, or no clean reference yet).
 */
export type Frames = { current: Features; reference: Features; hidden?: Uint8Array };

/** Least-squares fit of the observed change by `amplitude` x the predicted change. */
function fit(observed: Float32Array, energy: number, predicted: Float32Array): Fit {
	let op = 0;
	let pp = 0;
	for (let s = 0; s < SQUARES; s++) {
		op += observed[s] * predicted[s];
		pp += predicted[s] * predicted[s];
	}
	if (pp === 0 || op <= 0) return { explained: 0, amplitude: 0 };
	return { explained: (op * op) / pp / energy, amplitude: op / pp };
}

/**
 * Pick the explanation that best accounts for the per-square change map: every
 * legal move, the last move taken back, or (in fast play) a move and its reply.
 * Each is scored by how well the change the camera should see, with pieces as
 * solids that cover the squares behind them (`view`), fits the change observed.
 * Nothing is chosen unless it explains most of the change and clearly beats the
 * runner-up; a hand over the board or an ambiguous reading stays `unknown`.
 */
export function infer(chess: Chess, delta: Float32Array, threshold: number, view: View = OVERHEAD, frames?: Frames): Inference {
	const ranked = explain(chess, delta, threshold, view, frames);
	if (!ranked) return { kind: 'none' };
	const [best] = ranked.options;
	// A piece missing from its square is still in a hand, not straightened: wait for it to land.
	if (best?.result.kind === 'adjusted' && ranked.held >= best.explained - ADJUST_COST) return { kind: 'unknown', squares: ranked.squares };
	// The runner-up is the best option that means something else (other placements of the same move do not count).
	const second = best && ranked.options.find((o) => meaning(o.result) !== meaning(best.result));
	if (!best || best.explained < FIT || (best.amplitude ?? threshold) < threshold * 0.5) return { kind: 'unknown', squares: ranked.squares };
	// Never settle on a move whose piece has not visibly landed: its destination must be in view.
	// Where it came from may stay under a resting hand (a knight seen standing on c3 has been put
	// down, whatever still covers b1), except for a capture: taking a piece off the board on the
	// strength of half the evidence is the costliest mistake, so its origin must be seen too.
	const own = plies(best.result);
	const seen = (m: Move) => [...landing(m), ...(m.captured ? [m.from] : [])];
	const hid = (moves: Move[]) => !!frames?.hidden && moves.some((m) => seen(m).some((sq) => frames.hidden![index(sq)]));
	if (hid(own)) return { kind: 'unknown', squares: ranked.squares };
	// It must also fit the picture outright: a landing square that fits nothing in the position
	// the move leads to has something over it (a head or a hand resting at the board's edge),
	// not a piece that has landed. Nor may an origin in view still show its piece: that square
	// changed because something else left it (a hand that had rested there). Nor may that position
	// fit the move's squares clearly worse than the one before: a shadow the reference took in,
	// gone again, changes squares much as a move would, but the picture still shows the pieces
	// where they stood.
	const left = (m: Move) => [...seen(m), ...(frames?.hidden?.[index(m.from)] ? [] : [m.from])];
	if (frames && own.length > 0 && stray(view, own, chess, frames, left)) return { kind: 'unknown', squares: ranked.squares };
	// Undoing a recorded move deletes it: every square of that move must be in view.
	const undone = best.result.kind === 'takeback' ? chess.history({ verbose: true }).at(-1) : undefined;
	if (frames?.hidden && undone && footprint(undone).some((sq) => frames.hidden![index(sq)])) return { kind: 'unknown', squares: ranked.squares };
	const margin = Math.max(MARGIN_MIN, MARGIN * (1 - best.explained));
	if (second && best.score - second.score < margin) {
		// The picture cannot tell these moves apart (a white knight landing on a light square
		// barely shows): offer the most plausible one, for the caller to take if it persists.
		// The fit still ranks them; the prior only settles what is left of the tie.
		const tied = ranked.options.filter((o) => best.score - o.score < margin);
		const value = (o: Explanation) => o.score + PRIOR * plies(o.result).reduce((t, m) => t + plausibility(m), 0);
		// Never guess a move when "nothing was played" (a piece straightened, one still in the hand)
		// fits about as well: touching a piece is not moving it.
		const still = Math.max(ranked.held, ...ranked.options.filter((o) => o.result.kind === 'adjusted').map((o) => o.explained));
		// A pair tied with its own first move alone, whose reply stays on the squares next to that
		// move, shows no clear sign of a second ply: it is more likely what the camera model gets
		// wrong around the moved piece (its size). A simple move wins ties (PAIR_COST), so guess the
		// first move rather than invent a reply. A reply elsewhere is kept: dropping a real one
		// would lose it for good (the change is absorbed into the new reference).
		const first = (o: Explanation) => (o.result.kind === 'pair' ? o.result.moves[0].san : null);
		const near = (o: Explanation) => o.result.kind === 'pair' && beside(...o.result.moves);
		const pool = tied.filter((o) => !(near(o) && tied.some((p) => p.result.kind === 'move' && p.result.move.san === first(o))));
		const top = (list: Explanation[]) => list.reduce((a, b) => (value(b) > value(a) ? b : a));
		const plain = tied.every((o) => o.result.kind === 'move' || o.result.kind === 'pair') ? top(pool) : undefined;
		// The picture before the prior: a move whose origin should visibly empty, yet shows no change,
		// loses to one the picture does not contradict (Bb3 rather than b3 with b2 untouched). That
		// may change which move is guessed, never whether one is.
		const pick = plain && top(pool.some((o) => !o.unseen) ? pool.filter((o) => !o.unseen) : pool);
		const sure = (o?: Explanation) => !!o && o.explained - still >= 0.1;
		const guess = sure(plain) && sure(pick) && !hid(plies(pick!.result)) && !(frames && stray(view, plies(pick!.result), chess, frames, left)) ? plies(pick!.result) : undefined;
		return { kind: 'unknown', squares: ranked.squares, guess };
	}
	// Clear-cut: explains nearly all of the change and nothing else comes close. Such a reading
	// can be recorded at once instead of waiting to see it again.
	if ((best.result.kind === 'move' || best.result.kind === 'pair') && best.explained >= SURE && (!second || best.score - second.score >= SURE_MARGIN)) {
		return { ...best.result, sure: true };
	}
	return best.result;
}

const VALUE: Record<string, number> = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
/** Weight of the move prior against the share of the change explained. */
const PRIOR = 0.005;

/**
 * A rough prior over moves, used only to break ties the picture cannot: pieces head for the
 * centre, captures and checks are common, castling is. Not a chess engine.
 */
export function plausibility(m: Move): number {
	const centre = (sq: Square) => Math.hypot(sq.charCodeAt(0) - 97 - 3.5, sq.charCodeAt(1) - 49 - 3.5);
	const weight: Record<string, number> = { p: 0.5, n: 1, b: 1, r: 0.3, q: 0.3, k: -0.5 };
	let score = (centre(m.from) - centre(m.to)) * weight[m.piece];
	if (m.captured) score += VALUE[m.captured];
	if (m.san.includes('+')) score += 0.5;
	if (m.isKingsideCastle() || m.isQueensideCastle()) score += 2;
	return score;
}

/** `unseen`: a ply's origin is in view and should visibly change, yet shows no change. */
export type Explanation = Fit & { score: number; result: Inference; unseen?: boolean };

/** The plies an inference records: one move, a pair, or none. */
export function plies(r: Inference): Move[] {
	return r.kind === 'move' ? [r.move] : r.kind === 'pair' ? r.moves : [];
}

/**
 * Whether the picture contradicts `moves`: a square `squares(m)` names, for any of them, is foreign
 * to the position after them, or that position fits the squares they change (those in view)
 * clearly worse than the one before. Hidden squares stay out of the fitted colours.
 */
function stray(view: View, moves: Move[], chess: Chess, { current, hidden }: Frames, squares: (m: Move) => Square[]): boolean {
	const before = position(chess);
	const after = moves.reduce((p, m) => play(p, m), before);
	const off = new Set(foreign(view, after, current, hidden));
	if (moves.some((m) => squares(m).some((sq) => off.has(sq)))) return true;
	const changed = [...new Set(moves.flatMap(footprint).map(index))].filter((s) => !hidden?.[s]);
	const error = (pos: Position) => {
		const r = appearance(view, pos, current, hidden);
		return changed.reduce((t, s) => t + r[s], 0);
	};
	return error(after) > WORSE * error(before) + CLEAN * CLEAN * CH * changed.length;
}

/** Squares a move puts a piece on: its destination, and the rook's for castling. */
function landing(m: Move): Square[] {
	const out: Square[] = [m.to];
	const rank = m.color === 'w' ? '1' : '8';
	if (m.isKingsideCastle()) out.push(`f${rank}` as Square);
	if (m.isQueensideCastle()) out.push(`d${rank}` as Square);
	return out;
}

/** Lowest change a square needs to count as changed, whatever the camera's noise. */
const GATE_MIN = 0.06;

/**
 * How much a square must change to count: four times what the untouched squares of this
 * reading change by (their 75th percentile), between `GATE_MIN` and `threshold`. A clean
 * camera then catches a white bishop landing on a white square; a noisy one keeps the
 * strict gate.
 */
export function sensitivity(delta: Float32Array, threshold: number): number {
	const sorted = Array.from(delta).sort((a, b) => a - b);
	const noise = sorted[Math.floor(SQUARES * 0.75)];
	return Math.min(threshold, Math.max(GATE_MIN, 4 * noise));
}

/** What an inference says happened, so equivalent explanations compare equal. */
export function meaning(r: Inference): string {
	switch (r.kind) {
		case 'move':
			return r.move.san;
		case 'pair':
			return `${r.moves[0].san} ${r.moves[1].san}`;
		case 'unknown':
			return `?${r.squares.join('')}`;
		default:
			return r.kind;
	}
}

/**
 * Every candidate explanation of the change map, best first, and how well "a piece is
 * lifted and still in hand" fits (`held`); null when nothing changed.
 * With `frames`, each candidate predicts the colour every square should show (from the
 * light/dark square and white/black piece colours fitted to the reference) and is
 * judged against the current frame; otherwise only change magnitudes are compared.
 */
export function explain(
	chess: Chess,
	delta: Float32Array,
	threshold: number,
	view: View = OVERHEAD,
	frames?: Frames
): { options: Explanation[]; squares: Square[]; held: number } | null {
	const changed: number[] = [];
	const gate = sensitivity(delta, threshold);
	for (let s = 0; s < SQUARES; s++) if (delta[s] >= gate) changed.push(s);
	if (changed.length === 0) return null;
	const squares = changed.map(name);

	const observed = new Float32Array(SQUARES);
	let energy = 0;
	for (let s = 0; s < SQUARES; s++) {
		observed[s] = Math.max(0, delta[s] - FLOOR);
		energy += observed[s] * observed[s];
	}
	const before = position(chess);
	const judging = (v: View) =>
		frames
			? colours(v, before, frames)
			: (after: Position, nudge?: readonly [number, number], adjusted?: readonly number[]) =>
					fit(observed, energy, v.difference(before, after, nudge, adjusted).changed);
	const judge = judging(view);
	// A piece is rarely set down dead centre: let each single move try a few placements.
	const placed = (after: Position, probe?: number[], by = judge) => (frames ? NUDGES : [NUDGES[0]]).reduce<Fit>((best, n) => {
		const f = by(after, n, undefined, probe);
		return f.explained > best.explained ? f : best;
	}, { explained: -Infinity });
	// The pieces' height barely shows in a still frame (`measure`): a reply beside its first move may be
	// no ply but what a misjudged height leaves around the moved piece (its head over the next square).
	// Such a pair must also beat that move read at the height that suits it best (the pair read at that
	// height or at the measured one).
	let heights: ReturnType<typeof judging>[] | null = null;
	const alone = new Map<Move, number[]>();
	const needed = (a: { move: Move; after: Position; explained: number }, after: Position, pair: number) => {
		if (!HEIGHTENED.has(view)) HEIGHTENED.set(view, HEIGHTS.filter((h) => h !== view.size.h).map((h) => view.sized({ r: view.size.r, h })));
		heights ??= HEIGHTENED.get(view)!.map(judging);
		const fits = alone.get(a.move) ?? heights.map((by) => placed(a.after, undefined, by).explained);
		alone.set(a.move, fits);
		const k = fits.indexOf(Math.max(...fits));
		return fits[k] <= a.explained || Math.max(pair, heights[k](after).explained) - PAIR_COST > fits[k];
	};

	const options: Explanation[] = [];
	// A square the move should visibly change (by the camera model and the board's colours) that
	// is in view and shows no change at all says it did not happen: the piece is still in the hand,
	// or the change is something else, such as a hand reaching in at the board's edge. A piece
	// stepping onto the square its own head already covered, or a white piece onto a light square,
	// is not expected to show, and is not held against the move.
	const missing = (s: number, shown = 0) => !frames?.hidden?.[s] && delta[s] < FLOOR && shown >= SHOWN;
	const singles = chess.moves({ verbose: true }).map((move) => {
		const after = play(before, move);
		const fit = placed(after, [index(move.to), index(move.from)]);
		return { move, after, ...fit, unseen: missing(index(move.from), fit.shown?.[1]) };
	});
	// Promotions to different pieces look alike: one option per from/to, the queen first.
	const groups = new Map<string, typeof singles>();
	for (const c of singles) {
		const key = c.move.from + c.move.to;
		groups.set(key, [...(groups.get(key) ?? []), c]);
	}
	for (const twins of groups.values()) {
		const chosen = twins.find((c) => c.move.promotion === 'q') ?? twins[0];
		// A destination that should show and does not: no single move (it may still start a pair, Bxf6 Qxf6).
		if (missing(index(chosen.move.to), chosen.shown?.[0])) continue;
		options.push({
			...chosen,
			score: chosen.explained,
			result: {
				kind: 'move',
				move: chosen.move,
				score: chosen.explained,
				alternatives: twins.map((c) => c.move).filter((m) => m !== chosen.move),
				squares
			}
		});
	}

	// A player straightening a piece (the same position, one piece near the change pushed
	// off-centre), or holding one that is not set down yet (that piece missing): neither is a move.
	// Taking the last move back belongs here too. Read by `by`, so the second look below reads them alike.
	const still = (by: typeof judge) => {
		const nudged: Fit[] = [];
		let lift = -Infinity;
		for (const [sq] of before) {
			if (!changed.some((c) => adjacent(c, sq))) continue;
			for (const n of NUDGES.slice(1)) nudged.push(by(before, n, [sq]));
			const lifted = new Map(before);
			lifted.delete(sq);
			lift = Math.max(lift, by(lifted).explained);
		}
		const last = chess.undo();
		const back = last ? by(position(chess)) : null;
		if (last) chess.move(last);
		return { nudged, lift, back };
	};
	const calm = still(judge);
	let held = calm.lift;
	const quiet: Explanation[] = calm.nudged.map((f) => ({ ...f, score: f.explained - ADJUST_COST, result: { kind: 'adjusted', squares } }));
	options.push(...quiet);
	const taken: Explanation | null = calm.back && { ...calm.back, score: calm.back.explained - TAKEBACK_COST, result: { kind: 'takeback', squares } };
	if (taken) options.push(taken);

	// Castling half done: the king is on its new square, the rook not yet moved (on some
	// boards the rook barely shows). That still means castling: the rook can only follow.
	for (const c of singles) {
		const move = c.move;
		if (!move.isKingsideCastle() && !move.isQueensideCastle()) continue;
		const half = new Map(before);
		half.delete(index(move.from));
		half.set(index(move.to), `${move.color}k`);
		const f = judge(half, undefined, undefined, [index(move.to), index(move.from)]);
		if (missing(index(move.to), f.shown?.[0])) continue;
		options.push({ ...f, score: f.explained, unseen: missing(index(move.from), f.shown?.[1]), result: { kind: 'move', move, score: f.explained, alternatives: [], squares } });
	}

	// Two plies at once (fast play, a quick exchange): the replies to each first move that fits
	// well on its own, and to each that starts or lands on a square that visibly changed. On its
	// own a first move may fit badly: after Bxf6 Qxf6 a black piece stands on f6 again, and after
	// Nc3 Bb4 the bishop's move is most of the change (with b1 perhaps under a hand).
	const ranked = [...singles].sort((a, b) => b.explained - a.explained);
	if ((ranked[0]?.explained ?? 0) < 0.9) {
		const touches = (m: Move) => changed.includes(index(m.from)) || changed.includes(index(m.to));
		const firsts = new Set([
			...ranked.slice(0, 6).filter((a) => a.explained >= 0.05),
			...ranked.filter((a) => touches(a.move)).slice(0, 16)
		]);
		for (const a of firsts) {
			chess.move(a.move);
			for (const b of chess.moves({ verbose: true })) {
				const after = play(a.after, b);
				const pair = judge(after, undefined, undefined, [index(a.move.from), index(b.from)]);
				if (pair.explained - PAIR_COST > a.explained && (!beside(a.move, b) || needed(a, after, pair.explained))) {
					const unseen = missing(index(a.move.from), pair.shown?.[0]) || missing(index(b.from), pair.shown?.[1]);
					options.push({ ...pair, score: pair.explained - PAIR_COST, unseen, result: { kind: 'pair', moves: [a.move, b], score: pair.explained, squares } });
				}
			}
			chess.undo();
		}
	}

	options.sort((a, b) => b.score - a.score);
	// Judge the leading moves again with pieces a size wider; where those explain the change clearly
	// better, the measured size is too small here and each move keeps its better fit. The size is
	// fitted to the whole board, for some sets on the small side (lit piece tops look like the light
	// squares), and with pieces too narrow one set down right behind another is hidden in the model:
	// a move there explains nothing and costs nothing (Be2 behind the king for Bc4), or e3 and e4 fit
	// a pawn's move alike.
	if (frames) {
		const lead: Explanation[] = [];
		for (const o of options) {
			if (lead.length >= LEAD) break;
			if ((o.result.kind === 'move' || o.result.kind === 'pair') && !lead.some((l) => meaning(l.result) === meaning(o.result))) lead.push(o);
		}
		const wide = wider(view, before, frames, lead);
		const raise = (o: Explanation, fit: number) => {
			if (fit <= o.explained) return;
			o.score += fit - o.explained;
			o.explained = fit;
			if (o.result.kind === 'move' || o.result.kind === 'pair') o.result.score = fit;
		};
		for (const [o, fit] of wide ?? []) raise(o, fit);
		if (wide) {
			// "Nothing was played" gets the same second look, or a move would beat it on the wider look alone.
			const again = still(colours(WIDENED.get(view)!, before, frames));
			held = Math.max(held, again.lift);
			again.nudged.forEach((f, k) => raise(quiet[k], f.explained));
			if (taken && again.back) raise(taken, again.back.explained);
			options.sort((a, b) => b.score - a.score);
		}
	}
	return { options, squares, held };
}

/** Leading moves given a second look with wider pieces, */
const LEAD = 4;
/** this much wider (radius factor, one `SIZES` step), */
const WIDER = 0.15;
/** used where they explain this much more of the change than the measured size. */
const BETTER = 0.03;
/** The wider view of each view, kept so its geometry is computed once. */
const WIDENED = new WeakMap<View, View>();
/** Each view at the other `HEIGHTS` (radius kept), kept likewise. */
const HEIGHTENED = new WeakMap<View, View[]>();

/** How well each option fits with pieces `WIDER` wider, if one fits clearly better than at the measured size. */
function wider(view: View, before: Position, frames: Frames, options: Explanation[]): Map<Explanation, number> | undefined {
	if (!WIDENED.has(view)) WIDENED.set(view, view.sized({ r: view.size.r + WIDER, h: view.size.h }));
	const judge = colours(WIDENED.get(view)!, before, frames);
	const fits = options.map((o) => {
		const after = plies(o.result).reduce((p, m) => play(p, m), before);
		return (o.result.kind === 'move' ? NUDGES : [NUDGES[0]]).reduce((b, n) => Math.max(b, judge(after, n).explained), -Infinity);
	});
	if (!(Math.max(...fits) >= Math.max(...options.map((o) => o.explained)) + BETTER)) return undefined;
	return new Map(options.map((o, k) => [o, fits[k]]));
}

const STRIDE = 4; // vision.ts: mean R, G, B and luminance spread per square
/** Channels the colour model compares: R, G and B (a linear texture channel was tried and hurt). */
const CH = 3;
function value(f: Features, s: number, ch: number): number {
	return f[s * STRIDE + ch];
}
/** Range of the fitted contrast gain between predicted and observed colour change. */
const GAIN = [0.5, 1.6];
/** Off-centre placements (files, ranks) tried for the arriving piece. */
const NUDGES: readonly (readonly [number, number])[] = [
	[0, 0],
	[0.22, 0],
	[-0.22, 0],
	[0, 0.22],
	[0, -0.22]
];

/**
 * Judge candidate positions by colour. The colours of the four surface classes are
 * fitted by least squares to the reference frame, given what the camera sees of each
 * square in the committed position; a candidate then predicts each square's colour
 * and is scored by how much of the frame-to-reference difference it accounts for.
 */
function colours(
	view: View,
	before: Position,
	{ current, reference, hidden }: Frames
): (after: Position, nudge?: readonly [number, number], adjusted?: readonly number[], probe?: readonly number[]) => Fit {
	const seen = view.fractions(before);
	// Normal equations (A^T A + ridge) C = A^T Y for the 4 x 3 class colours.
	const ata = new Float64Array(CLASSES * CLASSES);
	const aty = new Float64Array(CLASSES * CH);
	for (let s = 0; s < SQUARES; s++) {
		if (hidden?.[s]) continue;
		for (let i = 0; i < CLASSES; i++) {
			const ai = seen[s * CLASSES + i];
			if (ai === 0) continue;
			for (let j = 0; j < CLASSES; j++) ata[i * CLASSES + j] += ai * seen[s * CLASSES + j];
			for (let ch = 0; ch < CH; ch++) aty[i * CH + ch] += ai * value(reference, s, ch);
		}
	}
	for (let i = 0; i < CLASSES; i++) ata[i * CLASSES + i] += 0.05;
	const palette = solve(ata, aty, CLASSES, CH);
	// A global lighting or exposure change between the frames is not a move.
	const matched = exposure(current, reference, hidden);
	const observed = new Float64Array(SQUARES * CH);
	let total = 0;
	for (let s = 0; s < SQUARES; s++) {
		if (hidden?.[s]) continue;
		for (let ch = 0; ch < CH; ch++) {
			const d = value(matched, s, ch) - value(reference, s, ch);
			observed[s * CH + ch] = d;
			total += d * d;
		}
	}
	const predicted = new Float64Array(SQUARES * CH);
	return (after, nudge, adjusted, probe) => {
		const { shift, same } = view.difference(before, after, nudge, adjusted);
		// The palette is a global average: fit one gain so shading and contrast errors do not dominate.
		let op = 0;
		let pp = 0;
		for (let s = 0; s < SQUARES; s++) {
			for (let ch = 0; ch < CH; ch++) {
				let v = 0;
				if (!hidden?.[s]) for (let c = 0; c < CLASSES; c++) v += shift[s * CLASSES + c] * palette[c * CH + ch];
				predicted[s * CH + ch] = v;
				op += observed[s * CH + ch] * v;
				pp += v * v;
			}
		}
		const gain = pp > 0 ? Math.min(GAIN[1], Math.max(GAIN[0], op / pp)) : 1;
		// Where a piece gives way to another of the same colour (a king stepping onto the square
		// its head covered) the colours cannot say how the square changes: do not hold it against
		// the candidate there.
		let residual = 0;
		for (let k = 0; k < SQUARES * CH; k++) residual += (observed[k] - gain * predicted[k]) ** 2 * (1 - same[Math.floor(k / CH)]);
		// What the model expects there before fitting the gain (a wrong candidate's gain only says it fits badly).
		const shown = probe?.map((s) => Math.hypot(predicted[s * CH], predicted[s * CH + 1], predicted[s * CH + 2]) / Math.sqrt(CH) / 255);
		return { explained: total > 0 ? 1 - residual / total : 0, shown };
	};
}

/** Solve the n x n system `a` x = `b` (m right-hand sides) by Gaussian elimination with pivoting. */
function solve(a: Float64Array, b: Float64Array, n: number, m: number): Float64Array {
	const A = Float64Array.from(a);
	const B = Float64Array.from(b);
	for (let col = 0; col < n; col++) {
		let pivot = col;
		for (let r = col + 1; r < n; r++) if (Math.abs(A[r * n + col]) > Math.abs(A[pivot * n + col])) pivot = r;
		if (pivot !== col) {
			for (let k = 0; k < n; k++) [A[col * n + k], A[pivot * n + k]] = [A[pivot * n + k], A[col * n + k]];
			for (let k = 0; k < m; k++) [B[col * m + k], B[pivot * m + k]] = [B[pivot * m + k], B[col * m + k]];
		}
		const d = A[col * n + col] || 1e-9;
		for (let r = 0; r < n; r++) {
			if (r === col) continue;
			const f = A[r * n + col] / d;
			if (f === 0) continue;
			for (let k = 0; k < n; k++) A[r * n + k] -= f * A[col * n + k];
			for (let k = 0; k < m; k++) B[r * m + k] -= f * B[col * m + k];
		}
	}
	const out = new Float64Array(n * m);
	for (let r = 0; r < n; r++) for (let k = 0; k < m; k++) out[r * m + k] = B[r * m + k] / (A[r * n + r] || 1e-9);
	return out;
}

/**
 * Re-read the last commit of `plies` plies: what explains the change between the frame
 * before it (`delta` and `frames` against that frame) from the position before it. Once
 * hands and heads are gone this catches a commit read while something covered the board.
 */
export function review(chess: Chess, plies: number, delta: Float32Array, threshold: number, view: View = OVERHEAD, frames?: Frames): Inference {
	const undone: Move[] = [];
	for (let k = 0; k < plies; k++) {
		const m = chess.undo();
		if (!m) break;
		undone.unshift(m);
	}
	try {
		return infer(chess, delta, threshold, view, frames);
	} finally {
		for (const m of undone) chess.move(m);
	}
}

/**
 * Whether the squares still changed next to a commit are part of the same action: every
 * one of them on or next to a square of `moves` (the commit, or what would replace it).
 * A revision while the board is still busy is only safe then; a change elsewhere is
 * probably the next move under way.
 */
export function local(squares: Square[], moves: Move[]): boolean {
	const cells = moves.flatMap((m) => footprint(m)).map(index);
	return squares.every((sq) => cells.some((c) => adjacent(c, index(sq))));
}

/** Colour rms (per channel) under which a square always counts towards the fitted colours. */
const OUTLIER = 30;
/** `stray`: how many times worse than the position before a move's may fit the squares it changes, */
const WORSE = 2;
/** plus this colour rms (per channel), which a square that fits may still show. */
const CLEAN = 15;

/**
 * How well a single frame looks like `pos` from this camera, with no reference frame: the
 * four surface colours (light square, dark square, white piece, black piece) are fitted to
 * the frame by least squares, ignoring `hidden` squares and those that fit far worse than the
 * rest, and each square's squared colour residual is returned. A hand, a sleeve or a wrong position shows
 * up as squares that no mix of those colours explains.
 */
export function appearance(view: View, pos: Position, frame: Features, hidden?: Uint8Array): Float64Array {
	const seen = view.fractions(pos);
	const residual = new Float64Array(SQUARES);
	const open = Array.from({ length: SQUARES }, (_, s) => s).filter((s) => !hidden?.[s]);
	let use = open;
	for (let pass = 0; pass < 2; pass++) {
		const ata = new Float64Array(CLASSES * CLASSES);
		const aty = new Float64Array(CLASSES * CH);
		for (const s of use) {
			for (let i = 0; i < CLASSES; i++) {
				const ai = seen[s * CLASSES + i];
				if (ai === 0) continue;
				for (let j = 0; j < CLASSES; j++) ata[i * CLASSES + j] += ai * seen[s * CLASSES + j];
				for (let ch = 0; ch < CH; ch++) aty[i * CH + ch] += ai * value(frame, s, ch);
			}
		}
		for (let i = 0; i < CLASSES; i++) ata[i * CLASSES + i] += 0.05;
		const palette = solve(ata, aty, CLASSES, CH);
		for (let s = 0; s < SQUARES; s++) {
			let r = 0;
			for (let ch = 0; ch < CH; ch++) {
				let v = 0;
				for (let c = 0; c < CLASSES; c++) v += seen[s * CLASSES + c] * palette[c * CH + ch];
				r += (value(frame, s, ch) - v) ** 2;
			}
			residual[s] = r;
		}
		// Only outliers, not a fixed share: the last few white pieces vary more than the board,
		// and dropping them all would leave their colour unfitted (and every one of them foreign).
		const typical = open.map((s) => residual[s]).sort((a, b) => a - b)[open.length >> 1] ?? 0;
		const bar = Math.max(OUTLIER * OUTLIER * CH, 16 * typical);
		use = open.filter((s) => residual[s] <= bar);
	}
	return residual;
}

/** Colour error (rms over R, G, B) above which a square shows something that is not board or piece. */
const FOREIGN = 70;

/** Squares of `frame` no mix of board and piece colours explains for `pos`: a hand, a sleeve, a wrong position (`hidden` ones are not judged). */
export function foreign(view: View, pos: Position, frame: Features, hidden?: Uint8Array): Square[] {
	const rms = Array.from(appearance(view, pos, frame, hidden), (r) => Math.sqrt(r / CH));
	const open = rms.filter((_, s) => !hidden?.[s]).sort((a, b) => a - b);
	const bar = Math.max(FOREIGN, 4 * (open[open.length >> 1] ?? 0));
	return rms.flatMap((v, s) => (v > bar && !hidden?.[s] ? [name(s)] : []));
}

/**
 * Which position a single frame shows, near the game's: the game position, or one or two
 * plies on (moves made before the app was looking), by how well the frame fits each. Other
 * positions are only considered when the game's leaves squares unexplained, and must then
 * fit clearly better. `foreign` lists the squares the
 * chosen position does not explain; the frame is only fit to read from when it is empty.
 */
export function locate(chess: Chess, frame: Features, view: View = OVERHEAD, hidden?: Uint8Array, blind?: Uint8Array): { moves: Move[]; foreign: Square[] } {
	const score = (pos: Position) => {
		// Cap each square so a hand over a few squares cannot decide between positions.
		const cap = (FOREIGN * 2) ** 2 * 3;
		return Array.from(appearance(view, pos, frame, hidden)).reduce((t, r, s) => t + (hidden?.[s] ? 0 : Math.min(r, cap)), 0);
	};
	const base = position(chess);
	// The game's own position explains every square: nothing was missed, whatever else might
	// fit marginally better (a frame is never perfect).
	const plain = foreign(view, base, frame, hidden);
	// One odd square (a reflection, a shadow) is no evidence of missed moves, unless it is one a
	// person covered at the last lock (`blind`): a move may have been made under the arm.
	if (plain.length < 2 && !plain.some((sq) => blind?.[index(sq)])) return { moves: [], foreign: plain };
	const here = score(base);
	let best: { moves: Move[]; score: number; pos: Position } = { moves: [], score: here, pos: base };
	const singles = chess.moves({ verbose: true }).map((m) => ({ m, after: play(base, m) })).map((c) => ({ ...c, score: score(c.after) }));
	singles.sort((a, b) => a.score - b.score);
	for (const c of singles.slice(0, 1)) if (c.score < best.score) best = { moves: [c.m], score: c.score, pos: c.after };
	for (const a of singles.slice(0, 4)) {
		chess.move(a.m);
		for (const b of chess.moves({ verbose: true })) {
			const after = play(a.after, b);
			const sc = score(after);
			if (sc < best.score) best = { moves: [a.m, b], score: sc, pos: after };
		}
		chess.undo();
	}
	// Missed moves must fit clearly better and account for every square the game's position
	// leaves unexplained.
	const covers = (moves: Move[]) => plain.every((sq) => moves.some((m) => footprint(m).includes(sq)));
	if (best.moves.length > 0 && (best.score > here * 0.6 || !covers(best.moves))) best = { moves: [], score: here, pos: base };
	return { moves: best.moves, foreign: foreign(view, best.pos, frame, hidden) };
}

/** Piece sizes tried when fitting a set: width and height relative to a tournament set. */
const HEIGHTS = [0.6, 0.8, 1, 1.2];
const SIZES = [0.55, 0.7, 0.85, 1].flatMap((r) => HEIGHTS.map((h) => ({ r, h })));

/**
 * The camera with this set's piece size: the width and height that best explain a clean
 * frame of a known position. Sets differ a lot (slim wooden pieces, tall Staunton ones),
 * and the size decides which squares the pieces cover in the picture.
 */
export function measure(view: View, chess: Chess, frame: Features): View {
	const pos = position(chess);
	const cap = (FOREIGN * 2) ** 2 * 3;
	let best = { view, score: Infinity };
	for (const size of SIZES) {
		const candidate = view.sized(size);
		const score = Array.from(appearance(candidate, pos, frame)).reduce((t, r) => t + Math.min(r, cap), 0);
		if (score < best.score) best = { view: candidate, score };
	}
	return best.view;
}

