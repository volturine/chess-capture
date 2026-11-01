import { Chess, type Move } from 'chess.js';
import { id as newId, type StoredGame } from './store.js';

export type Entry = {
	ply: number;
	san: string;
	move: Move;
	fen: string;
	at: Date;
	image: Blob;
	url: string;
};

export class Game {
	id = newId();
	startedAt = new Date();
	chess = new Chess();
	entries = $state<Entry[]>([]);
	tags = $state({ White: 'White', Black: 'Black', Event: 'Camera capture' });
	/** Result set by the user when the game ended without mate or stalemate on the board. */
	outcome = $state<'*' | '1-0' | '0-1' | '1/2-1/2'>('*');
	finished = $state(false);

	get turn(): 'w' | 'b' {
		return this.chess.turn();
	}

	get last(): Entry | undefined {
		return this.entries.at(-1);
	}

	get over(): boolean {
		return this.chess.isGameOver();
	}

	play(move: Pick<Move, 'from' | 'to' | 'promotion'> | string, image: Blob): Entry {
		const m = this.chess.move(move);
		const entry: Entry = {
			ply: this.entries.length + 1,
			san: m.san,
			move: m,
			fen: this.chess.fen(),
			at: new Date(),
			image,
			url: URL.createObjectURL(image)
		};
		this.entries.push(entry);
		return entry;
	}

	undo(): Entry | undefined {
		const entry = this.entries.pop();
		if (!entry) return;
		this.chess.undo();
		URL.revokeObjectURL(entry.url);
		return entry;
	}

	/** Replace the promotion piece of the last move, keeping its snapshot. */
	promote(piece: 'q' | 'r' | 'b' | 'n'): void {
		const entry = this.undo();
		if (!entry) return;
		this.play({ from: entry.move.from, to: entry.move.to, promotion: piece }, entry.image);
	}

	reset(): void {
		this.entries.forEach((e) => URL.revokeObjectURL(e.url));
		this.entries = [];
		this.chess.reset();
		this.id = newId();
		this.startedAt = new Date();
		this.outcome = '*';
		this.finished = false;
	}

	/** Plain record for the archive. */
	record(): StoredGame {
		return {
			id: this.id,
			startedAt: this.startedAt.toISOString(),
			updatedAt: new Date().toISOString(),
			white: this.tags.White,
			black: this.tags.Black,
			event: this.tags.Event,
			result: this.result(),
			pgn: this.pgn(),
			moves: this.entries.map((e) => ({ ply: e.ply, san: e.san, fen: e.fen, at: e.at.toISOString() })),
			finished: this.finished
		};
	}

	/** Rebuild from the archive; snapshots are supplied per ply (missing ones get an empty blob). */
	restore(stored: StoredGame, snapshots: (Blob | undefined)[]): void {
		this.reset();
		this.id = stored.id;
		this.startedAt = new Date(stored.startedAt);
		this.tags = { White: stored.white, Black: stored.black, Event: stored.event };
		this.finished = stored.finished;
		this.outcome = ['1-0', '0-1', '1/2-1/2'].includes(stored.result) ? (stored.result as Game['outcome']) : '*';
		stored.moves.forEach((m, i) => {
			const image = snapshots[i] ?? new Blob([], { type: 'image/jpeg' });
			const entry = this.play(m.san, image);
			entry.at = new Date(m.at);
		});
	}

	pgn(): string {
		const date = new Date().toISOString().slice(0, 10).replaceAll('-', '.');
		const chess = new Chess();
		chess.setHeader('Event', this.tags.Event);
		chess.setHeader('Date', date);
		chess.setHeader('White', this.tags.White);
		chess.setHeader('Black', this.tags.Black);
		chess.setHeader('Result', this.result());
		this.entries.forEach((e) => chess.move(e.san));
		return chess.pgn();
	}

	result(): string {
		if (this.chess.isCheckmate()) return this.chess.turn() === 'w' ? '0-1' : '1-0';
		if (this.chess.isGameOver()) return '1/2-1/2';
		return this.outcome;
	}
}
