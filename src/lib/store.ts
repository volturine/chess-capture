/**
 * Game archive in IndexedDB. Two stores: `games` holds the record (moves, PGN,
 * players, result); `snapshots` holds one JPEG blob per ply keyed by `${gameId}:${ply}`.
 */

export type StoredMove = { ply: number; san: string; fen: string; at: string };

export type StoredGame = {
	id: string;
	startedAt: string;
	updatedAt: string;
	white: string;
	black: string;
	event: string;
	result: string;
	pgn: string;
	moves: StoredMove[];
	finished: boolean;
};

export type Summary = Pick<StoredGame, 'id' | 'startedAt' | 'updatedAt' | 'white' | 'black' | 'result' | 'finished'> & {
	plies: number;
	opening: string;
};

const NAME = 'chess-capture';
const VERSION = 1;

let opening: Promise<IDBDatabase> | null = null;

function db(): Promise<IDBDatabase> {
	opening ??= new Promise((resolve, reject) => {
		const request = indexedDB.open(NAME, VERSION);
		request.onupgradeneeded = () => {
			const d = request.result;
			if (!d.objectStoreNames.contains('games')) {
				d.createObjectStore('games', { keyPath: 'id' }).createIndex('updatedAt', 'updatedAt');
			}
			if (!d.objectStoreNames.contains('snapshots')) d.createObjectStore('snapshots');
		};
		request.onsuccess = () => resolve(request.result);
		request.onerror = () => reject(request.error);
	});
	return opening;
}

function done<T>(request: IDBRequest<T>): Promise<T> {
	return new Promise((resolve, reject) => {
		request.onsuccess = () => resolve(request.result);
		request.onerror = () => reject(request.error);
	});
}

function finished(tx: IDBTransaction): Promise<void> {
	return new Promise((resolve, reject) => {
		tx.oncomplete = () => resolve();
		tx.onerror = () => reject(tx.error);
		tx.onabort = () => reject(tx.error);
	});
}

export function id(): string {
	return crypto.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

export async function saveGame(game: StoredGame): Promise<void> {
	const d = await db();
	const tx = d.transaction('games', 'readwrite');
	tx.objectStore('games').put(game);
	await finished(tx);
}

export async function saveSnapshot(gameId: string, ply: number, blob: Blob): Promise<void> {
	const d = await db();
	const tx = d.transaction('snapshots', 'readwrite');
	tx.objectStore('snapshots').put(blob, `${gameId}:${ply}`);
	await finished(tx);
}

export async function loadGame(gameId: string): Promise<StoredGame | undefined> {
	const d = await db();
	return done(d.transaction('games').objectStore('games').get(gameId) as IDBRequest<StoredGame | undefined>);
}

export async function loadSnapshots(gameId: string, plies: number): Promise<(Blob | undefined)[]> {
	const d = await db();
	const store = d.transaction('snapshots').objectStore('snapshots');
	return Promise.all(
		Array.from({ length: plies }, (_, i) => done(store.get(`${gameId}:${i + 1}`) as IDBRequest<Blob | undefined>))
	);
}

/** Drop snapshots beyond `plies`, after an undo. */
export async function trimSnapshots(gameId: string, plies: number, upTo: number): Promise<void> {
	const d = await db();
	const tx = d.transaction('snapshots', 'readwrite');
	for (let p = plies + 1; p <= upTo; p++) tx.objectStore('snapshots').delete(`${gameId}:${p}`);
	await finished(tx);
}

export async function listGames(): Promise<Summary[]> {
	const d = await db();
	const all = await done(d.transaction('games').objectStore('games').getAll() as IDBRequest<StoredGame[]>);
	return all
		.sort((a, b) => b.updatedAt.localeCompare(a.updatedAt))
		.map((g) => ({
			id: g.id,
			startedAt: g.startedAt,
			updatedAt: g.updatedAt,
			white: g.white,
			black: g.black,
			result: g.result,
			finished: g.finished,
			plies: g.moves.length,
			opening: g.moves
				.slice(0, 6)
				.map((m, i) => (i % 2 === 0 ? `${i / 2 + 1}. ${m.san}` : m.san))
				.join(' ')
		}));
}

/** The most recent game that was not finished, to resume after a reload. */
export async function latestUnfinished(): Promise<StoredGame | undefined> {
	const d = await db();
	const all = await done(d.transaction('games').objectStore('games').getAll() as IDBRequest<StoredGame[]>);
	return all.filter((g) => !g.finished).sort((a, b) => b.updatedAt.localeCompare(a.updatedAt))[0];
}

export async function deleteGame(gameId: string, plies: number): Promise<void> {
	const d = await db();
	const tx = d.transaction(['games', 'snapshots'], 'readwrite');
	tx.objectStore('games').delete(gameId);
	for (let p = 1; p <= plies; p++) tx.objectStore('snapshots').delete(`${gameId}:${p}`);
	await finished(tx);
}
