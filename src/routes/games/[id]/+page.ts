import { error } from '@sveltejs/kit';
import { loadGame, loadSnapshots } from '#lib/store.js';
import type { PageLoad } from './$types';

export const load: PageLoad = async ({ params }) => {
	const game = await loadGame(params.id);
	if (!game) error(404, 'This game no longer exists.');
	const snapshots = await loadSnapshots(game.id, game.moves.length);
	return { game, snapshots };
};
