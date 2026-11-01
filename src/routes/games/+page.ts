import { listGames } from '#lib/store.js';
import type { PageLoad } from './$types';

export const load: PageLoad = async () => ({ games: await listGames() });
