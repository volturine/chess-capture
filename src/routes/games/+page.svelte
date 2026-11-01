<script lang="ts">
	import { invalidateAll } from '$app/navigation';
	import Camera from '@lucide/svelte/icons/camera';
	import Trash from '@lucide/svelte/icons/trash';
	import { deleteGame, type Summary } from '#lib/store.js';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();

	const games = $derived(data.games);

	async function remove(game: Summary) {
		if (!confirm(`Delete the game ${game.white} vs ${game.black}?`)) return;
		await deleteGame(game.id, game.plies);
		await invalidateAll();
	}

	const when = (iso: string) =>
		new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
</script>

<main>
	<header class="bar">
		<h1>Games</h1>
		<span class="meta">{games.length} saved</span>
	</header>

	{#if games.length === 0}
		<section class="panel empty">
			<p>No games yet. Games are saved automatically while you capture them.</p>
			<a class="button" href="/"><Camera size={16} /> Start capturing</a>
		</section>
	{:else}
		<ul>
			{#each games as game (game.id)}
				<li>
					<a class="card" href="/games/{game.id}">
						<div class="head">
							<strong>{game.white} – {game.black}</strong>
							<span class="result" class:open={!game.finished}>{game.finished ? game.result : 'in progress'}</span>
						</div>
						<p class="opening">{game.opening || 'No moves'}{game.plies > 6 ? ' …' : ''}</p>
						<p class="meta">{when(game.startedAt)} · {game.plies} {game.plies === 1 ? 'ply' : 'plies'}</p>
					</a>
					<button class="ghost icon danger" aria-label="Delete game" onclick={() => remove(game)}>
						<Trash size={18} />
					</button>
				</li>
			{/each}
		</ul>
	{/if}
</main>

<style>
	main {
		max-width: 720px;
		margin: 0 auto;
		padding: 0.75rem 0.75rem 1.5rem;
		display: flex;
		flex-direction: column;
		gap: 0.75rem;
	}
	.bar {
		display: flex;
		align-items: baseline;
		justify-content: space-between;
		padding: 0.25rem 0.25rem 0;
	}
	h1 {
		font-size: 1.25rem;
		margin: 0;
	}
	.empty {
		align-items: flex-start;
	}
	.empty p {
		margin: 0;
		color: var(--muted);
	}
	.button {
		display: inline-flex;
		align-items: center;
		gap: 0.45rem;
		background: var(--ok);
		color: #06281b;
		font-weight: 600;
		text-decoration: none;
		border-radius: 12px;
		padding: 0.6rem 0.9rem;
		min-height: 44px;
	}
	ul {
		list-style: none;
		margin: 0;
		padding: 0;
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
	}
	li {
		display: flex;
		gap: 0.5rem;
		align-items: stretch;
	}
	.card {
		flex: 1;
		min-width: 0;
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
		background: var(--panel);
		border: 1px solid var(--line);
		border-radius: 14px;
		padding: 0.75rem 0.9rem;
		color: inherit;
		text-decoration: none;
	}
	.head {
		display: flex;
		justify-content: space-between;
		gap: 0.5rem;
		align-items: center;
	}
	.result {
		font-size: 0.8rem;
		font-weight: 600;
		padding: 0.15rem 0.5rem;
		border-radius: 999px;
		background: var(--well);
		color: var(--text);
	}
	.result.open {
		color: var(--ok);
	}
	.opening {
		margin: 0;
		color: var(--text);
		font-size: 0.9rem;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	li button {
		align-self: center;
	}
</style>
