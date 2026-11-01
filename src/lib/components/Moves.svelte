<script lang="ts">
	import type { Entry } from '#lib/game.svelte.js';

	interface Props {
		entries: Entry[];
	}

	let { entries }: Props = $props();

	const pairs = $derived(
		Array.from({ length: Math.ceil(entries.length / 2) }, (_, i) => ({
			number: i + 1,
			white: entries[i * 2],
			black: entries[i * 2 + 1]
		}))
	);
	const last = $derived(entries.at(-1));
</script>

{#if entries.length === 0}
	<p class="empty">Moves appear here as they are played. Each one keeps a snapshot of the board.</p>
{:else}
	<ol class="moves">
		{#each pairs as pair (pair.number)}
			<li>
				<span class="number">{pair.number}</span>
				{#each [pair.white, pair.black] as entry, i (i)}
					{#if entry}
						<a
							class="move"
							class:last={entry === last}
							href={entry.url}
							target="_blank"
							rel="noopener"
							title="{entry.fen} — {entry.at.toLocaleTimeString()}"
						>
							<img src={entry.url} alt="Board after {entry.san}" loading="lazy" />
							<span class="san">{entry.san}</span>
						</a>
					{:else}
						<span class="move placeholder" aria-hidden="true"></span>
					{/if}
				{/each}
			</li>
		{/each}
	</ol>
{/if}

<style>
	.empty {
		color: var(--muted);
		margin: 0;
		font-size: 0.9rem;
		line-height: 1.5;
	}
	.moves {
		list-style: none;
		padding: 0;
		margin: 0;
		display: flex;
		flex-direction: column;
		gap: 0.4rem;
	}
	li {
		display: grid;
		grid-template-columns: 1.75rem 1fr 1fr;
		align-items: center;
		gap: 0.4rem;
	}
	.number {
		color: var(--muted);
		font-variant-numeric: tabular-nums;
		font-size: 0.85rem;
		text-align: right;
		padding-right: 0.25rem;
	}
	.move {
		display: flex;
		align-items: center;
		gap: 0.6rem;
		text-decoration: none;
		color: inherit;
		background: var(--well);
		border: 1px solid transparent;
		border-radius: 10px;
		padding: 0.3rem;
		min-height: 48px;
		transition: border-color 150ms;
	}
	.move.last {
		border-color: var(--accent);
	}
	img {
		width: 60px;
		height: 44px;
		object-fit: cover;
		border-radius: 6px;
		background: #000;
	}
	.san {
		font-weight: 600;
		font-variant-numeric: tabular-nums;
	}
	.placeholder {
		background: transparent;
	}
	@media (prefers-reduced-motion: reduce) {
		.move {
			transition: none;
		}
	}
</style>
