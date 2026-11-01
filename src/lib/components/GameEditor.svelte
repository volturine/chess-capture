<script lang="ts">
	import { goto } from '$app/navigation';
	import ChevronLeft from '@lucide/svelte/icons/chevron-left';
	import Download from '@lucide/svelte/icons/download';
	import Share from '@lucide/svelte/icons/share';
	import Trash from '@lucide/svelte/icons/trash';
	import { deleteGame, loadSnapshots, saveGame, type StoredGame } from '#lib/store.js';
	import { Chess } from 'chess.js';

	interface Props {
		stored: StoredGame;
		snapshots: (Blob | undefined)[];
	}

	let { stored, snapshots }: Props = $props();

	// Local editable copy (the component is re-created per game id); the archive is updated on change.
	// svelte-ignore state_referenced_locally
	let game = $state<StoredGame>(structuredClone($state.snapshot(stored)) as StoredGame);
	const urls = $derived(snapshots.map((b) => (b && b.size > 0 ? URL.createObjectURL(b) : '')));

	$effect(() => {
		const current = urls;
		return () => current.forEach((u) => u && URL.revokeObjectURL(u));
	});

	const pairs = $derived(
		Array.from({ length: Math.ceil(game.moves.length / 2) }, (_, i) => ({
			number: i + 1,
			white: game.moves[i * 2],
			black: game.moves[i * 2 + 1]
		}))
	);

	/** PGN regenerated from the stored fields, so edited names and results are reflected. */
	function pgn(): string {
		const chess = new Chess();
		chess.setHeader('Event', game.event);
		chess.setHeader('Date', game.startedAt.slice(0, 10).replaceAll('-', '.'));
		chess.setHeader('White', game.white);
		chess.setHeader('Black', game.black);
		chess.setHeader('Result', game.result);
		game.moves.forEach((m) => chess.move(m.san));
		return chess.pgn();
	}

	async function save() {
		game.pgn = pgn();
		game.updatedAt = new Date().toISOString();
		await saveGame($state.snapshot(game) as StoredGame);
	}

	function result() {
		game.finished = game.result !== '*';
		void save();
	}

	function download(name: string, blob: Blob) {
		const a = document.createElement('a');
		a.href = URL.createObjectURL(blob);
		a.download = name;
		a.click();
		setTimeout(() => URL.revokeObjectURL(a.href), 1000);
	}

	const stamp = () => game.startedAt.slice(0, 19).replaceAll(/[:T]/g, '-');

	function exportPgn() {
		download(`game-${stamp()}.pgn`, new Blob([pgn()], { type: 'application/x-chess-pgn' }));
	}

	async function share() {
		const blobs = await loadSnapshots(game.id, game.moves.length);
		const files = [
			new File([pgn()], `game-${stamp()}.pgn`, { type: 'application/x-chess-pgn' }),
			...game.moves.flatMap((m, i) => {
				const b = blobs[i];
				return b && b.size > 0
					? [new File([b], `${String(m.ply).padStart(3, '0')}-${m.san.replaceAll(/[^A-Za-z0-9+#=-]/g, '')}.jpg`, { type: 'image/jpeg' })]
					: [];
			})
		];
		if (navigator.canShare?.({ files })) {
			await navigator.share({ files, title: `${game.white} vs ${game.black}` });
			return;
		}
		files.forEach((f) => download(f.name, f));
	}

	async function remove() {
		if (!confirm('Delete this game and its snapshots?')) return;
		await deleteGame(game.id, game.moves.length);
		await goto('/games');
	}

	async function copyPgn() {
		await navigator.clipboard?.writeText(pgn());
	}
</script>

<main>
	<header class="bar">
		<a class="back" href="/games" aria-label="Back to games"><ChevronLeft size={20} /></a>
		<h1>{game.white} – {game.black}</h1>
		<button class="ghost icon danger" aria-label="Delete game" onclick={remove}><Trash size={18} /></button>
	</header>

		<section class="panel">
			<div class="fields">
				<label>White <input type="text" bind:value={game.white} onchange={save} /></label>
				<label>Black <input type="text" bind:value={game.black} onchange={save} /></label>
				<label>Event <input type="text" bind:value={game.event} onchange={save} /></label>
				<label>
					Result
					<select bind:value={game.result} onchange={result}>
						<option value="*">In progress</option>
						<option value="1-0">1-0 White wins</option>
						<option value="0-1">0-1 Black wins</option>
						<option value="1/2-1/2">½-½ Draw</option>
					</select>
				</label>
			</div>
			<p class="meta">
				Started {new Date(game.startedAt).toLocaleString()} · {game.moves.length}
				{game.moves.length === 1 ? 'ply' : 'plies'}
			</p>
			<div class="row">
				<button onclick={exportPgn}><Download size={16} /> Export PGN</button>
				<button onclick={share}><Share size={16} /> Share</button>
				<button class="ghost" onclick={copyPgn}>Copy PGN</button>
			</div>
		</section>

		<section class="panel">
			<h2>Moves</h2>
			{#if game.moves.length === 0}
				<p class="meta">No moves were recorded.</p>
			{:else}
				<ol>
					{#each pairs as pair (pair.number)}
						<li>
							<span class="number">{pair.number}</span>
							{#each [pair.white, pair.black] as move, i (i)}
								{#if move}
									{@const url = urls[move.ply - 1]}
									<a class="move" href={url || undefined} target="_blank" rel="noopener" title={move.fen}>
										{#if url}<img src={url} alt="Board after {move.san}" loading="lazy" />{:else}<span class="noimg"></span>{/if}
										<span class="san">{move.san}</span>
									</a>
								{:else}
									<span></span>
								{/if}
							{/each}
						</li>
					{/each}
				</ol>
			{/if}
		</section>

	<details class="panel">
		<summary>PGN</summary>
		<pre>{pgn()}</pre>
	</details>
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
		align-items: center;
		gap: 0.5rem;
	}
	.back {
		display: grid;
		place-items: center;
		width: 44px;
		height: 44px;
		border-radius: 12px;
		color: var(--text);
	}
	h1 {
		flex: 1;
		font-size: 1.15rem;
		margin: 0;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	h2 {
		font-size: 1rem;
		margin: 0;
	}
	.fields {
		display: grid;
		grid-template-columns: 1fr 1fr;
		gap: 0.6rem;
	}
	.fields label {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
		font-size: 0.85rem;
		color: var(--muted);
	}
	.fields input,
	.fields select {
		width: 100%;
	}
	.row {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem;
	}
	ol {
		list-style: none;
		margin: 0;
		padding: 0;
		display: flex;
		flex-direction: column;
		gap: 0.4rem;
	}
	li {
		display: grid;
		grid-template-columns: 1.75rem 1fr 1fr;
		gap: 0.4rem;
		align-items: center;
	}
	.number {
		color: var(--muted);
		font-size: 0.85rem;
		text-align: right;
		padding-right: 0.25rem;
	}
	.move {
		display: flex;
		align-items: center;
		gap: 0.6rem;
		background: var(--well);
		border-radius: 10px;
		padding: 0.3rem;
		min-height: 48px;
		color: inherit;
		text-decoration: none;
	}
	img,
	.noimg {
		width: 60px;
		height: 44px;
		object-fit: cover;
		border-radius: 6px;
		background: #000;
	}
	.san {
		font-weight: 600;
	}
	pre {
		margin: 0;
		white-space: pre-wrap;
		word-break: break-word;
		font-size: 0.8rem;
		color: var(--muted);
	}
	summary {
		cursor: pointer;
		font-weight: 600;
	}
</style>
