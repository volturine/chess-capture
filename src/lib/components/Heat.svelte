<script lang="ts">
	interface Props {
		delta: Float32Array;
		threshold: number;
	}

	let { delta, threshold }: Props = $props();

	const cells = $derived(
		Array.from({ length: 64 }, (_, i) => {
			const rank = 7 - (i >> 3);
			const file = i % 8;
			const value = delta[rank * 8 + file] ?? 0;
			return { key: i, value, hot: value >= threshold, dark: (rank + file) % 2 === 0 };
		})
	);
</script>

<div class="heat" aria-label="Per-square change map">
	{#each cells as cell (cell.key)}
		<div
			class="cell"
			class:dark={cell.dark}
			class:hot={cell.hot}
			style:--level={Math.min(1, cell.value / (threshold * 2))}
		></div>
	{/each}
</div>

<style>
	.heat {
		display: grid;
		grid-template-columns: repeat(8, 1fr);
		aspect-ratio: 1;
		width: 100%;
		border-radius: 8px;
		overflow: hidden;
		border: 1px solid var(--line);
	}
	.cell {
		background: #8b5e3c;
		position: relative;
	}
	.cell.dark {
		background: #e9d3b0;
	}
	.cell::after {
		content: '';
		position: absolute;
		inset: 0;
		background: rgb(239 68 68 / var(--level));
	}
	.cell.hot {
		outline: 2px solid #ef4444;
		outline-offset: -2px;
	}
</style>
