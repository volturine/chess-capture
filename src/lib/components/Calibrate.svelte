<script lang="ts">
	import { homography, project, type Point } from '#lib/geometry.js';

	interface Props {
		width: number;
		height: number;
		corners: Point[];
		locked?: boolean;
		detected?: boolean;
	}

	/** Display only: the board is found and followed automatically, so touches pass through. */
	let { width, height, corners, locked = false, detected = false }: Props = $props();

	const labels = ['a1', 'h1', 'h8', 'a8'];
	const matrix = $derived(corners.length === 4 ? homography(corners) : null);
	const grid = $derived.by(() => {
		if (!matrix) return [];
		const lines: { from: Point; to: Point }[] = [];
		for (let i = 1; i < 8; i++) {
			const t = i / 8;
			lines.push({ from: project(matrix, t, 0), to: project(matrix, t, 1) });
			lines.push({ from: project(matrix, 0, t), to: project(matrix, 1, t) });
		}
		return lines;
	});
	const radius = $derived(Math.max(width, height) / 42);
</script>

<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none" class:locked class:detected aria-hidden="true">
	{#if corners.length === 4}
		<polygon points={corners.map((c) => `${c.x},${c.y}`).join(' ')} class="board" />
		{#each grid as line (line.from.x + ':' + line.from.y)}
			<line x1={line.from.x} y1={line.from.y} x2={line.to.x} y2={line.to.y} class="grid" />
		{/each}
	{/if}
	{#if !locked}
		{#each corners as c, i (i)}
			<circle cx={c.x} cy={c.y} r={radius} class="handle" />
			<circle cx={c.x} cy={c.y} r={radius / 4} class="dot" />
			<text x={c.x} y={c.y - radius * 1.5} font-size={radius * 1.5}>{labels[i]}</text>
		{/each}
	{:else}
		{#each corners as c, i (i)}
			<text x={c.x} y={c.y - radius * 0.6} font-size={radius * 1.2} class="faint">{labels[i]}</text>
		{/each}
	{/if}
</svg>

<style>
	svg {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		overflow: visible;
		pointer-events: none;
	}
	.board {
		fill: rgb(52 211 153 / 0.1);
		stroke: #34d399;
		stroke-width: 2.5;
		vector-effect: non-scaling-stroke;
		transition: stroke 200ms;
	}
	svg.detected:not(.locked) .board {
		stroke-dasharray: 8 6;
	}
	.grid {
		stroke: rgb(52 211 153 / 0.45);
		stroke-width: 1;
		vector-effect: non-scaling-stroke;
	}
	.handle {
		fill: rgb(251 191 36 / 0.25);
		stroke: #fbbf24;
		stroke-width: 2;
		vector-effect: non-scaling-stroke;
	}
	.dot {
		fill: #fbbf24;
	}
	text {
		fill: #fde68a;
		font-weight: 700;
		font-family: system-ui, sans-serif;
		text-anchor: middle;
		paint-order: stroke;
		stroke: rgb(0 0 0 / 0.8);
		stroke-width: 3px;
	}
	text.faint {
		fill: rgb(253 230 138 / 0.7);
	}
	@media (prefers-reduced-motion: reduce) {
		.board {
			transition: none;
		}
	}
</style>
