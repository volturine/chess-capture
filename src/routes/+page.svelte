<script lang="ts">
	import Calibrate from '#lib/components/Calibrate.svelte';
	import Heat from '#lib/components/Heat.svelte';
	import Camera from '@lucide/svelte/icons/camera';
	import CameraOff from '@lucide/svelte/icons/camera-off';
	import Crown from '@lucide/svelte/icons/crown';
	import Download from '@lucide/svelte/icons/download';
	import Ellipsis from '@lucide/svelte/icons/ellipsis';
	import Flag from '@lucide/svelte/icons/flag';
	import Hand from '@lucide/svelte/icons/hand';
	import Play from '@lucide/svelte/icons/play';
	import Plus from '@lucide/svelte/icons/plus';
	import RefreshCw from '@lucide/svelte/icons/refresh-cw';
	import RotateCcw from '@lucide/svelte/icons/rotate-ccw';
	import RotateCwSquare from '@lucide/svelte/icons/rotate-cw-square';
	import SwitchCamera from '@lucide/svelte/icons/switch-camera';
	import TriangleAlert from '@lucide/svelte/icons/triangle-alert';
	import Undo2 from '@lucide/svelte/icons/undo-2';
	import Moves from '#lib/components/Moves.svelte';
	import { session } from '#lib/session.svelte.js';

	const game = session.game;

	let manual = $state('');
	let finishing = $state(false);
	let expanded = $state(false);
	let menu = $state(false);

	const moves = $derived(game.entries);

	// Fill the screen like a camera app: the video covers the viewfinder and is cropped,
	// never letterboxed. The overlay lives in the same box, so it stays aligned; the box
	// is turned as a whole when the picture is rotated.
	let view = $state({ width: 0, height: 0 });
	const cover = $derived.by(() => {
		const odd = session.turned % 2 === 1;
		const video = session.size.width && session.size.height ? session.size.width / session.size.height : 3 / 4;
		const aspect = odd ? 1 / video : video;
		if (!view.width || !view.height) return { width: 0, height: 0 };
		const width = Math.max(view.width, view.height * aspect);
		const height = width / aspect;
		return odd ? { width: height, height: width } : { width, height };
	});
	const last = $derived(game.last);
	const label = $derived(
		{
			idle: 'Camera off',
			loading: 'Starting',
			calibrate: session.ready ? (session.confident ? 'Board found' : 'Checking') : 'Looking for board',
			track: { ok: 'Tracking', moving: 'Hold still', lost: 'Lost' }[session.tracking]
		}[session.phase]
	);
	const tone = $derived(
		session.phase === 'track'
			? { ok: 'ok', moving: 'warn', lost: 'danger' }[session.tracking]
			: session.phase === 'calibrate' && session.confident
				? 'ok'
				: 'muted'
	);
	const summary = $derived(
		moves.length === 0
			? session.phase === 'track'
				? `${session.turn} to move`
				: 'No moves yet'
			: moves
					.slice(-3)
					.map((e) => (e.ply % 2 === 1 ? `${Math.ceil(e.ply / 2)}. ${e.san}` : e.san))
					.join(' ')
	);

	// Attach the stream imperatively: iOS Safari needs an explicit play() after
	// srcObject is set, and reports the frame size late through `resize`.
	$effect(() => {
		const el = session.video;
		const stream = session.stream;
		if (!el) return;
		el.srcObject = stream;
		if (!stream) return;
		el.play().catch((e) => {
			session.error = `Video playback blocked: ${e instanceof Error ? e.message : String(e)}`;
		});
	});

	// Hands-off: open the camera as soon as the screen appears.
	$effect(() => {
		if (!session.attempted) void session.begin();
	});

	async function play(e: SubmitEvent) {
		e.preventDefault();
		if (await session.play(manual.trim())) manual = '';
	}

	function finish(outcome: '1-0' | '0-1' | '1/2-1/2' | '*') {
		session.finish(outcome);
		finishing = false;
	}

	function fresh() {
		if (moves.length && !confirm('Start a new game? The current one is kept in Games.')) return;
		finish('*');
		if (session.phase === 'idle') void session.begin();
	}

	function closeMenu(action: () => void) {
		menu = false;
		action();
	}
</script>

<svelte:document onvisibilitychange={() => session.visibility(document.visibilityState === 'visible')} />

<main>
	<section class="viewfinder" bind:clientWidth={view.width} bind:clientHeight={view.height}>
		<div
			class="frame"
			style:width="{cover.width}px"
			style:height="{cover.height}px"
			style:left="{(view.width - cover.width) / 2}px"
			style:top="{(view.height - cover.height) / 2}px"
			style:transform="rotate({session.turned * 90}deg)"
		>
			<video
				bind:this={session.video}
				autoplay
				playsinline
				muted
				onloadedmetadata={() => session.measure()}
				onresize={() => session.measure()}
				onplaying={() => session.measure()}
			></video>
			{#if session.stream && session.size.width}
				<Calibrate
					width={session.size.width}
					height={session.size.height}
					corners={session.corners}
					locked={session.phase === 'track'}
					detected={session.detected}
				/>
			{/if}
		</div>

		<div class="top">
			<span class="pill {tone}">
				<i></i>{label}
				{#if session.progress > 0}<b style:--p={session.progress}></b>{/if}
			</span>
			<span class="grow"></span>
			{#if session.stream}
				<button class="round" onclick={() => session.turn90()} aria-label="Rotate camera picture" title="Rotate camera picture">
					<RotateCwSquare size={20} />
				</button>
			{/if}
			<button class="round" onclick={() => (menu = !menu)} aria-label="More" aria-expanded={menu}>
				<Ellipsis size={20} />
			</button>
		</div>

		{#if menu}
			<div class="menu" role="menu">
				<button class="ghost" role="menuitem" disabled={!session.ready} onclick={() => closeMenu(() => session.rotate())}>
					<RotateCcw size={16} /> Rotate a1 label
				</button>
				<button class="ghost" role="menuitem" disabled={session.phase !== 'track'} onclick={() => closeMenu(() => session.resync())}>
					<RefreshCw size={16} /> Re-read position
				</button>
				{#if session.devices.length > 1}
					<button class="ghost" role="menuitem" onclick={() => closeMenu(() => session.switchCamera())}>
						<SwitchCamera size={16} /> Switch camera
					</button>
				{/if}
				<button class="ghost" role="menuitem" disabled={!session.stream} onclick={() => closeMenu(() => session.save())}>
					<Download size={16} /> Save camera frame
				</button>
				<button class="ghost" role="menuitem" onclick={() => closeMenu(() => (session.stream ? session.stop() : session.begin()))}>
					{#if session.stream}<CameraOff size={16} />{:else}<Camera size={16} />{/if} {session.stream ? 'Close camera' : 'Open camera'}
				</button>
			</div>
		{/if}

		{#if session.phase === 'idle'}
			<div class="center">
				<button class="primary big" onclick={() => session.begin()}>
					<Camera size={22} /> Start
				</button>
			</div>
		{:else if session.phase === 'loading'}
			<div class="center"><span class="spinner" aria-hidden="true"></span></div>
		{/if}

		{#if session.error}
			<p class="toast error"><TriangleAlert size={16} /> {session.error}</p>
		{:else if session.pending?.kind === 'unknown'}
			<p class="toast warn"><Hand size={16} /> Unexplained change on {session.pending.squares.join(', ')}. Fix the pieces or type the move.</p>
		{:else if last?.move.isPromotion()}
			<p class="toast info">
				<Crown size={16} /> Promoted to {last.san.split('=')[1]?.[0] ?? 'Q'}.
				{#each ['q', 'r', 'b', 'n'] as const as piece (piece)}
					<button class="mini" disabled={last.move.promotion === piece} onclick={() => game.promote(piece)}>{piece.toUpperCase()}</button>
				{/each}
			</p>
		{:else}
			<p class="toast">{session.status}</p>
		{/if}

		<section class="sheet" class:expanded>
			<button class="handle" onclick={() => (expanded = !expanded)} aria-expanded={expanded} aria-label={expanded ? 'Collapse' : 'Expand'}>
				<span></span>
			</button>
			<div class="row">
				<div class="summary">
					<strong>{summary}</strong>
					<span class="meta">{moves.length} {moves.length === 1 ? 'ply' : 'plies'}{session.resumed ? ' · resumed' : ''}</span>
				</div>
				{#if session.phase === 'calibrate' && !session.auto}
					<button class="primary" disabled={!session.ready} onclick={() => session.track()}><Play size={16} /> Track</button>
				{:else}
					<button class="primary" onclick={fresh}><Plus size={16} /> New game</button>
				{/if}
			</div>

			{#if expanded}
				<div class="body">
					<div class="players">
						<input type="text" bind:value={game.tags.White} aria-label="White player" />
						<span class="vs">vs</span>
						<input type="text" bind:value={game.tags.Black} aria-label="Black player" />
					</div>
					<Moves entries={moves} />
					{#if session.phase === 'track'}
						<form class="manual" onsubmit={play}>
							<input type="text" placeholder="Type a move, e.g. Nf3 or O-O" bind:value={manual} autocapitalize="off" autocomplete="off" />
							<button type="submit" disabled={!manual.trim()}>Enter</button>
						</form>
					{/if}
					<div class="actions">
						<button onclick={() => session.undo()} disabled={!moves.length}><Undo2 size={16} /> Undo</button>
						<button onclick={() => (finishing = !finishing)} disabled={!moves.length}><Flag size={16} /> Finish</button>
						<a class="link" href="/games">All games</a>
					</div>
					{#if finishing}
						<div class="actions">
							<button onclick={() => finish('1-0')}>1-0</button>
							<button onclick={() => finish('1/2-1/2')}>½-½</button>
							<button onclick={() => finish('0-1')}>0-1</button>
							<button class="ghost" onclick={() => finish('*')}>Unfinished</button>
						</div>
					{/if}
					<details bind:open={session.settings.debug}>
						<summary>Tuning &amp; debug</summary>
						<label>
							<span>Change threshold <b>{session.settings.threshold.toFixed(2)}</b></span>
							<input type="range" min="0.04" max="0.4" step="0.01" bind:value={session.settings.threshold} />
						</label>
						<label>
							<span>Snapshot width <b>{session.settings.width}px</b></span>
							<input type="range" min="320" max="1600" step="80" bind:value={session.settings.width} />
						</label>
						<label>
							<span>JPEG quality <b>{session.settings.quality.toFixed(2)}</b></span>
							<input type="range" min="0.2" max="0.95" step="0.05" bind:value={session.settings.quality} />
						</label>
						<label class="check">
							<input type="checkbox" bind:checked={session.auto} /> Start tracking automatically
						</label>
						<p class="meta">
							Still frames: {session.still} · tracking: {session.tracking} · grid quality: {session.quality.toFixed(2)}
							{#if session.searched}· last search: {session.searched} ms{/if}
						</p>
						<div class="debug">
							<div>
								<h3>Rectified board</h3>
								<canvas bind:this={session.board} width="192" height="192"></canvas>
							</div>
							<div>
								<h3>Change vs. reference</h3>
								<Heat delta={session.delta} threshold={session.settings.threshold} />
							</div>
						</div>
					</details>
				</div>
			{/if}
		</section>
	</section>
</main>

<style>
	main {
		height: calc(100dvh - var(--nav));
		overflow: hidden;
	}
	.viewfinder {
		position: relative;
		height: 100%;
		background: #000;
		display: flex;
		align-items: center;
		justify-content: center;
		overflow: hidden;
	}
	.frame {
		position: absolute;
	}
	video {
		display: block;
		width: 100%;
		height: 100%;
		object-fit: fill;
	}
	.top {
		position: absolute;
		top: 0;
		left: 0;
		right: 0;
		display: flex;
		align-items: center;
		gap: 0.5rem;
		padding: calc(0.75rem + env(safe-area-inset-top)) 0.75rem 0;
		pointer-events: none;
	}
	.top > * {
		pointer-events: auto;
	}
	.grow {
		flex: 1;
	}
	.pill {
		position: relative;
		display: inline-flex;
		align-items: center;
		gap: 0.45rem;
		font-size: 0.8rem;
		font-weight: 600;
		padding: 0.45rem 0.85rem;
		border-radius: 999px;
		background: rgb(0 0 0 / 0.5);
		backdrop-filter: blur(10px);
		-webkit-backdrop-filter: blur(10px);
		color: #e8e2d6;
		overflow: hidden;
	}
	.pill i {
		width: 8px;
		height: 8px;
		border-radius: 50%;
		background: currentColor;
	}
	.pill b {
		position: absolute;
		left: 0;
		bottom: 0;
		height: 2px;
		width: calc(var(--p) * 100%);
		background: var(--accent);
	}
	.pill.ok {
		color: var(--ok);
	}
	.pill.warn {
		color: var(--warn);
	}
	.pill.danger {
		color: var(--danger);
	}
	.round {
		width: 42px;
		height: 42px;
		min-height: 42px;
		padding: 0;
		border-radius: 50%;
		background: rgb(0 0 0 / 0.5);
		color: #fff;
		backdrop-filter: blur(10px);
		-webkit-backdrop-filter: blur(10px);
	}
	.menu {
		position: absolute;
		top: calc(3.6rem + env(safe-area-inset-top));
		right: 0.75rem;
		display: flex;
		flex-direction: column;
		min-width: 230px;
		padding: 0.35rem;
		border-radius: 16px;
		background: color-mix(in srgb, var(--panel) 92%, transparent);
		backdrop-filter: blur(16px);
		-webkit-backdrop-filter: blur(16px);
		box-shadow: 0 12px 40px rgb(0 0 0 / 0.45);
		z-index: 5;
	}
	.menu button {
		justify-content: flex-start;
		border-radius: 10px;
		min-height: 44px;
	}
	.center {
		position: absolute;
		inset: 0;
		display: grid;
		place-items: center;
	}
	.big {
		font-size: 1.1rem;
		padding: 0.9rem 1.6rem;
		border-radius: 999px;
	}
	.spinner {
		width: 36px;
		height: 36px;
		border-radius: 50%;
		border: 3px solid rgb(255 255 255 / 0.15);
		border-top-color: var(--accent);
		animation: spin 900ms linear infinite;
	}
	@keyframes spin {
		to {
			transform: rotate(360deg);
		}
	}
	.toast {
		position: absolute;
		left: 0.75rem;
		right: 0.75rem;
		bottom: calc(var(--sheet, 92px) + 0.6rem);
		margin: 0;
		padding: 0.55rem 0.8rem;
		border-radius: 12px;
		font-size: 0.85rem;
		color: #f1ece2;
		background: rgb(0 0 0 / 0.55);
		backdrop-filter: blur(10px);
		-webkit-backdrop-filter: blur(10px);
		display: flex;
		align-items: center;
		gap: 0.45rem;
		flex-wrap: wrap;
		pointer-events: none;
	}
	.toast :global(button) {
		pointer-events: auto;
	}
	.toast.error {
		color: var(--danger);
	}
	.toast.warn {
		color: #fcd34d;
	}
	.toast.info {
		color: var(--info);
	}
	.mini {
		min-height: 30px;
		padding: 0.2rem 0.6rem;
		border-radius: 8px;
		font-size: 0.8rem;
	}
	.sheet {
		position: absolute;
		left: 0;
		right: 0;
		bottom: 0;
		background: color-mix(in srgb, var(--panel) 94%, transparent);
		backdrop-filter: blur(18px);
		-webkit-backdrop-filter: blur(18px);
		border-radius: 20px 20px 0 0;
		padding: 0 1rem 0.9rem;
		box-shadow: 0 -8px 30px rgb(0 0 0 / 0.35);
		max-height: 78%;
		display: flex;
		flex-direction: column;
		transition: max-height 220ms ease;
	}
	.handle {
		background: transparent;
		min-height: 28px;
		padding: 0.6rem 0 0.2rem;
		width: 100%;
		border-radius: 0;
	}
	.handle span {
		display: block;
		width: 40px;
		height: 5px;
		border-radius: 3px;
		background: rgb(255 255 255 / 0.25);
	}
	.row {
		display: flex;
		align-items: center;
		gap: 0.75rem;
	}
	.summary {
		flex: 1;
		min-width: 0;
		display: flex;
		flex-direction: column;
		gap: 0.1rem;
	}
	.summary strong {
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
		font-size: 1rem;
	}
	.body {
		margin-top: 0.9rem;
		display: flex;
		flex-direction: column;
		gap: 0.8rem;
		overflow-y: auto;
		padding-bottom: 0.5rem;
	}
	.players {
		display: flex;
		align-items: center;
		gap: 0.5rem;
	}
	.players input {
		flex: 1;
		min-width: 0;
		font-weight: 600;
	}
	.vs {
		color: var(--muted);
		font-size: 0.85rem;
	}
	.manual {
		display: flex;
		gap: 0.5rem;
	}
	.manual input {
		flex: 1;
		min-width: 0;
	}
	.actions {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.5rem;
	}
	.link {
		margin-left: auto;
		color: var(--accent);
		font-weight: 600;
		text-decoration: none;
		padding: 0.6rem 0.25rem;
	}
	summary {
		cursor: pointer;
		font-weight: 600;
		color: var(--muted);
	}
	label {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
		color: var(--muted);
		font-size: 0.9rem;
		margin-top: 0.6rem;
	}
	label.check {
		flex-direction: row;
		align-items: center;
		gap: 0.5rem;
	}
	label b {
		color: var(--text);
		font-weight: 600;
	}
	label input[type='range'] {
		width: 100%;
	}
	h3 {
		font-size: 0.8rem;
		margin: 0 0 0.35rem;
		color: var(--muted);
		font-weight: 500;
	}
	.debug {
		display: grid;
		grid-template-columns: 1fr 1fr;
		gap: 0.75rem;
		margin-top: 0.6rem;
	}
	canvas {
		width: 100%;
		aspect-ratio: 1;
		image-rendering: pixelated;
		border-radius: 8px;
	}
	@media (min-width: 900px) {
		.sheet {
			left: auto;
			right: 1rem;
			bottom: 1rem;
			width: 400px;
			border-radius: 20px;
			max-height: calc(100% - 2rem);
		}
		.toast {
			right: calc(400px + 2rem);
			bottom: 1.25rem;
		}
	}
	@media (prefers-reduced-motion: reduce) {
		.spinner {
			animation-duration: 2s;
		}
		.sheet {
			transition: none;
		}
	}
</style>
