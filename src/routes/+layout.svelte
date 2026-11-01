<script lang="ts">
	import favicon from '#lib/assets/favicon.svg';
	import Nav from '#lib/components/Nav.svelte';
	import type { LayoutProps } from './$types';

	let { children }: LayoutProps = $props();

	// A camera app should not zoom: iOS Safari ignores user-scalable=no, so cancel its pinch gesture.
	$effect(() => {
		const stop = (e: Event) => e.preventDefault();
		document.addEventListener('gesturestart', stop);
		return () => document.removeEventListener('gesturestart', stop);
	});
</script>

<svelte:head>
	<link rel="icon" href={favicon} />
	<link rel="manifest" href="/manifest.webmanifest" />
	<link rel="apple-touch-icon" href="/apple-touch-icon.png" />
	<title>Chess Capture</title>
	<meta name="theme-color" content="#0f0e0c" />
	<meta name="apple-mobile-web-app-capable" content="yes" />
	<meta name="mobile-web-app-capable" content="yes" />
	<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
	<meta name="apple-mobile-web-app-title" content="Chess Capture" />
</svelte:head>

<div class="shell">
	{@render children()}
</div>
<Nav />

<style>
	:global(:root) {
		--bg: #0f0e0c;
		--panel: #1a1816;
		--well: #26231f;
		--line: rgb(255 255 255 / 0.08);
		--text: #f5efe4;
		--muted: #9a9184;
		--accent: #fbbf24;
		--ok: #34d399;
		--warn: #f59e0b;
		--danger: #f87171;
		--info: #93c5fd;
		--tabbar: 56px;
		--nav: calc(var(--tabbar) + env(safe-area-inset-bottom));
		color-scheme: dark;
	}
	:global(html) {
		background: var(--bg);
		color: var(--text);
		font-family:
			-apple-system,
			BlinkMacSystemFont,
			'SF Pro Text',
			ui-sans-serif,
			system-ui,
			'Segoe UI',
			Roboto,
			sans-serif;
		-webkit-text-size-adjust: 100%;
		-webkit-tap-highlight-color: transparent;
		overscroll-behavior-y: none;
		touch-action: pan-x pan-y;
	}
	:global(body) {
		margin: 0;
	}
	:global(*),
	:global(*::before),
	:global(*::after) {
		box-sizing: border-box;
	}
	.shell {
		min-height: 100dvh;
		padding-bottom: var(--nav);
	}
	/* Icons keep their size in a squeezed row (a button, a toast). */
	:global(.lucide-icon) {
		flex: none;
	}
	:global(button) {
		font: inherit;
		font-weight: 600;
		background: var(--well);
		color: var(--text);
		border: none;
		border-radius: 14px;
		padding: 0.65rem 1rem;
		min-height: 46px;
		cursor: pointer;
		display: inline-flex;
		align-items: center;
		justify-content: center;
		gap: 0.45rem;
		transition:
			background-color 150ms,
			opacity 150ms,
			transform 120ms;
	}
	:global(button:active) {
		transform: scale(0.97);
	}
	:global(button:focus-visible),
	:global(a:focus-visible) {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}
	:global(button.primary) {
		background: var(--accent);
		color: #2a1d02;
	}
	:global(button.danger) {
		color: var(--danger);
	}
	:global(button.ghost) {
		background: transparent;
	}
	:global(button.icon) {
		padding: 0.6rem;
		width: 46px;
	}
	:global(button:disabled) {
		opacity: 0.4;
		cursor: default;
		transform: none;
	}
	:global(input[type='text']),
	:global(select) {
		font: inherit;
		background: var(--well);
		color: var(--text);
		border: none;
		border-radius: 12px;
		padding: 0.6rem 0.85rem;
		min-height: 46px;
	}
	:global(input[type='text']:focus-visible),
	:global(select:focus-visible) {
		outline: 2px solid var(--accent);
		outline-offset: 1px;
	}
	:global(input[type='range']) {
		accent-color: var(--accent);
	}
	:global(.panel) {
		background: var(--panel);
		border-radius: 18px;
		padding: 1rem;
		display: flex;
		flex-direction: column;
		gap: 0.75rem;
	}
	:global(.meta) {
		color: var(--muted);
		font-size: 0.85rem;
		margin: 0;
	}
	@media (prefers-reduced-motion: reduce) {
		:global(button) {
			transition: none;
		}
	}
</style>
