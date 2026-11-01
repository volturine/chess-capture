<script lang="ts">
	import { page } from '$app/state';
	import Camera from '@lucide/svelte/icons/camera';
	import List from '@lucide/svelte/icons/list';

	const items = [
		{ href: '/', label: 'Capture', icon: Camera },
		{ href: '/games', label: 'Games', icon: List }
	];

	const active = (href: string) =>
		href === '/' ? page.url.pathname === '/' : page.url.pathname.startsWith(href);
</script>

<nav aria-label="Main">
	<div class="bar">
		{#each items as item (item.href)}
			<a href={item.href} class:active={active(item.href)} aria-current={active(item.href) ? 'page' : undefined}>
				<item.icon size={24} />
				<span>{item.label}</span>
			</a>
		{/each}
	</div>
</nav>

<style>
	nav {
		position: fixed;
		left: 0;
		right: 0;
		bottom: 0;
		z-index: 20;
		padding-bottom: env(safe-area-inset-bottom);
		background: color-mix(in srgb, #0f0e0c 82%, transparent);
		backdrop-filter: saturate(160%) blur(18px);
		-webkit-backdrop-filter: saturate(160%) blur(18px);
		border-top: 1px solid rgb(255 255 255 / 0.08);
	}
	.bar {
		display: flex;
		justify-content: space-around;
		max-width: 560px;
		margin: 0 auto;
		height: var(--tabbar);
	}
	a {
		flex: 1;
		display: flex;
		flex-direction: column;
		align-items: center;
		justify-content: center;
		gap: 2px;
		color: #8d8578;
		text-decoration: none;
		font-size: 0.66rem;
		font-weight: 600;
		letter-spacing: 0.01em;
	}
	a.active {
		color: var(--accent);
	}
	a:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: -4px;
		border-radius: 10px;
	}
</style>
