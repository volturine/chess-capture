<script lang="ts">
	import GameEditor from '#lib/components/GameEditor.svelte';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();
</script>

{#key data.game.id}
	<GameEditor stored={data.game} snapshots={data.snapshots} />
{/key}
