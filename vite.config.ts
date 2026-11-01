import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import basicSsl from '@vitejs/plugin-basic-ssl';
import { readdirSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { defineConfig, type Plugin } from 'vite';

/** Packages that ship no licence file; their notices are in static/models/LICENSE-APACHE-2.0.txt and static/third-party-notices.txt. */
const NOTICED = new Set(['@mediapipe/tasks-vision']);

/** Ships the licence texts of every npm package in the client bundle as third-party-licenses.txt. */
function licenses(): Plugin {
	return {
		name: 'third-party-licenses',
		apply: 'build',
		applyToEnvironment: (environment) => environment.name === 'client',
		generateBundle() {
			const require = createRequire(`${process.cwd()}/`);
			const roots = new Set<string>();
			for (const id of this.getModuleIds()) {
				// Vite's and Rolldown's own helpers are virtual modules such as \0vite/preload-helper.js.
				const helper = /^\0(vite|rolldown)\//.exec(id);
				const path = (helper ? require.resolve(`${helper[1]}/package.json`) : id.split('?')[0]).replaceAll('\\', '/');
				const at = path.lastIndexOf('/node_modules/');
				if (at < 0) continue;
				const parts = path.slice(at + 14).split('/');
				roots.add(path.slice(0, at + 14) + parts.slice(0, parts[0].startsWith('@') ? 2 : 1).join('/'));
			}
			const entries = [...roots].map((root) => {
				const pkg = JSON.parse(readFileSync(`${root}/package.json`, 'utf8'));
				const files = readdirSync(root, { withFileTypes: true })
					.filter((entry) => entry.isFile() && /^(licen[cs]e|notice|copying)/i.test(entry.name))
					.map((entry) => entry.name);
				if (!files.length && !NOTICED.has(pkg.name)) this.error(`${pkg.name} ships no licence file; add its notice to static/third-party-notices.txt and to NOTICED`);
				const texts = files.map((file) => readFileSync(`${root}/${file}`, 'utf8').trim());
				const text = texts.join('\n\n') || 'The package ships no licence file: see models/LICENSE-APACHE-2.0.txt and third-party-notices.txt.';
				return `${pkg.name}@${pkg.version} (${pkg.license})\n\n${text}`;
			});
			entries.sort();
			this.emitFile({ type: 'asset', fileName: 'third-party-licenses.txt', source: entries.join(`\n\n${'-'.repeat(72)}\n\n`) + '\n' });
		}
	};
}

export default defineConfig({
	plugins: [
		// Camera access requires a secure context, so the dev server runs over HTTPS.
		basicSsl(),
		licenses(),
		sveltekit({
			compilerOptions: {
				runes: ({ filename }) =>
					filename.split(/[/\\]/).includes('node_modules') ? undefined : true
			},
			adapter: adapter({ fallback: 'index.html' })
		})
	],
	server: {
		host: '0.0.0.0',
		port: 3000,
		allowedHosts: ['rolands-mac-mini.bee-justice.ts.net']
	}
});
