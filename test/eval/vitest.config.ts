import { defineConfig, mergeConfig } from 'vitest/config';
import base from '../../vite.config.js';

/** Benchmarks on downloaded datasets and videos (see test/eval/README.md); not part of `npm test`. */
export default mergeConfig(
	base,
	defineConfig({
		test: {
			include: ['test/eval/*.eval.ts'],
			testTimeout: 6 * 60 * 60 * 1000,
			pool: 'forks'
		}
	})
);
