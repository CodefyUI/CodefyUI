import { configDefaults, defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
import path from 'path';
import { actWarningsGate } from './scripts/act-warnings.mjs';

export default defineConfig({
  // actWarningsGate: `vitest run` fails when a test file prints more act()
  // warnings than scripts/act-warnings.baseline.json allows (#505).
  plugins: [react(), actWarningsGate()],
  resolve: {
    alias: [
      { find: '@', replacement: path.resolve(__dirname, './src') },
      // Tests read every locale synchronously; the app loads them lazily
      // (src/i18n/bundles/preloaded.ts).
      {
        find: /^\.\/bundles\/preloaded$/,
        replacement: path.resolve(__dirname, './src/i18n/bundles/preloaded.vitest.ts'),
      },
    ],
  },
  test: {
    globals: true,
    environment: 'jsdom',
    setupFiles: './src/test/setup.ts',
    // e2e/ holds the Playwright browser suite (`pnpm e2e`), not Vitest files.
    exclude: [...configDefaults.exclude, 'e2e/**'],
    coverage: {
      provider: 'v8',
      reporter: ['text-summary', 'json-summary', 'html'],
      include: ['src/**/*.{ts,tsx}'],
      exclude: [
        'src/**/*.test.{ts,tsx}',
        'src/**/*.d.ts',
        'src/main.tsx',
        'src/vite-env.d.ts',
        'src/test/**',
      ],
    },
  },
});
