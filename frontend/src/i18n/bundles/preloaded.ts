import type { LocaleBundle } from './types';

/**
 * Locale bundles present before any `loadLocale`: none in the app, where every
 * non-English locale is its own lazy chunk. vitest.config.ts aliases this
 * module to `preloaded.vitest.ts`, which preloads them all, so a test can set
 * `locale: 'zh-TW'` and render Chinese at once, as before the split.
 */
const preloaded: Record<string, LocaleBundle> = {};
export default preloaded;
