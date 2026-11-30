import type { LocaleBundle } from './types';

/**
 * How each non-English locale's chunk is fetched (see ../index.ts). Its own
 * module so a test can replace the dynamic import with a promise it controls
 * (lazyLoad.test.tsx); app code reads it only through `loadLocale`.
 */
export const localeLoaders: Record<'zh-TW', () => Promise<{ default: LocaleBundle }>> = {
  'zh-TW': () => import('./zh-TW'),
};
