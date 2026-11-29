import zhTW from './zh-TW';
import type { LocaleBundle } from './types';

/** Test-only stand-in for `preloaded.ts` (see vitest.config.ts). */
const preloaded: Record<string, LocaleBundle> = { 'zh-TW': zhTW };
export default preloaded;
