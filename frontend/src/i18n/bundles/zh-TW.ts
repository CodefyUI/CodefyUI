import messages from '../locales/zh-TW';
import nodes from '../nodeLocales/zh-TW';
import examples from '../exampleLocales/zh-TW';
import presets from '../presetLocales/zh-TW';
import type { LocaleBundle } from './types';

/**
 * Every zh-TW table in one module, so a Chinese session fetches one chunk.
 * Loaded through `loadLocale` (../index.ts), never imported statically by
 * app code: the English-only session does not pay for it.
 */
const bundle: LocaleBundle = { messages, nodes, examples, presets };
export default bundle;
