import type { TranslationKey } from '../locales/en';
import type { NodeTranslations } from '../nodeLocales/types';
import type { ExampleTranslations } from '../exampleLocales/types';

/** One non-English locale's tables: UI strings, nodes, examples, presets. */
export interface LocaleBundle {
  messages: Record<TranslationKey, string>;
  nodes?: NodeTranslations;
  examples?: ExampleTranslations;
  presets?: Record<string, { name?: string; description?: string }>;
}
