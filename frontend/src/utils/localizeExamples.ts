import { useMemo } from 'react';
import { useI18n } from '../i18n';
import type { ExampleSummary } from '../api/rest';
import { exampleCategoryLabel, freeTagsOf, tagLabel } from './exampleSections';

/** An example with its description already resolved for the active locale.
 *
 * `description` is what the reader sees, so every card, tooltip and detail
 * pane can keep reading that one field. `descriptionEn` keeps the English the
 * backend read out of `graph.json`, which the search boxes still match: an
 * engineer reading the UI in Chinese types `attention` as readily as
 * 「注意力」, and the example names are English in both locales anyway.
 */
export interface LocalizedExample extends ExampleSummary {
  descriptionEn: string;
  /** What a card or a row shows as the heading: the locale's title when one
   * exists, else the English `name`. `name` itself stays the English handle
   * (tab name, saved graph, docs, `run_graph.py`), so a caller that needs the
   * handle keeps reading `name`, and a heading shows `name` as secondary text
   * whenever `title !== name`. */
  title: string;
}

/** Resolve each example's description for the active locale.
 *
 * Untranslated examples -- one added since this build, one a third-party
 * plugin ships -- fall back to their English text rather than disappearing.
 */
export function useLocalizedExamples(examples: ExampleSummary[]): LocalizedExample[] {
  const { te, teTitle, locale } = useI18n();
  return useMemo(
    () =>
      examples.map((example) => ({
        ...example,
        description: te(example.path, example.description),
        descriptionEn: example.description,
        title: teTitle(example.path) ?? example.name,
      })),
    // `locale` as well as `te`: zustand hands back the same `te` function
    // across a switch to a locale already loaded (it reads the locale off the
    // store when called). When the active locale's tables arrive late, the
    // store hands out new functions, which is what `te` and `teTitle` here
    // catch (i18n/index.ts, lazyLoad.test.tsx).
    [examples, locale, te, teTitle],
  );
}

/** Roughly how many Latin characters wide this string renders.
 *
 * CJK ideographs, kana, Hangul and full-width punctuation occupy two Latin
 * columns each. A card that fits 80 Latin characters fits about 40 Chinese
 * ones, so a cut measured in code points clips an English card correctly and
 * lets a Chinese one run twice as far past the edge.
 */
export function displayWidth(text: string): number {
  let width = 0;
  for (const ch of text) {
    const cp = ch.codePointAt(0) ?? 0;
    width +=
      (cp >= 0x1100 && cp <= 0x115f) || // Hangul Jamo
      (cp >= 0x2e80 && cp <= 0x303e) || // CJK radicals, kangxi, CJK punctuation
      (cp >= 0x3041 && cp <= 0x33ff) || // kana, Hangul compat, CJK compat
      (cp >= 0x3400 && cp <= 0x4dbf) || // CJK ext A
      (cp >= 0x4e00 && cp <= 0x9fff) || // CJK unified
      (cp >= 0xa000 && cp <= 0xa4cf) || // Yi
      (cp >= 0xac00 && cp <= 0xd7a3) || // Hangul syllables
      (cp >= 0xf900 && cp <= 0xfaff) || // CJK compat ideographs
      (cp >= 0xfe30 && cp <= 0xfe6f) || // CJK compat forms
      (cp >= 0xff01 && cp <= 0xff60) || // full-width forms
      (cp >= 0xffe0 && cp <= 0xffe6) ||
      (cp >= 0x20000 && cp <= 0x3fffd) // CJK ext B and beyond
        ? 2
        : 1;
  }
  return width;
}

/** Cut `text` to at most `maxWidth` Latin columns, appending `…` when cut.
 *
 * Returns the string unchanged when it already fits, so a short description
 * never grows an ellipsis it did not earn.
 */
export function truncateToWidth(text: string, maxWidth: number): string {
  if (displayWidth(text) <= maxWidth) return text;
  let width = 0;
  let out = '';
  for (const ch of text) {
    const w = displayWidth(ch);
    if (width + w > maxWidth) break;
    width += w;
    out += ch;
  }
  return out.trimEnd() + '...';
}

/** Does this example match a lowercased search query?
 *
 * The English name and the locale's title both match, so `MNIST`, `Train
 * CNN` and 「訓練」 all find the MNIST trainer. The description and the category are
 * matched in both the displayed language and the original English, so
 * `usage` and 「使用範例」 both find a usage example (#684). Tags match by id
 * and by their translation, so `transfer-learning`, `transfer` and 「遷移」
 * all find the transfer-learning example (phase 3).
 */
export function exampleMatches(example: LocalizedExample, query: string): boolean {
  const t = useI18n.getState().t;
  return (
    example.name.toLowerCase().includes(query) ||
    example.title.toLowerCase().includes(query) ||
    example.description.toLowerCase().includes(query) ||
    example.descriptionEn.toLowerCase().includes(query) ||
    example.category.toLowerCase().includes(query) ||
    exampleCategoryLabel(example.category, t).toLowerCase().includes(query) ||
    freeTagsOf(example).some(
      (tag) => tag.includes(query) || tagLabel(tag, t).toLowerCase().includes(query),
    )
  );
}
