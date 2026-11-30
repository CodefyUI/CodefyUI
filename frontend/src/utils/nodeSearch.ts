import { useI18n } from '../i18n';
import type { NodeDefinition, PresetDefinition } from '../types';
import { nodeCategoryLabel } from './categoryLabels';
import { DIFFICULTY_LABEL_KEYS, isDifficulty } from './presetDifficulty';
import { pluginNameOf, type PluginIndex } from './provider';

/**
 * What a node search finds and in what order, for both places that search
 * the node library: the sidebar's Nodes tab and the quick search a
 * double-click on the canvas opens.
 *
 * Both used to filter only, so results came out in catalog order: "linear"
 * listed fifteen nodes, most of them because their descriptions mention a
 * linear layer, and the node named Linear came last. Quick search kept the
 * first 20 of such a list, so it could drop the exact match altogether. Both
 * now rank through this module, so they read the same fields and agree on
 * the order.
 *
 * A match is ordered by its tier first:
 *   Exact      the name is the query
 *   Prefix     the name starts with it
 *   Word       it starts at a word inside the name ("split" in TrainTestSplit)
 *   Substring  it is anywhere else in the name
 *   Text       only another text has it (description, details, plugin name)
 * with each name tier followed by the same tier through a search alias
 * (`keywords`: `torch.cat`, `bn`, `卷積`), a name subsequence (`bn2d`) after
 * the substrings, and one or two typos in a whole word of the name or an
 * alias last of all (see MatchTier),
 * then by the shorter name, then by where the entry stood, so equal matches
 * keep the order they had.
 *
 * A plugin node's name is qualified (`edu:FilterRows`). The part after the
 * last colon counts as a name of its own, so "filterrows" is an exact match.
 */

/**
 * `as const` rather than an enum: the frontend declares none.
 *
 * Each alias tier sits just after the name tier of the same kind, so a node
 * whose true name matches always goes first and an alias always beats a
 * description. Subsequence (`bn2d`, `ttsplit`) reads the name only and comes
 * after every substring; Fuzzy (one typo, two in a long query) is last, so a
 * typo can never outrank a real match, a description one included.
 */
export const MatchTier = {
  Exact: 0,
  AliasExact: 1,
  Prefix: 2,
  AliasPrefix: 3,
  Word: 4,
  AliasWord: 5,
  Substring: 6,
  AliasSubstring: 7,
  Subsequence: 8,
  Text: 9,
  Fuzzy: 10,
} as const;
export type MatchTier = (typeof MatchTier)[keyof typeof MatchTier];

/** Where a name splits into words, besides its case changes and digit runs. */
const SEPARATORS = /[:\-_\s]+/;

/** What a query and a name or alias drop before they are compared. */
const IGNORED = /[\s\-_]+/g;

/**
 * One word: an acronym up to the capital that starts the next word (`LSTM` in
 * `LSTMCell`), a capitalised or lower-case word, or a digit run.
 */
const WORD = /[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+/g;

/** The palette re-ranks on every keystroke, over the same few hundred names. */
const wordCache = new Map<string, string[]>();

function wordsOf(name: string): string[] {
  let words = wordCache.get(name);
  if (!words) {
    words = name
      .split(SEPARATORS)
      .flatMap((part) => part.match(WORD) ?? [])
      .map((word) => word.toLowerCase());
    if (wordCache.size > 5000) wordCache.clear();
    wordCache.set(name, words);
  }
  return words;
}

function compact(text: string): string {
  return text.toLowerCase().replace(IGNORED, '');
}

/** `torch.sub` -> `sub`, `nn.Conv2d` -> `conv2d`; anything else unchanged. */
function unqualified(text: string): string {
  const m = /^[a-z_][\w.]*\.([a-z_]\w*)$/i.exec(text);
  return m ? m[1] : text;
}

/**
 * Whether `query` starts at one of the name's words. The rest of the name is
 * read on from there, so "testsplit" starts at a word of `TrainTestSplit` too.
 */
function startsAtWord(name: string, query: string): boolean {
  const words = wordsOf(name);
  for (let i = 0; i < words.length; i++) {
    if (words.slice(i).join('').startsWith(query)) return true;
  }
  return false;
}

/**
 * Whether `query` splits into pieces that each start a word of the name, in
 * order, skipping words between them: `bn2d` is b(atch) n(orm) 2 d, `ttsplit`
 * is t(rain) t(est) split. A plain subsequence would find "resnet" in
 * RegressionMetrics.
 */
function isWordSubsequence(query: string, words: readonly string[]): boolean {
  // Too long for the letters the words hold: no split can fit.
  if (query.length > words.reduce((n, w) => n + w.length, 0)) return false;
  // Each (query position, word) state is tried once: without the memo a
  // repetitive name (`A-A-A-...`) made the search exponential (review 4).
  const failed = new Set<number>();
  const stride = words.length + 1;
  const from = (qi: number, wi: number): boolean => {
    if (qi === query.length) return true;
    const key = qi * stride + wi;
    if (failed.has(key)) return false;
    for (let w = wi; w < words.length; w++) {
      const word = words[w];
      for (let k = Math.min(word.length, query.length - qi); k >= 1; k--) {
        if (word.startsWith(query.slice(qi, qi + k)) && from(qi + k, w + 1)) return true;
      }
      if (w === wi && qi === 0) break; // the first piece starts the name
    }
    failed.add(key);
    return false;
  };
  return from(0, 0);
}

/**
 * Optimal-string-alignment (Damerau-Levenshtein) distance of `a` and `b`. With
 * a `limit`, any answer over `limit` only means "too far": it stops early with
 * `limit + 1` when the lengths differ by more than the limit or a whole row
 * exceeds it. Not banded: two long similar strings still cost their product,
 * which node names (a few dozen characters) keep small.
 */
export function editDistance(a: string, b: string, limit = Infinity): number {
  if (Math.abs(a.length - b.length) > limit) return limit + 1;
  let prev2: number[] = [];
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const row = [i];
    let rowMin = i;
    for (let j = 1; j <= b.length; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      let d = Math.min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost);
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
        d = Math.min(d, prev2[j - 2] + 1);
      }
      row.push(d);
      if (d < rowMin) rowMin = d;
    }
    if (rowMin > limit) return limit + 1;
    prev2 = prev;
    prev = row;
  }
  return prev[b.length];
}

/** How many typos a query of this length may carry: none under 4 characters. */
function typoBudget(length: number): number {
  if (length < 4) return 0;
  return length <= 7 ? 1 : 2;
}

/** One query token against the name only: its name tier, or null. */
function nameTier(name: string, q: string): MatchTier | null {
  const full = name.toLowerCase();
  const bare = full.slice(full.lastIndexOf(':') + 1);
  const cFull = compact(full);
  const cBare = compact(bare);
  const cq = compact(q);
  if (!cq) return null;
  if (full === q || bare === q || cFull === cq || cBare === cq) return MatchTier.Exact;
  if (full.startsWith(q) || bare.startsWith(q) || cBare.startsWith(cq)) return MatchTier.Prefix;
  if (startsAtWord(name, cq)) return MatchTier.Word;
  if (full.includes(q) || cFull.includes(cq)) return MatchTier.Substring;
  return null;
}

/** One query token against one alias: the alias tier, or null. */
function aliasTier(alias: string, q: string): MatchTier | null {
  const a = alias.toLowerCase();
  const forms = [compact(a), compact(unqualified(a))];
  const cq = compact(q);
  if (!cq) return null;
  if (forms.includes(cq)) return MatchTier.AliasExact;
  if (forms.some((f) => f.startsWith(cq))) return MatchTier.AliasPrefix;
  if (startsAtWord(alias, cq)) return MatchTier.AliasWord;
  // As typed only: the compacted alias would join its words, and "adm" would
  // be found inside "look-ahead mask".
  if (a.includes(q)) return MatchTier.AliasSubstring;
  return null;
}

/**
 * Whether `q` is one or two typos (by its length) from a word of the name or
 * an alias: null when not, else the match, naming the alias it came through.
 */
function nearMiss(name: string, aliases: readonly string[], q: string): TokenMatch | null {
  // Unqualified: "torch.sub" is not one typo-pair from "torch.mul".
  const cq = compact(unqualified(q));
  const limit = typoBudget(cq.length);
  if (!limit) return null;
  const near = (c: string) => c.length >= 3 && editDistance(cq, c, limit) <= limit;
  const bare = name.slice(name.lastIndexOf(':') + 1);
  if ([compact(bare), ...wordsOf(bare)].some(near)) return { tier: MatchTier.Fuzzy };
  const alias = aliases.find((a) => near(compact(unqualified(a.toLowerCase()))));
  return alias !== undefined ? { tier: MatchTier.Fuzzy, alias } : null;
}

interface TokenMatch {
  tier: MatchTier;
  /** The alias that matched, when the match came from one. */
  alias?: string;
}

function tokenMatch(
  name: string,
  aliases: readonly string[],
  lowerTexts: readonly string[],
  q: string,
): TokenMatch | null {
  // The query as typed, then without its `torch.` / `nn.` / `F.` qualifier.
  const forms = [q, unqualified(q)].filter((f, i, all) => f && all.indexOf(f) === i);
  let best: TokenMatch | null = null;
  const consider = (m: TokenMatch | null) => {
    if (m && (!best || m.tier < best.tier)) best = m;
  };
  for (const f of forms) {
    const tier = nameTier(name, f);
    if (tier !== null) consider({ tier });
    for (const alias of aliases) {
      let at = aliasTier(alias, f);
      // `torch.add` read as `add` against an alias of another namespace
      // (`numpy.add`): still found, but after the alias the query names
      // literally and every name match.
      if (at !== null && f !== q && unqualified(alias) !== alias) {
        at = Math.max(at, MatchTier.AliasSubstring) as MatchTier;
      }
      if (at !== null) consider({ tier: at, alias });
    }
  }
  if (best && (best as TokenMatch).tier <= MatchTier.AliasSubstring) return best;
  const cq = compact(q);
  if (cq.length >= 2 && isWordSubsequence(cq, wordsOf(name.slice(name.lastIndexOf(':') + 1)))) {
    return { tier: MatchTier.Subsequence };
  }
  if (lowerTexts.some((text) => text.includes(q))) return { tier: MatchTier.Text };
  return nearMiss(name, aliases, q);
}

/** How well a query matched, and through which alias if any. */
export interface MatchDetail {
  tier: MatchTier;
  alias?: string;
}

/**
 * {@link matchTier} with the alias that produced the match, for the row's
 * "why it matched" hint.
 *
 * The query is matched whole first (separators and case dropped, so
 * `batch norm` and `Conv_2D` read as `batchnorm` and `conv2d`), then, when it
 * has several words, word by word: every word must match somewhere and the
 * worst one ranks the entry. The better of the two counts.
 */
export function matchDetail(
  name: string,
  texts: readonly (string | null | undefined)[],
  query: string,
  aliases: readonly string[] = [],
): MatchDetail | null {
  const q = query.trim().toLowerCase();
  if (!q) return null;
  const lowerTexts = texts.filter((t): t is string => !!t).map((t) => t.toLowerCase());
  let whole = tokenMatch(name, aliases, lowerTexts, q);
  const tokens = q.split(/\s+/).filter(Boolean);
  if (tokens.length < 2) return whole;
  // A typo of the whole query does not count for several words: "linear z"
  // is one edit from "linearz", but its "z" matches nothing (review 4).
  if (whole?.tier === MatchTier.Fuzzy) whole = null;
  // Stop at the first word that matches nothing, and fold rather than spread
  // (a pasted query of many words overflowed `Math.max(...)`).
  let worst: TokenMatch | null = null;
  let alias: string | undefined;
  for (const token of tokens) {
    const m = tokenMatch(name, aliases, lowerTexts, token);
    if (m === null) {
      worst = null;
      break;
    }
    if (alias === undefined && m.alias) alias = m.alias;
    const tier: MatchTier = worst && worst.tier > m.tier ? worst.tier : m.tier;
    worst = alias ? { tier, alias } : { tier };
  }
  if (whole && (!worst || whole.tier <= worst.tier)) return whole;
  return worst;
}

/**
 * How well `query` matches an entry, or null when it does not.
 *
 * `name` is the node or preset name; `texts` are the other strings the search
 * reads (absent and empty ones are skipped); `aliases` are its search
 * keywords. The query is trimmed and matched without regard to case. An empty
 * query is not a search: the callers list everything in their own order
 * without asking, and it gets null here.
 */
export function matchTier(
  name: string,
  texts: readonly (string | null | undefined)[],
  query: string,
  aliases: readonly string[] = [],
): MatchTier | null {
  return matchDetail(name, texts, query, aliases)?.tier ?? null;
}

/** What a match is ordered by. */
export interface MatchRank {
  tier: MatchTier;
  /** The entry's name: of two equal tiers, the shorter name goes first. */
  name: string;
  /** Where the entry stood before ranking: the last tie-break. */
  index: number;
}

/** Sort comparator: better tier, then shorter name, then earlier position. */
export function compareMatches(a: MatchRank, b: MatchRank): number {
  return a.tier - b.tier || a.name.length - b.name.length || a.index - b.index;
}

export interface SearchMatch<T> extends MatchRank {
  item: T;
  /** The alias the match came through, for the row to show; absent otherwise. */
  alias?: string;
}

/**
 * The entries `query` matches, best first, each with its tier and its
 * position in `entries`.
 */
export function rankMatches<T>(
  entries: readonly T[],
  nameOf: (entry: T) => string,
  textsOf: (entry: T) => readonly (string | null | undefined)[],
  query: string,
  aliasesOf?: (entry: T) => readonly string[] | undefined,
): SearchMatch<T>[] {
  const matches: SearchMatch<T>[] = [];
  entries.forEach((item, index) => {
    const name = nameOf(item);
    const detail = matchDetail(name, textsOf(item), query, aliasesOf?.(item) ?? []);
    if (detail === null) return;
    const match: SearchMatch<T> = { item, tier: detail.tier, name, index };
    if (detail.alias) match.alias = detail.alias;
    matches.push(match);
  });
  return matches.sort(compareMatches);
}

/**
 * When nothing matched: the `count` names closest to `query` by edit
 * distance, closest first, for a "Did you mean" line. Names more than half
 * the query's length away (rounded up) are not suggestions, nor is anything
 * for a query with no letter or digit.
 */
export function closestNames(names: readonly string[], query: string, count = 3): string[] {
  const cq = compact(unqualified(query.trim().toLowerCase()));
  if (!/[\p{L}\p{N}]/u.test(cq)) return [];
  const limit = Math.ceil(cq.length / 2);
  const scored: { name: string; d: number; index: number }[] = [];
  names.forEach((name, index) => {
    const bare = name.slice(name.lastIndexOf(':') + 1);
    // Words of fewer than three letters (`d` in Conv2d) are near everything.
    const forms = [compact(bare), ...wordsOf(bare).filter((w) => w.length >= 3)];
    const d = Math.min(...forms.map((f) => editDistance(cq, f, limit)));
    if (d <= limit) scored.push({ name, d, index });
  });
  scored.sort((a, b) => a.d - b.d || a.name.length - b.name.length || a.index - b.index);
  return scored.slice(0, count).map((s) => s.name);
}

/** `useI18n`'s `tn`, narrowed to the two fields a search reads. */
export type TranslateNodeField = (
  nodeName: string,
  field: 'description' | 'details',
  fallback: string,
) => string;

/**
 * The strings a search reads for a node besides its name.
 *
 * `details` as well as the summary: the summary is one line, and the library
 * a node wraps, its caveats and its formula all live in `details`. A search
 * for "sklearn" that stopped matching them would make the node harder to find.
 *
 * The plugin's DISPLAY name: its id already matches through the qualified
 * node name (`edu:FilterRows`), while the name the Plugin Center shows appears
 * in no field of a definition.
 *
 * The UI language's own summary and details, so a Chinese query finds a node
 * by its Chinese description. The English texts stay, so an English query
 * still works in the Chinese UI; node names are never translated. The
 * fallback is empty rather than the English text, which is already listed.
 */
export function nodeSearchTexts(
  definition: NodeDefinition,
  pluginsById: PluginIndex,
  tn: TranslateNodeField,
): (string | null | undefined)[] {
  // The category as the UI names it, when that is not its English name: a
  // Chinese query for a category word finds its nodes. Not the English name,
  // which would make every Data node a match for "data".
  const category = definition.category
    ? nodeCategoryLabel(definition.category, useI18n.getState().t)
    : '';
  return [
    definition.description,
    definition.details,
    pluginNameOf(pluginsById, definition.provider),
    tn(definition.node_name, 'description', ''),
    tn(definition.node_name, 'details', ''),
    ...(category && category !== definition.category ? [category] : []),
  ];
}

/**
 * The strings a search reads for a preset besides its name.
 *
 * Each difficulty tag also in the UI language (#623): the badge shows that
 * word, and a search for the word on a badge has to find its preset. Only
 * words the tags do not already hold, so the English UI reads what it always
 * did. `t` is read from the store, not passed in: both searches call this,
 * and it is the same function in every language.
 */
export function presetSearchTexts(preset: PresetDefinition): string[] {
  const { t, tp } = useI18n.getState();
  const words = preset.tags.filter(isDifficulty).map((tag) => t(DIFFICULTY_LABEL_KEYS[tag]));
  // The description the palette shows, so a Chinese query finds a preset by
  // it (#684). Empty when it is the English text, which is already listed.
  const translated = tp(preset.preset_name, '');
  // The display name too, so 「訓練流程」 finds `Training Pipeline`.
  const shownName = useI18n.getState().tpName(preset.preset_name);
  return [
    preset.description,
    ...(shownName ? [shownName] : []),
    ...(translated ? [translated] : []),
    ...preset.tags,
    ...words.filter((word) => !preset.tags.includes(word)),
  ];
}
