import { create } from 'zustand';
import en from './locales/en';
import type { TranslationKey } from './locales/en';
import type { LocaleBundle } from './bundles/types';
import preloaded from './bundles/preloaded';
import { localeLoaders } from './bundles/loaders';

export type Locale = 'en' | 'zh-TW';

/**
 * Only English is in the entry chunk: it is the fallback for every lookup.
 * Each other locale is one chunk of its own (`bundles/<code>.ts`), fetched by
 * `loadLocale` -- before the first render for the locale the page starts in
 * (main.tsx), and on demand when the user switches. That keeps ~330 kB of
 * Chinese tables off an English session's first load.
 */
const loaders: Record<Exclude<Locale, 'en'>, () => Promise<{ default: LocaleBundle }>> = localeLoaders;

const bundles: Partial<Record<Locale, LocaleBundle>> = { ...preloaded };

const pending: Partial<Record<Locale, Promise<void>>> = {};

function isLocale(value: string): value is Locale {
  // Own keys only: `'constructor' in loaders` is true.
  return value === 'en' || Object.prototype.hasOwnProperty.call(loaders, value);
}

/**
 * Bumped by every language selection and every change of the active locale,
 * however it happened: a `setLocale` whose tables arrive after a newer
 * selection (or a direct store write) is stale and does nothing. In memory,
 * not localStorage, which another window shares.
 */
let selection = 0;

/**
 * Make *locale*'s tables available. Resolves at once for English or a locale
 * already loaded; a failed fetch is forgotten so the next call asks again,
 * and the UI keeps reading English (every lookup falls back to it).
 */
export function loadLocale(locale: Locale): Promise<void> {
  if (locale === 'en' || bundles[locale]) return Promise.resolve();
  const loader = loaders[locale as Exclude<Locale, 'en'>];
  if (!loader) return Promise.resolve();
  pending[locale] ??= loader().then(
    (mod) => {
      bundles[locale] = mod.default;
      // This locale may already be active (written straight to the store, so
      // English showed meanwhile). New translator functions, not only a new
      // `loaded`: a component that selects `t` alone, or memoises on `te` or
      // `tn`, sees a changed value and renders the tables that just arrived.
      const state = useI18n.getState();
      useI18n.setState({
        loaded: { ...state.loaded, [locale]: true },
        ...(state.locale === locale ? translators() : {}),
      });
    },
    (error) => {
      delete pending[locale];
      throw error;
    },
  );
  return pending[locale]!;
}

/** Whether *locale*'s tables are in memory. */
export function isLocaleLoaded(locale: Locale): boolean {
  return locale === 'en' || bundles[locale] !== undefined;
}

// All supported locales — add new ones here
export const SUPPORTED_LOCALES: { code: Locale; label: string; nativeName: string }[] = [
  { code: 'en', label: 'EN', nativeName: 'English' },
  { code: 'zh-TW', label: '中', nativeName: '繁體中文' },
];

const STORAGE_KEY = 'codefyui-locale';

function getInitialLocale(): Locale {
  const stored = localStorage.getItem(STORAGE_KEY);
  if (stored && isLocale(stored)) return stored;
  const browserLang = navigator.language;
  if (browserLang.startsWith('zh')) return 'zh-TW';
  return 'en';
}

interface I18nState {
  locale: Locale;
  /** Locales whose tables have arrived since load; changes re-render readers. */
  loaded: Partial<Record<Locale, true>>;
  setLocale: (locale: Locale) => void;
  t: (key: TranslationKey, vars?: Record<string, string | number>) => string;
  /** Translate node field. Falls back to `fallback` (the English backend text) if no translation exists. */
  tn: (
    nodeName: string,
    field:
      | 'description'
      | 'details'
      | `param.${string}`
      | `input.${string}`
      | `output.${string}`,
    fallback: string,
  ) => string;
  /**
   * Translate an example's description, keyed by the `path` from
   * `/api/examples/list`. Falls back to `fallback` (the English text the
   * backend read out of `graph.json`), so an example added since this build
   * -- or one a third-party plugin ships -- still reads, in English.
   */
  te: (examplePath: string, fallback: string) => string;
  /** An example's display title in the active locale, or `undefined` when the
   * locale is English or has none. The English name stays the handle. */
  teTitle: (examplePath: string) => string | undefined;
  /**
   * Translate a preset's description, keyed by its `preset_name`. Falls back
   * to `fallback` (the backend's English text), so a preset a user saved or a
   * plugin ships still reads.
   */
  tp: (presetName: string, fallback: string) => string;
  /** A preset's display name in the active locale, or `undefined`. */
  tpName: (presetName: string) => string | undefined;
}

type Translators = Pick<I18nState, 't' | 'tn' | 'te' | 'teTitle' | 'tp' | 'tpName'>;

/** Set by the store below: fresh translator functions bound to it. */
let translators: () => Translators;

export const useI18n = create<I18nState>((set, get) => {
  translators = () => makeTranslators(get);
  return {
    locale: getInitialLocale(),
    loaded: {},

    setLocale: (locale: Locale) => {
      const mine = ++selection;
      // Saved first, and a refusal throws before anything changes (a
      // workspace import relies on that: a choice it cannot save it does not
      // apply).
      const saved = localStorage.getItem(STORAGE_KEY);
      localStorage.setItem(STORAGE_KEY, locale);
      // Switch once the tables are here, so the UI goes straight from one
      // language to the other instead of through English. Already loaded (the
      // usual case after the first switch, and always under test): at once.
      if (isLocaleLoaded(locale)) {
        set({ locale });
        return;
      }
      loadLocale(locale).then(
        () => {
          // A newer selection, or a direct store write, came in meanwhile.
          if (mine === selection) set({ locale });
        },
        (error) => {
          console.warn(`[CodefyUI] Could not load the ${locale} translations`, error);
          // The UI stays where it was; so does the saved choice.
          if (mine === selection) {
            try {
              if (saved === null) localStorage.removeItem(STORAGE_KEY);
              else localStorage.setItem(STORAGE_KEY, saved);
            } catch {
              // Storage gone since: nothing more to undo.
            }
          }
        },
      );
    },

    ...makeTranslators(get),
  };
});

function makeTranslators(get: () => I18nState): Translators {
  return {
  t: (key: TranslationKey, vars?: Record<string, string | number>) => {
    const { locale } = get();
    let text = bundles[locale]?.messages?.[key] ?? en[key] ?? key;
    if (vars) {
      // One pass over every `{name}` in the message, so a placeholder the
      // sentence uses twice is filled both times, and a value that itself
      // contains `{other}` is never read as a placeholder. A FUNCTION
      // replacement, so the value goes in verbatim: passed as a string it is
      // a replacement PATTERN, where `$&`, `` $` ``, `$'` and `$$` are
      // substitutions -- and values are arbitrary data now that a graph's
      // parameters reach `git.gdiff.param`.
      text = text.replace(/\{(\w+)\}/g, (match, name: string) =>
        Object.prototype.hasOwnProperty.call(vars, name) ? String(vars[name]) : match,
      );
    }
    return text;
  },

  tn: (nodeName: string, field: string, fallback: string) => {
    const { locale } = get();
    if (locale === 'en') return fallback;

    const nodeT = bundles[locale]?.nodes?.[nodeName];
    if (!nodeT) return fallback;

    if (field === 'description' || field === 'details') {
      return nodeT[field] ?? fallback;
    }

    // field = "param.xxx", "input.xxx" or "output.xxx"
    const dot = field.indexOf('.');
    const name = field.slice(dot + 1);
    const section = { param: nodeT.params, input: nodeT.inputs, output: nodeT.outputs }[
      field.slice(0, dot) as 'param' | 'input' | 'output'
    ];
    return section?.[name] ?? fallback;
  },

  te: (examplePath: string, fallback: string) => {
    const { locale } = get();
    if (locale === 'en') return fallback;
    return bundles[locale]?.examples?.[examplePath]?.description ?? fallback;
  },

  teTitle: (examplePath: string) => {
    const { locale } = get();
    if (locale === 'en') return undefined;
    return bundles[locale]?.examples?.[examplePath]?.title || undefined;
  },

  tpName: (presetName: string) => {
    const { locale } = get();
    if (locale === 'en') return undefined;
    return bundles[locale]?.presets?.[presetName]?.name || undefined;
  },

  tp: (presetName: string, fallback: string) => {
    const { locale } = get();
    if (locale === 'en') return fallback;
    return bundles[locale]?.presets?.[presetName]?.description ?? fallback;
  },
  };
}

// The page's language is the UI's (#504). A screen reader picks its voice from
// `<html lang>`, so a page that always said "en" had the Chinese UI read out
// with English pronunciation (WCAG 3.1.1); Chrome also picks its CJK fallback
// font from it. Set here rather than where a locale is chosen, so the first
// load, the language menu, a workspace import and a direct `setState` are all
// covered. The locale code is used as is: `zh-TW` is valid BCP 47 and the
// language-plus-region form screen readers pick a voice by.
document.documentElement.lang = useI18n.getState().locale;
useI18n.subscribe((state, prev) => {
  if (state.locale !== prev.locale) {
    // Any change of the active locale outdates a selection still loading.
    selection += 1;
    document.documentElement.lang = state.locale;
    // A locale written straight to the store (a workspace import) rather
    // than through setLocale: fetch its tables; English shows until then.
    // If they cannot load, go back to the language that was showing, so the
    // page does not declare a language its text is not in.
    if (!isLocaleLoaded(state.locale)) {
      const wanted = state.locale;
      const back = prev.locale;
      loadLocale(wanted).catch((error) => {
        console.warn(`[CodefyUI] Could not load the ${wanted} translations`, error);
        if (useI18n.getState().locale === wanted) useI18n.setState({ locale: back });
      });
    }
  }
});

export type { TranslationKey };
