import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, act, cleanup } from '@testing-library/react';
import { useMemo } from 'react';
import zhTW from './bundles/zh-TW';
import type { LocaleBundle } from './bundles/types';

/**
 * The production lazy path of the locale loader (review 4). Every other test
 * runs with all locales preloaded (vitest.config.ts aliases `preloaded`), so
 * here `preloaded` is empty and the chunk import is a promise each case
 * resolves or rejects by hand. Each case imports a fresh copy of the store.
 */

vi.mock('./bundles/preloaded', () => ({ default: {} }));

interface Deferred {
  resolve: (b: { default: LocaleBundle }) => void;
  reject: (e: unknown) => void;
}
const calls: Deferred[] = [];
vi.mock('./bundles/loaders', () => ({
  localeLoaders: {
    'zh-TW': () =>
      new Promise<{ default: LocaleBundle }>((resolve, reject) => {
        calls.push({ resolve, reject });
      }),
  },
}));

const ZH = zhTW.messages['results.empty' as keyof typeof zhTW.messages] as string;

async function fresh() {
  vi.resetModules();
  return import('./index');
}

/** Let promise callbacks run. */
const flush = () => act(async () => {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
});

beforeEach(() => {
  calls.length = 0;
  localStorage.clear();
  document.documentElement.lang = 'en';
  vi.spyOn(console, 'warn').mockImplementation(() => {});
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  localStorage.clear();
});

describe('locale loader, lazy path', () => {
  it('is really lazy here: Chinese is not there until the chunk resolves', async () => {
    const { useI18n, isLocaleLoaded } = await fresh();
    expect(isLocaleLoaded('zh-TW')).toBe(false);
    useI18n.getState().setLocale('zh-TW');
    expect(useI18n.getState().locale).toBe('en');
    expect(calls).toHaveLength(1);
    calls[0].resolve({ default: zhTW });
    await flush();
    expect(useI18n.getState().locale).toBe('zh-TW');
    expect(useI18n.getState().t('results.empty')).toBe(ZH);
    expect(localStorage.getItem('codefyui-locale')).toBe('zh-TW');
  });

  it('a later choice of English wins over an earlier Chinese load that ends after it', async () => {
    const { useI18n } = await fresh();
    useI18n.getState().setLocale('zh-TW');
    useI18n.getState().setLocale('en');
    calls[0].resolve({ default: zhTW });
    await flush();
    expect(useI18n.getState().locale).toBe('en');
    expect(document.documentElement.lang).toBe('en');
    expect(localStorage.getItem('codefyui-locale')).toBe('en');
  });

  it('a direct store write back to English cancels a pending Chinese selection', async () => {
    const { useI18n } = await fresh();
    useI18n.getState().setLocale('zh-TW');
    // A workspace import, or anything else that writes the store directly.
    useI18n.setState({ locale: 'zh-TW' });
    useI18n.setState({ locale: 'en' });
    calls[0].resolve({ default: zhTW });
    await flush();
    expect(useI18n.getState().locale).toBe('en');
  });

  it('another window changing the saved locale does not cancel this one', async () => {
    const { useI18n } = await fresh();
    useI18n.getState().setLocale('zh-TW');
    localStorage.setItem('codefyui-locale', 'en');
    calls[0].resolve({ default: zhTW });
    await flush();
    expect(useI18n.getState().locale).toBe('zh-TW');
  });

  it('a chunk that fails leaves the UI, the saved choice and <html lang> as they were; a retry can succeed', async () => {
    localStorage.setItem('codefyui-locale', 'en');
    const { useI18n } = await fresh();
    useI18n.getState().setLocale('zh-TW');
    calls[0].reject(new Error('chunk failed'));
    await flush();
    expect(useI18n.getState().locale).toBe('en');
    expect(localStorage.getItem('codefyui-locale')).toBe('en');
    expect(document.documentElement.lang).toBe('en');
    useI18n.getState().setLocale('zh-TW');
    expect(calls).toHaveLength(2);
    calls[1].resolve({ default: zhTW });
    await flush();
    expect(useI18n.getState().locale).toBe('zh-TW');
  });

  it('a locale written straight to the store loads its tables, and a failure goes back', async () => {
    const { useI18n } = await fresh();
    useI18n.setState({ locale: 'zh-TW' });
    expect(calls).toHaveLength(1);
    calls[0].reject(new Error('chunk failed'));
    await flush();
    expect(useI18n.getState().locale).toBe('en');
    expect(document.documentElement.lang).toBe('en');
  });

  it('components that select only `t`, or memoise on `te`, re-render when the tables arrive', async () => {
    const { useI18n } = await fresh();
    function OnlyT() {
      const t = useI18n((s) => s.t);
      return <span data-testid="t">{t('results.empty')}</span>;
    }
    function Memo() {
      const te = useI18n((s) => s.te);
      const tn = useI18n((s) => s.tn);
      const v = useMemo(() => `${te('x', 'en')}|${tn('Conv2d', 'description', 'en')}`, [te, tn]);
      return <span data-testid="m">{v}</span>;
    }
    const { getByTestId } = render(
      <>
        <OnlyT />
        <Memo />
      </>,
    );
    const english = getByTestId('t').textContent;
    act(() => useI18n.setState({ locale: 'zh-TW' }));
    // English while the chunk loads.
    expect(getByTestId('t').textContent).toBe(english);
    calls[0].resolve({ default: zhTW });
    await flush();
    expect(getByTestId('t').textContent).toBe(ZH);
    expect(getByTestId('m').textContent).not.toBe('en|en');
  });

  it('a saved locale named after an Object.prototype key is not a locale', async () => {
    localStorage.setItem('codefyui-locale', 'constructor');
    const { useI18n } = await fresh();
    expect(useI18n.getState().locale).not.toBe('constructor');
    expect(() => useI18n.getState().t('results.empty')).not.toThrow();
  });
});
