import { describe, it, expect, beforeEach } from 'vitest';
import { act, render, screen, renderHook } from '@testing-library/react';
import { useI18n } from '../../i18n';
import { useErrorHintStore } from '../../store/errorHintStore';
import { useTabStore } from '../../store/tabStore';
import { HINT_SPECS, hintText, isKnownHint, parseErrorHint, renderableHint } from '../../utils/errorHints';
import en from '../../i18n/locales/en';
import zhTW from '../../i18n/locales/zh-TW';
import { ErrorHint } from './ErrorHint';
import { useErrorHintTitle } from './useErrorHintTitle';

const t = (k: any, vars?: any) => useI18n.getState().t(k, vars);

beforeEach(() => {
  useI18n.setState({ locale: 'en' });
  useErrorHintStore.setState({ byNode: {} });
});

describe('ErrorHint', () => {
  it('explains a known hint with its numbers filled in', () => {
    render(<ErrorHint hint={{ id: 'linear_in_features', values: { got: 3136, expected: 1024, param: 'in_features' } }} />);
    expect(screen.getByText(t('errorHint.meaningLabel'))).toBeInTheDocument();
    expect(screen.getByText(t('errorHint.tryLabel'))).toBeInTheDocument();
    const box = screen.getByTestId('error-hint');
    expect(box.textContent).toContain('3136');
    expect(box.textContent).toContain('1024');
    expect(box.textContent).not.toMatch(/\{\w+\}/);
  });

  it('renders nothing without a hint', () => {
    const { container } = render(<ErrorHint hint={undefined} />);
    expect(container).toBeEmptyDOMElement();
  });

  it('renders nothing for an id this client does not know', () => {
    const { container } = render(<ErrorHint hint={{ id: 'from_a_newer_server', values: { x: 1 } }} />);
    expect(container).toBeEmptyDOMElement();
  });

  it('is translated', () => {
    useI18n.setState({ locale: 'zh-TW' });
    render(<ErrorHint hint={{ id: 'labels_not_long', values: { expected: 'Long', found: 'Float' } }} />);
    expect(screen.getByText('這代表什麼')).toBeInTheDocument();
  });
});

describe('hintText', () => {
  it('falls back to the short sentence when an optional number is missing', () => {
    const full = hintText(t, { id: 'target_out_of_range', values: { target: 12, classes: 10 } });
    expect(full?.meaning).toContain('0 to 9');
    const short = hintText(t, { id: 'target_out_of_range', values: { target: 12 } });
    expect(short?.meaning).toBe(t('errorHint.target_out_of_range.meaningShort', { target: 12 }));
  });

  it('shows nothing rather than a sentence with a hole in it', () => {
    expect(hintText(t, { id: 'linear_in_features', values: { got: 3136 } })).toBeNull();
  });

  it('a class count sent as a string has no max: the short sentence, not "0 to {max}" (review 4)', () => {
    const got = hintText(t, { id: 'target_out_of_range', values: { target: 12, classes: '10' } });
    expect(got?.meaning).toBe(t('errorHint.target_out_of_range.meaningShort', { target: 12 }));
    expect(got?.meaning).not.toMatch(/\{\w+\}/);
  });

  it('the short sentence too needs its values: nothing at all rather than "{target}"', () => {
    expect(hintText(t, { id: 'target_out_of_range', values: {} })).toBeNull();
  });

  it('every sentence uses only values its spec requires, in both languages', () => {
    const tables = { en, zhTW } as Record<string, Record<string, string>>;
    const holes = (text: string) => [...text.matchAll(/\{(\w+)\}/g)].map((m) => m[1]);
    for (const [name, table] of Object.entries(tables)) {
      for (const [id, spec] of Object.entries(HINT_SPECS)) {
        const needs = new Set(spec.needs ?? []);
        for (const key of [spec.meaning, spec.try]) {
          for (const h of holes(table[key] ?? '')) expect(needs.has(h), `${name} ${key} {${h}}`).toBe(true);
        }
        if (spec.meaningShort) {
          const short = new Set(spec.shortNeeds ?? []);
          for (const key of [spec.meaningShort, spec.try]) {
            for (const h of holes(table[key] ?? '')) expect(short.has(h), `${name} ${key} {${h}} (short) ${id}`).toBe(true);
          }
        }
      }
    }
  });

  it('a known id that cannot be explained is not renderable, so the old error mapping stays (review 4)', () => {
    expect(isKnownHint({ id: 'linear_in_features', values: { got: 3136 } })).toBe(true);
    expect(renderableHint({ id: 'linear_in_features', values: { got: 3136 } })).toBeUndefined();
    const full = { id: 'linear_in_features', values: { got: 3136, expected: 1024 } };
    expect(renderableHint(full)).toBe(full);
    expect(renderableHint({ id: 'nope', values: {} })).toBeUndefined();
  });

  it('parses only well-formed payloads', () => {
    expect(parseErrorHint(undefined)).toBeUndefined();
    expect(parseErrorHint({ values: {} })).toBeUndefined();
    expect(parseErrorHint({ id: 'size_mismatch', values: { a: 3, b: { x: 1 }, dim: 1 } }))
      .toEqual({ id: 'size_mismatch', values: { a: 3, dim: 1 } });
    expect(isKnownHint(parseErrorHint({ id: 'nope' }))).toBe(false);
  });
});

describe('useErrorHintTitle', () => {
  it('one tab\'s hint does not explain the same node id in another tab (review 4)', () => {
    useTabStore.setState({ activeTabId: 'tab-b' });
    const { result } = renderHook(() => useErrorHintTitle('n1', 'raw message'));
    act(() => useErrorHintStore.getState().setNodeHint('tab-a', 'n1', { id: 'loss_not_finite', values: {} }));
    expect(result.current).toBe('raw message');
    act(() => useTabStore.setState({ activeTabId: 'tab-a' }));
    expect(result.current).toContain(t('errorHint.loss_not_finite.try'));
  });

  it('is the raw error alone without a hint, and raw plus hint with one', () => {
    const { result } = renderHook(() => useErrorHintTitle('n1', 'raw message'));
    expect(result.current).toBe('raw message');
    // No rerender(): the hook's own store subscription has to update it.
    act(() => useErrorHintStore.getState().setNodeHint(useTabStore.getState().activeTabId, 'n1', { id: 'loss_not_finite', values: {} }));
    expect(result.current?.startsWith('raw message\n\n')).toBe(true);
    expect(result.current).toContain(t('errorHint.loss_not_finite.try'));
    act(() => useErrorHintStore.getState().setNodeHint(useTabStore.getState().activeTabId, 'n1', undefined));
    expect(result.current).toBe('raw message');
  });
});
