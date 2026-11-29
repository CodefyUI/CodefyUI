import { describe, it, expect, beforeEach } from 'vitest';
import { act, render, screen, renderHook } from '@testing-library/react';
import { useI18n } from '../../i18n';
import { useErrorHintStore } from '../../store/errorHintStore';
import { hintText, isKnownHint, parseErrorHint } from '../../utils/errorHints';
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

  it('parses only well-formed payloads', () => {
    expect(parseErrorHint(undefined)).toBeUndefined();
    expect(parseErrorHint({ values: {} })).toBeUndefined();
    expect(parseErrorHint({ id: 'size_mismatch', values: { a: 3, b: { x: 1 }, dim: 1 } }))
      .toEqual({ id: 'size_mismatch', values: { a: 3, dim: 1 } });
    expect(isKnownHint(parseErrorHint({ id: 'nope' }))).toBe(false);
  });
});

describe('useErrorHintTitle', () => {
  it('is the raw error alone without a hint, and raw plus hint with one', () => {
    const { result, rerender } = renderHook(() => useErrorHintTitle('n1', 'raw message'));
    expect(result.current).toBe('raw message');
    act(() => useErrorHintStore.getState().setNodeHint('n1', { id: 'loss_not_finite', values: {} }));
    rerender();
    expect(result.current?.startsWith('raw message\n\n')).toBe(true);
    expect(result.current).toContain(t('errorHint.loss_not_finite.try'));
    act(() => useErrorHintStore.getState().setNodeHint('n1', undefined));
    rerender();
    expect(result.current).toBe('raw message');
  });
});
