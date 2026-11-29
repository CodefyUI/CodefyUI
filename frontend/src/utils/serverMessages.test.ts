import { beforeEach, describe, expect, it } from 'vitest';
import { useI18n } from '../i18n';
import en from '../i18n/locales/en';
import zhTW from '../i18n/locales/zh-TW';
import { serverDetail, serverMessageText } from './serverMessages';

beforeEach(() => {
  useI18n.setState({ locale: 'en' });
});

const CODES: [string, Record<string, unknown>, string][] = [
  ['graph_not_found', { name: 'alpha' }, 'serverMessage.graphNotFound'],
  ['graph_name_empty', {}, 'serverMessage.graphNameEmpty'],
  ['graph_name_too_long', { limit: 200, length: 300 }, 'serverMessage.graphNameTooLong'],
  ['graph_name_reserved', { name: 'x.graph' }, 'serverMessage.graphNameReserved'],
  ['graph_name_taken', { name: 'two' }, 'serverMessage.graphNameTaken'],
  ['graph_newer_version', { name: 'demo', version: '3' }, 'serverMessage.graphNewerVersion'],
  ['example_not_found', { path: 'CNN/MNIST' }, 'serverMessage.exampleNotFound'],
  ['example_unreadable', { path: 'CNN/MNIST' }, 'serverMessage.exampleUnreadable'],
  ['example_plugin_missing', { plugin: 'vision' }, 'serverMessage.examplePluginMissing'],
];

describe('serverMessageText', () => {
  it.each(CODES)('words %s in both languages with its values', (code, params, key) => {
    const enText = (en as Record<string, string>)[key];
    const zhText = (zhTW as Record<string, string>)[key];
    expect(enText).toBeTruthy();
    expect(zhText).toBeTruthy();
    expect(zhText).not.toBe(enText);
    for (const locale of ['en', 'zh-TW'] as const) {
      useI18n.setState({ locale });
      const worded = serverMessageText({ detail: 'English', code, params })!;
      expect(worded).not.toMatch(/\{\w+\}/);
      for (const name of ['name', 'limit', 'length', 'path', 'plugin']) {
        if (name in params) expect(worded).toContain(String(params[name]));
      }
    }
  });

  it('words a run refusal a REST submit carries', () => {
    useI18n.setState({ locale: 'zh-TW' });
    const worded = serverMessageText({ detail: 'x', code: 'run_limit_reached', params: { running: 2, limit: 2 } });
    expect(worded).toBe(useI18n.getState().t('execution.refusal.runLimitReached', { running: 2, limit: 2 }));
  });

  it('gives null for no code, an unknown code, or a missing value', () => {
    expect(serverMessageText({ detail: 'x' })).toBeNull();
    expect(serverMessageText(null)).toBeNull();
    expect(serverMessageText({ detail: 'x', code: 'from_a_newer_server', params: {} })).toBeNull();
    expect(serverMessageText({ detail: 'x', code: 'graph_not_found', params: {} })).toBeNull();
  });
});

describe('serverDetail', () => {
  it('falls back to the server sentence, then to the caller text', () => {
    expect(serverDetail({ detail: 'Graph is odd', code: 'unknown_code', params: {} }, 'fallback')).toBe('Graph is odd');
    expect(serverDetail({ detail: { error: 'graph_exists' } }, 'fallback')).toBe('fallback');
    expect(serverDetail(null, 'fallback')).toBe('fallback');
  });
});
