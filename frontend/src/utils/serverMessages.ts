/**
 * A coded HTTP refusal in the active language (round 7).
 *
 * The server answers some refusals with `{detail, code, params}`
 * (`backend/app/core/coded_http.py`): `detail` is its English sentence,
 * which every reader that knows no code shows as before, and `code` /
 * `params` name the refusal and its values. This words a code this build
 * knows; anything else gives null, and `serverDetail` then falls back to
 * the server's `detail`, then to the caller's own text.
 */
import { useI18n, type TranslationKey } from '../i18n';
import { runRefusalText } from './runReasons';

type Translate = (key: TranslationKey, vars?: Record<string, string | number>) => string;

/** Each code, the key that words it and the params its sentence needs. */
const CODES = new Map<string, [TranslationKey, readonly string[]]>([
  ['graph_not_found', ['serverMessage.graphNotFound', ['name']]],
  ['graph_name_empty', ['serverMessage.graphNameEmpty', []]],
  ['graph_name_too_long', ['serverMessage.graphNameTooLong', ['limit', 'length']]],
  ['graph_name_reserved', ['serverMessage.graphNameReserved', ['name']]],
  ['graph_name_taken', ['serverMessage.graphNameTaken', ['name']]],
  ['graph_newer_version', ['serverMessage.graphNewerVersion', ['name']]],
  ['example_not_found', ['serverMessage.exampleNotFound', ['path']]],
  ['example_unreadable', ['serverMessage.exampleUnreadable', ['path']]],
  ['example_plugin_missing', ['serverMessage.examplePluginMissing', ['plugin']]],
]);

function record(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null;
}

/** The refusal in *body* worded in the active language, or null. */
export function serverMessageText(body: unknown, t: Translate = useI18n.getState().t): string | null {
  const value = record(body);
  const code = value && typeof value.code === 'string' ? value.code : null;
  const params = value && record(value.params);
  if (!code || !params) return null;
  // The run refusals a REST submit shares with the canvas socket.
  const run = runRefusalText({ code, params }, t);
  if (run) return run;
  const entry = CODES.get(code);
  if (!entry) return null;
  const [key, needs] = entry;
  const vars: Record<string, string | number> = {};
  for (const name of needs) {
    const param = params[name];
    if (typeof param === 'string' && param !== '') vars[name] = param;
    else if (typeof param === 'number' && Number.isFinite(param)) vars[name] = param;
    else return null;
  }
  return t(key, vars);
}

/**
 * What to show for a refused request: the coded sentence, else the server's
 * `detail` when it is a string, else *fallback*.
 */
export function serverDetail(body: unknown, fallback: string): string {
  const worded = serverMessageText(body);
  if (worded) return worded;
  const detail = record(body)?.detail;
  return typeof detail === 'string' ? detail : fallback;
}
