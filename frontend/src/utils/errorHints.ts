/**
 * Plain-language hints under a failed node's raw error.
 *
 * The backend (`core/error_hints.py`) classifies a node failure and sends
 * `hint: { id, values }` on the node's error payload: a stable id and a few
 * numbers pulled out of the PyTorch message. The wording lives here, in the
 * locale files, so it is translated and can change without a server release.
 *
 * Never guesses: an id this client does not know (a newer server's) yields
 * nothing, and so does a payload without a hint. The raw error is always
 * shown as well; a hint only adds to it.
 */
import type { TranslationKey } from '../i18n/locales/en';

export interface ErrorHint {
  id: string;
  values: Record<string, string | number>;
}

type T = (key: TranslationKey, vars?: Record<string, string | number>) => string;

interface HintCopy {
  meaning: TranslationKey;
  try: TranslationKey;
  /**
   * Values the `meaning` and `try` sentences cannot do without, a derived
   * `max` included (it exists only when `classes` / `vocab` is a number)...
   */
  needs?: string[];
  /** ...and the sentence used when one of them is missing... */
  meaningShort?: TranslationKey;
  /** ...with the values IT cannot do without (the `try` sentence's too). */
  shortNeeds?: string[];
}

const copy = (id: string, extra: Partial<HintCopy> = {}): HintCopy => ({
  meaning: `errorHint.${id}.meaning` as TranslationKey,
  try: `errorHint.${id}.try` as TranslationKey,
  ...extra,
});

/** Every id this client can explain. Mirrors `HINT_IDS` in error_hints.py. */
const HINTS: Readonly<Record<string, HintCopy>> = {
  linear_in_features: copy('linear_in_features', { needs: ['got', 'expected'] }),
  linear_needs_flatten: copy('linear_needs_flatten', { needs: ['shape', 'got', 'expected'] }),
  matmul_shape: copy('matmul_shape', { needs: ['a', 'b', 'got', 'expected'] }),
  conv_channels: copy('conv_channels', { needs: ['expected', 'got'] }),
  norm_features: copy('norm_features', { needs: ['expected', 'got'] }),
  wrong_ndim: copy('wrong_ndim', { needs: ['op', 'expected', 'shape', 'got_ndim'] }),
  size_mismatch: copy('size_mismatch', { needs: ['a', 'b', 'dim'] }),
  concat_size_mismatch: copy('concat_size_mismatch', { needs: ['dim', 'expected', 'got'] }),
  batch_size_mismatch: copy('batch_size_mismatch', { needs: ['input', 'target'] }),
  reshape_invalid: copy('reshape_invalid', { needs: ['shape', 'size'] }),
  labels_not_long: copy('labels_not_long', { needs: ['expected', 'found'] }),
  labels_extra_dim: copy('labels_extra_dim'),
  dtype_mismatch: copy('dtype_mismatch', { needs: ['a', 'b'] }),
  embedding_index_dtype: copy('embedding_index_dtype', { needs: ['found'] }),
  target_out_of_range: copy('target_out_of_range', {
    needs: ['target', 'classes', 'max'],
    meaningShort: 'errorHint.target_out_of_range.meaningShort',
    shortNeeds: ['target'],
  }),
  embedding_out_of_range: copy('embedding_out_of_range', {
    needs: ['vocab', 'max'],
    meaningShort: 'errorHint.embedding_out_of_range.meaningShort',
  }),
  device_mismatch: copy('device_mismatch', { needs: ['a', 'b'] }),
  out_of_memory: copy('out_of_memory'),
  loss_not_finite: copy('loss_not_finite'),
  input_not_connected: copy('input_not_connected', { needs: ['port'] }),
  file_not_found: copy('file_not_found', { needs: ['path'] }),
  missing_package: copy('missing_package', { needs: ['package'] }),
  missing_pack: copy('missing_pack', { needs: ['pack'] }),
  script_policy: copy('script_policy'),
};

/** The hint on a raw payload, or undefined when it is absent or malformed. */
export function parseErrorHint(raw: unknown): ErrorHint | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const { id, values } = raw as { id?: unknown; values?: unknown };
  if (typeof id !== 'string' || !id) return undefined;
  const clean: Record<string, string | number> = {};
  if (values && typeof values === 'object') {
    for (const [k, v] of Object.entries(values as Record<string, unknown>)) {
      if (typeof v === 'string' || (typeof v === 'number' && Number.isFinite(v))) clean[k] = v;
    }
  }
  return { id, values: clean };
}

/** The sentence keys and required values of every hint, for the contract test. */
export const HINT_SPECS: Readonly<Record<string, Readonly<HintCopy>>> = HINTS;

export function isKnownHint(hint: ErrorHint | undefined | null): hint is ErrorHint {
  return !!hint && Object.prototype.hasOwnProperty.call(HINTS, hint.id);
}

/**
 * The two sentences for *hint*, filled in, or null for an unknown id.
 *
 * A required value the server did not send makes the hint either fall back
 * to its short sentence or, when it has none, show nothing at all -- a
 * sentence with a literal `{got}` in it would teach the wrong thing.
 */
export function hintText(t: T, hint: ErrorHint | undefined | null): { meaning: string; tryText: string } | null {
  if (!isKnownHint(hint)) return null;
  const spec = HINTS[hint.id];
  const values: Record<string, string | number> = { ...hint.values };
  // The largest valid index, for the two "0 to {max}" sentences.
  const top = typeof values.classes === 'number' ? values.classes
    : typeof values.vocab === 'number' ? values.vocab : undefined;
  if (top !== undefined) values.max = top - 1;
  const has = (keys: string[] | undefined) => (keys ?? []).every((k) => values[k] !== undefined);
  let meaningKey: TranslationKey | undefined = spec.meaning;
  if (!has(spec.needs)) meaningKey = has(spec.shortNeeds) ? spec.meaningShort : undefined;
  if (!meaningKey) return null;
  return { meaning: t(meaningKey, values), tryText: t(spec.try, values) };
}

/**
 * *hint* when this client can draw an explanation for it, else undefined: a
 * known id whose required values are missing explains nothing, and the
 * caller keeps its older one-line error mapping for it.
 */
export function renderableHint(hint: ErrorHint | undefined | null): ErrorHint | undefined {
  return hintText((key) => key, hint) ? (hint as ErrorHint) : undefined;
}
