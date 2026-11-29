import { useI18n } from '../../i18n';
import { useErrorHintStore } from '../../store/errorHintStore';
import { hintText } from '../../utils/errorHints';

/**
 * The tooltip for a node card's error footer: the raw error, then the
 * plain-language hint when the server sent one this client knows. One
 * selector per card, on a store that changes only when a node fails.
 */
export function useErrorHintTitle(nodeId: string, error: string | undefined): string | undefined {
  const hint = useErrorHintStore((s) => s.byNode[nodeId]);
  const t = useI18n((s) => s.t);
  useI18n((s) => s.locale);
  if (!error) return error;
  const text = hintText(t, hint);
  if (!text) return error;
  return `${error}\n\n${t('errorHint.meaningLabel')}: ${text.meaning}\n${t('errorHint.tryLabel')}: ${text.tryText}`;
}
