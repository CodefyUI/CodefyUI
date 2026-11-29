import { useI18n } from '../../i18n';
import { hintText, type ErrorHint as Hint } from '../../utils/errorHints';
import styles from './ErrorHint.module.css';

/**
 * "What this means" and "What to try" under a raw error. Renders nothing for
 * a missing hint or one this client does not know -- the raw error, shown
 * by the caller, is then the whole story.
 */
export function ErrorHint({ hint, compact = false }: { hint?: Hint | null; compact?: boolean }) {
  const t = useI18n((s) => s.t);
  // Subscribe to the locale so a language switch re-renders the sentences.
  useI18n((s) => s.locale);
  const text = hintText(t, hint);
  if (!text) return null;
  return (
    <div className={`${styles.hint} ${compact ? styles.compact : ''}`} data-testid="error-hint">
      <div>
        <span className={styles.label}>{t('errorHint.meaningLabel')}</span>{' '}
        <span>{text.meaning}</span>
      </div>
      <div>
        <span className={styles.label}>{t('errorHint.tryLabel')}</span>{' '}
        <span>{text.tryText}</span>
      </div>
    </div>
  );
}
