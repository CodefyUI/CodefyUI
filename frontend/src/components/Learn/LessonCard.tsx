import { useState } from 'react';
import { useI18n } from '../../i18n';
import type { Lesson, LearningPath } from '../../api/rest';
import { lt, useLearnStore } from './learnStore';
import { openLesson } from './openLesson';
import styles from './Learn.module.css';

/** The label for one `requires` entry, or null for one this build does not know. */
export function requirementLabel(
  req: string,
  t: ReturnType<typeof useI18n.getState>['t'],
): string {
  if (req === 'download') return t('learn.requires.download');
  if (req === 'gpu') return t('learn.requires.gpu');
  if (req.startsWith('plugin:')) return t('learn.requires.plugin', { plugin: req.slice(7) });
  return req;
}

interface LessonCardProps {
  path: LearningPath;
  lesson: Lesson;
  index: number;
  /**
   * `sidebar`: beside the canvas, in the Templates tab, for the lesson this tab
   * was opened for. `preview`: inside the gallery's Learn view, before opening.
   */
  variant: 'sidebar' | 'preview';
  /** Sidebar only: stop showing the card for this tab. */
  onClose?: () => void;
}

/**
 * One lesson: what you will learn, try-this experiments to tick off, self-check
 * questions with the answer behind a button, mark-as-done and next lesson.
 */
export function LessonCard({ path, lesson, index, variant, onClose }: LessonCardProps) {
  const { t, locale } = useI18n();
  const done = useLearnStore((s) => s.done.includes(lesson.id));
  // "Path complete" only when every lesson of the path is done, not just this last one.
  const pathComplete = useLearnStore((s) => path.lessons.every((l) => s.done.includes(l.id)));
  const tried = useLearnStore((s) => s.tried[lesson.id]);
  const storageAvailable = useLearnStore((s) => s.storageAvailable);
  const setDone = useLearnStore((s) => s.setDone);
  const toggleTried = useLearnStore((s) => s.toggleTried);
  const [revealed, setRevealed] = useState<number[]>([]);
  const [busy, setBusy] = useState(false);
  const next = path.lessons[index + 1] ?? null;
  const headingId = `lesson-${variant}-${lesson.id}`;

  const open = async (target: Lesson) => {
    if (busy) return;
    setBusy(true);
    try {
      await openLesson(target.id, target.example);
    } finally {
      setBusy(false);
    }
  };

  return (
    <section
      className={`${styles.lessonCard} ${variant === 'sidebar' ? styles.lessonCardSidebar : ''}`}
      aria-labelledby={headingId}
      data-testid={`lesson-card-${variant}`}
    >
      <div className={styles.lessonHead}>
        <div className={styles.lessonKicker}>
          {lt(path.title, locale)} · {t('learn.lessonOf', { n: index + 1, total: path.lessons.length })}
        </div>
        {variant === 'sidebar' && onClose && (
          <button
            type="button"
            className={styles.iconBtn}
            onClick={onClose}
            aria-label={t('learn.close')}
            title={t('learn.close')}
          >
            &#215;
          </button>
        )}
      </div>
      <h3 id={headingId} className={styles.lessonTitle}>
        {lt(lesson.title, locale)}
        {done && <span className={styles.doneBadge}>{t('learn.done')}</span>}
      </h3>
      {lesson.requires.length > 0 && (
        <div className={styles.requires}>
          {lesson.requires.map((req) => (
            <span key={req} className={styles.requireChip}>{requirementLabel(req, t)}</span>
          ))}
        </div>
      )}

      <h4 className={styles.lessonSection}>{t('learn.objectives')}</h4>
      <ul className={styles.objectives}>
        {lesson.objectives.map((o, i) => (
          <li key={i}>{lt(o, locale)}</li>
        ))}
      </ul>

      <h4 className={styles.lessonSection}>{t('learn.try')}</h4>
      <ul className={styles.tryList}>
        {lesson.try.map((item, i) => {
          const id = `${headingId}-try-${i}`;
          return (
            <li key={i} className={styles.tryItem}>
              <input
                id={id}
                type="checkbox"
                className={styles.tryBox}
                checked={tried?.includes(i) ?? false}
                onChange={() => toggleTried(lesson.id, i)}
              />
              <label htmlFor={id}>{lt(item, locale)}</label>
            </li>
          );
        })}
      </ul>

      <h4 className={styles.lessonSection}>{t('learn.check')}</h4>
      <ol className={styles.checkList}>
        {lesson.check.map((c, i) => {
          const shown = revealed.includes(i);
          const answerId = `${headingId}-answer-${i}`;
          return (
            <li key={i} className={styles.checkItem}>
              <div className={styles.question}>{lt(c.q, locale)}</div>
              <button
                type="button"
                className={styles.revealBtn}
                aria-expanded={shown}
                aria-controls={answerId}
                onClick={() =>
                  setRevealed((r) => (r.includes(i) ? r.filter((x) => x !== i) : [...r, i]))
                }
              >
                {shown ? t('learn.hide') : t('learn.reveal')}
              </button>
              <div id={answerId} className={styles.answer} hidden={!shown}>
                {lt(c.a, locale)}
              </div>
            </li>
          );
        })}
      </ol>

      {!storageAvailable && <p className={styles.storageNote}>{t('learn.storageOff')}</p>}

      <div className={styles.lessonActions}>
        {variant === 'preview' && (
          <button
            type="button"
            className={styles.primaryBtn}
            disabled={busy}
            onClick={() => void open(lesson)}
          >
            {t('learn.openLesson')}
          </button>
        )}
        <button
          type="button"
          className={`${styles.secondaryBtn} ${done ? styles.secondaryBtnOn : ''}`}
          aria-pressed={done}
          onClick={() => setDone(lesson.id, !done)}
        >
          {done ? t('learn.done') : t('learn.markDone')}
        </button>
        {variant === 'sidebar' && next && (
          <button
            type="button"
            className={styles.primaryBtn}
            disabled={busy}
            onClick={() => void open(next)}
            title={lt(next.title, locale)}
          >
            {t('learn.next')}
          </button>
        )}
        {variant === 'sidebar' && !next && pathComplete && (
          <span className={styles.pathDone}>{t('learn.pathDone')}</span>
        )}
      </div>
    </section>
  );
}
