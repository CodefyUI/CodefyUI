import { useEffect } from 'react';
import { useI18n, type TranslationKey } from '../../i18n';
import type { LearningPath } from '../../api/rest';
import { LessonCard } from './LessonCard';
import { lt, pathProgress, useLearnStore } from './learnStore';
import styles from './Learn.module.css';

/** "3 of 6" with a thin bar; the bar is decoration, the text carries the number. */
export function PathProgress({ path }: { path: LearningPath }) {
  const { t } = useI18n();
  const done = useLearnStore((s) => pathProgress(path, s.done));
  const total = path.lessons.length;
  return (
    <span className={styles.progress} title={t('learn.progressLabel', { done, total })}>
      <span className={styles.progressBar} aria-hidden="true">
        <span className={styles.progressFill} style={{ width: `${total ? (done / total) * 100 : 0}%` }} />
      </span>
      <span>{t('learn.progress', { done, total })}</span>
    </span>
  );
}

/**
 * The Template Gallery's Learn view: paths on the left, the chosen path's
 * lessons in order in the middle, and the chosen lesson's card on the right
 * with "Open lesson in new tab".
 */
export function LearnBrowser() {
  const { t, locale, teTitle } = useI18n();
  const paths = useLearnStore((s) => s.paths);
  const loading = useLearnStore((s) => s.loading);
  const loaded = useLearnStore((s) => s.loaded);
  const error = useLearnStore((s) => s.error);
  const load = useLearnStore((s) => s.load);
  const done = useLearnStore((s) => s.done);
  const selectedPathId = useLearnStore((s) => s.selectedPathId);
  const selectedLessonId = useLearnStore((s) => s.selectedLessonId);
  const selectPath = useLearnStore((s) => s.selectPath);
  const selectLesson = useLearnStore((s) => s.selectLesson);

  useEffect(() => {
    void load();
  }, [load]);

  const path = paths.find((p) => p.id === selectedPathId) ?? paths[0] ?? null;
  // The first lesson not yet done is where a returning student picks up.
  const lessonIndex = path
    ? Math.max(
        0,
        path.lessons.findIndex((l) =>
          selectedLessonId ? l.id === selectedLessonId : !done.includes(l.id),
        ),
      )
    : -1;
  const lesson = path ? path.lessons[lessonIndex] ?? null : null;

  if (loading || (!loaded && !error)) {
    return <div className={styles.stateMessage}>{t('learn.loading')}</div>;
  }
  if (error) {
    return (
      <div className={styles.stateMessage}>
        <div className={styles.errorText}>{t('learn.loadFail', { error })}</div>
        <button type="button" className={styles.secondaryBtn} onClick={() => void load(true)}>
          {t('palette.retry')}
        </button>
      </div>
    );
  }
  if (paths.length === 0 || !path) {
    return <div className={styles.stateMessage}>{t('learn.empty')}</div>;
  }

  return (
    <div className={styles.learnBody}>
      <nav className={styles.column} aria-label={t('learn.paths')}>
        <h3 className={styles.columnTitle}>{t('learn.paths')}</h3>
        <ul className={styles.pathList}>
          {paths.map((p) => (
            <li key={p.id}>
              <button
                type="button"
                className={`${styles.pathBtn} ${p.id === path.id ? styles.pathBtnActive : ''}`}
                aria-current={p.id === path.id ? 'true' : undefined}
                onClick={() => selectPath(p.id)}
              >
                <span className={styles.pathRow}>
                  <span className={styles.pathName}>{lt(p.title, locale)}</span>
                  <span className={styles.pathLevel}>{t(`learn.level.${p.level}` as TranslationKey)}</span>
                </span>
                <span className={styles.pathSummary}>{lt(p.summary, locale)}</span>
                <PathProgress path={p} />
              </button>
            </li>
          ))}
        </ul>
      </nav>

      <section className={styles.column} aria-label={t('learn.lessonList')}>
        <h3 className={styles.columnTitle}>{lt(path.title, locale)}</h3>
        <ol className={styles.lessonList}>
          {path.lessons.map((l, i) => {
            const isDone = done.includes(l.id);
            return (
              <li key={l.id}>
                <button
                  type="button"
                  className={`${styles.lessonBtn} ${lesson?.id === l.id ? styles.lessonBtnActive : ''}`}
                  aria-current={lesson?.id === l.id ? 'true' : undefined}
                  onClick={() => selectLesson(l.id)}
                >
                  <span
                    className={`${styles.lessonNum} ${isDone ? styles.lessonNumDone : ''}`}
                    aria-hidden="true"
                  >
                    {i + 1}
                  </span>
                  <span className={styles.lessonText}>
                    <span className={styles.lessonName}>{lt(l.title, locale)}</span>
                    {/* The example's Chinese title when there is one; the
                        path stays in the tooltip, which is what the docs and
                        the opened tab name. */}
                    <span className={styles.lessonExample} title={l.example}>
                      {isDone
                        ? `${t('learn.done')} · ${teTitle(l.example) ?? l.example}`
                        : teTitle(l.example) ?? l.example}
                    </span>
                  </span>
                </button>
              </li>
            );
          })}
        </ol>
      </section>

      <div className={styles.column}>
        {lesson ? (
          <LessonCard key={lesson.id} path={path} lesson={lesson} index={lessonIndex} variant="preview" />
        ) : (
          <div className={styles.stateMessage}>{t('learn.selectLesson')}</div>
        )}
      </div>
    </div>
  );
}
