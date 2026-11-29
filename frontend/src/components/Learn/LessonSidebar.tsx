import { useEffect } from 'react';
import { useTabStore } from '../../store/tabStore';
import { LessonCard } from './LessonCard';
import { findLesson, useLearnStore } from './learnStore';

/**
 * The lesson card for the active tab, when that tab was opened from a lesson.
 *
 * Rendered at the top of the sidebar's Templates tab, so the lesson sits
 * beside the canvas in a panel the app already has instead of over it.
 * Renders nothing for a tab that is not a lesson.
 */
export function LessonSidebar() {
  const activeTabId = useTabStore((s) => s.activeTabId);
  const lessonId = useLearnStore((s) => (activeTabId ? s.lessonByTab[activeTabId] : undefined));
  const paths = useLearnStore((s) => s.paths);
  const load = useLearnStore((s) => s.load);
  const unbindTab = useLearnStore((s) => s.unbindTab);

  // A tab restored after a reload remembers its lesson; the curriculum itself
  // is fetched on demand.
  useEffect(() => {
    if (lessonId) void load();
  }, [lessonId, load]);

  const ref = findLesson(paths, lessonId);
  if (!ref || !activeTabId) return null;
  return (
    <LessonCard
      key={ref.lesson.id}
      path={ref.path}
      lesson={ref.lesson}
      index={ref.index}
      variant="sidebar"
      onClose={() => unbindTab(activeTabId)}
    />
  );
}
