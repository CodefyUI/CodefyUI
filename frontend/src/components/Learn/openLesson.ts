import { useTabStore } from '../../store/tabStore';
import { useUIStore } from '../../store/uiStore';
import { openExampleInNewTab } from '../../utils/openExample';
import { useLearnStore } from './learnStore';

/**
 * Open a lesson's example in a new tab, the way the gallery opens any example,
 * then bind that tab to the lesson so the sidebar's Templates tab shows the
 * lesson card beside the canvas.
 *
 * Returns what `openExampleInNewTab` returned: false means the fetch failed,
 * a toast already said so, and no tab was opened or bound.
 */
export async function openLesson(lessonId: string, examplePath: string): Promise<boolean> {
  const ok = await openExampleInNewTab(examplePath);
  if (!ok) return false;
  const tabId = useTabStore.getState().activeTabId;
  if (tabId) useLearnStore.getState().bindTab(tabId, lessonId);
  const ui = useUIStore.getState();
  if (ui.templateGalleryOpen) ui.closeTemplateGallery();
  ui.setSidebarTab('templates');
  ui.setSidebarCollapsed(false);
  return true;
}
