import { Suspense, useEffect, useState } from 'react';
import { ActionMenu, type ActionMenuItem } from '../shared/ActionMenu';
import { lazyRetry } from '../shared/lazyRetry';
import { useI18n } from '../../i18n';
import { useGitStore } from '../../store/gitStore';
import { useProjectStore } from '../../store/projectStore';
import { useUIStore } from '../../store/uiStore';
import { confirmLeavingUnsavedTabs, finishSwitch } from '../../utils/projectSwitch';
import { openProject } from '../../api/projects';
import { useToastStore } from '../../store/toastStore';
import type { ProjectDialogMode } from './ProjectDialog';
import { reviewAndLoad } from './agentModsWrite';
import styles from './Projects.module.css';

/** Its own chunk, loaded when a dialog opens; a failed load closes it. */
const ProjectDialog = lazyRetry(
  () => import('./ProjectDialog').then((m) => m.ProjectDialog),
  (props) => props.onClose(),
);

/** How many recent projects the menu lists; the Open dialog lists all. */
const MENU_RECENTS = 5;

/**
 * The toolbar's project chip (phase 4A): the open project's name and git
 * branch, with a dot while the working tree has changes. Its menu switches
 * projects -- a recent one, a folder, a new one, a clone -- and, in flat mode,
 * offers to import the graphs that are still in the pre-project folder.
 */
export function ProjectChip() {
  const { t } = useI18n();
  const projectName = useProjectStore((s) => s.projectName);
  const overview = useProjectStore((s) => s.overview);
  const agentModsPending = useProjectStore((s) => s.agentModsPaths.length > 0);
  const status = useGitStore((s) => s.status);
  const [dialog, setDialog] = useState<ProjectDialogMode | null>(null);
  const repoState = useGitStore((s) => s.repoState);

  // The branch is read once when a project is open; the Source Control
  // panel keeps it current from then on (it refreshes after every write).
  useEffect(() => {
    if (projectName && repoState === 'unknown') void useGitStore.getState().refresh();
  }, [projectName, repoState]);

  const branch = projectName ? status?.branch ?? null : null;
  const dirty = !!status && (status.staged.length + status.unstaged.length
    + status.untracked.length + status.conflicted.length) > 0;
  const recent = (overview?.recent ?? [])
    .filter((entry) => entry.path !== overview?.current?.path)
    .slice(0, MENU_RECENTS);

  const switchToRecent = async (path: string) => {
    if (!(await confirmLeavingUnsavedTabs())) return;
    try {
      const result = await openProject(path);
      if (!result.unchanged) await finishSwitch(result);
    } catch (err) {
      useToastStore.getState().addToast(
        err instanceof Error ? err.message : String(err), 'error');
    }
  };

  const label = projectName ?? t('projects.chip.none');
  const tooltip = !branch
    ? t('projects.chip.title', { name: label })
    : t(dirty ? 'projects.chip.titleDirty' : 'projects.chip.titleBranch', { name: label, branch });

  const items: ActionMenuItem[] = [];
  const restart = overview?.mods?.restart_recommended === true;
  // mods/ changed and no reload has checked it yet (an agent's write, a
  // pull), or a checked tree waits for consent: one icon, and the menu's
  // first item runs the check (round 6, round 3).
  const modsUnchecked = !!projectName && (agentModsPending || overview?.mods?.disk_changed === true);
  const modsWaiting = !!projectName && (modsUnchecked || overview?.mods?.needs_consent === true);
  if (modsWaiting) {
    items.push({
      id: 'mods-changed',
      label: t(modsUnchecked ? 'projects.mods.reviewAndLoad' : 'projects.menu.reviewMods'),
      onSelect: () => {
        if (modsUnchecked) void reviewAndLoad();
        else useProjectStore.getState().openModsReview();
      },
    });
  }
  if (restart) {
    // The whole sentence here; the chip itself only carries an icon, so the
    // project's name keeps the room (phase 4C review, round 1).
    items.push({
      id: 'restart-recommended',
      label: t('projects.chip.restartTitle'),
      disabled: true,
      onSelect: () => undefined,
    });
  }
  if (branch) {
    // First, so a narrow window that hides the branch on the chip still
    // says it (and whether there is anything to commit) one click away.
    items.push({
      id: 'branch',
      label: t(dirty ? 'projects.menu.branchDirty' : 'projects.menu.branch', { branch }),
      onSelect: () => useUIStore.getState().setSidebarTab('git'),
    });
  }
  items.push(
    ...recent.map((entry) => ({
      id: `recent:${entry.path}`,
      label: t('projects.menu.recent', { name: entry.name }),
      disabled: entry.missing,
      hint: entry.missing ? t('projects.menu.missing', { path: entry.path }) : undefined,
      onSelect: () => void switchToRecent(entry.path),
    })),
    { id: 'open', label: t('projects.menu.open'), onSelect: () => setDialog('open') },
    { id: 'create', label: t('projects.menu.create'), onSelect: () => setDialog('create') },
    { id: 'clone', label: t('projects.menu.clone'), onSelect: () => setDialog('clone') },
  );
  if (!projectName && (overview?.flat_graphs ?? 0) > 0) {
    items.push({
      id: 'import',
      label: t('projects.menu.import', { count: overview!.flat_graphs }),
      onSelect: () => setDialog('import'),
    });
  }
  const mods = overview?.mods;
  if (projectName && mods && mods.state !== 'none' && !modsWaiting) {
    items.push({
      id: 'review-mods',
      label: t('projects.menu.reviewMods'),
      onSelect: () => useProjectStore.getState().openModsReview(),
    });
  }
  if (projectName && !branch) {
    items.push({
      id: 'source-control',
      label: t('projects.menu.sourceControl'),
      onSelect: () => useUIStore.getState().setSidebarTab('git'),
    });
  }

  return (
    <>
      <ActionMenu
        label={t('projects.chip.menu', { name: label })}
        title={tooltip}
        items={items}
        className={`${styles.chip} ${projectName ? '' : styles.chipFlat}`}
      >
        <span className={styles.chipName} data-testid="project-chip-name">{label}</span>
        {restart && (
          <span className={styles.chipRestart} role="img"
            aria-label={t('projects.chip.restart')} title={t('projects.chip.restartTitle')}
            data-testid="project-chip-restart">
            <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
              <path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9M13.5 2.5v2.6h-2.6" fill="none"
                stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>
        )}
        {modsWaiting && (
          <span className={styles.chipRestart} role="img"
            aria-label={t('projects.chip.modsChanged')} title={t('projects.chip.modsChangedTitle')}
            data-testid="project-chip-mods">
            <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
              <path d="M8 1.8 14.5 13.5h-13z M8 6v3.6 M8 11.4v.1" fill="none"
                stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>
        )}
        {branch && (
          <span className={styles.chipBranch} title={t('projects.chip.branch', { branch })}>
            {branch}
            {dirty && (
              <span className={styles.chipDot} role="img"
                aria-label={t('projects.chip.dirty')} title={t('projects.chip.dirty')} />
            )}
          </span>
        )}
      </ActionMenu>
      {dialog && (
        <Suspense fallback={null}>
          <ProjectDialog mode={dialog} onClose={() => setDialog(null)} />
        </Suspense>
      )}
    </>
  );
}
