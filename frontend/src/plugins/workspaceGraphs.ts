/**
 * `workspace.saveGraph` and `workspace.openSavedGraph` (apiVersion 7, round 6
 * H4): an agent saves and opens graphs through the same two paths the editor
 * uses -- `commitTabSave` (the toolbar's Save without its dialogs) and
 * `openSavedGraphTab` (a click on a Graphs panel row). Neither opens a dialog
 * or throws: a refusal is a returned code.
 */
import { listGraphs, ProjectChangedError } from '../api/rest';
import { useI18n } from '../i18n';
import { useProjectStore } from '../store/projectStore';
import { useTabStore } from '../store/tabStore';
import { useToastStore } from '../store/toastStore';
import { GraphMissingError, openSavedGraphTab } from '../utils/openSavedGraph';
import { commitTabSave } from '../utils/saveActiveGraph';
import { MAX_WORKSPACE_TABS } from '../utils/workspaceLimits';
import { graphViewOf } from './api';

/** Longest graph name a save accepts. */
const MAX_GRAPH_NAME = 120;

export interface WorkspaceSaveRequest {
  /** Defaults to the active tab. */
  tabId?: string;
  /** The graph's name. Omitted: save in place to the graph the tab is bound to. */
  name?: string;
  /** Replace another graph that already has this name. Default false. */
  overwrite?: boolean;
}

export type WorkspaceSaveRefusal =
  | 'unknown_tab' | 'read_only' | 'editing_subgraph' | 'needs_name' | 'invalid_name'
  | 'exists' | 'cross_project' | 'project_changed' | 'failed';

export type WorkspaceSaveResult =
  | { ok: true; tabId: string; name: string; file: string; created: boolean }
  | { ok: false; code: WorkspaceSaveRefusal; message: string };

export type WorkspaceOpenSavedResult =
  | { ok: true; tabId: string; alreadyOpen: boolean }
  | { ok: false; code: 'not_found' | 'unreadable' | 'too_many_tabs' | 'failed'; message: string };

const refuse = (code: WorkspaceSaveRefusal, message: string): WorkspaceSaveResult =>
  ({ ok: false, code, message });

export async function saveWorkspaceGraph(request: WorkspaceSaveRequest = {}): Promise<WorkspaceSaveResult> {
  try {
    const state = useTabStore.getState();
    const tabId = request.tabId ?? state.activeTabId;
    const tab = state.getTab(tabId);
    if (!tab) return refuse('unknown_tab', `No tab ${tabId}.`);
    if (tab.readOnly) {
      return refuse('read_only', 'This tab is read-only: its graph was written by a newer CodefyUI.');
    }
    if (!graphViewOf(tab).atTopLevel) {
      return refuse('editing_subgraph',
        'The user is inside a block in this tab; save once the tab is back at the top level.');
    }
    const projectDir = useProjectStore.getState().projectDir;
    if (projectDir !== null && tab.projectOrigin != null && tab.projectOrigin !== projectDir) {
      return refuse('cross_project',
        `This tab belongs to another project (${tab.projectOrigin}); it is never saved into this one.`);
    }

    let name: string;
    let targetFile: string | null;
    let inPlace: boolean;
    const bound = tab.currentGraphFile;
    if (request.name === undefined) {
      if (!bound) return refuse('needs_name', 'This tab is not a saved graph yet; give it a name.');
      // In place, exactly as the toolbar's one-click Save.
      name = tab.currentGraphName || tab.name;
      targetFile = bound;
      inPlace = true;
    } else {
      name = typeof request.name === 'string' ? request.name.trim() : '';
      if (!name || name.length > MAX_GRAPH_NAME || !/[\p{L}\p{N}]/u.test(name)
          || /[\u0000-\u001f\u007f]/.test(name)) {
        return refuse('invalid_name',
          `A graph name is 1-${MAX_GRAPH_NAME} characters on one line, with at least one letter or digit.`);
      }
      if (bound && name === tab.currentGraphName) {
        targetFile = bound;
        inPlace = true;
      } else {
        // Save As: the server derives the address from the name and refuses
        // another graph's file unless `overwrite` says otherwise.
        targetFile = null;
        inPlace = false;
      }
    }

    const outcome = await commitTabSave({
      tabId, targetName: name, targetFile, inPlace,
      onExists: async () => request.overwrite === true,
    });
    if (outcome.kind === 'gone') return refuse('unknown_tab', `Tab ${tabId} was closed.`);
    if (outcome.kind === 'declined') {
      return refuse('exists',
        `A graph named "${outcome.existing.name}" (${outcome.existing.file}) already exists; `
        + 'pass overwrite: true to replace it, or choose another name.');
    }
    const t = useI18n.getState().t;
    useToastStore.getState().addToast(t('toolbar.save.success', { name: outcome.name }), 'success');
    return { ok: true, tabId, name: outcome.name, file: outcome.file, created: outcome.created };
  } catch (e) {
    if (e instanceof ProjectChangedError) return refuse('project_changed', e.message);
    return refuse('failed', e instanceof Error ? e.message : String(e));
  }
}

export async function openWorkspaceSavedGraph(
  name: string,
  options: { activate?: boolean } = {},
): Promise<WorkspaceOpenSavedResult> {
  try {
    if (typeof name !== 'string' || !name.trim()) {
      return { ok: false, code: 'not_found', message: 'No graph name given.' };
    }
    const wanted = name.trim();
    const graphs = await listGraphs();
    // The file stem first (what /api/agent/context lists), then a title that
    // names exactly one graph.
    const byFile = graphs.find((g) => g.file === wanted);
    const byTitle = graphs.filter((g) => g.name === wanted);
    const graph = byFile ?? (byTitle.length === 1 ? byTitle[0] : undefined);
    if (!graph) {
      const why = byTitle.length > 1 ? `${byTitle.length} graphs are called "${wanted}"; use its file name`
        : `No saved graph "${wanted}"`;
      return { ok: false, code: 'not_found', message: `${why}.` };
    }
    const outcome = await openSavedGraphTab(graph, {
      activate: options.activate ?? true, maxTabs: MAX_WORKSPACE_TABS,
    });
    switch (outcome.kind) {
      case 'opened':
        return { ok: true, tabId: outcome.tabId, alreadyOpen: false };
      case 'already':
        return { ok: true, tabId: outcome.tabId, alreadyOpen: true };
      case 'too_many_tabs':
        return { ok: false, code: 'too_many_tabs',
          message: `${outcome.limit} tabs are open; close one first.` };
      default:
        return { ok: false, code: 'failed', message: `"${graph.name}" is being opened already.` };
    }
  } catch (e) {
    if (e instanceof GraphMissingError) {
      return { ok: false, code: 'not_found', message: `The graph file ${e.file} is gone.` };
    }
    return { ok: false, code: 'unreadable', message: e instanceof Error ? e.message : String(e) };
  }
}
