/**
 * The editor hears an agent's write into `mods/` the moment it lands
 * (round 6, round 3).
 *
 * Measured with a real model: an agent wrote `mods/nodes/<name>.py`, said
 * "CodefyUI will ask you to trust it", and the editor showed nothing until
 * the window lost and regained focus. `PUT /api/agent/files` already answers
 * `mods_consent_required: true` for such a write, so the plugin
 * `http.fetch` wrapper hands that answer here. From it:
 *
 * - the mods status is read again, so the chip shows its mods icon;
 * - one toast (replaced, never stacked, when the agent writes several
 *   files) names what was written and offers **Review and load**, which is
 *   the existing check: reload nodes, then the trust prompt.
 *
 * Nothing loads without the user: the toast only opens the prompt.
 */
import { useI18n } from '../../i18n';
import { useNodeDefStore } from '../../store/nodeDefStore';
import { useProjectStore } from '../../store/projectStore';
import { useToastStore } from '../../store/toastStore';

let toastId: string | null = null;
let unsubscribe: (() => void) | null = null;

/** A reload from anywhere (Reload Nodes, the File menu) checked the tree: the toast goes. */
function watchForCheck(): void {
  if (unsubscribe !== null) return;
  unsubscribe = useProjectStore.subscribe((state) => {
    if (state.agentModsPaths.length === 0 && toastId !== null) {
      useToastStore.getState().removeToast(toastId);
      toastId = null;
    }
  });
}

/** Whether *url* / *init* is a PUT to this page's `/api/agent/files`. */
export function isAgentFileWrite(url: unknown, init?: RequestInit): boolean {
  const request = typeof Request !== 'undefined' && url instanceof Request ? url : null;
  const method = (init?.method ?? request?.method ?? 'GET').toUpperCase();
  if (method !== 'PUT') return false;
  try {
    const resolved = new URL(request ? request.url : String(url), document.baseURI);
    return resolved.origin === window.location.origin
      && resolved.pathname.replace(/\/+$/, '') === '/api/agent/files';
  } catch {
    return false;
  }
}

/**
 * Read a successful agent write's answer (a clone: the caller's body is
 * untouched) and, when it needs the user's consent, say so. Never throws.
 */
export async function noticeAgentFileWrite(response: Response): Promise<void> {
  if (!response.ok) return;
  let body: unknown;
  try {
    body = await response.json();
  } catch {
    return;
  }
  if (!body || typeof body !== 'object') return;
  const answer = body as { mods_consent_required?: unknown; path?: unknown };
  if (answer.mods_consent_required !== true) return;
  agentWroteMods(typeof answer.path === 'string' ? answer.path : 'mods/');
}

/** An agent wrote *path* under `mods/`: refresh the status and offer the check. */
export function agentWroteMods(path: string): void {
  watchForCheck();
  const projects = useProjectStore.getState();
  projects.noteAgentModsWrite(path);
  void projects.loadOverview();

  const { t } = useI18n.getState();
  const paths = useProjectStore.getState().agentModsPaths;
  const message = paths.length > 1
    ? t('projects.mods.agentWroteMany', { count: paths.length, path })
    : t('projects.mods.agentWrote', { path });
  const toasts = useToastStore.getState();
  if (toastId !== null) toasts.removeToast(toastId);
  toastId = toasts.addToast(message, 'warning', {
    sticky: true,
    action: { label: t('projects.mods.reviewAndLoad'), onClick: () => void reviewAndLoad() },
  });
}

/** The existing check: reload nodes (the trust gate runs), then the prompt. */
export async function reviewAndLoad(): Promise<void> {
  if (toastId !== null) {
    useToastStore.getState().removeToast(toastId);
    toastId = null;
  }
  try {
    await useNodeDefStore.getState().reload();
  } catch (err) {
    useToastStore.getState().addToast(err instanceof Error ? err.message : String(err), 'error');
    return;
  }
  const projects = useProjectStore.getState();
  projects.clearAgentModsWrites();
  // Asked for by a click: open the prompt even for a tree the user said
  // "not now" to earlier in this session.
  if (projects.overview?.mods?.needs_consent) projects.openModsReview();
}

/** Test-only. */
export function _resetAgentModsWriteForTesting(): void {
  toastId = null;
  unsubscribe?.();
  unsubscribe = null;
}
