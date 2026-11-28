/**
 * An agent's write into mods/ is shown at once (round 6, round 3).
 *
 * Measured with a real model before this: the agent wrote
 * `mods/nodes/sklearn_wine_dataset.py`, told the user to find the trust
 * prompt, and the editor showed no icon and no toast.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { act, render, screen } from '@testing-library/react';
import { _setSessionTokenForTesting } from '../../api/_auth';
import { useProjectStore } from '../../store/projectStore';
import { useNodeDefStore } from '../../store/nodeDefStore';
import { useToastStore } from '../../store/toastStore';
import { buildPluginAPI } from '../../plugins/api';
import * as projectsApi from '../../api/projects';
import type { ProjectsOverview } from '../../api/projects';
import { ProjectChip } from './ProjectChip';
import { ProjectNotices } from './ProjectNotices';
import {
  _resetAgentModsWriteForTesting, isAgentFileWrite, reviewAndLoad,
} from './agentModsWrite';

vi.mock('../../api/projects', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../api/projects')>();
  return { ...actual, getProjects: vi.fn() };
});
const getProjects = vi.mocked(projectsApi.getProjects);

function overview(mods: Partial<NonNullable<ProjectsOverview['mods']>>): ProjectsOverview {
  return {
    project_id: 'p1', current: { name: 'demo', path: '/demo' }, recent: [], flat_graphs: 0,
    env: { state: 'none', names: [], needs_consent: false },
    mods: { state: 'trusted', loaded: true, needs_consent: false, ...mods },
  } as unknown as ProjectsOverview;
}

function answer(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status, headers: { 'Content-Type': 'application/json' } });
}

const WRITE = { method: 'PUT', body: JSON.stringify({ path: 'x', content: 'y', expected_sha256: null }) };

/**
 * Answer each agent-file request with the next of *answers* (a fresh
 * Response each time); the token bootstrap and anything else (the chip's
 * git status) get harmless answers.
 */
function serve(...answers: [unknown, number?][]) {
  const queue = [...answers];
  return vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
    const url = String(input instanceof Request ? input.url : input);
    if (url.includes('/api/auth/bootstrap')) return answer({ token: 'tok' });
    if (url.includes('/api/agent/files')) {
      const [body, status] = queue.shift() ?? [{}, 200];
      return answer(body, status ?? 200);
    }
    return answer({});
  });
}

async function settle() {
  for (let i = 0; i < 5; i += 1) await Promise.resolve();
  await new Promise((r) => setTimeout(r, 0));
}

beforeEach(() => {
  vi.restoreAllMocks();
  getProjects.mockReset();
  _resetAgentModsWriteForTesting();
  _setSessionTokenForTesting('tok');
  useToastStore.setState({ toasts: [] });
  useProjectStore.setState({
    projectDir: '/demo', projectName: 'demo', loaded: true, stale: false,
    overview: overview({}), modsReviewOpen: false, agentModsPaths: [],
  });
});

describe('isAgentFileWrite', () => {
  it('is a PUT to this origin\'s /api/agent/files only', () => {
    expect(isAgentFileWrite('/api/agent/files', { method: 'PUT' })).toBe(true);
    expect(isAgentFileWrite(`${window.location.origin}/api/agent/files`, { method: 'put' })).toBe(true);
    expect(isAgentFileWrite('/api/agent/files?path=notes')).toBe(false);
    expect(isAgentFileWrite('/api/agent/files', { method: 'POST' })).toBe(false);
    expect(isAgentFileWrite('/api/agent/data-files', { method: 'PUT' })).toBe(false);
    expect(isAgentFileWrite('https://elsewhere.example/api/agent/files', { method: 'PUT' })).toBe(false);
  });
});

describe('a write the server says needs consent', () => {
  it('refreshes the mods status, shows the chip icon and one toast with Review and load', async () => {
    serve([{ path: 'mods/nodes/wine.py', sha256: 'a'.repeat(64), created: true,
      mods_consent_required: true }]);
    getProjects.mockResolvedValue(overview({ disk_changed: true }));
    // The chip reads the git status on mount; let that land inside act().
    await act(async () => {
      render(<ProjectChip />);
      await settle();
    });
    expect(screen.queryByTestId('project-chip-mods')).toBeNull();

    const api = buildPluginAPI('agent', () => document.createElement('div'));
    let response: Response | undefined;
    // The write's answer refreshes the store the chip renders from.
    await act(async () => {
      response = await api.http.fetch('/api/agent/files', WRITE);
      await settle();
    });
    // The plugin still reads the whole answer itself.
    expect((await response!.json()).mods_consent_required).toBe(true);

    expect(getProjects).toHaveBeenCalledTimes(1);
    expect(await screen.findByTestId('project-chip-mods')).toBeTruthy();
    const toasts = useToastStore.getState().toasts;
    expect(toasts).toHaveLength(1);
    expect(toasts[0].message).toContain('mods/nodes/wine.py');
    expect(toasts[0].type).toBe('warning');
    expect(toasts[0].action?.label).toBe('Review and load');
  });

  it('a second write replaces the toast and counts both files', async () => {
    serve([{ path: 'mods/nodes/a.py', mods_consent_required: true }],
      [{ path: 'mods/presets/b.json', mods_consent_required: true }]);
    getProjects.mockResolvedValue(overview({ disk_changed: true }));
    const api = buildPluginAPI('agent', () => document.createElement('div'));
    await api.http.fetch('/api/agent/files', WRITE);
    await settle();
    await api.http.fetch('/api/agent/files', WRITE);
    await settle();
    const toasts = useToastStore.getState().toasts;
    expect(toasts).toHaveLength(1);
    expect(toasts[0].message).toContain('2 files');
    expect(toasts[0].message).toContain('mods/presets/b.json');
  });

  it('a write outside mods/, a refusal and a read say nothing', async () => {
    serve([{ path: 'notes/a.md', mods_consent_required: false }],
      [{ detail: { code: 'path_not_writable' } }, 403],
      // A GET answered with the flag (it never is) still says nothing.
      [{ path: 'mods/nodes/a.py', mods_consent_required: true }]);
    const api = buildPluginAPI('agent', () => document.createElement('div'));
    await api.http.fetch('/api/agent/files', WRITE);
    await api.http.fetch('/api/agent/files', WRITE);
    await api.http.fetch('/api/agent/files?path=mods/nodes/a.py');
    await settle();
    expect(useToastStore.getState().toasts).toHaveLength(0);
    expect(getProjects).not.toHaveBeenCalled();
    expect(useProjectStore.getState().agentModsPaths).toEqual([]);
  });

  it('the disk-changed banner does not repeat the toast', async () => {
    serve([{ path: 'mods/nodes/a.py', mods_consent_required: true }]);
    getProjects.mockResolvedValue(overview({ disk_changed: true }));
    await act(async () => {
      render(<ProjectNotices />);
      await settle();
    });
    await act(async () => {
      await buildPluginAPI('agent', () => document.createElement('div'))
        .http.fetch('/api/agent/files', WRITE);
      await settle();
    });
    expect(useProjectStore.getState().overview?.mods?.disk_changed).toBe(true);
    expect(screen.queryByTestId('mods-disk-changed')).toBeNull();
  });
});

describe('Review and load', () => {
  it('runs the existing check (reload nodes) and opens the trust prompt', async () => {
    useProjectStore.getState().noteAgentModsWrite('mods/nodes/a.py');
    const reload = vi.spyOn(useNodeDefStore.getState(), 'reload').mockImplementation(async () => {
      useProjectStore.setState({ overview: overview({ state: 'changed', needs_consent: true, digest: 'd' }) });
    });
    await reviewAndLoad();
    expect(reload).toHaveBeenCalledTimes(1);
    expect(useProjectStore.getState().modsReviewOpen).toBe(true);
    expect(useProjectStore.getState().agentModsPaths).toEqual([]);
  });

  it('a Reload Nodes from elsewhere also takes the toast away', async () => {
    serve([{ path: 'mods/nodes/a.py', mods_consent_required: true }]);
    getProjects.mockResolvedValueOnce(overview({ disk_changed: true }));
    await buildPluginAPI('agent', () => document.createElement('div'))
      .http.fetch('/api/agent/files', WRITE);
    await settle();
    expect(useToastStore.getState().toasts).toHaveLength(1);
    // The reload's overview: the tree was checked, so nothing is pending.
    getProjects.mockResolvedValueOnce(overview({ state: 'changed', needs_consent: true }));
    await useProjectStore.getState().loadOverview();
    expect(useProjectStore.getState().agentModsPaths).toEqual([]);
    expect(useToastStore.getState().toasts).toHaveLength(0);
  });

  it('an overview asked for before the write does not clear it', async () => {
    let resolveOld: (o: ProjectsOverview) => void = () => {};
    getProjects.mockImplementationOnce(() => new Promise((r) => { resolveOld = r; }));
    const old = useProjectStore.getState().loadOverview();
    useProjectStore.getState().noteAgentModsWrite('mods/nodes/a.py');
    resolveOld(overview({ disk_changed: false }));
    await old;
    expect(useProjectStore.getState().agentModsPaths).toEqual(['mods/nodes/a.py']);
  });
});
