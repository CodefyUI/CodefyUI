/**
 * The apiVersion 7 surface (round 6, H4): `unsaved` and `savedGraph` on every
 * tab row, `workspace.saveGraph` and `workspace.openSavedGraph`.
 *
 * This file owns the exact version number (see `api.v3.test.ts` for why only
 * one file may pin it).
 *
 * Measured with a real model before this: "save it as iris-mlp and commit"
 * ended in "this integration cannot call the editor's Save", and asked
 * whether a tab had unsaved edits, the model answered that the host does not
 * say.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { useTabStore } from '../store/tabStore';
import { useNodeDefStore } from '../store/nodeDefStore';
import { useProjectStore } from '../store/projectStore';
import { buildPluginAPI } from './api';
import type { NodeDefinition } from '../types';
import * as rest from '../api/rest';

vi.mock('../store/tabPersistence', () => ({
  readSnapshot: vi.fn(async () => null),
  writeSnapshot: vi.fn(async () => {}),
}));

vi.mock('../api/rest', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/rest')>();
  return { ...actual, saveGraph: vi.fn(), listGraphs: vi.fn() };
});

const saveGraph = vi.mocked(rest.saveGraph);
const listGraphs = vi.mocked(rest.listGraphs);
const store = () => useTabStore.getState();

const DEFS: NodeDefinition[] = [{
  node_name: 'Source', category: 'Layer', description: '', inputs: [],
  outputs: [{ name: 'out', data_type: 'TENSOR', description: '', optional: false }], params: [],
}];

function freshApi() {
  return buildPluginAPI('agent', () => document.createElement('div'));
}

function addSource() {
  store().addNode(DEFS[0], { x: 0, y: 0 });
}

function savedFile(name: string) {
  return {
    name, description: '', presets: [], segmentGroups: [], subgraphs: [], edges: [],
    nodes: [{ id: 'n1', type: 'Source', position: { x: 0, y: 0 }, data: { params: {} } }],
  };
}

beforeEach(() => {
  vi.restoreAllMocks();
  saveGraph.mockReset();
  listGraphs.mockReset();
  useProjectStore.setState({ projectDir: null, projectName: null, loaded: false });
  useTabStore.setState({ tabs: [], activeTabId: null as unknown as string, clipboard: null });
  store().addTab('live');
  useNodeDefStore.setState({ definitions: DEFS, presets: [] } as never);
  window.localStorage.clear();
});

describe('apiVersion 7', () => {
  it('reports 7 and offers saveGraph / openSavedGraph', () => {
    const api = freshApi();
    expect(api.apiVersion).toBe(7);
    expect(typeof api.workspace.saveGraph).toBe('function');
    expect(typeof api.workspace.openSavedGraph).toBe('function');
  });
});

describe('tab rows: unsaved and savedGraph', () => {
  it('a new empty tab is neither unsaved nor bound; an edit makes it unsaved', () => {
    const api = freshApi();
    expect(api.workspace.tabs()[0]).toMatchObject({ unsaved: false, savedGraph: null });
    addSource();
    expect(api.workspace.tabs()[0].unsaved).toBe(true);
    // The snapshot carries the same two fields; its `graph` is still the document.
    const snap = api.workspace.snapshot();
    expect(snap).toMatchObject({ unsaved: true, savedGraph: null });
    expect('graph' in snap && Array.isArray(snap.graph.nodes)).toBe(true);
  });

  it('a saved tab is bound and not unsaved until the next edit', async () => {
    saveGraph.mockResolvedValue({ file: 'iris-mlp' });
    addSource();
    const api = freshApi();
    const result = await api.workspace.saveGraph({ name: 'iris-mlp' });
    expect(result).toEqual({ ok: true, tabId: store().activeTabId, name: 'iris-mlp',
      file: 'iris-mlp', created: true });
    expect(api.workspace.tabs()[0]).toMatchObject({
      unsaved: false, savedGraph: { name: 'iris-mlp', file: 'iris-mlp' } });
    addSource();
    expect(api.workspace.tabs()[0].unsaved).toBe(true);
  });
});

describe('workspace.saveGraph', () => {
  it('an unbound tab with no name is needs_name, and nothing is sent', async () => {
    addSource();
    const result = await freshApi().workspace.saveGraph();
    expect(result).toMatchObject({ ok: false, code: 'needs_name' });
    expect(saveGraph).not.toHaveBeenCalled();
  });

  it('a bound tab with no name saves in place, addressed to its file', async () => {
    saveGraph.mockResolvedValue({ file: 'g1' });
    addSource();
    store().setTabGraphFile(store().activeTabId, 'g1', 'Graph One');
    const result = await freshApi().workspace.saveGraph();
    expect(result).toMatchObject({ ok: true, name: 'Graph One', file: 'g1', created: false });
    expect(saveGraph).toHaveBeenCalledTimes(1);
    expect(saveGraph.mock.calls[0][0]).toMatchObject({ name: 'Graph One', file: 'g1', overwrite: false });
  });

  it('a different name saves as a new graph and rebinds the tab', async () => {
    saveGraph.mockResolvedValue({ file: 'copy' });
    addSource();
    store().setTabGraphFile(store().activeTabId, 'g1', 'Graph One');
    const result = await freshApi().workspace.saveGraph({ name: 'copy' });
    expect(result).toMatchObject({ ok: true, file: 'copy', created: true });
    expect(saveGraph.mock.calls[0][0]).not.toHaveProperty('file');
    expect(store().getTab(store().activeTabId)!.currentGraphFile).toBe('copy');
  });

  it('a name another graph has is exists, naming it; overwrite replaces it', async () => {
    saveGraph.mockRejectedValueOnce(new rest.GraphExistsError('iris', 'Iris demo'));
    addSource();
    const api = freshApi();
    const refused = await api.workspace.saveGraph({ name: 'iris' });
    expect(refused).toMatchObject({ ok: false, code: 'exists' });
    expect(!refused.ok && refused.message).toContain('Iris demo');
    expect(saveGraph).toHaveBeenCalledTimes(1);

    saveGraph.mockReset();
    saveGraph.mockRejectedValueOnce(new rest.GraphExistsError('iris', 'Iris demo'));
    saveGraph.mockResolvedValueOnce({ file: 'iris' });
    const replaced = await api.workspace.saveGraph({ name: 'iris', overwrite: true });
    expect(replaced).toMatchObject({ ok: true, file: 'iris', created: false });
    expect(saveGraph.mock.calls[1][0]).toMatchObject({ file: 'iris', overwrite: true });
  });

  it('refuses a read-only tab, an unknown tab, a bad name, and another project\'s tab', async () => {
    const api = freshApi();
    expect(await api.workspace.saveGraph({ tabId: 'nope', name: 'x' }))
      .toMatchObject({ ok: false, code: 'unknown_tab' });
    for (const name of ['', '   ', '!!!', 'a\nb', 'x'.repeat(121)]) {
      expect(await api.workspace.saveGraph({ name }), name)
        .toMatchObject({ ok: false, code: 'invalid_name' });
    }
    useTabStore.setState({
      tabs: store().tabs.map((t) => ({ ...t, readOnly: true })),
    });
    expect(await api.workspace.saveGraph({ name: 'x' })).toMatchObject({ ok: false, code: 'read_only' });
    useTabStore.setState({
      tabs: store().tabs.map((t) => ({ ...t, readOnly: false, projectOrigin: '/other' })),
    });
    useProjectStore.setState({ projectDir: '/mine' });
    expect(await api.workspace.saveGraph({ name: 'x' })).toMatchObject({ ok: false, code: 'cross_project' });
    expect(saveGraph).not.toHaveBeenCalled();
  });

  it('a window on a switched project gets project_changed, other failures failed', async () => {
    addSource();
    saveGraph.mockRejectedValueOnce(new rest.ProjectChangedError('reload the page'));
    expect(await freshApi().workspace.saveGraph({ name: 'x' }))
      .toEqual({ ok: false, code: 'project_changed', message: 'reload the page' });
    saveGraph.mockRejectedValueOnce(new Error('Save failed: Internal Server Error'));
    expect(await freshApi().workspace.saveGraph({ name: 'x' }))
      .toMatchObject({ ok: false, code: 'failed', message: 'Save failed: Internal Server Error' });
  });

  it('never throws', async () => {
    saveGraph.mockImplementation(() => { throw new TypeError('boom'); });
    addSource();
    await expect(freshApi().workspace.saveGraph({ name: 'x' })).resolves.toMatchObject({ ok: false });
  });
});

describe('workspace.openSavedGraph', () => {
  function serve(files: Record<string, unknown>) {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      const file = decodeURIComponent(url.split('/graph/load/')[1] ?? '');
      if (file in files) return new Response(JSON.stringify(files[file]), { status: 200 });
      return new Response('{}', { status: 404 });
    });
  }

  it('opens by file stem into a tab bound to it, then answers alreadyOpen', async () => {
    listGraphs.mockResolvedValue([{ name: 'Iris demo', file: 'iris' }]);
    serve({ iris: savedFile('Iris demo') });
    addSource(); // the live tab has content, so a new tab is opened
    const api = freshApi();
    const first = await api.workspace.openSavedGraph('iris');
    expect(first).toMatchObject({ ok: true, alreadyOpen: false });
    const tab = store().getTab((first as { tabId: string }).tabId)!;
    expect(tab.currentGraphFile).toBe('iris');
    expect(store().activeTabId).toBe(tab.id);
    expect(await api.workspace.openSavedGraph('Iris demo'))
      .toEqual({ ok: true, tabId: tab.id, alreadyOpen: true });
  });

  it('activate: false leaves the user where they are', async () => {
    listGraphs.mockResolvedValue([{ name: 'g', file: 'g' }]);
    serve({ g: savedFile('g') });
    addSource();
    const before = store().activeTabId;
    const opened = await freshApi().workspace.openSavedGraph('g', { activate: false });
    expect(opened.ok).toBe(true);
    expect(store().activeTabId).toBe(before);
  });

  it('not_found for an unknown name, a deleted file, or a title two graphs share', async () => {
    listGraphs.mockResolvedValue([{ name: 'gone', file: 'gone' },
      { name: 'Twin', file: 'twin1' }, { name: 'Twin', file: 'twin2' }]);
    serve({});
    const api = freshApi();
    expect(await api.workspace.openSavedGraph('nope')).toMatchObject({ ok: false, code: 'not_found' });
    expect(await api.workspace.openSavedGraph('gone')).toMatchObject({ ok: false, code: 'not_found' });
    const twin = await api.workspace.openSavedGraph('Twin');
    expect(twin).toMatchObject({ ok: false, code: 'not_found' });
    expect(!twin.ok && twin.message).toContain('2 graphs');
  });

  it('unreadable when the read fails, too_many_tabs at the limit', async () => {
    listGraphs.mockResolvedValue([{ name: 'g', file: 'g' }]);
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('x', { status: 500 }));
    expect(await freshApi().workspace.openSavedGraph('g')).toMatchObject({ ok: false, code: 'unreadable' });

    serve({ g: savedFile('g') });
    addSource();
    for (let i = 0; i < 31; i += 1) store().createTab({ title: `t${i}`, activate: false });
    expect(store().tabs.length).toBe(32);
    expect(await freshApi().workspace.openSavedGraph('g')).toMatchObject({ ok: false, code: 'too_many_tabs' });
  });
});
