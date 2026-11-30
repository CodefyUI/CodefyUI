import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import {
  exportGraph,
  fetchNodeDefinitions,
  fetchNodeDefinition,
  validateScript,
  listDataFiles,
  uploadDataFile,
  deleteDataFile,
  downloadDataFile,
  fetchPresetDefinitions,
  fetchDevices,
  fetchHealth,
  validateGraph,
  saveGraph,
  loadGraph,
  listGraphs,
  deleteGraph,
  renameGraph,
  resetWeights,
  createPreset,
  listExamples,
  listExampleTags,
  loadExample,
  listPlugins,
  reloadNodes,
  listCustomNodes,
  toggleCustomNode,
  uploadCustomNode,
  deleteCustomNode,
  listModelFiles,
  uploadModelFile,
  deleteModelFile,
  downloadModelFile,
  listImageFiles,
  uploadImageFile,
  deleteImageFile,
  downloadImageFile,
  fetchCodexStatus,
  startCodexLogin,
  logoutCodex,
  getRun,
  listRuns,
  cancelRun,
  deleteRun,
  getRunEvents,
  getRunMetrics,
  getRunArtifacts,
  downloadRunMetricsCsv,
  createSweep,
  submitRun,
  estimateMemory,
  getSweep,
  cancelSweep,
  downloadSweepCsv,
  ACTIVE_RUN_STATUSES,
  TERMINAL_RUN_STATUSES,
  listPacks,
  installPack,
  cancelPackJob,
  getPackJobEvents,
  removePackItem,
  PackApiError,
  ApiError,
  GraphExistsError,
  errorDetail,
  listPluginCatalog,
  inspectPluginSource,
  installPlugin,
  updatePlugin,
  uninstallPlugin,
  setPluginEnabled,
  getPluginJobEvents,
  cancelPluginJob,
  type PluginCatalogEntry,
  type PluginInspection,
  type SavedGraphSummary,
} from './rest';
import { _setSessionTokenForTesting } from './_auth';
import { cachedAppVersion } from '../utils/appVersion';
import { useI18n } from '../i18n';

const g = globalThis as unknown as { fetch: typeof fetch };
let originalFetch: typeof fetch;

function mockFetch(status: number, body: unknown) {
  const response = {
    ok: status >= 200 && status < 300,
    status,
    statusText: 'mock',
    json: async () => body,
    text: async () => '',
  } as unknown as Response;
  g.fetch = vi.fn().mockResolvedValue(response) as unknown as typeof fetch;
  return g.fetch as unknown as ReturnType<typeof vi.fn>;
}

// Error response whose .json() rejects — exercises the not-JSON fallbacks in
// the upload* / download* error handlers (`.catch(() => ({}))`) and in
// `readApiError`, which is what createPreset reads a refusal through (#476).
function mockFetchJsonThrows(status: number) {
  const response = {
    ok: status >= 200 && status < 300,
    status,
    statusText: 'mock',
    json: async () => {
      throw new SyntaxError('not json');
    },
    text: async () => '',
  } as unknown as Response;
  g.fetch = vi.fn().mockResolvedValue(response) as unknown as typeof fetch;
  return g.fetch as unknown as ReturnType<typeof vi.fn>;
}

beforeEach(() => {
  originalFetch = g.fetch;
  // Pre-seed the cached session token so apiFetch doesn't try to bootstrap
  // (mocking that round-trip in every test would be noisy).
  _setSessionTokenForTesting('test-token');
});

afterEach(() => {
  g.fetch = originalFetch;
  _setSessionTokenForTesting(null);
  vi.restoreAllMocks();
});

describe('exportGraph', () => {
  it('sends name when provided so the script header uses it', async () => {
    const fetchMock = mockFetch(200, { script: '...' });
    await exportGraph([], [], 'Train CNN on MNIST');
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/graph/export');
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual({ nodes: [], edges: [], name: 'Train CNN on MNIST' });
  });

  it('omits name when not provided so backend falls back to its default', async () => {
    const fetchMock = mockFetch(200, { script: '...' });
    await exportGraph([], []);
    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(init.body)).toEqual({ nodes: [], edges: [] });
  });

  // core#136 review, M-6. The exported script had no seed at all, so an
  // exported augmenting graph drew fresh entropy on every invocation while
  // the docs promised the same crops every time. The canvas seed now
  // travels with the export and becomes the script's `--seed` default.
  it('sends the canvas seed so the exported script reproduces the run', async () => {
    const fetchMock = mockFetch(200, { script: '...' });
    await exportGraph([], [], undefined, undefined, { seed: 4321, deterministic: true });
    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(init.body)).toEqual({
      nodes: [],
      edges: [],
      seed: 4321,
      deterministic: true,
    });
  });

  it('sends seed 0 rather than dropping it as falsy', async () => {
    const fetchMock = mockFetch(200, { script: '...' });
    await exportGraph([], [], undefined, undefined, { seed: 0, deterministic: false });
    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(init.body)).toEqual({ nodes: [], edges: [], seed: 0 });
  });

  it('omits seed entirely when the canvas has none, so the export is unseeded', async () => {
    const fetchMock = mockFetch(200, { script: '...' });
    await exportGraph([], [], undefined, undefined, { seed: null, deterministic: false });
    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(init.body)).toEqual({ nodes: [], edges: [] });
  });

  it('sends embedded preset definitions needed for portable expansion', async () => {
    const fetchMock = mockFetch(200, { script: '...' });
    const preset = { preset_name: 'Portable', nodes: [], edges: [] } as any;
    await exportGraph([], [], 'portable', [preset]);
    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(init.body)).toEqual({
      nodes: [],
      edges: [],
      name: 'portable',
      presets: [preset],
    });
  });

  // core#137 review, MAJOR 2. `exportGraph` had no `subgraphs` parameter at
  // all, so Export -> Python posted a graph whose `subgraph:<id>` instance
  // nodes named definitions the request did not carry. The backend has no
  // registry to look them up in and answered 400 `Unknown subgraph: <id>`,
  // making every graph with a collapsed block un-exportable from the UI.
  it('sends subgraph definitions so a collapsed block can be expanded server-side', async () => {
    const fetchMock = mockFetch(200, { script: '...' });
    const definition = {
      id: 'blk',
      name: 'Block',
      description: '',
      nodes: [{ id: 'inner', type: 'Add', position: { x: 0, y: 0 }, data: { params: {} } }],
      edges: [],
      interface: { inputs: [], outputs: [], triggerTargets: [] },
    };
    const instance = {
      id: 'one', type: 'subgraph:blk', position: { x: 0, y: 0 }, data: { params: {} },
    };
    await exportGraph([instance], [], 'blocks', undefined, undefined, [definition]);
    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(init.body)).toEqual({
      nodes: [instance],
      edges: [],
      name: 'blocks',
      subgraphs: [definition],
    });
  });

  it('sends the graph settings so the exported script bakes in the device', async () => {
    const fetchMock = mockFetch(200, { script: '...' });
    await exportGraph([], [], 'gpu', undefined, undefined, undefined, { device: 'cuda:1' });
    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(init.body)).toEqual({
      nodes: [],
      edges: [],
      name: 'gpu',
      settings: { device: 'cuda:1' },
    });
  });

  it('omits subgraphs when the graph has no blocks, so the body is unchanged', async () => {
    const fetchMock = mockFetch(200, { script: '...' });
    await exportGraph([], [], 'plain', undefined, undefined, []);
    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(init.body)).toEqual({ nodes: [], edges: [], name: 'plain' });
  });

  it('throws when the endpoint fails', async () => {
    mockFetch(500, {});
    await expect(exportGraph([], [], 'x')).rejects.toThrow(/Export failed/);
  });

  it('surfaces backend validation details when export fails', async () => {
    mockFetch(400, { detail: ['Unknown node type: Missing', 'No start node defined'] });
    await expect(exportGraph([], [], 'x')).rejects.toThrow(
      /Unknown node type: Missing; No start node defined/,
    );
  });

  it('returns the parsed script payload on success', async () => {
    mockFetch(200, { script: 'print(1)' });
    await expect(exportGraph([], [])).resolves.toEqual({ script: 'print(1)' });
  });

  // #557: the toolbar names the nodes whose absolute file path ties the
  // script to this computer, from what the server sends beside the script.
  it('hands back the warnings the server sends beside the script', async () => {
    const warnings = [{
      code: 'absolute_path',
      node_id: 'blk/csv',
      label: 'CSVReader',
      param: 'path',
      value: 'C:\\Users\\student01\\grades.csv',
      containers: [{ node_id: 'blk', label: 'Loader' }],
    }];
    mockFetch(200, { script: 'print(1)', warnings });
    await expect(exportGraph([], [])).resolves.toEqual({ script: 'print(1)', warnings });
  });
});

// ── Simple GET endpoints (fetch, success + error) ──

describe('GET endpoints', () => {
  const cases: Array<{
    name: string;
    fn: () => Promise<unknown>;
    url: string;
    errorRe: RegExp;
  }> = [
    {
      name: 'fetchNodeDefinitions',
      fn: () => fetchNodeDefinitions(),
      url: '/api/nodes',
      errorRe: /Failed to fetch node definitions/,
    },
    {
      name: 'fetchPresetDefinitions',
      fn: () => fetchPresetDefinitions(),
      url: '/api/presets',
      errorRe: /Failed to fetch presets/,
    },
    {
      name: 'fetchDevices',
      fn: () => fetchDevices(),
      url: '/api/system/devices',
      errorRe: /Failed to fetch devices/,
    },
    {
      name: 'listGraphs',
      fn: () => listGraphs(),
      url: '/api/graph/list',
      errorRe: /List failed/,
    },
    {
      name: 'listExamples',
      fn: () => listExamples(),
      url: '/api/examples/list',
      errorRe: /Failed to list examples/,
    },
    {
      name: 'listExampleTags',
      fn: () => listExampleTags(),
      url: '/api/examples/tags',
      errorRe: /Failed to list example tags/,
    },
    {
      name: 'listCustomNodes',
      fn: () => listCustomNodes(),
      url: '/api/custom-nodes',
      errorRe: /Failed to list custom nodes/,
    },
    {
      name: 'listPlugins',
      fn: () => listPlugins(),
      url: '/api/plugins',
      errorRe: /Failed to list plugins/,
    },
    {
      name: 'listModelFiles',
      fn: () => listModelFiles(),
      url: '/api/models',
      errorRe: /Failed to list model files/,
    },
    {
      name: 'listImageFiles',
      fn: () => listImageFiles(),
      url: '/api/images',
      errorRe: /Failed to list image files/,
    },
  ];

  for (const c of cases) {
    it(`${c.name} fetches ${c.url} and returns the body on success`, async () => {
      const fetchMock = mockFetch(200, [{ id: 1 }]);
      const out = await c.fn();
      expect(fetchMock).toHaveBeenCalledWith(c.url);
      expect(out).toEqual([{ id: 1 }]);
    });

    it(`${c.name} throws on a non-ok response`, async () => {
      mockFetch(500, {});
      await expect(c.fn()).rejects.toThrow(c.errorRe);
    });
  }
});

// fetchHealth is NOT a plain passthrough GET (unlike the `cases` table
// above): it normalizes the backend's project-mode-only `project` key so
// callers never see `undefined`. Covered separately so that distinction is
// pinned explicitly (Task 12 controller item 1).
describe('fetchHealth', () => {
  it('passes through the project path string when present (project mode)', async () => {
    const fetchMock = mockFetch(200, {
      status: 'ok', version: '2.2.0', nodes_loaded: 3, presets_loaded: 1,
      caches: { execution_cache: { instances: 1, entries: 2, bytes: 2048, max_bytes_each: 4096 } },
      project: '/home/me/my-service',
    });
    const out = await fetchHealth();
    expect(fetchMock).toHaveBeenCalledWith('/api/health');
    expect(out).toEqual({
      status: 'ok', version: '2.2.0', nodes_loaded: 3, presets_loaded: 1,
      caches: { execution_cache: { instances: 1, entries: 2, bytes: 2048, max_bytes_each: 4096 } },
      project: '/home/me/my-service',
    });
  });

  it('normalizes an ABSENT project key (non-project mode) to null, never undefined', async () => {
    mockFetch(200, { status: 'ok', nodes_loaded: 3, presets_loaded: 1 });
    const out = await fetchHealth();
    expect(out.project).toBeNull();
    expect('project' in out).toBe(true);
  });

  // #193 item 2: the settings panel maps over `caches` on every render and
  // prints `version` into a value column, so neither may arrive as undefined.
  it('normalizes an absent caches block to an empty map and an absent version to null', async () => {
    mockFetch(200, { status: 'ok', nodes_loaded: 3, presets_loaded: 1 });
    const out = await fetchHealth();
    expect(out.caches).toEqual({});
    expect(out.version).toBeNull();
  });

  it('passes the per-store cache usage through untouched', async () => {
    // Each store reports a DIFFERENT set of keys (see CacheUsage); the client
    // must not narrow them to some common subset.
    mockFetch(200, {
      status: 'ok', version: '2.2.0', nodes_loaded: 3, presets_loaded: 1,
      caches: {
        execution_cache: { instances: 2, entries: 5, bytes: 1024, max_bytes_each: 2048 },
        run_output_store: { runs: 1, max_runs: 20, bytes: 4096, max_bytes: 8192 },
        node_state_store: { modules: 3, max_modules: 64, bytes: 512, max_bytes: 1024 },
      },
    });
    const out = await fetchHealth();
    expect(out.caches.run_output_store).toEqual({
      runs: 1, max_runs: 20, bytes: 4096, max_bytes: 8192,
    });
    expect(Object.keys(out.caches)).toEqual([
      'execution_cache', 'run_output_store', 'node_state_store',
    ]);
  });

  // The Package Center's restart flow polls /api/health to tell "the server
  // answered again" from "a NEW server came up": only a changed boot_id
  // proves the second one, so the field has to survive the normalization.
  it('exposes boot_id when present, and undefined when the server predates it', async () => {
    mockFetch(200, {
      status: 'ok', nodes_loaded: 3, presets_loaded: 1, boot_id: 'boot-abc',
    });
    expect((await fetchHealth()).boot_id).toBe('boot-abc');

    mockFetch(200, { status: 'ok', nodes_loaded: 3, presets_loaded: 1 });
    expect((await fetchHealth()).boot_id).toBeUndefined();
  });

  it('throws on a non-ok response', async () => {
    mockFetch(500, {});
    await expect(fetchHealth()).rejects.toThrow(/Health failed/);
  });

  it('remembers the version, for the caller that cannot wait on the network', async () => {
    mockFetch(200, { status: 'ok', version: '2.8.2', nodes_loaded: 3, presets_loaded: 1 });
    await fetchHealth();
    expect(cachedAppVersion()).toBe('2.8.2');

    // The newest answer wins, including "this server does not say".
    mockFetch(200, { status: 'ok', nodes_loaded: 3, presets_loaded: 1 });
    await fetchHealth();
    expect(cachedAppVersion()).toBeNull();
  });
});

describe('loadGraph', () => {
  it('url-encodes the name and returns the body', async () => {
    const fetchMock = mockFetch(200, { nodes: [] });
    await loadGraph('My Graph/v2');
    expect(fetchMock).toHaveBeenCalledWith('/api/graph/load/My%20Graph%2Fv2');
  });

  it('throws on failure', async () => {
    mockFetch(404, {});
    await expect(loadGraph('x')).rejects.toThrow(/Load failed/);
  });
});

describe('loadExample', () => {
  it('url-encodes the path query param', async () => {
    const fetchMock = mockFetch(200, { nodes: [] });
    await loadExample('examples/foo bar.json');
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/examples/load?path=examples%2Ffoo%20bar.json',
    );
  });

  it('throws on failure', async () => {
    mockFetch(500, {});
    await expect(loadExample('p')).rejects.toThrow(/Failed to load example/);
  });

  it('keeps the coded refusal body on the error it throws', async () => {
    const refusal = { detail: 'Example not found', code: 'example_not_found', params: { path: 'p' } };
    mockFetch(404, refusal);
    const error = await loadExample('p').catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as InstanceType<typeof ApiError>).status).toBe(404);
    expect((error as InstanceType<typeof ApiError>).body).toEqual(refusal);
  });
});

// ── Mutating JSON endpoints (apiFetch → token header) ──

describe('validateGraph', () => {
  it('POSTs nodes/edges with the token header and returns the body', async () => {
    const fetchMock = mockFetch(200, { valid: true });
    const out = await validateGraph([{ id: 'a' }], [{ id: 'e' }]);
    expect(out).toEqual({ valid: true });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/graph/validate');
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual({
      nodes: [{ id: 'a' }],
      edges: [{ id: 'e' }],
      presets: [],
      // core#137: definitions are graph-local, so validation only sees inside
      // a subgraph if the request carries them.
      subgraphs: [],
    });
    expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
  });

  it('POSTs graph-embedded presets so portable graphs validate (#84)', async () => {
    const fetchMock = mockFetch(200, { valid: true });
    const presets = [{ preset_name: 'EmbeddedPr' }];
    await validateGraph([{ id: 'a' }], [], presets);
    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(init.body).presets).toEqual(presets);
  });

  it('throws on failure', async () => {
    mockFetch(422, {});
    await expect(validateGraph([], [])).rejects.toThrow(/Validation failed/);
  });
});

describe('saveGraph', () => {
  // `toEqual`, not `objectContaining`: a caller that sends no `file` must put
  // no `file` on the wire, because an absent one is what asks the server for
  // its original behaviour -- derive the address from the name.
  it('POSTs the data and returns the body', async () => {
    const fetchMock = mockFetch(200, { saved: true });
    await saveGraph({ name: 'g', nodes: [], edges: [] } as never);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/graph/save');
    expect(JSON.parse(init.body)).toEqual({ name: 'g', nodes: [], edges: [] });
  });

  // `file` is the ADDRESS the write lands on; `name` is only the graph's
  // title. One string used to do both jobs, which is how a tab bound to
  // `Beta` came to overwrite `Alpha` -- see `saveGraph`'s own comment. All
  // this function owes the fix is carrying the field through untouched.
  it('sends `file` beside `name`, so the address is not the title', async () => {
    const fetchMock = mockFetch(200, { saved: true });
    await saveGraph({ name: 'Alpha', file: 'Beta', nodes: [], edges: [] } as never);
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
      name: 'Alpha', file: 'Beta', nodes: [], edges: [],
    });
  });

  // The caller binds the tab to the stem that comes back rather than
  // re-deriving it: the frontend's `sanitizeGraphName` and the backend's
  // `_sanitize_name` read different Unicode tables and disagree on 16 BMP
  // code points, and a tab bound to the loser's answer holds a stem
  // `/api/graph/list` will never report. All this function owes that is
  // handing the body back untouched -- and TYPED, so the caller does not have
  // to widen `any` at the call site to read the field.
  it('returns the stem the server says it wrote', async () => {
    mockFetch(200, { message: 'Graph saved', path: '/g/My_Graph.json', file: 'My_Graph' });
    await expect(
      saveGraph({ name: 'My Graph', nodes: [], edges: [] } as never),
    ).resolves.toMatchObject({ file: 'My_Graph' });
  });

  // A frontend built from source can meet a backend older than the field, the
  // same gap `SavedGraphSummary.modified` is optional for. `file` is
  // therefore optional on the result type, and the caller falls back.
  it('carries a body with no `file` through unchanged', async () => {
    mockFetch(200, { message: 'Graph saved', path: '/g/My_Graph.json' });
    await expect(
      saveGraph({ name: 'My Graph', nodes: [], edges: [] } as never),
    ).resolves.toEqual({ message: 'Graph saved', path: '/g/My_Graph.json' });
  });

  // #455. The taken-name 409 is a QUESTION, not a failure: the address the
  // server derived from the title already holds a DIFFERENT graph, and the
  // answer is this same request again with `overwrite: true`. A caller cannot
  // tell that from `Save failed: Conflict`, so it arrives as a class it can
  // narrow on, carrying both halves the dialog needs -- the stem to write to
  // and the title to put in front of the user.
  it('throws a typed GraphExistsError for the taken-name 409', async () => {
    mockFetch(409, {
      detail: { error: 'graph_exists', file: '模型_', name: '模型 v1' },
    });
    const err = await saveGraph({ name: '模型\u{2EBF0}', nodes: [], edges: [] } as never)
      .then(() => null, (e: unknown) => e);
    expect(err).toBeInstanceOf(GraphExistsError);
    // The SERVER's stem, which for this title is not the one the frontend's
    // own sanitizer would derive -- that gap is the whole of #455.
    expect((err as GraphExistsError).file).toBe('模型_');
    // `name` is the TITLE of the graph about to be replaced, deliberately
    // shadowing `Error.name`: it is the only form of that graph the user has
    // ever seen, and the only thing worth showing in the confirm.
    expect((err as GraphExistsError).name).toBe('模型 v1');
  });

  it('carries `overwrite` through on the retry', async () => {
    const fetchMock = mockFetch(200, { file: 'taken' });
    await saveGraph(
      { name: 'Taken', file: 'taken', overwrite: true, nodes: [], edges: [] } as never,
    );
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
      name: 'Taken', file: 'taken', overwrite: true, nodes: [], edges: [],
    });
  });

  // The parse stays defensive on every step. A 409 raised anywhere else in
  // the stack carries a plain-string `detail`, and a proxy or a dead server
  // answers with no JSON at all -- neither may surface as a SyntaxError
  // thrown over the top of the real failure.
  it('keeps the plain error for a 409 that is not a taken name', async () => {
    mockFetch(409, { detail: 'Conflict raised somewhere else' });
    await expect(saveGraph({} as never)).rejects.toThrow(/Save failed/);
  });

  it('keeps the plain error for a 409 whose body is not JSON at all', async () => {
    mockFetchJsonThrows(409);
    await expect(saveGraph({} as never)).rejects.toThrow(/Save failed/);
  });

  // A stem-less body cannot be retried: an empty `file` reads as "no address
  // given" on the route, which is the silent overwrite this refusal exists to
  // stop. It is reported as an ordinary failure instead.
  it('keeps the plain error for a taken-name 409 with no stem in it', async () => {
    mockFetch(409, { detail: { error: 'graph_exists', name: 'Something' } });
    await expect(saveGraph({} as never)).rejects.toThrow(/Save failed/);
  });

  it('throws a plain Error on every other failure', async () => {
    mockFetch(500, {});
    const err = await saveGraph({} as never).then(() => null, (e: unknown) => e);
    expect(err).toBeInstanceOf(Error);
    // Not the taken-name class: a 500 is a failure to report, not a question
    // to ask, and a caller narrowing on `instanceof` must not be handed one
    // for the other.
    expect(err).not.toBeInstanceOf(GraphExistsError);
    expect((err as Error).message).toMatch(/Save failed/);
  });
});

describe('listGraphs', () => {
  // The table above already covers the url and the failure. What is worth a
  // case of its own is `modified` being optional: the panel sorts on it, and
  // a backend older than the Graphs panel does not send it at all.
  it('carries rows through with and without modified', async () => {
    mockFetch(200, [
      { name: 'Alpha', file: 'alpha', modified: 1758000000 },
      { name: 'Beta', file: 'beta' },
    ]);
    const rows: SavedGraphSummary[] = await listGraphs();
    expect(rows[0].modified).toBe(1758000000);
    expect(rows[1].modified).toBeUndefined();
  });
});

describe('deleteGraph', () => {
  it('DELETEs the url-encoded name with the session token', async () => {
    const fetchMock = mockFetch(200, { deleted: true });
    expect(await deleteGraph('My Graph/v2')).toEqual({ deleted: true });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/graph/My%20Graph%2Fv2');
    expect(init.method).toBe('DELETE');
    expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
  });

  it('surfaces the 404 for a graph another tab already deleted', async () => {
    mockFetch(404, { detail: "Graph 'gone' not found" });
    await expect(deleteGraph('gone')).rejects.toThrow(/Graph 'gone' not found/);
  });

  it('surfaces the 409 naming both halves of a collision', async () => {
    mockFetch(409, { detail: 'both alpha.json and alpha.graph.json exist' });
    await expect(deleteGraph('alpha')).rejects.toThrow(/alpha\.graph\.json/);
  });

  it('falls back to the status text when the error body is not JSON', async () => {
    mockFetchJsonThrows(500);
    await expect(deleteGraph('alpha')).rejects.toThrow(/Delete failed/);
  });
});

describe('renameGraph', () => {
  it('POSTs from/to with the session token and returns the body', async () => {
    const fetchMock = mockFetch(200, { file: 'beta' });
    expect(await renameGraph('alpha', 'beta')).toEqual({ file: 'beta' });
    const [url, init] = fetchMock.mock.calls[0];
    // A fixed route, not a path segment: the name travels in the body, so
    // nothing here needs encoding the way deleteGraph's does.
    expect(url).toBe('/api/graph/rename');
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual({ from: 'alpha', to: 'beta' });
    expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
  });

  it('surfaces the 409 the server sends when the new name is taken', async () => {
    mockFetch(409, { detail: "A graph named 'beta' already exists" });
    await expect(renameGraph('alpha', 'beta')).rejects.toThrow(/already exists/);
  });

  it('surfaces the refusal of a reserved suffix', async () => {
    mockFetch(400, { detail: "'.graph' and '.layout' are reserved" });
    await expect(renameGraph('alpha', 'beta.graph')).rejects.toThrow(/reserved/);
  });

  it('falls back to the status text when the error body is not JSON', async () => {
    mockFetchJsonThrows(500);
    await expect(renameGraph('alpha', 'beta')).rejects.toThrow(/Rename failed/);
  });

  it('says a coded refusal in the active language (round 7)', async () => {
    useI18n.setState({ locale: 'zh-TW' });
    mockFetch(409, { detail: 'Graph exists', code: 'graph_name_taken', params: { name: 'beta' } });
    await expect(renameGraph('alpha', 'beta'))
      .rejects.toThrow(useI18n.getState().t('serverMessage.graphNameTaken', { name: 'beta' }));
    useI18n.setState({ locale: 'en' });
  });

  it('shows the server sentence for a code this build does not know', async () => {
    mockFetch(409, { detail: 'Graph exists, said newly', code: 'from_a_newer_server', params: {} });
    await expect(renameGraph('alpha', 'beta')).rejects.toThrow('Graph exists, said newly');
  });
});

describe('coded refusals on save and submit (round 7)', () => {
  it('words an empty name on save', async () => {
    mockFetch(400, { detail: 'A graph name cannot be empty', code: 'graph_name_empty', params: {} });
    await expect(saveGraph({ name: '', nodes: [], edges: [] } as never))
      .rejects.toThrow(useI18n.getState().t('serverMessage.graphNameEmpty'));
  });

  it('keeps the old save failure text without a code', async () => {
    mockFetch(400, { detail: 'something' });
    await expect(saveGraph({ name: 'x', nodes: [], edges: [] } as never)).rejects.toThrow('Save failed: mock');
  });

  it('words the cap refusal of a REST submit', async () => {
    mockFetch(503, { detail: 'cap', code: 'run_limit_reached', params: { running: 2, limit: 2 } });
    await expect(submitRun({ graph: { nodes: [], edges: [] } } as never))
      .rejects.toThrow(useI18n.getState().t('execution.refusal.runLimitReached', { running: 2, limit: 2 }));
  });
});

describe('resetWeights', () => {
  it('omits node_ids when no ids are provided', async () => {
    const fetchMock = mockFetch(200, { graph_id: 'g', scope: 'graph', evicted: 3 });
    const out = await resetWeights('g');
    expect(out).toEqual({ graph_id: 'g', scope: 'graph', evicted: 3 });
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ graph_id: 'g' });
  });

  it('omits node_ids when an empty array is provided', async () => {
    const fetchMock = mockFetch(200, {});
    await resetWeights('g', []);
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ graph_id: 'g' });
  });

  it('includes node_ids when a non-empty array is provided', async () => {
    const fetchMock = mockFetch(200, {});
    await resetWeights('g', ['n1', 'n2']);
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
      graph_id: 'g',
      node_ids: ['n1', 'n2'],
    });
  });

  it('throws on failure', async () => {
    mockFetch(500, {});
    await expect(resetWeights('g')).rejects.toThrow(/Reset weights failed/);
  });
});

describe('createPreset', () => {
  it('POSTs the payload and returns the created preset', async () => {
    const fetchMock = mockFetch(200, { name: 'p', nodes: [], edges: [] });
    const out = await createPreset({ name: 'p', nodes: [], edges: [] });
    expect((out as unknown as { name: string }).name).toBe('p');
    expect(fetchMock.mock.calls[0][0]).toBe('/api/presets/create');
  });

  it('surfaces the backend detail message on failure', async () => {
    mockFetch(400, { detail: 'name already exists' });
    await expect(createPreset({ name: 'p', nodes: [], edges: [] })).rejects.toThrow(
      /name already exists/,
    );
  });

  /**
   * #476. The name refusals answer `{detail: {code, ...fields}}` with
   * deliberately no `message` -- the sentence the user reads is the editor's,
   * in the user's language -- so the thrown error has to CARRY that dict.
   * `throw new Error(body.detail)` stringified it, and the toast read
   * `Export failed: [object Object]`.
   */
  it('throws an ApiError carrying the coded detail of a refused name', async () => {
    mockFetch(400, { detail: { code: 'name_separator', character: '/' } });
    const err = await createPreset({ name: 'a/b', nodes: [], edges: [] }).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(400);
    expect(errorDetail(err)).toEqual({ code: 'name_separator', character: '/' });
    expect((err as Error).message).not.toContain('[object Object]');
    // The message of a coded refusal IS the bare code, because the body
    // carries no prose. That is the seam: it is unreadable on purpose, and
    // the toolbar translates it (`exportFailureText`) rather than showing it.
    expect((err as Error).message).toBe('name_separator');
  });

  it('carries the 409 file-exists code and its filename', async () => {
    mockFetch(409, { detail: { code: 'preset_file_exists', filename: 'llm_preset.json' } });
    const err = await createPreset({ name: 'LLM Preset', nodes: [], edges: [] }).catch((e) => e);
    expect((err as ApiError).status).toBe(409);
    expect(errorDetail(err)).toEqual({
      code: 'preset_file_exists',
      filename: 'llm_preset.json',
    });
  });

  it('falls back to the status text when the error body has no detail', async () => {
    mockFetch(500, {});
    const err = await createPreset({ name: 'p', nodes: [], edges: [] }).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(500);
    expect((err as Error).message).toBe('mock');
  });

  it('falls back to the status text when the error body is not JSON', async () => {
    mockFetchJsonThrows(500);
    const err = await createPreset({ name: 'p', nodes: [], edges: [] }).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).body).toBeNull();
    expect((err as Error).message).toBe('mock');
  });
});


describe('Codex auth endpoints', () => {
  it('fetchCodexStatus GETs the status endpoint', async () => {
    const fetchMock = mockFetch(200, { status: 'logged_in', email: 'me@example.com' });
    await expect(fetchCodexStatus()).resolves.toEqual({
      status: 'logged_in',
      email: 'me@example.com',
    });
    expect(fetchMock).toHaveBeenCalledWith('/api/llm/codex/status');
  });

  it('fetchCodexStatus throws on failure', async () => {
    mockFetch(500, {});
    await expect(fetchCodexStatus()).rejects.toThrow(/Codex status failed/);
  });

  it('startCodexLogin POSTs with the auth token and returns auth_url', async () => {
    const fetchMock = mockFetch(200, { auth_url: 'https://auth.example' });
    await expect(startCodexLogin()).resolves.toEqual({ auth_url: 'https://auth.example' });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/llm/codex/login');
    expect(init.method).toBe('POST');
    expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
  });

  it('logoutCodex POSTs with the auth token', async () => {
    const fetchMock = mockFetch(200, { status: 'logged_out' });
    await expect(logoutCodex()).resolves.toEqual({ status: 'logged_out' });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/llm/codex/logout');
    expect(init.method).toBe('POST');
    expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
  });
});
describe('reloadNodes', () => {
  it('POSTs to /api/nodes/reload and returns the body', async () => {
    const fetchMock = mockFetch(200, { reloaded: true });
    const out = await reloadNodes();
    expect(out).toEqual({ reloaded: true });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/nodes/reload');
    expect(init.method).toBe('POST');
  });

  it('throws on failure', async () => {
    mockFetch(500, {});
    await expect(reloadNodes()).rejects.toThrow(/Reload failed/);
  });
});

describe('toggleCustomNode', () => {
  it('POSTs the filename and returns the body', async () => {
    const fetchMock = mockFetch(200, { enabled: false });
    await toggleCustomNode('my_node.py');
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/custom-nodes/toggle');
    expect(JSON.parse(init.body)).toEqual({ filename: 'my_node.py' });
  });

  it('throws on failure', async () => {
    mockFetch(500, {});
    await expect(toggleCustomNode('x')).rejects.toThrow(/Toggle failed/);
  });
});

// ── FormData upload endpoints ──

describe('uploadCustomNode', () => {
  it('POSTs a FormData with the file and returns the body', async () => {
    const fetchMock = mockFetch(200, { filename: 'x.py' });
    const file = new File(['code'], 'x.py');
    await uploadCustomNode(file);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/custom-nodes/upload');
    expect(init.method).toBe('POST');
    expect(init.body).toBeInstanceOf(FormData);
    expect((init.body as FormData).get('file')).toBe(file);
  });

  it('throws on failure', async () => {
    mockFetch(500, {});
    await expect(uploadCustomNode(new File([''], 'x'))).rejects.toThrow(/Upload failed/);
  });

  // #520: every refusal of a custom-node upload read "Upload failed: Bad
  // Request", including the ones that say what to change.
  it('surfaces the backend detail on failure', async () => {
    const detail = "File names cannot contain '?', which Windows does not allow.";
    mockFetch(400, { detail });
    await expect(uploadCustomNode(new File([''], 'what?.py'))).rejects.toThrow(detail);
  });

  it('falls back to a generic message when the error body is not JSON', async () => {
    mockFetchJsonThrows(500);
    await expect(uploadCustomNode(new File([''], 'x.py'))).rejects.toThrow(/Upload failed/);
  });
});

describe('uploadModelFile', () => {
  it('POSTs a FormData and returns the body', async () => {
    const fetchMock = mockFetch(200, { filename: 'm.pt', size: 10 });
    const file = new File(['weights'], 'm.pt');
    const out = await uploadModelFile(file);
    expect(out).toEqual({ filename: 'm.pt', size: 10 });
    expect(fetchMock.mock.calls[0][0]).toBe('/api/models/upload');
    expect((fetchMock.mock.calls[0][1].body as FormData).get('file')).toBe(file);
  });

  it('surfaces the backend detail on failure', async () => {
    mockFetch(413, { detail: 'file too large' });
    await expect(uploadModelFile(new File([''], 'm.pt'))).rejects.toThrow(/file too large/);
  });

  it('falls back to a generic message when the error body is not JSON', async () => {
    mockFetchJsonThrows(500);
    await expect(uploadModelFile(new File([''], 'm.pt'))).rejects.toThrow(/Upload failed/);
  });
});

describe('uploadImageFile', () => {
  it('POSTs a FormData and returns the body', async () => {
    const fetchMock = mockFetch(200, { filename: 'i.png', size: 4 });
    const file = new File(['img'], 'i.png');
    const out = await uploadImageFile(file);
    expect(out).toEqual({ filename: 'i.png', size: 4 });
    expect(fetchMock.mock.calls[0][0]).toBe('/api/images/upload');
  });

  it('surfaces the backend detail on failure', async () => {
    mockFetch(413, { detail: 'image too large' });
    await expect(uploadImageFile(new File([''], 'i.png'))).rejects.toThrow(/image too large/);
  });

  it('falls back to a generic message when the error body is not JSON', async () => {
    mockFetchJsonThrows(500);
    await expect(uploadImageFile(new File([''], 'i.png'))).rejects.toThrow(/Upload failed/);
  });
});

// ── DELETE endpoints ──

describe('delete endpoints', () => {
  const cases: Array<{
    name: string;
    fn: (f: string) => Promise<unknown>;
    url: string;
    errorRe: RegExp;
  }> = [
    {
      name: 'deleteCustomNode',
      fn: (f) => deleteCustomNode(f),
      url: '/api/custom-nodes/a%20b.py',
      errorRe: /Delete failed/,
    },
    {
      name: 'deleteModelFile',
      fn: (f) => deleteModelFile(f),
      url: '/api/models/a%20b.py',
      errorRe: /Delete failed/,
    },
    {
      name: 'deleteImageFile',
      fn: (f) => deleteImageFile(f),
      url: '/api/images/a%20b.py',
      errorRe: /Delete failed/,
    },
  ];

  for (const c of cases) {
    it(`${c.name} DELETEs the url-encoded filename`, async () => {
      const fetchMock = mockFetch(200, { deleted: true });
      await c.fn('a b.py');
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe(c.url);
      expect(init.method).toBe('DELETE');
      expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
    });

    it(`${c.name} throws on failure`, async () => {
      mockFetch(500, {});
      await expect(c.fn('x')).rejects.toThrow(c.errorRe);
    });
  }
});

// ── Download endpoints (blob → anchor click) ──

describe('download endpoints', () => {
  let createObjectURL: ReturnType<typeof vi.fn>;
  let revokeObjectURL: ReturnType<typeof vi.fn>;
  let clickSpy: ReturnType<typeof vi.spyOn>;
  let appendSpy: ReturnType<typeof vi.spyOn>;

  function mockFetchBlob(status: number, body: unknown) {
    const response = {
      ok: status >= 200 && status < 300,
      status,
      statusText: 'mock',
      json: async () => body,
      text: async () => '',
      blob: async () => new Blob(['data']),
    } as unknown as Response;
    g.fetch = vi.fn().mockResolvedValue(response) as unknown as typeof fetch;
    return g.fetch as unknown as ReturnType<typeof vi.fn>;
  }

  beforeEach(() => {
    createObjectURL = vi.fn().mockReturnValue('blob:mock-url');
    revokeObjectURL = vi.fn();
    // jsdom doesn't implement these; install spies we can assert against.
    (URL as unknown as { createObjectURL: unknown }).createObjectURL = createObjectURL;
    (URL as unknown as { revokeObjectURL: unknown }).revokeObjectURL = revokeObjectURL;
    // Don't actually navigate when the synthetic anchor is clicked.
    clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(() => {});
    appendSpy = vi.spyOn(document.body, 'appendChild');
  });

  afterEach(() => {
    clickSpy.mockRestore();
    appendSpy.mockRestore();
    delete (URL as unknown as { createObjectURL?: unknown }).createObjectURL;
    delete (URL as unknown as { revokeObjectURL?: unknown }).revokeObjectURL;
  });

  describe('downloadModelFile', () => {
    it('fetches a nested path, encoding each segment, and triggers a download', async () => {
      const fetchMock = mockFetchBlob(200, null);
      await downloadModelFile('runs/exp 1/model.pt');
      // Slashes preserved, each segment encoded.
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/models/download/runs/exp%201/model.pt',
      );
      expect(createObjectURL).toHaveBeenCalledTimes(1);
      expect(clickSpy).toHaveBeenCalledTimes(1);
      expect(revokeObjectURL).toHaveBeenCalledWith('blob:mock-url');
      // The anchor's download attribute is just the basename.
      const anchor = appendSpy.mock.calls[0][0] as HTMLAnchorElement;
      expect(anchor.download).toBe('model.pt');
      expect(anchor.href).toContain('blob:mock-url');
      // The transient anchor is removed from the DOM after clicking.
      expect(document.body.contains(anchor)).toBe(false);
    });

    it('uses the whole filename as the download name when there is no slash', async () => {
      mockFetchBlob(200, null);
      await downloadModelFile('model.pt');
      const anchor = appendSpy.mock.calls[0][0] as HTMLAnchorElement;
      expect(anchor.download).toBe('model.pt');
    });

    it('surfaces the backend detail on failure', async () => {
      mockFetchBlob(404, { detail: 'gone' });
      await expect(downloadModelFile('m.pt')).rejects.toThrow(/gone/);
      expect(clickSpy).not.toHaveBeenCalled();
    });

    it('falls back to a generic message when the error body is not JSON', async () => {
      const response = {
        ok: false,
        status: 500,
        statusText: 'mock',
        json: async () => {
          throw new SyntaxError('not json');
        },
        blob: async () => new Blob(['x']),
      } as unknown as Response;
      g.fetch = vi.fn().mockResolvedValue(response) as unknown as typeof fetch;
      await expect(downloadModelFile('m.pt')).rejects.toThrow(/Download failed/);
    });
  });

  describe('downloadImageFile', () => {
    it('fetches a nested path and triggers a download', async () => {
      const fetchMock = mockFetchBlob(200, null);
      await downloadImageFile('runs/img 1.png');
      expect(fetchMock).toHaveBeenCalledWith('/api/images/download/runs/img%201.png');
      expect(clickSpy).toHaveBeenCalledTimes(1);
      const anchor = appendSpy.mock.calls[0][0] as HTMLAnchorElement;
      expect(anchor.download).toBe('img 1.png');
    });

    it('surfaces the backend detail on failure', async () => {
      mockFetchBlob(404, { detail: 'no image' });
      await expect(downloadImageFile('i.png')).rejects.toThrow(/no image/);
    });

    it('falls back to a generic message when the error body is not JSON', async () => {
      const response = {
        ok: false,
        status: 500,
        statusText: 'mock',
        json: async () => {
          throw new SyntaxError('not json');
        },
        blob: async () => new Blob(['x']),
      } as unknown as Response;
      g.fetch = vi.fn().mockResolvedValue(response) as unknown as typeof fetch;
      await expect(downloadImageFile('i.png')).rejects.toThrow(/Download failed/);
    });
  });
});

// ── Runs (#120/#123/#124) ────────────────────────────────────────────────

describe('run endpoints', () => {
  it('exposes status vocabularies that mirror the backend', () => {
    expect([...ACTIVE_RUN_STATUSES]).toEqual(['queued', 'running', 'disconnected']);
    expect([...TERMINAL_RUN_STATUSES]).toEqual([
      'succeeded', 'failed', 'cancelled', 'interrupted',
    ]);
  });

  describe('getRun', () => {
    it('returns null for a run the server has never heard of', async () => {
      mockFetch(404, {});
      expect(await getRun('gone')).toBeNull();
    });

    it('throws on any other failure', async () => {
      mockFetch(500, {});
      await expect(getRun('x')).rejects.toThrow(/Failed to fetch run/);
    });
  });

  describe('listRuns', () => {
    // The run readers go through `apiFetch` (#132), which normalises the
    // init argument, so these assert the URL rather than the whole call.
    it('sends no query at all when nothing is narrowed', async () => {
      const fetchMock = mockFetch(200, { runs: [], total: 0, limit: 50, offset: 0 });
      await listRuns();
      expect(fetchMock.mock.calls[0][0]).toBe('/api/runs');
    });

    it('repeats ?status= per status rather than joining with commas', async () => {
      const fetchMock = mockFetch(200, { runs: [], total: 0, limit: 50, offset: 0 });
      await listRuns({ status: ['queued', 'running'], limit: 10, offset: 20 });
      expect(fetchMock.mock.calls[0][0]).toBe(
        '/api/runs?status=queued&status=running&limit=10&offset=20',
      );
    });

    it('throws when the list fails', async () => {
      mockFetch(503, {});
      await expect(listRuns()).rejects.toThrow(/Failed to list runs/);
    });
  });

  describe('cancelRun', () => {
    it('POSTs with the session token and returns the outcome', async () => {
      const fetchMock = mockFetch(200, { run_id: 'r1', status: 'running', cancelled: true });
      expect(await cancelRun('r1')).toEqual({
        run_id: 'r1', status: 'running', cancelled: true,
      });
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe('/api/runs/r1/cancel');
      expect(init.method).toBe('POST');
      expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
    });

    it('surfaces the backend detail on failure', async () => {
      mockFetch(404, { detail: 'run not found' });
      await expect(cancelRun('r1')).rejects.toThrow(/run not found/);
    });

    it('falls back to the status text when the error body is not JSON', async () => {
      mockFetchJsonThrows(500);
      await expect(cancelRun('r1')).rejects.toThrow(/Cancel failed/);
    });
  });

  describe('deleteRun', () => {
    it('DELETEs the run row with the session token', async () => {
      const fetchMock = mockFetch(200, { run_id: 'r1', deleted: true });
      expect(await deleteRun('r1')).toEqual({ run_id: 'r1', deleted: true });
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe('/api/runs/r1');
      expect(init.method).toBe('DELETE');
      expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
    });

    it('surfaces the 409 the server sends for a live run', async () => {
      mockFetch(409, { detail: 'queued or running; cancel it first' });
      await expect(deleteRun('r1')).rejects.toThrow(/cancel it first/);
    });

    it('falls back to the status text when the error body is not JSON', async () => {
      mockFetchJsonThrows(500);
      await expect(deleteRun('r1')).rejects.toThrow(/Delete failed/);
    });
  });

  describe('getRunEvents', () => {
    it('defaults to no query and passes the abort signal through', async () => {
      const fetchMock = mockFetch(200, { events: [], cursor: 0 });
      const controller = new AbortController();
      await getRunEvents('r1', { signal: controller.signal });
      expect(fetchMock).toHaveBeenCalledWith('/api/runs/r1/events', {
        signal: controller.signal,
      });
    });

    it('carries the cursor, the long-poll wait and the page limit', async () => {
      const fetchMock = mockFetch(200, { events: [], cursor: 7 });
      await getRunEvents('r1', { cursor: 7, wait: 25, limit: 100 });
      expect(fetchMock.mock.calls[0][0]).toBe(
        '/api/runs/r1/events?cursor=7&wait=25&limit=100',
      );
    });

    it('throws when the run vanishes mid-follow', async () => {
      mockFetch(404, {});
      await expect(getRunEvents('r1')).rejects.toThrow(/Failed to fetch run events/);
    });
  });

  describe('getRunMetrics', () => {
    it('fetches every series, or one by name', async () => {
      const fetchMock = mockFetch(200, { run_id: 'r1', names: [], metrics: [] });
      await getRunMetrics('r1');
      expect(fetchMock.mock.calls[0][0]).toBe('/api/runs/r1/metrics');
      await getRunMetrics('r1', 'train loss');
      expect(fetchMock.mock.calls[1][0]).toBe('/api/runs/r1/metrics?name=train%20loss');
    });

    it('throws when metrics are unavailable', async () => {
      mockFetch(500, {});
      await expect(getRunMetrics('r1')).rejects.toThrow(/Failed to fetch run metrics/);
    });
  });

  describe('getRunArtifacts', () => {
    it('fetches all artifacts, or one kind', async () => {
      const fetchMock = mockFetch(200, { run_id: 'r1', artifacts: [] });
      await getRunArtifacts('r1');
      expect(fetchMock.mock.calls[0][0]).toBe('/api/runs/r1/artifacts');
      await getRunArtifacts('r1', 'checkpoint');
      expect(fetchMock.mock.calls[1][0]).toBe('/api/runs/r1/artifacts?kind=checkpoint');
    });

    it('throws when artifacts are unavailable', async () => {
      mockFetch(404, {});
      await expect(getRunArtifacts('r1')).rejects.toThrow(/Failed to fetch run artifacts/);
    });
  });

  describe('downloadRunMetricsCsv', () => {
    let createObjectURL: ReturnType<typeof vi.fn>;
    let revokeObjectURL: ReturnType<typeof vi.fn>;
    let clickSpy: ReturnType<typeof vi.spyOn>;

    function mockFetchBlob(status: number, body: unknown) {
      const response = {
        ok: status >= 200 && status < 300,
        status,
        statusText: 'mock',
        json: async () => body,
        blob: async () => new Blob(['run_id,name\n']),
      } as unknown as Response;
      g.fetch = vi.fn().mockResolvedValue(response) as unknown as typeof fetch;
      return g.fetch as unknown as ReturnType<typeof vi.fn>;
    }

    beforeEach(() => {
      createObjectURL = vi.fn().mockReturnValue('blob:mock-url');
      revokeObjectURL = vi.fn();
      (URL as unknown as { createObjectURL: unknown }).createObjectURL = createObjectURL;
      (URL as unknown as { revokeObjectURL: unknown }).revokeObjectURL = revokeObjectURL;
      clickSpy = vi
        .spyOn(HTMLAnchorElement.prototype, 'click')
        .mockImplementation(() => {});
    });

    afterEach(() => {
      clickSpy.mockRestore();
      delete (URL as unknown as { createObjectURL?: unknown }).createObjectURL;
      delete (URL as unknown as { revokeObjectURL?: unknown }).revokeObjectURL;
    });

    it('asks for CSV and saves it under a run-scoped filename', async () => {
      const appendSpy = vi.spyOn(document.body, 'appendChild');
      const fetchMock = mockFetchBlob(200, null);
      await downloadRunMetricsCsv('abc123');
      expect(fetchMock).toHaveBeenCalledWith('/api/runs/abc123/metrics?format=csv');
      const anchor = appendSpy.mock.calls[0][0] as HTMLAnchorElement;
      expect(anchor.download).toBe('run-abc123-metrics.csv');
      expect(clickSpy).toHaveBeenCalledTimes(1);
      expect(revokeObjectURL).toHaveBeenCalledWith('blob:mock-url');
      expect(document.body.contains(anchor)).toBe(false);
      appendSpy.mockRestore();
    });

    it('surfaces the backend detail rather than downloading an error page', async () => {
      mockFetchBlob(404, { detail: 'run not found' });
      await expect(downloadRunMetricsCsv('nope')).rejects.toThrow(/run not found/);
      expect(clickSpy).not.toHaveBeenCalled();
    });

    it('falls back to a generic message when the error body is not JSON', async () => {
      const response = {
        ok: false,
        status: 500,
        statusText: 'mock',
        json: async () => {
          throw new SyntaxError('not json');
        },
        blob: async () => new Blob(['x']),
      } as unknown as Response;
      g.fetch = vi.fn().mockResolvedValue(response) as unknown as typeof fetch;
      await expect(downloadRunMetricsCsv('r1')).rejects.toThrow(/Download failed/);
    });
  });
});

// ── Sweeps (#140) ────────────────────────────────────────────────────────

describe('queued run submit (#775)', () => {
  const request = {
    graph: { nodes: [], edges: [], presets: [] },
    options: { target: { worker: 'gpu-box', devices: ['cuda:0', 'cuda:1'] }, device: 'cuda:0' },
    name: 'nightly',
  };

  it('posts the run with the session token and returns its id and status', async () => {
    const fetchMock = mockFetch(200, { run_id: 'r1', status: 'queued' });
    await expect(submitRun(request)).resolves.toEqual({ run_id: 'r1', status: 'queued' });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/runs');
    expect(init.method).toBe('POST');
    expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
    expect(new Headers(init.headers).get('Content-Type')).toBe('application/json');
    expect(JSON.parse(init.body)).toEqual(request);
  });

  it('throws the server sentence of a refused placement, status kept', async () => {
    mockFetch(400, { detail: "worker 'gpu-box' is not connected to this server" });
    const error = await submitRun(request).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 400, message: "worker 'gpu-box' is not connected to this server" });
  });
});

describe('memory estimate (#788)', () => {
  const estimate = { suggested_gib: 2.4, source: 'history', peak_bytes: 2147483648, from_run: 'r1' };

  it('posts the graph with the devices it would run on and returns the suggestion', async () => {
    const fetchMock = mockFetch(200, estimate);
    const graph = { nodes: [], edges: [] };
    const options = { device: 'cuda:1', target: { devices: ['cuda:1'] } };
    await expect(estimateMemory(graph, options)).resolves.toEqual(estimate);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/runs/estimate');
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual({ graph, options });
  });

  it('throws the server sentence for a malformed graph', async () => {
    mockFetch(400, { detail: 'graph.nodes is empty' });
    await expect(estimateMemory({}, {})).rejects.toThrow('graph.nodes is empty');
  });
});

describe('sweep endpoints', () => {
  const request = {
    base_graph: { nodes: [], edges: [], presets: [] },
    sweep_spec: {
      method: 'grid' as const,
      seed: null,
      samples: null,
      params: [{ node_id: 'train', param: 'epochs', values: [2, 4] }],
    },
    objective: { metric: 'loss', direction: 'minimize' as const },
    options: null,
    name: 'Epoch sweep',
    seed_variants: false,
  };

  it('creates a sweep with the exact backend request shape', async () => {
    const body = { sweep_id: 's1', state: 'running', variants: [] };
    const fetchMock = mockFetch(201, body);

    await expect(createSweep(request)).resolves.toBe(body);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/sweeps');
    expect(init.method).toBe('POST');
    expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
    expect(JSON.parse(init.body)).toEqual(request);
  });

  it('fetches a sweep detail by encoded id', async () => {
    const body = { sweep_id: 's one', state: 'finished', variants: [] };
    const fetchMock = mockFetch(200, body);
    await expect(getSweep('s one')).resolves.toBe(body);
    expect(fetchMock.mock.calls[0][0]).toBe('/api/sweeps/s%20one');
  });

  it('asks every active child to stop', async () => {
    const body = {
      sweep_id: 's1', state: 'cancelling', cancelled: 2,
      already_finished: 1, variants: [],
    };
    const fetchMock = mockFetch(200, body);
    await expect(cancelSweep('s1')).resolves.toBe(body);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/sweeps/s1/cancel');
    expect(init.method).toBe('POST');
    expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
  });

  it('surfaces the backend validation detail', async () => {
    mockFetch(400, { detail: 'grid sweep exceeds the 32-run cap' });
    await expect(createSweep(request)).rejects.toThrow(/32-run cap/);
  });

  it('reads a 422 validation list as one line per field, not [object Object]', async () => {
    mockFetch(422, {
      detail: [
        { type: 'int_type', loc: ['body', 'sweep_spec', 'seed'], msg: 'Input should be a valid integer', input: 'x' },
        { type: 'missing', loc: ['body', 'objective'], msg: 'Field required', input: {} },
      ],
    });
    await expect(createSweep(request)).rejects.toThrow(
      'sweep_spec.seed: Input should be a valid integer; objective: Field required',
    );
  });

  it('rejects a sweep the server does not know with its status kept', async () => {
    mockFetch(404, { detail: "sweep 'gone' not found" });
    const error = await getSweep('gone').catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 404, message: "sweep 'gone' not found" });
  });

  it('hands the abort signal to the sweep and metrics reads', async () => {
    const controller = new AbortController();
    const fetchMock = mockFetch(200, { sweep_id: 's1', run_id: 'r1', names: [], metrics: [] });
    await getSweep('s1', controller.signal);
    await getRunMetrics('r1', 'train_loss', controller.signal);
    expect(fetchMock.mock.calls[0][1]).toMatchObject({ signal: controller.signal });
    expect(fetchMock.mock.calls[1][0]).toBe('/api/runs/r1/metrics?name=train_loss');
    expect(fetchMock.mock.calls[1][1]).toMatchObject({ signal: controller.signal });
  });

  describe('downloadSweepCsv', () => {
    let clickSpy: ReturnType<typeof vi.spyOn>;

    beforeEach(() => {
      (URL as unknown as { createObjectURL: unknown }).createObjectURL =
        vi.fn().mockReturnValue('blob:sweep');
      (URL as unknown as { revokeObjectURL: unknown }).revokeObjectURL = vi.fn();
      clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    });

    afterEach(() => {
      clickSpy.mockRestore();
      delete (URL as unknown as { createObjectURL?: unknown }).createObjectURL;
      delete (URL as unknown as { revokeObjectURL?: unknown }).revokeObjectURL;
    });

    it('downloads the server comparison CSV with a sweep-scoped filename', async () => {
      const response = {
        ok: true,
        status: 200,
        statusText: 'ok',
        json: async () => ({}),
        blob: async () => new Blob(['rank,variant_index\n']),
        headers: new Headers({ 'content-type': 'text/csv; charset=utf-8' }),
      } as unknown as Response;
      g.fetch = vi.fn().mockResolvedValue(response) as unknown as typeof fetch;
      const appendSpy = vi.spyOn(document.body, 'appendChild');

      await downloadSweepCsv('s one');

      expect(g.fetch).toHaveBeenCalledWith('/api/sweeps/s%20one?format=csv');
      const anchor = appendSpy.mock.calls[0][0] as HTMLAnchorElement;
      expect(anchor.download).toBe('sweep-s one-comparison.csv');
      expect(clickSpy).toHaveBeenCalledOnce();
      expect(document.body.contains(anchor)).toBe(false);
      appendSpy.mockRestore();
    });

    it('does not download a non-CSV response', async () => {
      const response = {
        ok: true,
        status: 200,
        statusText: 'ok',
        json: async () => ({}),
        blob: async () => new Blob(['{}']),
        headers: new Headers({ 'content-type': 'application/json' }),
      } as unknown as Response;
      g.fetch = vi.fn().mockResolvedValue(response) as unknown as typeof fetch;

      await expect(downloadSweepCsv('s1')).rejects.toThrow(/CSV/);
      expect(clickSpy).not.toHaveBeenCalled();
    });
  });
});

// ── Optional packs / Package Center ──────────────────────────────────────

describe('pack endpoints', () => {
  /** Await a call that must fail, and hand back the PackApiError it threw. */
  async function packError(call: Promise<unknown>): Promise<PackApiError> {
    const err = await call.then(() => null, (e: unknown) => e);
    expect(err).toBeInstanceOf(PackApiError);
    return err as PackApiError;
  }

  describe('listPacks', () => {
    // The panel polls this route and maps over `packs`, `items`, `pip` and
    // `blocked_by` on every render, so an absent key has to arrive as an
    // empty list rather than as a crash halfway through a repaint.
    it('normalizes a sparse payload', async () => {
      const fetchMock = mockFetch(200, {
        packs: [{
          id: 'word-vectors', title: 'Word vectors',
          description: 'GloVe embeddings', install_mode: 'live',
        }],
        launch_mode: 'systemd',
      });
      const out = await listPacks();
      expect(fetchMock).toHaveBeenCalledWith('/api/packs');
      expect(out).toEqual({
        packs: [{
          id: 'word-vectors',
          title: 'Word vectors',
          description: 'GloVe embeddings',
          install_mode: 'live',
          status: 'not_installed',
          pip_ready: false,
          usable: false,
          depends_on: [],
          blocked_by: [],
          pip: [],
          items: [],
          size_bytes_total: 0,
          install_command: null,
        }],
        active_job: null,
        last_restart_job: null,
        // Absent is read as "allowed": the server is what actually refuses a
        // remote install, with a 403 the panel then reports.
        remote_install_allowed: true,
        // A launch mode outside {start, dev} is one nothing here can act on.
        launch_mode: 'unknown',
        // The opposite default, and deliberately so: a server that does not
        // say it can restart itself cannot, and the panel must show the
        // command rather than a button that answers 409.
        restart_available: false,
        gpu: null,
      });
    });

    // The other half of normalizing: a mapped payload is also a payload a
    // forgotten key can silently vanish from.
    it('carries a full payload through unchanged', async () => {
      mockFetch(200, {
        packs: [{
          id: 'gpu-torch', title: 'GPU PyTorch', description: 'CUDA wheels',
          install_mode: 'restart', status: 'partial', pip_ready: true,
          usable: false, depends_on: ['word-vectors'], blocked_by: ['word-vectors'],
          pip: [{ spec: 'torch==2.6.0' }],
          items: [{
            id: 'glove-6b-100d', kind: 'hf', repo_id: 'stanfordnlp/glove',
            url: null, size_bytes: 347116733, license: 'PDDL', status: 'downloading',
          }],
          size_bytes_total: 347116733,
          install_command: 'cdui install --gpu cu128',
        }],
        active_job: { job_id: 'j1', pack_id: 'gpu-torch' },
        last_restart_job: { job_id: 'j0', status: 'done' },
        remote_install_allowed: false,
        launch_mode: 'dev',
        restart_available: true,
        gpu: {
          detected_label: 'NVIDIA GeForce RTX 4080', recommended_variant: 'cu128',
          installed_variant: 'cpu', variants: ['cpu', 'cu128'],
          install_command: 'cdui install --gpu cu128',
        },
      });
      const out = await listPacks();
      expect(out.packs[0].items[0].status).toBe('downloading');
      expect(out.packs[0].pip).toEqual([{ spec: 'torch==2.6.0' }]);
      expect(out.packs[0].blocked_by).toEqual(['word-vectors']);
      expect(out.active_job).toEqual({ job_id: 'j1', pack_id: 'gpu-torch' });
      expect(out.last_restart_job).toEqual({ job_id: 'j0', status: 'done' });
      expect(out.remote_install_allowed).toBe(false);
      expect(out.launch_mode).toBe('dev');
      expect(out.restart_available).toBe(true);
      expect(out.gpu?.recommended_variant).toBe('cu128');
    });

    it('reads only a literal true as "this server can restart itself"', async () => {
      // The catalog is the ONE thing that decides whether the panel offers
      // an install-and-restart button, so a truthy stand-in for the key —
      // an older server's `null`, a proxy's `"1"` — must not be read as yes.
      mockFetch(200, { packs: [], restart_available: 'yes' });
      expect((await listPacks()).restart_available).toBe(false);
    });

    it('throws PackApiError with the status on 404', async () => {
      // What a server with no `/api/packs` route at all answers: FastAPI's
      // own not-found body. It is the ONE status the store reads as "this
      // build predates the Package Center".
      mockFetch(404, { detail: 'Not Found' });
      const err = await packError(listPacks());
      expect(err.status).toBe(404);
      expect(err.message).toBe('Not Found');
    });

    it('throws a plain PackApiError when the route exists but is disabled', async () => {
      // The 503 the backend raises when the Package Center is switched off:
      // a route that EXISTS and refused, which is an error to report rather
      // than a server to treat as pack-less.
      mockFetch(503, { detail: 'Package Center is not available' });
      const err = await packError(listPacks());
      expect(err.status).toBe(503);
      expect(err.message).toBe('Package Center is not available');
    });
  });

  describe('installPack', () => {
    it('posts the token header and omits undefined body keys', async () => {
      const fetchMock = mockFetch(202, { job_id: 'j1' });
      // `items: undefined` is what a caller spreading a partly filled options
      // object sends; it must not reach the wire as `items: null`.
      expect(
        await installPack('gpu-torch', {
          items: undefined, mode: 'restart', variant: 'cu128',
        }),
      ).toEqual({ job_id: 'j1' });
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe('/api/packs/gpu-torch/install');
      expect(init.method).toBe('POST');
      expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
      // No `items` key at all: omitting it is what means "the whole pack",
      // and the backend's InstallRequest forbids anything it did not declare.
      expect(JSON.parse(init.body)).toEqual({ mode: 'restart', variant: 'cu128' });
    });

    it('sends an empty object when the caller narrows nothing', async () => {
      const fetchMock = mockFetch(202, { job_id: 'j1' });
      await installPack('word-vectors');
      expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({});
    });

    it('surfaces 409 as PackApiError carrying the body', async () => {
      const body = { detail: 'an install is already running', job_id: 'j-running' };
      mockFetch(409, body);
      const err = await packError(installPack('word-vectors'));
      expect(err.status).toBe(409);
      expect(err.message).toBe('an install is already running');
      // The panel offers "follow that job instead", which needs its id.
      expect(err.body).toEqual(body);
    });

    it('falls back to the status text when the error body is not JSON', async () => {
      mockFetchJsonThrows(500);
      const err = await packError(installPack('word-vectors'));
      expect(err.status).toBe(500);
      expect(err.message).toBe('mock');
      expect(err.body).toBeNull();
    });
  });

  describe('cancelPackJob', () => {
    it('POSTs to the job with the session token', async () => {
      const fetchMock = mockFetch(200, { job_id: 'j1', cancelled: true });
      expect(await cancelPackJob('j1')).toEqual({ job_id: 'j1', cancelled: true });
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe('/api/packs/jobs/j1/cancel');
      expect(init.method).toBe('POST');
      expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
    });

    it('throws PackApiError when the job is already forgotten', async () => {
      mockFetch(404, { detail: "job 'j1' not found" });
      expect((await packError(cancelPackJob('j1'))).status).toBe(404);
    });
  });

  describe('getPackJobEvents', () => {
    it('passes cursor, wait, limit and the signal', async () => {
      const fetchMock = mockFetch(200, {
        job_id: 'j1', status: 'running', events: [], cursor: 7,
      });
      const controller = new AbortController();
      await getPackJobEvents('j1', {
        cursor: 7, wait: 25, limit: 100, signal: controller.signal,
      });
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/packs/jobs/j1/events?cursor=7&wait=25&limit=100',
        { signal: controller.signal },
      );
    });

    it('sends no query when following from the beginning', async () => {
      const fetchMock = mockFetch(200, {
        job_id: 'j1', status: 'done', events: [], cursor: 0,
      });
      const page = await getPackJobEvents('j1');
      expect(fetchMock).toHaveBeenCalledWith('/api/packs/jobs/j1/events', {
        signal: undefined,
      });
      expect(page.status).toBe('done');
    });

    it('throws PackApiError when the job is gone mid-follow', async () => {
      mockFetch(404, { detail: "job 'j1' not found" });
      expect((await packError(getPackJobEvents('j1'))).status).toBe(404);
    });
  });

  describe('removePackItem', () => {
    it('issues DELETE', async () => {
      const fetchMock = mockFetch(200, {
        pack_id: 'word-vectors', item_id: 'glove-6b-100d', removed: true,
      });
      expect(await removePackItem('word-vectors', 'glove-6b-100d')).toEqual({
        pack_id: 'word-vectors', item_id: 'glove-6b-100d', removed: true,
      });
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe('/api/packs/word-vectors/items/glove-6b-100d');
      expect(init.method).toBe('DELETE');
      expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
    });

    it('surfaces the 409 sent while a job targets the pack', async () => {
      mockFetch(409, { detail: 'an install is running', job_id: 'j1' });
      const err = await packError(removePackItem('word-vectors', 'glove-6b-100d'));
      expect(err.status).toBe(409);
      expect(err.body).toEqual({ detail: 'an install is running', job_id: 'j1' });
    });
  });
});

// ── Plugin Center ────────────────────────────────────────────────────────

describe('plugin center endpoints', () => {
  /** Await a call that must fail, and hand back the ApiError it threw. */
  async function apiErr(call: Promise<unknown>): Promise<ApiError> {
    const err = await call.then(() => null, (e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    return err as ApiError;
  }

  /** A complete inspection, so a test only states the field it is about. */
  function inspection(overrides: Partial<PluginInspection> = {}): PluginInspection {
    return {
      inspection_id: 'insp-1',
      expires_at: '2026-09-03T12:00:00Z',
      kind: 'github',
      mode: 'install',
      plugin_id: 'c1-tokenizer',
      catalog_id: null,
      official: true,
      source: 'CodefyUI/CodefyUI-Plugin-C1',
      url: 'https://github.com/CodefyUI/CodefyUI-Plugin-C1',
      ref: 'main',
      sha: 'abc123',
      name: 'Chapter 1',
      version: '1.0.0',
      description: 'Tokenizer nodes',
      homepage: 'https://example.invalid/c1',
      manifest: { id: 'c1-tokenizer', api_version: 5 },
      capabilities: ['network'],
      allowed_modules: ['requests'],
      python_deps: { requests: '>=2' },
      has_frontend: true,
      chapters: ['C1'],
      lessons: [],
      consent_required: true,
      installed: null,
      up_to_date: false,
      capabilities_added: ['network'],
      allowed_modules_added: ['requests'],
      warnings: [],
      path: null,
      source_form: null,
      digest: null,
      ...overrides,
    };
  }

  describe('ApiError', () => {
    it('keeps the status and the parsed body of a coded refusal', async () => {
      const body = { detail: { code: 'busy', job_id: 'j-running' } };
      mockFetch(409, body);
      const err = await apiErr(installPlugin({ inspection_id: 'insp-1' }));
      expect(err.status).toBe(409);
      // No `message` in the detail, so the code is the readable half of it.
      expect(err.message).toBe('busy');
      // The panel offers "follow that job instead", which needs its id.
      expect(err.body).toEqual(body);
    });

    it('prefers a coded detail\'s message over its code', async () => {
      mockFetch(409, {
        detail: { code: 'files_locked', message: 'a file is open', hint: 'close it' },
      });
      const err = await apiErr(uninstallPlugin('c1-tokenizer'));
      expect(err.message).toBe('a file is open');
    });

    it('reads a string detail as the message', async () => {
      // What a server with no `/api/plugins/catalog` route answers: FastAPI's
      // own not-found body. The ONE status the store reads as "this build
      // predates the Plugin Center".
      mockFetch(404, { detail: 'Not Found' });
      const err = await apiErr(listPluginCatalog());
      expect(err.status).toBe(404);
      expect(err.message).toBe('Not Found');
    });

    it('falls back to the status text when the body is not JSON', async () => {
      mockFetchJsonThrows(503);
      const err = await apiErr(listPluginCatalog());
      expect(err.status).toBe(503);
      expect(err.message).toBe('mock');
      expect(err.body).toBeNull();
    });

    it('falls back to the status text for a detail with neither key', async () => {
      // `400 {code: unknown_catalog_name, known: [...]}` without a code is not
      // a shape the backend sends, but a body this client cannot read must
      // still leave a message rather than "undefined".
      mockFetch(400, { detail: { known: ['c1-tokenizer'] } });
      const err = await apiErr(listPluginCatalog());
      expect(err.message).toBe('mock');
      expect(err.body).toEqual({ detail: { known: ['c1-tokenizer'] } });
    });

    // PackApiError is now a SUBCLASS of ApiError rather than the same class,
    // so packStore's `err instanceof PackApiError` narrowing keeps meaning
    // "a PACK call refused" instead of widening to every center at once.
    it('is what a pack refusal extends, and not the other way round', async () => {
      mockFetch(404, { detail: 'Not Found' });
      const packErr = await listPacks().then(() => null, (e: unknown) => e);
      expect(packErr).toBeInstanceOf(PackApiError);
      expect(packErr).toBeInstanceOf(ApiError);
      // Unchanged from before there was a base class.
      expect((packErr as Error).name).toBe('PackApiError');

      mockFetch(404, { detail: 'Not Found' });
      const pluginErr = await apiErr(listPluginCatalog());
      expect(pluginErr).not.toBeInstanceOf(PackApiError);
      expect(pluginErr.name).toBe('ApiError');
    });
  });

  // The unwrapper every plugin caller shares. A pack route answers a flat
  // body and is read with `err.body?.command`; a plugin route nests the same
  // kind of keys one level down, where that read finds nothing.
  describe('errorDetail', () => {
    it('hands back the coded object a plugin refusal nests', async () => {
      mockFetch(400, {
        detail: { code: 'consent_required', missing_capabilities: ['network'] },
      });
      const err = await apiErr(installPlugin({ inspection_id: 'insp-1' }));
      expect(errorDetail(err)).toEqual({
        code: 'consent_required', missing_capabilities: ['network'],
      });
    });

    it('answers null for a plain-text detail', async () => {
      // `{detail: "Not Found"}` carries no keys to read: the message is the
      // whole of it, and a caller must not get a string where it asked for a
      // record.
      mockFetch(404, { detail: 'Not Found' });
      expect(errorDetail(await apiErr(listPluginCatalog()))).toBeNull();
    });

    it('answers null for a body with no detail at all', async () => {
      // A pack-shaped body reaching a plugin caller: flat, so there is
      // nothing nested to return.
      const err = new ApiError(409, 'busy', { command: 'cdui update', job_id: 'j1' });
      expect(errorDetail(err)).toBeNull();
    });

    it('answers null for a list detail', async () => {
      // FastAPI's 422 puts a LIST under `detail`. It is an object by
      // `typeof`, and reading `.code` off it would be a silent undefined.
      const err = new ApiError(422, 'invalid', { detail: [{ loc: ['body'] }] });
      expect(errorDetail(err)).toBeNull();
    });

    it('answers null for anything that is not an ApiError', () => {
      expect(errorDetail(new Error('Failed to fetch'))).toBeNull();
      expect(errorDetail('consent_required')).toBeNull();
      expect(errorDetail(null)).toBeNull();
    });
  });

  describe('listPluginCatalog', () => {
    // The panel maps over `chapters`, `nodes` and `capabilities` on every
    // render, so an absent key has to arrive as an empty list rather than as
    // a crash halfway through a repaint.
    it('normalizes a sparse payload', async () => {
      const fetchMock = mockFetch(200, {
        entries: [{
          id: 'c1-tokenizer',
          name: 'Chapter 1',
          description: 'Tokenizer nodes',
          kind: 'github',
          source: 'CodefyUI/CodefyUI-Plugin-C1',
          homepage: 'https://example.invalid/c1',
        }],
      });
      const out = await listPluginCatalog();
      expect(fetchMock).toHaveBeenCalledWith('/api/plugins/catalog');
      expect(out).toEqual({
        entries: [{
          id: 'c1-tokenizer',
          name: 'Chapter 1',
          description: 'Tokenizer nodes',
          kind: 'github',
          official: false,
          // No status at all is a plugin nothing has installed.
          status: 'available',
          source_kind: null,
          source: 'CodefyUI/CodefyUI-Plugin-C1',
          repo: null,
          ref: null,
          sha: null,
          url: null,
          homepage: 'https://example.invalid/c1',
          version: null,
          installed_at: null,
          enabled: false,
          chapters: [],
          lessons: [],
          tags: [],
          nodes: [],
          node_count: 0,
          capabilities: [],
          trusted_modules: [],
          python_deps: {},
          has_frontend: false,
          consent_required: false,
          frontend_entry: null,
          job: null,
        }],
        active_job: null,
        // Absent is read as "allowed": the server is what actually refuses a
        // remote install, with a 403 the panel then reports.
        remote_install_allowed: true,
        generation: 0,
      });
    });

    it('derives enabled from the status when the server omits it', async () => {
      mockFetch(200, {
        entries: [
          { id: 'a', status: 'installed' },
          { id: 'b', status: 'disabled' },
          // An explicit false survives: only an ABSENT key is derived.
          { id: 'c', status: 'installed', enabled: false },
        ],
      });
      const out = await listPluginCatalog();
      expect(out.entries.map((e) => e.enabled)).toEqual([true, false, false]);
    });

    it('reads a value outside its union as the safe member', async () => {
      // A newer server's vocabulary must degrade to something the panel can
      // render, not arrive as an unhandled case: an unknown status is a
      // plugin the user may install, and an unknown kind has no source this
      // client could re-fetch.
      mockFetch(200, {
        entries: [{ id: 'a', status: 'quarantined', kind: 'sideloaded', source_kind: 'ftp' }],
      });
      const [entry] = (await listPluginCatalog()).entries;
      expect(entry.status).toBe('available');
      expect(entry.kind).toBe('external');
      expect(entry.source_kind).toBeNull();
    });

    // The other half of normalizing: a mapped payload is also a payload a
    // forgotten key can silently vanish from.
    it('carries a full payload through unchanged', async () => {
      const entry: PluginCatalogEntry = {
        id: 'c1-tokenizer',
        name: 'Chapter 1',
        description: 'Tokenizer nodes',
        kind: 'github',
        official: true,
        status: 'installed',
        source_kind: 'github_url',
        source: 'CodefyUI/CodefyUI-Plugin-C1',
        repo: 'CodefyUI/CodefyUI-Plugin-C1',
        ref: 'main',
        sha: 'abc123',
        url: 'https://github.com/CodefyUI/CodefyUI-Plugin-C1',
        homepage: 'https://example.invalid/c1',
        version: '1.0.0',
        installed_at: '2026-09-01T10:00:00Z',
        enabled: true,
        chapters: ['C1'],
        lessons: ['C1L1'],
        tags: ['edu'],
        nodes: ['Tokenizer'],
        node_count: 3,
        capabilities: ['network'],
        trusted_modules: ['requests'],
        python_deps: { requests: '>=2' },
        has_frontend: true,
        consent_required: false,
        frontend_entry: 'index.js',
        job: { job_id: 'j1', status: 'running', current_step: 'download' },
      };
      mockFetch(200, {
        entries: [entry],
        active_job: {
          job_id: 'j1', plugin_id: 'c1-tokenizer', kind: 'install',
          status: 'running', current_step: 'download',
        },
        remote_install_allowed: false,
        generation: 7,
      });
      const out = await listPluginCatalog();
      expect(out.entries).toEqual([entry]);
      expect(out.active_job).toEqual({
        job_id: 'j1', plugin_id: 'c1-tokenizer', kind: 'install',
        status: 'running', current_step: 'download',
      });
      expect(out.remote_install_allowed).toBe(false);
      expect(out.generation).toBe(7);
    });
  });

  describe('inspectPluginSource', () => {
    it('POSTs the source with the session token', async () => {
      const fetchMock = mockFetch(200, inspection());
      const out = await inspectPluginSource('CodefyUI/CodefyUI-Plugin-C1');
      expect(out).toEqual(inspection());
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe('/api/plugins/inspect');
      expect(init.method).toBe('POST');
      expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
      expect(JSON.parse(init.body)).toEqual({
        source: 'CodefyUI/CodefyUI-Plugin-C1',
      });
    });

    it('surfaces the 400 a source it could not parse answers', async () => {
      const body = { detail: { code: 'unknown_catalog_name', known: ['c1-tokenizer'] } };
      mockFetch(400, body);
      const err = await apiErr(inspectPluginSource('c1-tokeniser'));
      expect(err.status).toBe(400);
      expect(err.message).toBe('unknown_catalog_name');
      expect(err.body).toEqual(body);
    });

    // The review card maps over four of these arrays on every repaint and
    // slices `installed.sha` down to seven characters. An absent key has to
    // arrive as an empty list, or the consent screen crashes halfway through
    // rendering the thing it is asking the user to agree to.
    it('normalizes a sparse inspection', async () => {
      mockFetch(200, { inspection_id: 'insp-1', plugin_id: 'c1-tokenizer' });
      expect(await inspectPluginSource('c1-tokenizer')).toEqual({
        inspection_id: 'insp-1',
        expires_at: '',
        // Not said is not `builtin`: that is the narrower claim.
        kind: 'github',
        mode: 'install',
        plugin_id: 'c1-tokenizer',
        catalog_id: null,
        official: false,
        source: '',
        url: null,
        ref: null,
        sha: null,
        name: '',
        version: '',
        description: '',
        homepage: '',
        manifest: {},
        capabilities: [],
        allowed_modules: [],
        python_deps: {},
        has_frontend: false,
        chapters: [],
        lessons: [],
        consent_required: false,
        installed: null,
        up_to_date: false,
        capabilities_added: [],
        allowed_modules_added: [],
        warnings: [],
        path: null,
        source_form: null,
        digest: null,
      });
    });

    it("folds a builtin's absent sha and a legacy source_kind to null", async () => {
      // What the lockfile actually holds for an installed built-in pack: no
      // commit, because nothing was fetched from a repository, and a
      // `source_kind` written before that field had a vocabulary. The server
      // passes the dict through untouched, so this is the only place either
      // can be made safe to read.
      mockFetch(200, inspection({
        installed: {
          sha: null, version: '1.0.0', source_kind: '',
        } as unknown as PluginInspection['installed'],
      }));
      const out = await inspectPluginSource('c1-tokenizer');
      expect(out.installed).toEqual({
        sha: null,
        version: '1.0.0',
        capabilities: [],
        trusted_modules: [],
        // A record with no switch in it predates disabling: it is on.
        enabled: true,
        source_kind: null,
      });
    });

    it('reads a kind, a mode or a source_kind outside its union', async () => {
      mockFetch(200, inspection({
        kind: 'ftp' as PluginInspection['kind'],
        mode: 'repair' as PluginInspection['mode'],
        installed: {
          sha: 'abc123', version: '1.0.0', capabilities: [], trusted_modules: [],
          enabled: false, source_kind: 'ftp',
        } as unknown as PluginInspection['installed'],
      }));
      const out = await inspectPluginSource('c1-tokenizer');
      // A source this build cannot name is still one it can install from a
      // repository, and a mode it cannot name is a fresh install rather than
      // an update of nothing.
      expect(out.kind).toBe('github');
      expect(out.mode).toBe('install');
      expect(out.installed?.source_kind).toBeNull();
      // An explicit false survives: only an ABSENT switch is derived.
      expect(out.installed?.enabled).toBe(false);
    });

    it('reads a local source with its path, form and digest', async () => {
      mockFetch(200, inspection({
        kind: 'local', path: '/srv/usb/demo.zip', source_form: 'archive',
        digest: 'c'.repeat(64),
        installed: {
          sha: null, version: '0.1.0', capabilities: [], trusted_modules: [],
          enabled: true, source_kind: 'local_copy',
        },
      }));
      const out = await inspectPluginSource('/srv/usb/demo.zip');
      expect(out).toMatchObject({
        kind: 'local', path: '/srv/usb/demo.zip', source_form: 'archive',
        digest: 'c'.repeat(64),
      });
      expect(out.installed?.source_kind).toBe('local_copy');

      mockFetch(200, inspection({ kind: 'local', source_form: 'folder' }));
      expect((await inspectPluginSource('/srv/usb/demo')).source_form).toBe('folder');
    });

    it('reads a repository on another git host as kind git', async () => {
      mockFetch(200, inspection({
        kind: 'git', url: 'https://codeberg.org/a/b',
        installed: {
          sha: 'abc', version: '1.0.0', capabilities: [], trusted_modules: [],
          enabled: true, source_kind: 'git_url',
        },
      }));
      const out = await inspectPluginSource('https://codeberg.org/a/b');
      expect(out.kind).toBe('git');
      expect(out.installed?.source_kind).toBe('git_url');
    });

    it('drops a source form this build cannot name', async () => {
      mockFetch(200, inspection({
        kind: 'local', source_form: 'disk-image' as PluginInspection['source_form'],
      }));
      expect((await inspectPluginSource('/srv/usb/demo.dmg')).source_form).toBeNull();
    });
  });

  describe('installPlugin', () => {
    it('posts the request and omits undefined keys', async () => {
      const fetchMock = mockFetch(202, { job_id: 'j1' });
      // `trust_author: undefined` is what a caller spreading a partly filled
      // request sends; it must not reach the wire as `trust_author: null`.
      expect(
        await installPlugin({
          inspection_id: 'insp-1',
          accept_capabilities: ['network'],
          trust_author: undefined,
          force: undefined,
        }),
      ).toEqual({ job_id: 'j1' });
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe('/api/plugins/install');
      expect(init.method).toBe('POST');
      expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
      expect(JSON.parse(init.body)).toEqual({
        inspection_id: 'insp-1',
        accept_capabilities: ['network'],
      });
    });

    it('sends only the inspection id when the caller accepts nothing', async () => {
      const fetchMock = mockFetch(202, { job_id: 'j1' });
      await installPlugin({ inspection_id: 'insp-1' });
      expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
        inspection_id: 'insp-1',
      });
    });

    it('surfaces the consent refusal with what is missing', async () => {
      const body = {
        detail: { code: 'consent_required', missing_capabilities: ['network'] },
      };
      mockFetch(400, body);
      const err = await apiErr(installPlugin({ inspection_id: 'insp-1' }));
      expect(err.status).toBe(400);
      expect(err.body).toEqual(body);
    });
  });

  describe('updatePlugin', () => {
    it('reads a 202 as a job to follow', async () => {
      const fetchMock = mockFetch(202, { job_id: 'j2' });
      expect(await updatePlugin('c1-tokenizer')).toEqual({ kind: 'job', job_id: 'j2' });
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe('/api/plugins/c1-tokenizer/update');
      expect(init.method).toBe('POST');
      expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
    });

    it('reads a 200 up_to_date as nothing to do', async () => {
      mockFetch(200, { status: 'up_to_date', sha: 'abc123' });
      expect(await updatePlugin('c1-tokenizer')).toEqual({
        kind: 'up_to_date', sha: 'abc123',
      });
    });

    it('reads a 200 needs_consent as the inspection to show', async () => {
      const insp = inspection({ mode: 'update', up_to_date: false });
      mockFetch(200, {
        status: 'needs_consent',
        inspection: insp,
        capabilities_added: ['network'],
        allowed_modules_added: ['requests'],
      });
      expect(await updatePlugin('c1-tokenizer')).toEqual({
        kind: 'needs_consent',
        inspection: insp,
        capabilities_added: ['network'],
        allowed_modules_added: ['requests'],
      });
    });

    it('normalizes the inspection a needs_consent carries', async () => {
      // The same review card renders this as renders a fresh install's, so it
      // gets the same defaults rather than being trusted because it arrived
      // on a different route.
      mockFetch(200, {
        status: 'needs_consent',
        inspection: { inspection_id: 'insp-2', plugin_id: 'c1-tokenizer' },
      });
      const out = await updatePlugin('c1-tokenizer');
      if (out.kind !== 'needs_consent') throw new Error('not a consent answer');
      expect(out.inspection.capabilities).toEqual([]);
      expect(out.inspection.python_deps).toEqual({});
      expect(out.inspection.installed).toBeNull();
      expect(out.inspection.mode).toBe('install');
      // The two lists beside it default too, so the card can read either.
      expect(out.capabilities_added).toEqual([]);
      expect(out.allowed_modules_added).toEqual([]);
    });

    it('throws rather than guessing at a 200 that is neither shape', async () => {
      // Both guesses -- "there was nothing to do", "a job is running" -- would
      // leave the panel telling the user something that did not happen.
      mockFetch(200, { status: 'moved' });
      const err = await apiErr(updatePlugin('c1-tokenizer'));
      expect(err.status).toBe(200);
      expect(err.message).toContain('moved');
      expect(err.body).toEqual({ status: 'moved' });
    });

    it('throws on a 202 with no job to follow', async () => {
      // Falling back to '' would start a follower on `/jobs//events`, which
      // spends its retry budget and then reports the install as lost.
      mockFetch(202, {});
      const err = await apiErr(updatePlugin('c1-tokenizer'));
      expect(err.status).toBe(202);
      expect(err.message).toContain('job_id');
    });

    it('throws on an up_to_date with no sha', async () => {
      // "Up to date at ''" is a version the panel would show as fact.
      mockFetch(200, { status: 'up_to_date' });
      const err = await apiErr(updatePlugin('c1-tokenizer'));
      expect(err.message).toContain('sha');
    });

    it('encodes an id that needs it', async () => {
      const fetchMock = mockFetch(202, { job_id: 'j2' });
      await updatePlugin('scope/name');
      expect(fetchMock.mock.calls[0][0]).toBe('/api/plugins/scope%2Fname/update');
    });
  });

  describe('uninstallPlugin', () => {
    it('issues DELETE and reports what it left behind', async () => {
      const result = {
        id: 'c1-tokenizer',
        removed: true,
        tombstoned: false,
        files_removed: true,
        python_deps_left: ['requests'],
        uninstall_command: 'uv pip uninstall requests',
        reinstall_hint: 'cdui plugin install c1-tokenizer',
      };
      const fetchMock = mockFetch(200, result);
      expect(await uninstallPlugin('c1-tokenizer')).toEqual(result);
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe('/api/plugins/c1-tokenizer');
      expect(init.method).toBe('DELETE');
      expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
    });

    it('surfaces the 409 sent while a job targets the plugin', async () => {
      const body = { detail: { code: 'busy', job_id: 'j1' } };
      mockFetch(409, body);
      const err = await apiErr(uninstallPlugin('c1-tokenizer'));
      expect(err.status).toBe(409);
      expect(err.body).toEqual(body);
    });
  });

  describe('setPluginEnabled', () => {
    it('POSTs enable with the session token', async () => {
      const fetchMock = mockFetch(200, { id: 'c1-tokenizer', enabled: true });
      expect(await setPluginEnabled('c1-tokenizer', true)).toEqual({
        id: 'c1-tokenizer', enabled: true,
      });
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe('/api/plugins/c1-tokenizer/enable');
      expect(init.method).toBe('POST');
      expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
    });

    it('POSTs disable for the other half', async () => {
      const fetchMock = mockFetch(200, { id: 'c1-tokenizer', enabled: false });
      await setPluginEnabled('c1-tokenizer', false);
      expect(fetchMock.mock.calls[0][0]).toBe('/api/plugins/c1-tokenizer/disable');
    });
  });

  describe('getPluginJobEvents', () => {
    it('passes cursor, wait, limit and the signal', async () => {
      const fetchMock = mockFetch(200, {
        job_id: 'j1', status: 'running', events: [], cursor: 7,
      });
      const controller = new AbortController();
      await getPluginJobEvents('j1', {
        cursor: 7, wait: 25, limit: 100, signal: controller.signal,
      });
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/plugins/jobs/j1/events?cursor=7&wait=25&limit=100',
        { signal: controller.signal },
      );
    });

    it('sends no query when following from the beginning', async () => {
      const fetchMock = mockFetch(200, {
        job_id: 'j1',
        status: 'needs_restart',
        events: [{ type: 'needs_restart', cursor: 1, command: 'cdui start' }],
        cursor: 1,
      });
      const page = await getPluginJobEvents('j1');
      expect(fetchMock).toHaveBeenCalledWith('/api/plugins/jobs/j1/events', {
        signal: undefined,
      });
      expect(page.status).toBe('needs_restart');
      expect(page.events[0].command).toBe('cdui start');
    });

    it('throws when the job is gone mid-follow', async () => {
      mockFetch(404, { detail: "job 'j1' not found" });
      expect((await apiErr(getPluginJobEvents('j1'))).status).toBe(404);
    });
  });

  describe('cancelPluginJob', () => {
    it('POSTs to the job with the session token', async () => {
      const fetchMock = mockFetch(200, { job_id: 'j1', cancelled: true });
      expect(await cancelPluginJob('j1')).toEqual({ job_id: 'j1', cancelled: true });
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe('/api/plugins/jobs/j1/cancel');
      expect(init.method).toBe('POST');
      expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
    });

    it('throws when the job is already forgotten', async () => {
      mockFetch(404, { detail: "job 'j1' not found" });
      expect((await apiErr(cancelPluginJob('j1'))).status).toBe(404);
    });
  });
});

// ── Remaining branches: node docs, script gate, data files, sweep refusals ──

describe('fetchNodeDefinition', () => {
  it('GETs the url-encoded node name', async () => {
    const fetchMock = mockFetch(200, { node_name: 'Conv 2D' });
    expect(await fetchNodeDefinition('Conv 2D')).toEqual({ node_name: 'Conv 2D' });
    expect(fetchMock).toHaveBeenCalledWith('/api/nodes/Conv%202D');
  });

  it('throws on failure so the Docs tab keeps its local copy', async () => {
    mockFetch(404, {});
    await expect(fetchNodeDefinition('Gone')).rejects.toThrow(/Failed to fetch node definition/);
  });
});

describe('getRun success', () => {
  it('returns the run body on 200', async () => {
    mockFetch(200, { run_id: 'r1', status: 'running' });
    expect(await getRun('r1')).toEqual({ run_id: 'r1', status: 'running' });
  });
});

describe('validateScript', () => {
  it('POSTs the code with the session token and returns the verdict', async () => {
    const fetchMock = mockFetch(200, { ok: false, errors: ['import os'] });
    expect(await validateScript('import os')).toEqual({ ok: false, errors: ['import os'] });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/nodes/script/validate');
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual({ code: 'import os' });
    expect(new Headers(init.headers).get('X-CodefyUI-Token')).toBe('test-token');
  });

  it('throws only on a transport failure', async () => {
    mockFetch(500, {});
    await expect(validateScript('x = 1')).rejects.toThrow(/Script validation failed/);
  });
});

describe('sweep refusals (detailError)', () => {
  async function refusal(call: Promise<unknown>): Promise<ApiError> {
    const err = await call.then(() => null, (e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    return err as ApiError;
  }

  it('falls back to the status text when the body is not JSON', async () => {
    mockFetchJsonThrows(502);
    const err = await refusal(createSweep({} as never));
    expect(err.status).toBe(502);
    expect(err.message).toBe('Failed to create sweep: mock');
    expect(err.body).toBeNull();
  });

  it('treats a non-object JSON body as no body', async () => {
    mockFetch(500, 'boom');
    const err = await refusal(getSweep('s1'));
    expect(err.message).toBe('Failed to fetch sweep: mock');
    expect(err.body).toBeNull();
  });

  it('reads 422 entries with and without a loc or a msg', async () => {
    mockFetch(422, {
      detail: [
        { loc: ['body', 'axes', 0], msg: 'bad axis' },
        { loc: ['body'], msg: 'whole body' },
        { msg: 'no loc' },
        { loc: ['query', 'x'], code: 7 },
        null,
      ],
    });
    const err = await refusal(createSweep({} as never));
    expect(err.message).toBe(
      'axes.0: bad axis; whole body; no loc; query.x: {"loc":["query","x"],"code":7}; null',
    );
  });

  it('keeps the fallback for an empty detail list', async () => {
    mockFetch(422, { detail: [] });
    const err = await refusal(createSweep({} as never));
    expect(err.message).toBe('Failed to create sweep: mock');
  });

  it('cancelSweep reports a refusal', async () => {
    mockFetch(404, { detail: 'sweep not found' });
    const err = await refusal(cancelSweep('s1'));
    expect(err.status).toBe(404);
    expect(err.message).toBe('sweep not found');
  });

  it('downloadSweepCsv reports a refusal before reading any CSV', async () => {
    mockFetch(404, { detail: 'sweep not found' });
    const err = await refusal(downloadSweepCsv('s1'));
    expect(err.message).toBe('sweep not found');
  });
});

describe('saveGraph taken-name without a title', () => {
  it('uses the stem as the name when the server sends none', async () => {
    mockFetch(409, { detail: { error: 'graph_exists', file: 'mnist' } });
    const err = await saveGraph({} as never).then(() => null, (e: unknown) => e);
    expect(err).toBeInstanceOf(GraphExistsError);
    expect((err as GraphExistsError).file).toBe('mnist');
    expect((err as GraphExistsError).name).toBe('mnist');
  });
});

describe('exportGraph string detail', () => {
  it('surfaces a plain-string refusal', async () => {
    mockFetch(400, { detail: 'graph has a cycle' });
    await expect(exportGraph([], [])).rejects.toThrow('Export failed: graph has a cycle');
  });
});

describe('Codex login refusals', () => {
  it('startCodexLogin throws on failure', async () => {
    mockFetch(500, {});
    await expect(startCodexLogin()).rejects.toThrow(/Codex login failed/);
  });

  it('logoutCodex throws on failure', async () => {
    mockFetch(500, {});
    await expect(logoutCodex()).rejects.toThrow(/Codex logout failed/);
  });
});

describe('data files', () => {
  it('listDataFiles returns the listing', async () => {
    const fetchMock = mockFetch(200, [{ filename: 'a.csv', size: 3 }]);
    expect(await listDataFiles()).toEqual([{ filename: 'a.csv', size: 3 }]);
    expect(fetchMock).toHaveBeenCalledWith('/api/files');
  });

  it('listDataFiles throws on failure', async () => {
    mockFetch(500, {});
    await expect(listDataFiles()).rejects.toThrow(/Failed to list data files/);
  });

  it('uploadDataFile POSTs a form with the file', async () => {
    const fetchMock = mockFetch(200, { filename: 'a.csv', size: 3 });
    const file = new File(['x,y'], 'a.csv');
    expect(await uploadDataFile(file)).toEqual({ filename: 'a.csv', size: 3 });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/files/upload');
    expect(init.method).toBe('POST');
    expect((init.body as FormData).get('file')).toBeInstanceOf(File);
  });

  it('uploadDataFile surfaces the backend detail', async () => {
    mockFetch(400, { detail: 'too big' });
    await expect(uploadDataFile(new File([''], 'a.csv'))).rejects.toThrow('too big');
  });

  it('uploadDataFile falls back to the status text without a detail', async () => {
    mockFetch(400, {});
    await expect(uploadDataFile(new File([''], 'a.csv'))).rejects.toThrow('Upload failed: mock');
  });

  it('uploadDataFile falls back to the status text when the body is not JSON', async () => {
    mockFetchJsonThrows(502);
    await expect(uploadDataFile(new File([''], 'a.csv'))).rejects.toThrow('Upload failed: mock');
  });

  it('deleteDataFile DELETEs the url-encoded name', async () => {
    const fetchMock = mockFetch(200, { deleted: true });
    expect(await deleteDataFile('a b.csv')).toEqual({ deleted: true });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/files/a%20b.csv');
    expect(init.method).toBe('DELETE');
  });

  it('deleteDataFile throws on failure', async () => {
    mockFetch(500, {});
    await expect(deleteDataFile('a.csv')).rejects.toThrow(/Delete failed/);
  });

  describe('downloadDataFile', () => {
    let clickSpy: ReturnType<typeof vi.spyOn>;
    const createObjectURL = vi.fn();
    const revokeObjectURL = vi.fn();

    beforeEach(() => {
      createObjectURL.mockReset().mockReturnValue('blob:data-url');
      revokeObjectURL.mockReset();
      (URL as unknown as { createObjectURL: unknown }).createObjectURL = createObjectURL;
      (URL as unknown as { revokeObjectURL: unknown }).revokeObjectURL = revokeObjectURL;
      clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    });

    afterEach(() => {
      clickSpy.mockRestore();
      delete (URL as unknown as { createObjectURL?: unknown }).createObjectURL;
      delete (URL as unknown as { revokeObjectURL?: unknown }).revokeObjectURL;
    });

    function mockBlob(status: number, body: unknown) {
      const response = {
        ok: status >= 200 && status < 300,
        status,
        statusText: 'mock',
        json: async () => body,
        blob: async () => new Blob(['a,b']),
      } as unknown as Response;
      g.fetch = vi.fn().mockResolvedValue(response) as unknown as typeof fetch;
      return g.fetch as unknown as ReturnType<typeof vi.fn>;
    }

    it('encodes each path segment and downloads under the basename', async () => {
      const fetchMock = mockBlob(200, null);
      await downloadDataFile('sets/my data.csv');
      expect(fetchMock).toHaveBeenCalledWith('/api/files/download/sets/my%20data.csv');
      expect(clickSpy).toHaveBeenCalledTimes(1);
      const anchor = clickSpy.mock.instances[0] as unknown as HTMLAnchorElement;
      expect(anchor.download).toBe('my data.csv');
      expect(revokeObjectURL).toHaveBeenCalledWith('blob:data-url');
    });

    it('surfaces the backend detail', async () => {
      mockBlob(404, { detail: 'gone' });
      await expect(downloadDataFile('a.csv')).rejects.toThrow('gone');
      expect(clickSpy).not.toHaveBeenCalled();
    });

    it('falls back to the status text without a detail', async () => {
      mockBlob(404, {});
      await expect(downloadDataFile('a.csv')).rejects.toThrow('Download failed: mock');
    });

    it('falls back to the status text when the body is not JSON', async () => {
      mockFetchJsonThrows(502);
      await expect(downloadDataFile('a.csv')).rejects.toThrow('Download failed: mock');
    });
  });
});

describe('pack and plugin normalisation fallbacks', () => {
  it('listPacks reads an absent pack list as empty', async () => {
    mockFetch(200, {});
    expect((await listPacks()).packs).toEqual([]);
  });

  it('listPluginCatalog reads an absent entry list as empty', async () => {
    mockFetch(200, {});
    expect((await listPluginCatalog()).entries).toEqual([]);
  });

  it('a catalog entry with no id or status reads as an available, unnamed row', async () => {
    mockFetch(200, { entries: [{}] });
    const [entry] = (await listPluginCatalog()).entries;
    expect(entry.id).toBe('');
    expect(entry.status).toBe('available');
  });

  it('a sparse inspection keeps a builtin kind and a known installed source_kind', async () => {
    mockFetch(200, { kind: 'builtin', installed: { source_kind: 'local' } });
    const out = await inspectPluginSource('c1');
    expect(out.inspection_id).toBe('');
    expect(out.plugin_id).toBe('');
    expect(out.kind).toBe('builtin');
    expect(out.installed).toEqual({
      sha: null,
      version: '',
      capabilities: [],
      trusted_modules: [],
      enabled: true,
      source_kind: 'local',
    });
  });

  it('an installed record with no source_kind reads as null', async () => {
    mockFetch(200, { installed: { sha: 'abc', version: '1' } });
    expect((await inspectPluginSource('c1')).installed?.source_kind).toBeNull();
  });

  it('updatePlugin reports a refusal', async () => {
    mockFetch(409, { detail: 'busy' });
    await expect(updatePlugin('c1')).rejects.toBeInstanceOf(ApiError);
  });

  it('setPluginEnabled reports a refusal', async () => {
    mockFetch(404, { detail: 'no such plugin' });
    await expect(setPluginEnabled('c1', true)).rejects.toBeInstanceOf(ApiError);
  });
});
