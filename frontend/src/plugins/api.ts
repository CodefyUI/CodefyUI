/**
 * CodefyUIPluginAPI — the object handed to every plugin frontend entry.
 *
 * This is a public, versioned surface: changing or removing anything here
 * breaks installed plugins. Add, don't mutate; bump apiVersion on breaking
 * changes.
 */
import {
  useTabStore, lastCommitOrigin, documentChanged, tabHasUnsavedWork,
  type GraphDocument, type TabState,
} from '../store/tabStore';
import {
  openWorkspaceSavedGraph, saveWorkspaceGraph,
  type WorkspaceOpenSavedResult, type WorkspaceSaveRequest, type WorkspaceSaveResult,
} from './workspaceGraphs';
import { useNodeDefStore } from '../store/nodeDefStore';
import { useToastStore } from '../store/toastStore';
import type { ToastType } from '../store/toastStore';
import { useUIStore } from '../store/uiStore';
import { apiFetch } from '../api/_auth';
import { isAgentFileWrite, noticeAgentFileWrite } from '../components/Projects/agentModsWrite';
import {
  getRun, getRunMetrics, listRuns,
  type RunInfo as HostRunInfo, type RunListPage as HostRunListPage,
  type RunMetrics, type RunStatus as HostRunStatus,
  type RunSummary as HostRunSummary,
} from '../api/rest';
import type { NodeDefinition, WorkspaceSource } from '../types';
import { layoutAllTargetIds, layoutFitBounds, layoutTargetsChanged } from '../utils/autoLayout';
import { resolveUnboundDocument } from '../utils/openExample';
import { subgraphViewPath } from '../utils/subgraph';
import { MAX_WORKSPACE_GRAPH_BYTES, MAX_WORKSPACE_TABS } from '../utils/workspaceLimits';
import { definitionsWithDynamicPorts } from '../utils/livePorts';
import { applyGraphOps, type ApplyOutcome, type GraphOp, type OpResult } from './ops';
import { registerNodeRenderer, type PluginNodeRenderer } from './nodeRenderers';
import {
  panelKey, registerPluginPanel, removePluginPanel,
  type PluginPanelOptions,
} from './panels';
import { isSidePanelOpen, setSidePanelOpen } from './sideDock';
import {
  registerPluginToolbarButton, removePluginToolbarButton,
  type PluginToolbarButtonOptions,
} from './toolbarButtons';
import { subscribeExecutionEvents, type ExecutionEvent } from './executionEvents';

export interface ApplyResult {
  results: OpResult[];
  refs: Record<string, string>;
  node_count: number;
  edge_count: number;
}

export type SerializedGraph = ReturnType<
  ReturnType<typeof useTabStore.getState>['getSerializedGraph']
>;

export type { WorkspaceSource };

/**
 * The document a plugin hands `workspace.openGraphs`.
 *
 * Deliberately looser than `SerializedGraph`, which is the store's exact
 * RETURN type with every list non-optional: a plugin composes this object
 * itself, and the honest shape of "whatever a graph file holds" is two
 * required lists and a bag. Everything else is read defensively by the same
 * document reader a file load uses.
 */
export interface WorkspaceGraphInput {
  nodes: unknown[];
  edges: unknown[];
  presets?: unknown[];
  segmentGroups?: unknown[];
  subgraphs?: unknown[];
  name?: string;
  description?: string;
  /**
   * Graph-level run settings; `device` is read through `readGraphDevice`,
   * `seed` through `readGraphSeed`.
   */
  settings?: { device?: string; seed?: number };
  format_version?: unknown;
  [key: string]: unknown;
}

export interface WorkspaceOpenEntry {
  /** Shown on the tab. Stored whole; the tab bar ellipsises what will not fit. */
  title: string;
  graph: WorkspaceGraphInput;
  /** Default false. A read-only tab refuses plugin writes on both paths. */
  readOnly?: boolean;
  source?: WorkspaceSource;
  /** Default false: the tab is transient and is gone after a reload. */
  persist?: boolean;
}

export type WorkspaceOpenResult =
  | { tabId: string; revision: number }
  | { error: string; code: 'invalid_graph' | 'too_many_tabs' | 'too_large' };

export interface WorkspaceTabInfo {
  tabId: string;
  title: string;
  revision: number;
  readOnly: boolean;
  transient: boolean;
  source: WorkspaceSource | null;
  active: boolean;
  /** This tab's live block-editing context, whether or not it is active. */
  view: GraphView;
  /** apiVersion 7: closing it would ask -- `tabHasUnsavedWork`. */
  unsaved: boolean;
  /** apiVersion 7: the saved graph the tab is bound to, or null. */
  savedGraph: { name: string; file: string } | null;
}

export type WorkspaceSnapshot =
  | (WorkspaceTabInfo & { graph: SerializedGraph })
  | { error: 'unknown_tab' };

export interface WorkspaceApplyRequest {
  /** Defaults to the active tab. */
  tabId?: string;
  /** Omitted: no compare. Present and stale: nothing is written. */
  expectedRevision?: number;
  operations: GraphOp[];
  /** Default false. True: any failing op means nothing is committed. */
  atomic?: boolean;
}

export type WorkspaceConflict =
  | 'revision_mismatch' | 'read_only' | 'unknown_tab' | 'editing_subgraph';

export interface WorkspaceApplyResult extends ApplyResult {
  tabId: string;
  /** The tab's revision AFTER this call; unchanged on a conflict or a preflight failure. */
  revision: number;
  /**
   * False when nothing was written: a conflict, a failed `atomic` preflight,
   * or a batch that left the document exactly as it was -- which commits
   * nothing and adds no undo step even when every op in it succeeded (#397).
   */
  committed: boolean;
  conflict?: WorkspaceConflict;
}

export type WorkspaceEvent =
  | { type: 'graph'; tabId: string; revision: number; origin?: { pluginId: string } }
  | { type: 'tabs'; tabId: string; revision: number; removed: boolean }
  | { type: 'active-tab'; tabId: string; revision: number };

/**
 * Refusal for a legacy batch that would commit a top-level segment from
 * inside a block (#341 section 4.6).
 *
 * Written once and in the same voice as `'tab is read-only'` -- what is
 * wrong, not what to do about it. The contract does not freeze either
 * literal; both are read by people, not matched on.
 */
const SEGMENT_INSIDE_BLOCK_ERROR =
  'set_segment and remove_segment cannot apply while a block is open';

/**
 * The run statuses a plugin sees (apiVersion 3+). A `disconnected` row
 * (#783, a worker run waiting for its worker) reads as `running`: it is
 * still active, and the published contract has no other word for it, so
 * the host keeps it to itself rather than break every installed plugin.
 */
export type RunStatus = Exclude<HostRunStatus, 'disconnected'>;
export type RunSummary = Omit<HostRunSummary, 'status'> & { status: RunStatus };
export type RunInfo = Omit<HostRunInfo, 'status'> & { status: RunStatus };
export type RunListPage = Omit<HostRunListPage, 'runs'> & { runs: RunSummary[] };

/** *run* as a plugin sees it (see {@link RunStatus}). */
export function pluginRun<T extends HostRunSummary>(
  run: T,
): Omit<T, 'status'> & { status: RunStatus } {
  return run.status === 'disconnected' ? { ...run, status: 'running' } : { ...run, status: run.status };
}

/** A plugin's status filter for the server: `running` covers `disconnected`. */
function hostStatuses(status: readonly RunStatus[] | undefined): HostRunStatus[] | undefined {
  if (status === undefined) return undefined;
  return status.includes('running') ? [...status, 'disconnected'] : [...status];
}

export interface RunListOptions {
  status?: readonly RunStatus[];
  limit?: number;
  offset?: number;
}

/**
 * One opened block on the path from the graph to the canvas the user sees.
 *
 * Structurally the `SubgraphPathEntry` the shared derivation returns; declared
 * separately because the published contract (`contract.ts`) has to declare it
 * with no imports, and `contract.assert.ts` proves the two stay identical.
 */
export interface GraphViewLevel {
  subgraphId: string;
  /**
   * The block node that was entered, on the level above (2.8.10, still
   * apiVersion 5: additive). With the levels above it, this names a node's id
   * in a run, which `/api/execution/outputs` reads by (#621).
   */
  instanceId: string;
  /** The block's name, exactly as the breadcrumb bar shows it. */
  name: string;
}

/**
 * Where the user is looking, as `api.graph.getView()` answers (core#200 item 7).
 *
 * READ-ONLY, and read live: nothing here can be set through the plugin API, and
 * the object is a fresh snapshot of the moment it was asked for.
 */
export interface GraphView {
  /** 0 at the top level, 1 inside a block, 2 inside a block inside a block. */
  depth: number;
  /** The opened blocks, outermost first. Empty at the top level. */
  path: GraphViewLevel[];
  /** `depth === 0`, named so the common check reads as a sentence. */
  atTopLevel: boolean;
}

/** Derive a fresh view snapshot for any tab, including a background tab. */
export function graphViewOf(
  tab: Pick<TabState, 'subgraphStack' | 'subgraphs'> | null | undefined,
): GraphView {
  const path = subgraphViewPath(tab?.subgraphStack, tab?.subgraphs);
  return { depth: path.length, path, atTopLevel: path.length === 0 };
}

/**
 * The current view context, derived from the active tab's editing stack.
 *
 * Optional-chained through the tab because a plugin may call this at any time,
 * including from an activation that runs before the editor has restored its
 * tabs -- and `graphViewOf(undefined)` honestly reports the top level rather
 * than throwing inside third-party code.
 */
export function currentGraphView(): GraphView {
  // `getTab` rather than `getActiveTab`: the latter is typed as always
  // returning a tab (it asserts the lookup with `!`), so asking it would mean
  // casting the answer back to something that can be missing.
  const { activeTabId, getTab } = useTabStore.getState();
  return graphViewOf(getTab(activeTabId));
}

export interface CodefyUIPluginAPI {
  apiVersion: 7;
  pluginId: string;
  ui: {
    addFloatingWidget(opts: { id: string }): HTMLElement;
    toast(message: string, type?: ToastType): void;
    /** Register a dock panel; returns its stable container element. */
    addPanel(opts: PluginPanelOptions): HTMLElement;
    removePanel(id: string): void;
    /** Open or close one of this plugin's side panels (apiVersion 6). */
    setPanelOpen(id: string, open: boolean): boolean;
    isPanelOpen(id: string): boolean;
    /** Register a toolbar button; returns a remove fn. */
    addToolbarButton(opts: PluginToolbarButtonOptions): () => void;
    removeToolbarButton(id: string): void;
  };
  graph: {
    /** Always the WHOLE graph, from the top level down. See `getView`. */
    getGraph(): SerializedGraph;
    getNodeDefinitions(): NodeDefinition[];
    /**
     * Applies to the canvas the user has open, which is not always the top
     * level. See `getView` -- and `commitGraphOperations` below for why.
     */
    applyOperations(ops: GraphOp[]): ApplyResult;
    onGraphChanged(cb: () => void): () => void;
    /** Read-only: which level of the graph the user is looking at (#200 item 7). */
    getView(): GraphView;
  };
  /**
   * Tabs, snapshots and compare-and-swap writes -- requires apiVersion >= 5.
   *
   * Absent on an older editor rather than stubbed, so
   * `typeof api.workspace?.openGraphs === 'function'` is an honest check.
   */
  workspace: {
    openGraphs(
      entries: WorkspaceOpenEntry[],
      options?: { activate?: 'first' | 'last' | 'none' },
    ): WorkspaceOpenResult[];
    tabs(): WorkspaceTabInfo[];
    snapshot(tabId?: string): WorkspaceSnapshot;
    applyOperations(request: WorkspaceApplyRequest): WorkspaceApplyResult;
    onChanged(cb: (event: WorkspaceEvent) => void): () => void;
    /** apiVersion 7: save a tab as the toolbar's Save does, without dialogs. */
    saveGraph(request?: WorkspaceSaveRequest): Promise<WorkspaceSaveResult>;
    /** apiVersion 7: open a saved graph as a Graphs panel row does. */
    openSavedGraph(name: string, options?: { activate?: boolean }): Promise<WorkspaceOpenSavedResult>;
  };
  nodes: {
    /** Register a custom renderer for a node type's card body. Returns an unregister fn. */
    registerRenderer(nodeType: string, renderer: PluginNodeRenderer): () => void;
  };
  events: {
    /** Subscribe to run lifecycle events. Returns an unsubscribe fn. */
    onExecution(cb: (event: ExecutionEvent) => void): () => void;
  };
  runs: {
    list(opts?: RunListOptions): Promise<RunListPage>;
    get(id: string): Promise<RunInfo | null>;
    metrics(id: string, name?: string): Promise<RunMetrics>;
  };
  http: {
    fetch(url: string, init?: RequestInit): Promise<Response>;
  };
  storage: {
    get(key: string): string | null;
    set(key: string, value: string): void;
    remove(key: string): void;
  };
}

/** The two ops that write `segmentGroups`, which is top-level state. */
function isSegmentOp(op: GraphOp): boolean {
  return op.op === 'set_segment' || op.op === 'remove_segment';
}

function tabInfoOf(tab: TabState, activeTabId: string): WorkspaceTabInfo {
  return {
    tabId: tab.id,
    title: tab.name,
    revision: tab.revision,
    readOnly: tab.readOnly,
    transient: tab.transient,
    source: tab.source,
    active: tab.id === activeTabId,
    view: graphViewOf(tab),
    unsaved: tabHasUnsavedWork(tab),
    savedGraph: tab.currentGraphFile
      ? { name: tab.currentGraphName || tab.currentGraphFile, file: tab.currentGraphFile }
      : null,
  };
}

/**
 * Apply a plugin's batch to a NAMED tab, under a compare-and-swap (#341 4.4).
 *
 * The order of the refusals is the contract, and each returns without a side
 * effect: an unknown tab, then a read-only tab, then a tab whose canvas is
 * showing a block's insides, then a stale revision. Only after all four does
 * the pure reducer run, and only after `atomic`'s preflight does anything get
 * written.
 *
 * Conflicts are RETURNED, never thrown: the consumer treats a throw out of
 * this call as "the canvas may hold a partial update", which is the one thing
 * that is never true here.
 *
 * `refuseInsideBlock` is the ONE way the two callers differ, and it is not a
 * knob a plugin can reach: the workspace path refuses outright, and the legacy
 * path keeps writing the open canvas because that is what it has always done
 * and moving an installed plugin's writes out from under it is not a change to
 * make silently (see `commitGraphOperations`). "The open canvas" is the whole
 * of it, though: inside a block the legacy path refuses the two segment ops
 * and drops the reducer's segment outcome, because `segmentGroups` is the
 * GRAPH's list from in there and no legacy op ever wrote it before v5. Both
 * halves are below.
 */
function commitToTab(
  pluginId: string,
  request: WorkspaceApplyRequest,
  options: { refuseInsideBlock: boolean },
): WorkspaceApplyResult {
  const store = useTabStore.getState();
  const tabId = request.tabId ?? store.activeTabId;
  const tab = store.getTab(tabId);
  const empty = { results: [] as OpResult[], refs: {} as Record<string, string> };

  if (!tab) {
    return { ...empty, tabId, revision: 0, committed: false,
             conflict: 'unknown_tab', node_count: 0, edge_count: 0 };
  }
  // The counts on a refusal describe the tab as it stands, so a plugin that
  // logs them is not told the graph is empty when it is not.
  const counts = { node_count: tab.nodes.length, edge_count: tab.edges.length };
  if (tab.readOnly) {
    return { ...empty, ...counts, tabId, revision: tab.revision,
             committed: false, conflict: 'read_only' };
  }
  // Read again at the commit below. Past the branch this opens, a non-empty
  // stack can only be the legacy path: the workspace path has returned.
  const insideBlock = tab.subgraphStack.length > 0;
  if (insideBlock) {
    // While a block is open, `tab.nodes` / `tab.edges` are the BLOCK's
    // contents, and `snapshot()` answers with the flushed top level -- so a
    // workspace write here would land somewhere the plugin never read.
    // Refused rather than redirected: the plugin retries from a new snapshot
    // once the user steps back out (stepping out advances the revision). Read
    // this named tab again with `workspace.snapshot(tabId).view.atTopLevel`;
    // `graph.getView()` describes only the active tab.
    if (options.refuseInsideBlock) {
      return { ...empty, ...counts, tabId, revision: tab.revision,
               committed: false, conflict: 'editing_subgraph' };
    }
    // The legacy path goes on writing the open canvas -- except for the two
    // segment ops, which do not write the canvas at all. `enterSubgraph`
    // CAPTURES `segmentGroups` instead of swapping them, so a segment
    // committed from in here is a TOP-LEVEL overlay naming inner node ids: it
    // survives the exit, reaches the saved file, and draws nothing -- which
    // also means the user cannot remove it, the control being on the bubble.
    // `remove_segment` is the mirror, deleting a real top-level overlay the
    // user cannot even see from where they are standing.
    //
    // Refused whole-batch and shaped like the read-only refusal (#341 section
    // 4.6). Not a behaviour change for anybody: both ops are new in v5, so no
    // installed plugin sends them, and a batch without one is untouched.
    if (request.operations.some(isSegmentOp)) {
      return {
        ...counts, tabId, revision: tab.revision, committed: false,
        refs: {},
        results: request.operations.map((_, index) => ({
          index, ok: false, error: SEGMENT_INSIDE_BLOCK_ERROR,
        })),
      };
    }
  }
  if (
    request.expectedRevision !== undefined
    && request.expectedRevision !== tab.revision
  ) {
    return { ...empty, ...counts, tabId, revision: tab.revision,
             committed: false, conflict: 'revision_mismatch' };
  }

  const definitions = useNodeDefStore.getState().definitions;
  const outcome: ApplyOutcome = applyGraphOps(
    { nodes: tab.nodes, edges: tab.edges, segmentGroups: tab.segmentGroups },
    definitions,
    request.operations,
  );
  const applied = {
    tabId,
    results: outcome.results,
    refs: outcome.refs,
    node_count: outcome.nodes.length,
    edge_count: outcome.edges.length,
  };

  // The preflight `atomic` buys: the reducer already works on copies, so
  // "discard the outcome" is the whole implementation. The results are still
  // returned in full so the model can see WHICH op it got wrong -- but the
  // COUNTS come from the tab, because the outcome they would describe is the
  // one being thrown away (#396). Every return that commits nothing now says
  // the same thing the four refusals above say: the graph as it stands.
  if (request.atomic && outcome.results.some((r) => !r.ok)) {
    return { ...applied, ...counts, revision: tab.revision, committed: false };
  }

  // What the commit below writes. The legacy path inside a block writes the
  // open canvas and NOTHING else, which is what it did before v5 -- back then
  // it wrote only nodes and edges, and the reducer's segments fell on the
  // floor. They have to keep falling: `segmentGroups` is the GRAPH's list
  // while a block is open (`enterSubgraph` captures it rather than swapping
  // it), so committing the outcome would let `clear_graph` wipe every overlay
  // on a canvas the user is not looking at, and `remove_node` prune one whose
  // endpoint id an inner node happens to reuse. Neither is a canvas write, and
  // both reach the next save. The two ops that mean to write segments are
  // refused outright above; this is the same bar for the ops that would have
  // done it by accident.
  const written = {
    nodes: outcome.nodes,
    edges: outcome.edges,
    segmentGroups: insideBlock ? tab.segmentGroups : outcome.segmentGroups,
  };
  // A batch that leaves the document exactly as it was commits nothing
  // (#397). The reducer's `mutated` cannot be the judge of that on its own:
  // it is kept op by op, so it misses a batch whose ops cancel out -- a node
  // moved away and back -- and any op that writes without comparing first,
  // such as `clear_graph` on an empty canvas. Committing such a batch pushed
  // an undo step that restored what was already on screen, and pushing a
  // frame empties the redo stack. So the question is put to what would be
  // WRITTEN, by the rule the revision counter uses -- which is also what keeps
  // `committed: true` and "the revision moved" from disagreeing.
  if (!outcome.mutated || !documentChanged(tab, { ...tab, ...written })) {
    return { ...applied, ...counts, revision: tab.revision, committed: false };
  }

  // One snapshot, then one write: that is what makes a batch one Ctrl+Z.
  store.pushUndoSnapshotFor(tabId);
  store.commitDocument(tabId, {
    ...written,
    dirtyIds: outcome.dirtyIds,
    origin: { pluginId },
  });
  if (outcome.results.some((r) => r.ok && request.operations[r.index]?.op === 'auto_layout')) {
    fitViewToLayout(tabId, tab.nodes, outcome.nodes);
  }
  const after = useTabStore.getState().getTab(tabId)!;
  return { ...applied, revision: after.revision, committed: true };
}

/**
 * After a committed `auto_layout`, move the view the way the toolbar's Auto
 * Layout does (#401 item 3). A plugin has no viewport call of its own, so a
 * graph it laid out off screen used to leave the user looking at empty canvas.
 *
 * Only when a node the layout arranges was added, removed or moved. A batch
 * that sets a param and ends in `auto_layout`, on a graph already laid out,
 * leaves every node where it was, and a fit would pull a user who had zoomed
 * in back out for nothing.
 *
 * The request names the tab laid out and waits until that tab is on screen,
 * so a handler that lays out one tab and switches tabs in the same turn, in
 * either order, frames each tab by its own graph (#522). A tab in the
 * background is framed on its next visit, in place of the view it had before
 * the layout.
 *
 * Unlike the toolbar, no toast about unbound notes: Graph Copilot ends every
 * structural batch with `auto_layout`, so the warning would answer each batch.
 */
function fitViewToLayout(
  tabId: string,
  before: ApplyOutcome['nodes'],
  after: ApplyOutcome['nodes'],
): void {
  if (!layoutTargetsChanged(before, after)) return;
  const bounds = layoutFitBounds(after, layoutAllTargetIds(after));
  if (bounds) useUIStore.getState().requestLayoutFit(tabId, bounds);
}

/** The tab-addressed write path, as `api.workspace.applyOperations` exposes it. */
export function commitWorkspaceOperations(
  pluginId: string,
  request: WorkspaceApplyRequest,
): WorkspaceApplyResult {
  return commitToTab(pluginId, request, { refuseInsideBlock: true });
}

/**
 * Apply a plugin's batch to the canvas the user has open.
 *
 * `tab.nodes` / `tab.edges` are the canvas in FRONT OF THE USER, which while a
 * block is open are the block's insides rather than the graph -- so a batch
 * applied then lands inside the block, and `clear_graph` empties the block
 * instead of the graph (core#200 item 7).
 *
 * That is deliberately left as it stands (maintainer decision, 2026-08-12).
 * Changing where a write lands would silently redirect every installed plugin's
 * edits, and both answers are defensible; what was missing was any way for a
 * plugin to KNOW. So the gradual step is `api.graph.getView()` -- read-only
 * view context, above -- letting a plugin refuse, warn, or ask instead of
 * writing blind. A future revision can add an explicit write target on top of
 * it without having moved anybody's writes in the meantime.
 *
 * Note the asymmetry this leaves, and why `getView` matters: `getGraph()`
 * flushes and answers with the whole graph, so a plugin that reads, reasons and
 * writes can compute node ids that exist at the top level and apply them to a
 * canvas where they do not.
 *
 * Since v5 this is a thin shim over the tab-addressed path above: same target,
 * same undo semantics, same `ApplyResult` shape, and none of the conflict
 * channel -- a v1 plugin reads four keys and would not know what to do with a
 * fifth. It keeps `refuseInsideBlock: false` precisely to preserve the
 * behaviour this comment describes; `workspace.applyOperations` is where a
 * plugin gets the refusal instead. The ONE behaviour change v5 makes to an
 * installed plugin is the other one -- a read-only tab now refuses per op
 * instead of being written through (#341 section 4.6).
 *
 * The segment carve-out above is not a third: `set_segment` and
 * `remove_segment` are new in v5, so no installed plugin can send them, and
 * refusing them inside a block keeps a top-level overlay naming inner node
 * ids out of the saved file.
 */
export function commitGraphOperations(ops: GraphOp[], pluginId = ''): ApplyResult {
  const result = commitToTab(pluginId, { operations: ops }, { refuseInsideBlock: false });
  if (result.conflict === 'read_only') {
    return {
      results: ops.map((_, index) => ({
        index, ok: false, error: 'tab is read-only',
      })),
      refs: {},
      node_count: result.node_count,
      edge_count: result.edge_count,
    };
  }
  return {
    results: result.results,
    refs: result.refs,
    node_count: result.node_count,
    edge_count: result.edge_count,
  };
}

function subscribeGraphChanged(cb: () => void): () => void {
  let prevTabId = useTabStore.getState().activeTabId;
  let prevTab = useTabStore.getState().tabs.find((t) => t.id === prevTabId);
  return useTabStore.subscribe((state) => {
    const tab = state.tabs.find((t) => t.id === state.activeTabId);
    // `subgraphs` belongs here alongside nodes and edges (core#200 item 3):
    // it is part of what `graph.getGraph()` answers with, so renaming a block
    // or editing its insides and stepping back out changes the bytes a plugin
    // would read while telling it nothing happened. Reference comparison, the
    // same as the other two -- every store action that touches the definition
    // list replaces it.
    // `graphDevice` and `seed` are part of the same answer: `getGraph()`
    // serializes them as `settings.device` and `settings.seed`, so a change
    // to either changes the bytes a plugin reads.
    const changed =
      state.activeTabId !== prevTabId
      || tab?.nodes !== prevTab?.nodes
      || tab?.edges !== prevTab?.edges
      || tab?.subgraphs !== prevTab?.subgraphs
      || tab?.graphDevice !== prevTab?.graphDevice
      || tab?.seed !== prevTab?.seed;
    prevTabId = state.activeTabId;
    prevTab = tab;
    if (changed) cb();
  });
}

function openWorkspaceGraphs(
  entries: WorkspaceOpenEntry[],
  options?: { activate?: 'first' | 'last' | 'none' },
): WorkspaceOpenResult[] {
  const results: WorkspaceOpenResult[] = [];
  const opened: string[] = [];

  for (const entry of entries) {
    const title = typeof entry?.title === 'string' ? entry.title.trim() : '';
    if (!title) {
      results.push({ error: 'openGraphs: title must be a non-empty string', code: 'invalid_graph' });
      continue;
    }
    let serialized: string;
    try {
      serialized = JSON.stringify(entry.graph);
    } catch {
      results.push({ error: 'openGraphs: graph is not JSON-serializable', code: 'invalid_graph' });
      continue;
    }
    const bytes = new TextEncoder().encode(serialized).byteLength;
    if (bytes > MAX_WORKSPACE_GRAPH_BYTES) {
      results.push({
        error: `openGraphs: the graph is ${Math.round(bytes / 1024 / 1024)} MiB; the limit is 8 MiB`,
        code: 'too_large',
      });
      continue;
    }
    // Before the read, because reading merges the presets the graph carries
    // that this server has never seen into the palette (`resolveExample`), and
    // nothing short of re-fetching the node definitions takes them out again:
    // an entry refused here must never reach it (#416). Against the live
    // count, so two entries in one call cannot both slip under a limit only
    // one of them fits -- each earlier entry's tab already exists.
    if (useTabStore.getState().tabs.length >= MAX_WORKSPACE_TABS) {
      results.push({
        error: `openGraphs: the editor already has ${MAX_WORKSPACE_TABS} tabs open`,
        code: 'too_many_tabs',
      });
      continue;
    }
    let doc: GraphDocument;
    try {
      doc = resolveUnboundDocument(entry.graph);
    } catch (error) {
      results.push({
        error: `openGraphs: ${error instanceof Error ? error.message : String(error)}`,
        code: 'invalid_graph',
      });
      continue;
    }

    const tabId = useTabStore.getState().createTab({ title, activate: false });
    const tooNew = useTabStore.getState().loadGraphDocumentInto(tabId, doc);
    // The install records that the tab matches what it opened, which lets an
    // unchanged graph close without asking. A plugin's graph may exist only in
    // the plugin's memory, so its tab keeps asking (`forgetTabMatch`, #596).
    useTabStore.getState().forgetTabMatch([tabId]);
    useTabStore.getState().setTabMeta(tabId, {
      // Either reason is enough: the plugin asked, or the document is from a
      // build this one does not understand.
      readOnly: entry.readOnly === true || tooNew,
      source: entry.source ?? null,
      transient: entry.persist !== true,
    });
    results.push({
      tabId,
      revision: useTabStore.getState().getTab(tabId)!.revision,
    });
    opened.push(tabId);
  }

  const activate = options?.activate ?? 'first';
  if (activate !== 'none' && opened.length > 0) {
    useTabStore.getState().setActiveTab(
      activate === 'last' ? opened[opened.length - 1] : opened[0],
    );
  }
  return results;
}

/**
 * One store subscription, diffed element-wise, fanned out as ordered events
 * (#341 section 4.5).
 *
 * The order -- added, changed, activated, removed -- is what lets a consumer
 * process a batch in one pass: a tab it is told about has already been
 * announced, and a tab it is told is gone was still there for everything
 * before it.
 */
function subscribeWorkspaceChanged(
  cb: (event: WorkspaceEvent) => void,
): () => void {
  let prevTabs = useTabStore.getState().tabs;
  let prevActive = useTabStore.getState().activeTabId;
  let alive = true;
  const unsubscribe = useTabStore.subscribe((state) => {
    if (!alive) return;
    const { tabs, activeTabId } = state;
    const before = new Map(prevTabs.map((t) => [t.id, t] as const));
    const after = new Map(tabs.map((t) => [t.id, t] as const));
    const events: WorkspaceEvent[] = [];

    for (const t of tabs) {
      if (!before.has(t.id)) {
        events.push({ type: 'tabs', tabId: t.id, revision: t.revision, removed: false });
      }
    }
    for (const t of tabs) {
      const was = before.get(t.id);
      if (was && was.revision !== t.revision) {
        // Read inside the notification, which is the only window the store
        // keeps it open for.
        const origin = lastCommitOrigin();
        events.push({
          type: 'graph', tabId: t.id, revision: t.revision,
          ...(origin ? { origin } : {}),
        });
      }
    }
    if (activeTabId !== prevActive) {
      events.push({
        type: 'active-tab', tabId: activeTabId,
        revision: after.get(activeTabId)?.revision ?? 0,
      });
    }
    for (const t of prevTabs) {
      if (!after.has(t.id)) {
        events.push({ type: 'tabs', tabId: t.id, revision: t.revision, removed: true });
      }
    }

    // Advanced BEFORE the fan-out: a callback is allowed to write to the
    // store, and a re-entrant notification must diff against what it sees.
    prevTabs = tabs;
    prevActive = activeTabId;

    for (const event of events) {
      try {
        cb(event);
      } catch (error) {
        // A plugin must never be able to break the store, and a callback that
        // throws once will throw on the next event too -- so it is dropped
        // rather than left to fire into a burst of drag events.
        console.error(
          '[CodefyUI] a plugin workspace.onChanged callback threw; unsubscribing it',
          error,
        );
        alive = false;
        unsubscribe();
        return;
      }
    }
  });
  return () => {
    alive = false;
    unsubscribe();
  };
}

/**
 * Warn when a plugin registers a renderer for a node type nothing will look up.
 *
 * `PluginNodeBridge` resolves a renderer by the node's namespaced type and
 * falls back to the stock card body on a miss, so one wrong character costs a
 * plugin its custom node body with no error and nothing in the console. The
 * shipped `official-template` bundle hit exactly that, registering
 * `official_template:MovingAverage` for a node the backend namespaces as
 * `official-template:MovingAverage`.
 *
 * WARNS and never refuses. The definition list is what the host happens to
 * know right now, a plugin may register for a builtin or for a node pack that
 * arrives later, and a registration the host threw away would be a far worse
 * failure than the one this catches. The guard's whole job is to say out loud
 * what would otherwise go nowhere in silence.
 */
function warnIfUnknownNodeType(pluginId: string, nodeType: string): void {
  const defs = useNodeDefStore.getState().definitions;
  // An empty list means "not loaded", which is not "absent": PluginHost's
  // waitForNodeDefinitions gives up after 15 s, and a slow /api/nodes must not
  // make every installed plugin warn about types that do exist.
  if (defs.length === 0) return;
  if (defs.some((d) => d.node_name === nodeType)) return;
  // The namespace is the one part a plugin author spells by hand, so an
  // otherwise-known node under a different namespace is worth naming outright.
  const corrected = nodeType.replace(/^[^:]+:/, `${pluginId}:`);
  const hint = corrected !== nodeType && defs.some((d) => d.node_name === corrected)
    ? ` Did you mean "${corrected}"? A plugin's node namespace is its manifest`
      + ' id verbatim, hyphens included; only the Python import path is snake_cased.'
    : '';
  console.warn(
    `[plugins] ${pluginId}: registerRenderer("${nodeType}") names no known node`
    + ` type, so the renderer will never mount.${hint}`,
  );
}

/** Whether *url* names this page's own `/api/agent/...`. */
export function isOwnAgentRoute(url: unknown): boolean {
  const raw = typeof Request !== 'undefined' && url instanceof Request ? url.url : String(url);
  try {
    const resolved = new URL(raw, document.baseURI);
    return resolved.origin === window.location.origin
      && resolved.pathname.startsWith('/api/agent/');
  } catch {
    return false;
  }
}

export function buildPluginAPI(
  pluginId: string,
  getWidgetContainer: (id: string) => HTMLElement,
  trackCleanup?: (fn: () => void) => void,
): CodefyUIPluginAPI {
  const ns = (key: string) => `plugin:${pluginId}:${key}`;
  return {
    // Bumped for `workspace` and the six agent canvas ops (#341, #342). The
    // number is the only way a plugin can tell a host that has them from one
    // that does not: on a 2.0-to-2.4 editor `api.workspace` is simply
    // `undefined` -- never a stub whose methods throw -- and the documented
    // feature checks are `api.apiVersion >= 5` and
    // `typeof api.workspace?.openGraphs === 'function'`.
    // 6 added the side dock (`dock: 'side'`) and `ui.setPanelOpen` /
    // `ui.isPanelOpen`. Additive like every bump before it: a plugin checks
    // `api.apiVersion >= 6` before asking for a side panel, and an older
    // editor simply has neither member.
    apiVersion: 7,
    pluginId,
    ui: {
      addFloatingWidget: ({ id }) => getWidgetContainer(id),
      toast: (message, type = 'info') =>
        useToastStore.getState().addToast(message, type),
      addPanel: (opts) => {
        const element = registerPluginPanel(pluginId, opts);
        // Tracked so `teardownPlugins()` (dev hot-reload, and the unload path)
        // removes the panel even if the plugin never calls removePanel.
        trackCleanup?.(() => removePluginPanel(pluginId, opts.id));
        return element;
      },
      removePanel: (id) => removePluginPanel(pluginId, id),
      setPanelOpen: (id, open) => setSidePanelOpen(panelKey(pluginId, id), open),
      isPanelOpen: (id) => isSidePanelOpen(panelKey(pluginId, id)),
      addToolbarButton: (opts) => {
        const remove = registerPluginToolbarButton(pluginId, opts);
        trackCleanup?.(remove);
        return remove;
      },
      removeToolbarButton: (id) => removePluginToolbarButton(pluginId, id),
    },
    graph: {
      getGraph: () => useTabStore.getState().getSerializedGraph(),
      getNodeDefinitions: () => definitionsWithDynamicPorts(useNodeDefStore.getState().definitions),
      applyOperations: (ops) => commitGraphOperations(ops, pluginId),
      onGraphChanged: (cb) => {
        // Track the unsubscribe so the host can tear it down on a dev
        // hot-reload — otherwise re-activation would stack subscriptions.
        const unsubscribe = subscribeGraphChanged(cb);
        trackCleanup?.(unsubscribe);
        return unsubscribe;
      },
      getView: () => currentGraphView(),
    },
    workspace: {
      openGraphs: (entries, options) => openWorkspaceGraphs(entries, options),
      tabs: () => {
        const { tabs, activeTabId } = useTabStore.getState();
        return tabs.map((t) => tabInfoOf(t, activeTabId));
      },
      snapshot: (tabId) => {
        const state = useTabStore.getState();
        const tab = state.getTab(tabId ?? state.activeTabId);
        if (!tab) return { error: 'unknown_tab' };
        return {
          ...tabInfoOf(tab, state.activeTabId),
          graph: state.getSerializedGraphOf(tab),
        };
      },
      applyOperations: (request) => commitWorkspaceOperations(pluginId, request),
      onChanged: (cb) => {
        // Tracked like `onGraphChanged`'s, so a dev hot-reload does not stack
        // subscriptions.
        const unsubscribe = subscribeWorkspaceChanged(cb);
        trackCleanup?.(unsubscribe);
        return unsubscribe;
      },
      saveGraph: (request) => saveWorkspaceGraph(request),
      openSavedGraph: (name, options) => openWorkspaceSavedGraph(name, options),
    },
    nodes: {
      registerRenderer: (nodeType, renderer) => {
        warnIfUnknownNodeType(pluginId, nodeType);
        const unregister = registerNodeRenderer(nodeType, renderer);
        trackCleanup?.(unregister);
        return unregister;
      },
    },
    events: {
      onExecution: (cb) => {
        const unsubscribe = subscribeExecutionEvents(cb);
        trackCleanup?.(unsubscribe);
        return unsubscribe;
      },
    },
    // Read-only by design (see the contract). Every request goes through the
    // host's own API client, so the session token is attached where the host
    // attaches it, and nothing on this facade, or on anything it returns,
    // holds it. That is a convenience: plugin code runs in the editor page and
    // can reach the token another way (the reference's Trust model).
    runs: {
      list: async (opts = {}) => {
        const page = await listRuns({ ...opts, status: hostStatuses(opts.status) });
        return { ...page, runs: page.runs.map(pluginRun) };
      },
      get: async (id) => {
        const run = await getRun(id);
        return run === null ? null : pluginRun(run);
      },
      metrics: (id, name) => getRunMetrics(id, name),
    },
    http: {
      // A GET to this server's /api/agent/ (project files, data files) carries
      // the session token too: those reads take it at route level, and the
      // token only goes to this page's own origin (round 6 H5).
      // A write into mods/ (`mods_consent_required: true`) is told to the
      // editor at once: the chip's mods icon and a toast that opens the
      // trust prompt (round 6, round 3). The plugin gets the response as is.
      fetch: async (url, init) => {
        const response = await apiFetch(url, init, { authenticate: isOwnAgentRoute(url) });
        if (isAgentFileWrite(url, init)) void noticeAgentFileWrite(response.clone());
        return response;
      },
    },
    storage: {
      get: (key) => window.localStorage.getItem(ns(key)),
      set: (key, value) => window.localStorage.setItem(ns(key), value),
      remove: (key) => window.localStorage.removeItem(ns(key)),
    },
  };
}
