import type { ErrorHint } from '../utils/errorHints';
import { create, type StateCreator } from 'zustand';
import { applyNodeChanges, applyEdgeChanges } from '@xyflow/react';
import type { Node, Edge, NodeChange, EdgeChange, Connection } from '@xyflow/react';
import {
  generateId,
  buildFlowNode,
  buildNoteNode,
  isBypassable,
  resolveSerializedEdges,
  resolveSerializedNodes,
  migrateStaleEdgeStrokes,
  presetCardDefinition,
} from '../utils';
import {
  useNodeDefStore,
  rememberNodeSecrets,
  rememberPresetNodeSecrets,
  rememberedPresetSecrets,
  rememberedSecrets,
} from './nodeDefStore';
import { forgetViewport } from '../utils/viewportMemory';
import { withoutOccupants } from '../utils/occupiedInput';
import { staleEdges } from '../utils/livePorts';
import { idbAvailable } from '../utils/idb';
import { withParamDefaults, withSubgraphParamDefaults } from '../utils/paramDefaults';
import { readSnapshot, writeSnapshot } from './tabPersistence';
import { autoLayout, autoLayoutWithTargets, nodesBoundingBox, type LayoutMode } from '../utils/autoLayout';
import type { NodeData, NodeDefinition, PresetDefinition, ExecutionStatus, OutputSummary, NodeProgress, SegmentGroup, SubgraphDefinition, WorkspaceSource } from '../types';
import {
  collapseSelection,
  definitionFromCanvas,
  expandInstance,
  instanceDefinition,
  normalizeSubgraphs,
  pruneStaleBoundaryEdges,
  reachableSubgraphIds,
  refreshInstances,
  sameSubgraphs,
  subgraphIdOf,
  SUBGRAPH_TYPE_PREFIX,
  triggerStarts, // for the block boundary helpers below
  runNodePrefix,
  type CollapseResult,
} from '../utils/subgraph';
import { ExecutionWebSocket } from '../api/ws';
import { isFormatTooNew } from '../utils/formatVersion';
import { isRunSeed } from '../utils/graphSettings';
import { useToastStore } from './toastStore';
import { useUIStore } from './uiStore';
import { useI18n, type TranslationKey } from '../i18n';
import { useProjectStore } from './projectStore';
import { markParamEdit, paramEditContinues, paramEditKeepAlive } from './paramEditUndo';
import { pushRemovalStep } from './removalUndo'; // a deletion is one undo step
import { grownSwitchParams } from '../utils/switchNode';
import { fanInInputs, withSwitchFor } from '../utils/fanIn';
import {
  effectivePresets,
  mergeOwnedPresets,
  presetDefinitionName,
  withPresetDefaults,
} from '../utils/presetOwnership';

// ── Per-tab state ──

/**
 * What a log entry carries, mirroring the backend's `output_kind` (#117).
 * A plain string enum, not a closed union of everything the app will ever
 * render, so a later node pack can add its own kind; unknown kinds are
 * ignored by the panel rather than rendered wrong.
 */
export type LogKind = 'text' | 'image' | 'progress' | 'chart' | 'video';

/** Base64 media payload of a `kind: 'image'` entry. */
export interface LogImagePayload {
  /** Image subtype for the data URL (`png`, `svg+xml`, ...). */
  format: string;
  encoding: string;
  data: string;
  /** Output port the image came from, when the backend named one. */
  port?: string;
}

/**
 * Reference payload of a `kind: 'video'` entry (#310). Never the bytes —
 * one node_status event is capped at 128 KB, so the backend writes the
 * file under its media dir and ships where to find it; `url` is served by
 * `/api/media` with a real Content-Type (GETs are unauthenticated reads).
 */
export interface LogVideoPayload {
  /** POSIX-style path relative to the backend's media directory. */
  path: string;
  /** Same-origin URL a <video>/<img> element can point at directly. */
  url: string;
  format: string;
  fps?: number;
  frames?: number;
  width?: number;
  height?: number;
  bytes?: number;
  /** Output port the clip came from, when the backend named one. */
  port?: string;
}

/**
 * Chart spec of a `kind: 'chart'` entry (#130) — the payload a port declaring
 * `media=MEDIA_CHART` produced, verbatim.
 *
 * Deliberately NOT a discriminated union over `kind`: the backend's kinds are
 * open strings, so a pack can ship a fifth one, and a union would make that
 * payload unrepresentable rather than merely unrendered. `ChartView` switches
 * on `kind` and renders nothing for one it does not know.
 *
 * Every number here is finite by the producer's contract — run events are
 * serialised with `allow_nan=False`, so a NaN would already have become
 * `null` upstream. See `plugins/stats/README.md`.
 */
export interface LogChartPayload {
  kind: string;
  title?: string;
  x_label?: string;
  y_label?: string;
  /** Downsampling / substitution notice, shown under the title. */
  note?: string;
  /** `kind: 'bar'` */
  bars?: { label: string; value: number }[];
  /** `kind: 'line'` — each series' points are `[x, y]` pairs. */
  series?: { name: string; points: [number, number][] }[];
  /** `kind: 'scatter'` */
  points?: { x: number; y: number; label?: string; cluster?: number }[];
  /** `kind: 'heatmap'` */
  matrix?: number[][];
  row_labels?: string[];
  col_labels?: string[];
  /** Colour-scale bounds — the scale to read against, not the data's extent. */
  vmin?: number;
  vmax?: number;
  colormap?: string;
  /** Output port the chart came from, when the backend named one. */
  port?: string;
}

export interface LogEntry {
  timestamp: number;
  nodeId?: string;
  /**
   * The run id of the node inside a block or preset card that produced this
   * entry (`<card>/<node>`, #559). `nodeId` is then its outermost card, the
   * node the top level draws.
   */
  innerNodeId?: string;
  message: string;
  type: 'info' | 'error' | 'success';
  /**
   * Set on the one marker line a trimmed log starts with: how many earlier
   * lines were dropped to keep the log within `LOG_RETAIN` (perf-fe-logs).
   * Its `message` holds an English fallback for code that only reads text.
   */
  dropped?: number;
  /**
   * Structured payload kind (#117). Absent means a plain text message
   * (an app-generated line such as "Execution started"). Before #117
   * images and progress events were smuggled through `message` as
   * `__IMAGE__:` / `__PROGRESS__:` prefixed strings.
   */
  kind?: LogKind;
  /** Set when `kind === 'image'`. */
  image?: LogImagePayload;
  /** Set when `kind === 'progress'` — the raw progress event. */
  progress?: Record<string, any>;
  /** Set when `kind === 'chart'` (#130) — the spec to draw. */
  chart?: LogChartPayload;
  /** Set when `kind === 'video'` (#310) — the clip reference to play. */
  video?: LogVideoPayload;
  /**
   * On a node's error line, or a text line carrying a node warning: the
   * server's plain-language hint
   * (`core/error_hints.py`), drawn under the raw message.
   */
  hint?: ErrorHint;
}

/**
 * The newest lines a tab's log keeps (perf-fe-logs). A long training run can
 * print tens of thousands of lines; without a cap every append copied the
 * whole array (quadratic over the run) and the log grew without bound.
 * Ten thousand is far more than anyone scrolls back through, and keeps an
 * append, a copy of at most `LOG_RETAIN + LOG_TRIM_SLACK` entries, well under
 * a millisecond.
 */
export const LOG_RETAIN = 10_000;
/** Trim only once this many lines over the cap: one trim per thousand appends, not one per append. */
const LOG_TRIM_SLACK = 1_000;

/**
 * Append one entry, trimming the oldest lines once the log is over its cap.
 * The entry just appended is always kept. Ordinary lines go first, then
 * structured progress entries (the Training tab's series), and error lines
 * and lines carrying a hint last, each oldest first; a marker line at the top
 * counts what was dropped. The cap wins over errors: a run that prints more
 * than `LOG_RETAIN` errors keeps only the newest of them.
 */
export function appendLog(logs: LogEntry[], entry: LogEntry): LogEntry[] {
  const next = logs.concat(entry);
  return next.length > LOG_RETAIN + LOG_TRIM_SLACK + 1 ? trimLog(next) : next;
}

/** Eviction order: 0 goes first, 2 last. */
function evictionTier(e: LogEntry): number {
  if (e.type === 'error' || e.hint) return 2;
  if (e.kind === 'progress') return 1;
  return 0;
}

function trimLog(logs: LogEntry[]): LogEntry[] {
  const hasMarker = logs[0]?.dropped !== undefined;
  let dropped = hasMarker ? logs[0].dropped! : 0;
  const body = hasMarker ? logs.slice(1) : logs;
  let excess = body.length - LOG_RETAIN;
  // The newest entry (the one just appended) is never a candidate; LOG_RETAIN
  // is at least 1, so the candidates always cover the excess.
  const candidates = body.length - 1;
  const drop = new Uint8Array(body.length);
  for (let tier = 0; tier <= 2 && excess > 0; tier++) {
    for (let i = 0; i < candidates && excess > 0; i++) {
      if (!drop[i] && evictionTier(body[i]) === tier) {
        drop[i] = 1;
        excess -= 1;
        dropped += 1;
      }
    }
  }
  const kept = body.filter((_, i) => !drop[i]);
  const marker: LogEntry = {
    timestamp: kept[0]?.timestamp ?? Date.now(),
    message: `${dropped} earlier log lines were dropped`,
    type: 'info',
    dropped,
  };
  return [marker, ...kept];
}

interface UndoSnapshot {
  nodes: Node<NodeData>[];
  edges: Edge[];
  presets: PresetDefinition[];
  /**
   * Subgraph definitions (core#137). Collapse and expand change the graph
   * AND the definition list in one commit, so a snapshot that carried only
   * nodes/edges would undo a collapse into a canvas holding an instance node
   * whose definition had been taken away.
   */
  subgraphs: SubgraphDefinition[];
  /**
   * Teaching Inspector overlays (#200 item 2).
   *
   * Same argument as `subgraphs`, one field later: every action that takes a
   * node off the canvas ALSO prunes the segments naming it -- `deleteNode`,
   * `collapseSelectionToSubgraph`, `expandSubgraphInstance` -- because a
   * segment whose head or tail is gone can never resolve a path. A frame
   * without this field made that pruning one-way: undo put the node back and
   * left the overlay deleted, with nothing on screen to say a step had only
   * half happened. Since `segmentGroups` is persisted through save, the loss
   * then reached the file.
   *
   * `activeSegment` travels with the list because it points INTO it. Restoring
   * the groups alone brings the bubble back unfocused; restoring the highlight
   * alone leaves it naming a group that is not there. Every other site that
   * writes one writes both (`removeSegmentGroup`, `loadGraphDocument`, the two
   * subgraph actions), and a frame is no different.
   *
   * Cheap to carry, which is why it fits the shallow-snapshot budget
   * documented above `pushUndoSnapshot`: a group is three strings, so fifty
   * frames of overlays cost less than one node's params.
   */
  segmentGroups: SegmentGroup[];
  activeSegment: SegmentGroup | null;
  /**
   * Clear Canvas only (`documentFieldsOf`): the document fields a Clear
   * resets along with the graph, as they were. Absent from every other frame.
   */
  description?: TabState['description'];
  graphDevice?: TabState['graphDevice'];
  currentGraphFile?: TabState['currentGraphFile'];
  currentGraphName?: TabState['currentGraphName'];
  readOnly?: TabState['readOnly'];
}

/**
 * One level of "inside a subgraph" (core#137).
 *
 * Entering swaps the definition's contents into `tab.nodes`/`tab.edges` and
 * stashes what was there. Every existing canvas action -- drag, connect,
 * delete, undo -- then works inside a block with no changes at all, because
 * from their point of view nothing happened. The undo stacks travel with the
 * frame so an undo inside a block can never reach past its own boundary.
 */
interface SubgraphFrame {
  subgraphId: string;
  /**
   * The canvas id of the instance that was entered, at the level above
   * (#621). With the frames above it, this names the run's flattened ids: the
   * engine runs an inner node as `<instance>/<inner>`, and two copies of one
   * block hold the same inner ids, so the definition alone cannot say which.
   */
  instanceId: string;
  nodes: Node<NodeData>[];
  edges: Edge[];
  presets: PresetDefinition[];
  undoStack: UndoSnapshot[];
  redoStack: UndoSnapshot[];
  selectedNodeId: string | null;
  /**
   * The definition list as it stood on ENTRY.
   *
   * Leaving a block pushes ONE undo snapshot describing the whole visit, and
   * a snapshot restores `subgraphs` as well as nodes and edges -- so it needs
   * the pre-entry list, not the post-edit one. It is also what "did anything
   * actually change in there?" is answered against, which is how entering and
   * leaving without editing manages to push nothing at all.
   */
  subgraphs: SubgraphDefinition[];
  /**
   * The overlays as they stood on ENTRY (#200 item 2), for the same reason as
   * the list above: the exit frame describes the pre-entry state, and it now
   * carries overlays too.
   *
   * They are not per-level -- `enterSubgraph` leaves `segmentGroups` alone, so
   * a top-level overlay is simply not renderable while a block is open -- but
   * the actions inside a block still prune them: a `deleteNode` in there drops
   * any segment naming that inner node. That delete's own undo entry lives in
   * the inner stack, which is discarded on the way out, so without these two
   * fields the exit frame was the last chance to get the overlay back and did
   * not take it.
   */
  segmentGroups: SegmentGroup[];
  activeSegment: SegmentGroup | null;
}

const MAX_UNDO = 50;

/**
 * Batched execution updates: tabId -> nodeId -> patch (#125).
 *
 * The patch type itself lives in `nodeUpdateQueue`, which owns the frame
 * coalescing; the store only knows how to apply a batch. Imported as a type
 * so the module graph stays one-directional (queue -> store) at runtime.
 */
export type PendingNodeUpdates = Map<
  string,
  Map<string, import('./nodeUpdateQueue').PendingNodePatch>
>;

/**
 * The last run's status and progress for a node inside a block or preset
 * card, keyed by the id the run gives it (`blk/nest/mul`, #559). Painted onto
 * the node whenever its block is open, so two copies of one block, which hold
 * the same canvas ids, never show each other's state.
 */
export interface InnerRunState {
  executionStatus?: ExecutionStatus;
  error?: string;
  progress?: NodeProgress;
}

/**
 * Why a submitted run has not started (#680). `device`: it waits in its
 * device's FIFO, at `position` (1-based, null when the server cannot say).
 * `seed`: a canvas run waits on the process-wide lock that gives a seeded
 * run the process to itself.
 */
export type RunQueueInfo =
  | { reason: 'device'; device: string | null; position: number | null }
  | { reason: 'seed' };

export interface TabState {
  id: string;
  name: string;
  // Graph-level metadata carried through save/load (distinct from the tab
  // label `name`). `description` round-trips to the saved file;
  // `currentGraphFile` is the sanitized stem of the saved graph this tab is
  // bound to (set on load and on save), used to skip the overwrite warning
  // when re-saving the same graph.
  description: string;
  // The device this graph runs on. Written to the graph file as
  // `settings.device`. `null` means no assignment: a run follows the
  // browser's Settings device, and the saved file carries no device.
  // `seed` below is written beside it, as `settings.seed`.
  graphDevice: string | null;
  currentGraphFile: string | null;
  // The DISPLAY NAME of the graph inside that file -- what the Graphs panel
  // lists it as, and the string an in-place save has to write back.
  //
  // Stored beside the stem because it cannot be recovered from it:
  // `sanitizeGraphName` is lossy, so `My_Graph` could have come from "My
  // Graph", "My/Graph" or "My.Graph", and `POST /api/graph/save` writes the
  // whole payload -- `name` included -- into the file that `GET
  // /api/graph/list` reads it back out of. Sending the stem therefore does
  // not merely address the right file, it RENAMES the graph inside it: press
  // the toolbar's save icon on "My Graph" and both the panel row and the
  // toast say "My_Graph" from that moment on.
  //
  // Null means "this tab does not know its graph's name" -- a record written
  // by 2.8.0, which persisted the stem and nothing else. `saveActiveGraph`
  // answers that by asking, once, rather than by guessing.
  currentGraphName: string | null;
  // Project directory (absolute path) this tab's bound graph was last saved
  // into or loaded from. `null` for a tab never touched by a project save
  // (e.g. a brand-new tab, or one opened before any project was resolved).
  // Used by saveActiveGraph's cross-project refusal guard (ID10).
  projectOrigin: string | null;
  // True when the loaded graph's format_version is NEWER than this build
  // understands (ID8). The editor opens it read-only -- saveActiveGraph
  // refuses to write it -- so an older CodefyUI build can never
  // destructively down-save a newer file.
  readOnly: boolean;
  /**
   * Compare-and-swap token for this tab's document (#341).
   *
   * Starts at 1 and only ever climbs. It advances by exactly one whenever a
   * `set` changes this tab's `nodes`, `edges`, `subgraphs` or `segmentGroups`
   * -- four of the five fields an undo frame captures, which is to say "the
   * document". `activeSegment`, the fifth, is deliberately excluded: it is a
   * view choice about which stretch of the graph is highlighted, not the
   * document. Undo and redo advance it too: they restore older CONTENT, and
   * a plugin holding a revision from before the undo must not be told nothing
   * happened.
   *
   * "Changes" is by CONTENT, not by array reference, and that distinction is
   * the whole difficulty -- see `documentChanged`. React Flow rewrites the
   * nodes array for selection and for remeasuring a card, neither of which is
   * a document change, and a counter that climbed for those would expire a
   * plugin's compare-and-swap every time the user panned the canvas.
   *
   * No action sets this by hand. The store's `set` is wrapped once, in
   * `create()` below, so a mutating action added later cannot forget it. The
   * one exception is the persistence loader, which restores the number a tab
   * was saved with -- see `withRevisions`.
   */
  revision: number;
  /**
   * The `revision` at which this tab's document last matched a file (#596),
   * or null (absent on a tab object built without it) for "never". Written by
   * the two things that make the graph on screen the graph in a file: every
   * install of a document (`loadGraphDocumentInto`, the one door all readers
   * use) and a successful save (`markTabSaved`, at the revision the save
   * serialized). `fillParamDefaults` carries it along, because defaults the
   * node list fills in are nobody's edit. `forgetTabMatch` clears it where
   * no file is known to hold the graph: a graph a plugin opened, and a tab
   * whose file a Source Control operation rewrote or removed.
   *
   * `revision` only climbs, so anything that changes the document afterwards
   * -- an edit, an undo, entering a block, a plugin write -- leaves the two
   * different, and closing the tab asks again (`tabHasUnsavedWork`). Never
   * persisted: a tab restored after a reload has matched no file, as every
   * tab was treated before this field.
   */
  savedRevision?: number | null;
  /**
   * The saved graph the tab was bound to (`currentGraphFile`) when it last
   * matched one (`savedRevision`), or null for a match made while bound to
   * nothing -- an import, an example, a workspace file. A match made while
   * bound lapses when that binding is dropped: the Graphs panel's delete, a
   * rename onto that file, or another tab's Save As over it leaves the file
   * holding something else, so this graph is on screen only. A rename that
   * moves the binding keeps the match. Never persisted, like `savedRevision`.
   */
  savedFile?: string | null;
  /**
   * True for a tab a plugin opened without asking for it to survive a reload
   * (#341 section 4.8). Never persisted: `persistedTabsFor` skips the whole
   * record, and a tab that came BACK from storage is by definition not
   * transient.
   */
  transient: boolean;
  /** Who opened this tab, or null for one the user opened. */
  source: WorkspaceSource | null;
  // flow
  nodes: Node<NodeData>[];
  edges: Edge[];
  /** Portable preset definitions owned by this document. */
  presets: PresetDefinition[];
  /**
   * Subgraph definitions local to this graph (core#137). Instances reference
   * one by id, so two instances of a definition are the SAME block: editing
   * it changes both, which is the reuse a flattened preset cannot offer.
   */
  subgraphs: SubgraphDefinition[];
  /** Non-empty while the canvas is showing a subgraph's insides. */
  subgraphStack: SubgraphFrame[];
  selectedNodeId: string | null;
  presetModalNodeId: string | null;
  /**
   * Node whose *layers* editor is open, or null (core#199).
   *
   * Unrelated to `subgraphs` / `subgraphStack` above, which are graph nesting
   * (core#137). This one drives `components/LayersEditor`, a modal that edits
   * one SequentialModel node's `layers` JSON param — a list of neural-network
   * layers, not a nested graph. The two features shared the word "subgraph"
   * until the rename.
   */
  layersModalNodeId: string | null;
  /**
   * Node whose detail modal (#127) is open, or null. Transient like the other
   * two modal ids above — never persisted, so a reload lands on the canvas
   * rather than on top of a modal the user has no memory of opening.
   */
  nodeDetailNodeId: string | null;
  /**
   * Node whose visualization viewer is open, or null (core#324) -- the
   * heatmap or scatter modal an attention / embedding card opens from its
   * "View full" affordance. Store-driven for the same reason the three modal
   * ids above are: the viewer is rendered once at the app root by
   * `VizViewerModal`, outside the canvas, so a card that
   * `onlyRenderVisibleElements` (#162) unmounts while its viewer is up -- a
   * window resize, a browser zoom, Shift+L, Ctrl+Z -- no longer takes the
   * viewer down with it. Transient like the others.
   */
  vizModalNodeId: string | null;
  /**
   * Tab id the detail modal should open on, or null for its default (#129).
   * Set by the edge tooltip's "View stats" link; every other entry point
   * writes null, so a deep link never becomes sticky.
   */
  nodeDetailTab: string | null;
  /**
   * Port the modal was opened *about*, as `nodeId::port`, or null. Handed to
   * every tab so a list-of-ports tab can scroll to the one that was asked for.
   */
  nodeDetailPort: string | null;
  /**
   * Bumped on every `openNodeDetail` call. The modal watches it so a SECOND
   * deep link into the node it is already showing still lands: following
   * "View stats" from another edge into the same consumer changes neither the
   * node id nor the requested tab, and an effect keyed on those alone would
   * see nothing happen and leave the user on whatever tab they had wandered
   * to (#129).
   */
  nodeDetailRequest: number;
  // undo/redo
  undoStack: UndoSnapshot[];
  redoStack: UndoSnapshot[];
  // dirty tracking for partial re-execution
  dirtyNodeIds: Set<string>;
  // execution
  status: ExecutionStatus;
  logs: LogEntry[];
  ws: ExecutionWebSocket;
  // output summaries per node (for edge inspection)
  outputSummaries: Record<string, Record<string, OutputSummary>>;
  /**
   * Run state of the nodes inside blocks, by run id (#559). Not part of the
   * document: never saved, and cleared with the cards' statuses when a run
   * starts. Absent until a run reports a node inside a block.
   */
  innerRunStates?: Record<string, InnerRunState>;
  // Teaching Inspector state
  recordOutputs: boolean;
  lastRunId: string | null;
  /**
   * Set while the tab's run is submitted but waiting to start (#680): the
   * tab's `status` is `running` throughout, so Stop and the re-attach work
   * as for a started run, and this says why nothing is happening yet.
   * Session state, never saved; any `setTabStatus` clears it.
   */
  runQueue?: RunQueueInfo | null;
  // #121: highest event cursor this tab has rendered for `lastRunId`. Used
  // to resume an attach after a dropped socket without replaying history
  // that is already on screen. In-memory only — a page reload starts with
  // an empty log panel, so it re-attaches from 0 and replays everything.
  lastRunCursor: number;
  activeSegment: SegmentGroup | null;
  segmentGroups: SegmentGroup[];
  // A1: verbose / step-trace mode
  verboseMode: boolean;
  // A2: per-node weight persistence — graphId is a stable per-tab UUID
  // sent to the backend so NodeStateStore can key persistent layer weights
  // even if the tab is renamed or the user closes/reopens the workspace.
  graphId: string;
  weightsPersistent: boolean;
  // A3: gradient capture
  backwardMode: boolean;
  autoBackward: boolean;
  // core#134: reproducibility. `null` means "no seed" — the run uses
  // whatever entropy torch picks, which is the historical behaviour and
  // stays the default. A number makes the run reproducible: every node is
  // seeded from it and the engine executes serially.
  seed: number | null;
  deterministic: boolean;
}

/**
 * The per-tab switches a run reads. Derived from `TabState`, so it cannot
 * drift from the fields it names.
 */
export type TabRunSettings = Pick<
  TabState,
  | 'seed'
  | 'deterministic'
  | 'recordOutputs'
  | 'verboseMode'
  | 'weightsPersistent'
  | 'backwardMode'
  | 'autoBackward'
>;

/**
 * A tab's run settings, lifted off it.
 *
 * An object LITERAL against the annotated return type, so an eighth setting
 * added above is a compile error here rather than a field the workspace
 * exporter quietly stops writing. Its one caller is `exportWorkspace.ts`,
 * which used to list the seven fields by hand.
 */
export function runSettingsOf(tab: TabState): TabRunSettings {
  return {
    seed: tab.seed,
    deterministic: tab.deterministic,
    recordOutputs: tab.recordOutputs,
    verboseMode: tab.verboseMode,
    weightsPersistent: tab.weightsPersistent,
    backwardMode: tab.backwardMode,
    autoBackward: tab.autoBackward,
  };
}

/**
 * What `activeTabId` holds when no tab is open at all.
 *
 * The empty string rather than `null` so the field stays a `string` and the
 * ~30 selectors that compare against it (`t.id === s.activeTabId`) keep
 * working untouched: no tab id is ever empty, so every one of them simply
 * misses, which is the intended answer. `App` asks the same question once --
 * `tabs.some(t => t.id === activeTabId)` -- and renders the welcome screen
 * when it is false.
 */
export const NO_ACTIVE_TAB = '';

function createTabState(id: string, name: string): TabState {
  return {
    id,
    name,
    description: '',
    graphDevice: null,
    currentGraphFile: null,
    currentGraphName: null,
    projectOrigin: null,
    readOnly: false,
    revision: 1,
    savedRevision: null,
    savedFile: null,
    transient: false,
    source: null,
    nodes: [],
    edges: [],
    presets: [],
    subgraphs: [],
    subgraphStack: [],
    selectedNodeId: null,
    presetModalNodeId: null,
    layersModalNodeId: null,
    nodeDetailNodeId: null,
    nodeDetailTab: null,
    nodeDetailPort: null,
    vizModalNodeId: null,
    nodeDetailRequest: 0,
    undoStack: [],
    redoStack: [],
    dirtyNodeIds: new Set(),
    status: 'idle',
    logs: [],
    ws: new ExecutionWebSocket(),
    outputSummaries: {},
    recordOutputs: true,
    lastRunId: null,
    lastRunCursor: 0,
    activeSegment: null,
    segmentGroups: [],
    verboseMode: false,
    graphId:
      typeof crypto !== 'undefined' && 'randomUUID' in crypto
        ? crypto.randomUUID()
        : `graph-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`,
    // Off, so every run starts fresh the way an exported script does.
    weightsPersistent: false,
    backwardMode: false,
    autoBackward: false,
    seed: null,
    deterministic: false,
  };
}

/**
 * How many nodes this tab would take with it if it closed right now (#331).
 *
 * Counting `tab.nodes` alone is wrong while a block is open: `enterSubgraph`
 * SWAPS the graph's nodes out into a `subgraphStack` frame and puts the
 * definition's insides on the canvas, so a user standing inside a freshly
 * created (empty) block has `tab.nodes.length === 0` with a whole graph
 * stashed one level up. Every open frame is added back here for the same
 * reason `buildPersistedTab` flushes the stack before persisting: the tab is
 * the whole document, not the sub-canvas currently on screen.
 */
export function tabNodeCount(
  tab: Pick<TabState, 'nodes' | 'subgraphStack'>,
): number {
  return (
    (tab.nodes?.length ?? 0) +
    (tab.subgraphStack ?? []).reduce((n, frame) => n + frame.nodes.length, 0)
  );
}

/**
 * Is there anything in this tab to lose? One half of what the tab's close x
 * asks (#331); `tabHasUnsavedWork` below adds the other, whether it changed
 * since it last matched a file (`savedRevision`).
 *
 * Deliberately NOT derived from `dirtyNodeIds`. That set is the
 * partial-re-execution hint and answers a different question: `clearDirty`
 * empties it at the start of every run, and `addNode` never adds to it at
 * all — so a graph that was dragged together and run but never saved reads as
 * perfectly clean, which is exactly the tab whose loss hurts most. Whether the
 * tab still matches a file is `savedRevision`'s question, not this one: the
 * Import fill rule, the `.cduiworkspace` importer and exporter, and the
 * error-boundary backup (`workspaceBackup.ts`) ask only this.
 */
export function tabHasContent(
  tab: Pick<TabState, 'nodes' | 'edges' | 'subgraphs' | 'subgraphStack'>,
): boolean {
  if (tabNodeCount(tab) > 0) return true;
  // An edge or a leftover block definition without any node is not reachable
  // through normal editing, but it is still authored content — and a tab that
  // has one is not the "brand-new empty tab" the silent close is for.
  if (tab.edges?.length) return true;
  if (tab.subgraphs?.length) return true;
  return false;
}

/**
 * Would closing this tab lose work? Drives the confirm on the tab's close x
 * (#331, #596): a tab with content asks, unless its document is exactly what
 * it was when it was opened or last saved (`savedRevision === revision`) and
 * the file it matched still holds it (`savedFile`). Asking whether to discard
 * a graph the file holds read as "your save did not work".
 *
 * Errs towards asking: an undo back to the saved graph moves `revision` too,
 * and a revision cannot tell that from an edit. A step into or out of a block
 * moves it as well, but carries the match along (`updateTabKeepingFileMatch`):
 * what changes while a block is open moves the revision on its own.
 */
export function tabHasUnsavedWork(
  tab: Pick<
    TabState,
    'nodes' | 'edges' | 'subgraphs' | 'subgraphStack' | 'revision' | 'savedRevision' | 'savedFile' | 'currentGraphFile'
  >,
): boolean {
  if (!tabHasContent(tab)) return false;
  if (tab.savedRevision !== tab.revision) return true;
  // Matched while bound, and bound to nothing now: the file was deleted or
  // written over by another graph (see `savedFile`).
  return tab.savedFile != null && tab.currentGraphFile == null;
}

// ── Store ──

/**
 * A whole graph document, in the shape every reader of one already holds
 * after parsing a file (#200 items 4 and 8).
 *
 * Optional here means "the file may omit it", NOT "leave whatever the
 * previous graph left": `loadGraphDocument` writes every field either way.
 * That distinction is the bug this type exists to close -- opening an
 * example used to leave the previous graph's `description` on the tab
 * because the field was simply never mentioned on that path.
 */
export interface GraphDocument {
  nodes: Node<NodeData>[];
  edges: Edge[];
  /**
   * The saved-graph file the tab is bound to AFTER this load -- the file a
   * plain Save overwrites in place -- or null for "bound to nothing, so ask
   * where this should go" (#200 item 9).
   *
   * REQUIRED, and the only field here the caller does not read out of the
   * document: it is the reader's binding decision, and there is no safe
   * default for it. Omitting it meant "keep whatever the PREVIOUS graph was
   * bound to", which is how opening an example into a tab holding `foo.json`
   * made the next Save write the example over `foo.json` with no overwrite
   * warning. Required so the compiler asks every reader -- the two in
   * `Toolbar` always answered it (they assigned it right after the call);
   * the third, `openExample`, never knew there was a question.
   */
  boundFile: string | null;
  /**
   * The display name the file named by `boundFile` carries, which the tab
   * saves it back under. Null, or absent, for "the reader does not know".
   *
   * Optional where `boundFile` is required, and the asymmetry is the point.
   * Forgetting `boundFile` meant inheriting the PREVIOUS graph's save target
   * and overwriting a file nobody named -- silently, with no prompt, because
   * the prompt is skipped precisely when a tab claims to be bound -- and
   * only the compiler could catch that. Forgetting this one leaves the tab
   * bound to a file whose name it does not know, and `saveActiveGraph`
   * answers that by asking for a name. The mistake that costs a file is
   * required; the mistake that costs a question is not.
   *
   * That is also why the three readers that install UNBOUND documents --
   * `openExample`, `importGraphFile` and the plugin API -- need no line
   * here: with no file there is no name, and the action below enforces it.
   */
  boundName?: string | null;
  presets?: PresetDefinition[];
  subgraphs?: SubgraphDefinition[];
  segmentGroups?: SegmentGroup[];
  /**
   * Tab label to adopt. Absent/blank keeps the tab's current name -- a
   * saved graph is bound to its file by `currentGraphFile`, not by the tab
   * label, so `Toolbar`'s load path deliberately passes nothing here.
   */
  name?: string | null;
  description?: string;
  /**
   * The device the file assigns (`settings.device`, already validated by
   * `readGraphDevice`). Absent or null installs "no assignment", so a
   * previous graph's device never survives a load.
   */
  device?: string | null;
  /**
   * The run seed the file stores (`settings.seed`, already validated by
   * `readGraphSeed`). A number replaces the tab's seed. Absent or null
   * leaves the tab's seed alone, unlike `device`: a file written before
   * 2.8.9 carries no seed, and the tab's seed is the user's run setting, so
   * "set the seed, then open a graph" keeps the seed that was set.
   */
  seed?: number | null;
  /**
   * The document's raw `format_version` field, untrusted and unparsed. The
   * read-only verdict is computed inside the action rather than by the
   * caller, so a reader cannot forget the gate (ID8, #200 item 4).
   */
  formatVersion?: unknown;
  /**
   * How many things the server had to repair to read a graph stored as a
   * folder (an edge to a node whose file is gone, two files with one id...).
   * Nothing was written back: the install says so once and leaves the tab
   * unsaved, so the repaired graph reaches disk only when the user saves.
   */
  storageRepairs?: number;
}

/** One document write, as `commitDocument` applies it. */
export interface DocumentCommit {
  nodes: Node<NodeData>[];
  edges: Edge[];
  segmentGroups: SegmentGroup[];
  /** Node ids to add to the tab's partial-re-execution set. */
  dirtyIds: string[];
  /**
   * The plugin this write came from, for `workspace.onChanged`'s `origin`.
   * Lives only for the duration of this transition's listener fan-out.
   */
  origin?: { pluginId: string } | null;
}

interface TabStoreState {
  tabs: TabState[];
  activeTabId: string;

  // tab management
  /**
   * Create a tab and RETURN its id (#341).
   *
   * `addTab` delegates here and stays the UI's door: it always activates,
   * because clicking `+` and landing somewhere else would be a bug. A plugin
   * opening a candidate for review passes `activate: false` and gets the id
   * back, which `addTab`'s `void` return could never give it.
   */
  createTab: (options?: { title?: string; activate?: boolean }) => string;
  addTab: (name?: string) => void;
  removeTab: (id: string) => void;
  setActiveTab: (id: string) => void;
  renameTab: (id: string, name: string) => void;
  // graph-level metadata (active tab)
  setDescription: (description: string) => void;
  /** Assign the active graph's run device; '' or null clears the assignment. */
  setGraphDevice: (device: string | null) => void;
  /**
   * Bind the ACTIVE tab to a saved graph, or unbind it with `(null, null)`.
   *
   * One call takes both halves, and the name is REQUIRED rather than
   * defaulted, because the two are one fact: which saved graph this tab
   * writes to. A tab holding a file with a stale or missing name renames
   * that graph on its next in-place save -- the save writes the whole
   * payload, `name` included -- so a caller able to set one without the
   * other is exactly the bug the pair exists to prevent. The compiler asks
   * for both; the action drops the name when there is no file.
   */
  setCurrentGraphFile: (file: string | null, name: string | null) => void;
  /**
   * `setCurrentGraphFile`, addressed by tab id -- the active-tab wrapper
   * calls this, the way `loadGraphDocument` calls `loadGraphDocumentInto`.
   *
   * `saveActiveGraph` needs the addressed form because a save that stopped
   * for a name dialog resumes in a store where the active tab may no longer
   * be the tab the save started on: writing the binding to "the active tab"
   * then stamps the file onto whichever tab the user moved to.
   */
  setTabGraphFile: (tabId: string, file: string | null, name: string | null) => void;
  /**
   * Move, or drop, the save binding of EVERY tab that holds `from`.
   *
   * A rename or a delete happens to the file, not to the tab in front of the
   * user, and any number of tabs can be bound to one graph -- the Graphs
   * panel opens one into a new tab in a click. A tab left holding a name that
   * is no longer on disk writes the graph back on its next Save: under the
   * old name after a rename (the graph then exists twice), or recreating the
   * file that was just deleted, both without asking, because an in-place Save
   * neither prompts nor checks for a collision. The binding is persisted, so
   * a stale one survives a reload too.
   *
   * `exceptTabId` spares ONE tab: the tab whose binding to `from` is the true
   * one. `saveActiveGraph` names the active tab after a Save As that
   * overwrote a file some other tab held -- the file is that tab's graph now,
   * so every OTHER binding to it is stale in exactly the way this action
   * exists to clear, while the binding the save just made correct has to
   * survive. Omitted, no tab is spared and every holder is rebound, which is
   * what a rename and a delete want: those happen to the file itself, so no
   * tab's binding to it is left standing.
   *
   * `to` carries the file and the display name TOGETHER, or is null for "drop
   * the binding", because a rename changes both and the pair has no meaning
   * split up. The Graphs panel renames "My Graph" to "Draft 2"; a tab moved
   * onto `Draft_2` while still holding "My Graph" writes that old name back
   * into the new file on its next in-place save, renaming the graph back by
   * the act of saving it. Passing a name without a file is not expressible,
   * which is what a delete needs it to be.
   *
   * A non-empty `to.name` also relabels every holder, so the tab strip shows
   * the graph's new name, as it does after a Save As. A null `to` keeps it.
   */
  rebindGraphFile: (
    from: string,
    to: { file: string; name: string | null } | null,
    exceptTabId?: string,
  ) => void;
  setTabReadOnly: (v: boolean) => void;
  /**
   * Give every node whose type starts with *prefix* the definition the node
   * list now has for it (phase 4C: `project:` nodes opened while the
   * project's mods were not loaded carried a placeholder). Their params,
   * ids and wires were never touched; no undo frame, nothing marked dirty.
   */
  refreshNodeDefinitions: (prefix: string) => void;
  // Per-project persistence scoping (ID10)
  rehydrateForProject: (projectId: string | null) => void;
  stampActiveTabProject: (projectId: string | null) => void;
  /**
   * `stampActiveTabProject`, addressed by tab id. Same reason as
   * `setTabGraphFile`: a save that started on one tab has to stamp THAT tab,
   * even when the user has moved to another one while the dialog was open.
   */
  stampTabProject: (tabId: string, projectId: string | null) => void;

  // flow actions (operate on active tab)
  setNodes: (nodes: Node<NodeData>[]) => void;
  setEdges: (edges: Edge[]) => void;
  onNodesChange: (changes: NodeChange[]) => void;
  onEdgesChange: (changes: EdgeChange[]) => void;
  onConnect: (connection: Connection) => void;
  addNode: (definition: NodeDefinition, position: { x: number; y: number }) => void;
  addPresetNode: (preset: PresetDefinition, position: { x: number; y: number }) => void;
  updateNodeParams: (nodeId: string, params: Record<string, any>) => void;
  updatePresetInternalParam: (nodeId: string, internalNodeId: string, paramName: string, value: any) => void;
  setSelectedNodeId: (id: string | null) => void;
  selectNodeExclusively: (id: string | null) => void;
  openPresetModal: (id: string) => void;
  closePresetModal: () => void;
  /* The layers editor (core#199) — one node's `layers` param. Not nesting;
     the graph-nesting actions are `enterSubgraph` / `exitSubgraph` / friends
     further down. */
  openLayersModal: (id: string) => void;
  closeLayersModal: () => void;
  openNodeDetail: (id: string, target?: { tab?: string; port?: string }) => void;
  closeNodeDetail: () => void;
  /** One viz card's heatmap / scatter viewer (core#324); see `vizModalNodeId`. */
  openVizModal: (id: string) => void;
  closeVizModal: () => void;
  updateNodeLayers: (nodeId: string, layersJson: string) => void;
  setNodeExecutionStatus: (nodeId: string, status: NodeData['executionStatus'], error?: string) => void;
  clearExecutionStatus: () => void;
  clear: () => void;
  /**
   * Route the wires into each input that has more than one through a new
   * Switch whose selector names the last of them -- the wire the old
   * last-edge-wins rule read (#658). `targets` limits it to those inputs;
   * without it, every such input on the canvas on screen. ONE undo step.
   * Returns how many Switches it inserted.
   */
  insertSwitchesForFanIn: (targets?: ReadonlyArray<{ nodeId: string; port: string }>) => number;
  /**
   * SECRET params (an API key typed into a node) come back as `""`, so no
   * save, export or plugin read carries a key. `keepSecrets: true` is for the
   * Run message alone (`useGraphExecution`), whose run needs the key: it keeps
   * each typed value the server will blank in its stored copy of the run
   * (#251), and blanks the rest (see `secretsTheServerMisses`).
   */
  getSerializedGraph: (options?: { keepSecrets?: boolean }) => {
    nodes: any[];
    edges: any[];
    // None of these are optional: the serializer always answers with a list,
    // so callers do not each have to re-establish that (core#137 review
    // round 1 for `subgraphs`; round 2 for the other two, which were the
    // same latent trap one field over -- `presets` in particular became
    // load-bearing once a preset could live inside a block, and an
    // `| undefined` on it is how a caller ends up quietly skipping it).
    presets: import('../types').PresetDefinition[];
    segmentGroups: SegmentGroup[];
    subgraphs: SubgraphDefinition[];
    // Present only when the graph assigns a device or a seed, so a file
    // with neither stays byte-identical.
    settings?: import('../types').GraphSettings;
  };
  /** The serializer as a pure function of a tab. `getSerializedGraph()` calls it with the active one. */
  getSerializedGraphOf: (tab: TabState, options?: { keepSecrets?: boolean }) => ReturnType<TabStoreState['getSerializedGraph']>;
  /**
   * Collapse the canvas selection into one subgraph instance (core#137).
   *
   * ONE undo step: the whole next state -- nodes, edges and the definition
   * list -- is computed first and committed in a single `set`.
   */
  /** Replace the definition list wholesale (load / import). */
  setSubgraphs: (subgraphs: SubgraphDefinition[]) => void;
  /**
   * Install a whole graph document into the active tab in ONE update
   * (#200 items 4 and 8) -- the single door for every reader of a document.
   *
   * Returns true when the document opened READ-ONLY because its
   * `format_version` is newer than this build writes: the store owns the
   * verdict, the caller owns the notice it shows for it.
   *
   * The tab's save target comes from `doc.boundFile` and is always written,
   * so no document can be installed onto another file's binding (#200
   * item 9). See the field's own note for why it is required.
   */
  loadGraphDocument: (doc: GraphDocument) => boolean;
  /** `loadGraphDocument`, addressed by tab id. The active-tab wrapper calls this. */
  loadGraphDocumentInto: (tabId: string, doc: GraphDocument) => boolean;
  /**
   * Give every open tab's nodes the params the node list has defaults for,
   * by the rule each load applies (#556). Called when the list arrives or
   * changes, which can be after the tabs it describes were opened.
   */
  fillParamDefaults: () => void;
  /**
   * Record that a tab's document matched a file at `revision` -- its
   * `savedRevision` (#596) -- and that the file is the one the tab is bound
   * to now (`savedFile`). `saveActiveGraph` passes the revision it
   * serialized, not the tab's revision when the server answers, so an edit
   * made while the request was in flight still counts as unsaved.
   */
  markTabSaved: (tabId: string, revision: number) => void;
  /**
   * Forget that these tabs match a file (#596): `savedRevision` and
   * `savedFile` back to null, so closing them asks again. For a tab whose file
   * a Source Control operation rewrote or removed, and for a graph a plugin
   * opened, which may exist only in the plugin. A later install, such as the
   * offered reload from disk, records the match again.
   */
  forgetTabMatch: (tabIds: string[]) => void;
  /**
   * Take off the canvas the edges a folder save just dropped (an edge to a
   * missing node, a second edge between the same two ports), so the next
   * save does not report them again. No undo frame; a tab that matched its
   * file before still does, since the file no longer has them either.
   * Skipped while a block is open: the top level is in the frame stack then.
   */
  removeDroppedEdges: (tabId: string, dropped: { block: string | null; id: string }[]) => void;
  collapseSelectionToSubgraph: (name?: string) => CollapseResult;
  /** Put an instance's definition back on the canvas. One undo step. */
  expandSubgraphInstance: (nodeId: string) => boolean;
  /** Open an instance's definition on the canvas (breadcrumb push). */
  enterSubgraph: (nodeId: string) => boolean;
  /**
   * Leave the innermost sub-canvas, writing the edit back. One undo step,
   * but only when the definitions actually changed while inside.
   */
  exitSubgraph: () => void;
  /**
   * Jump straight back to the top level from any depth, writing every level's
   * edit back on the way. Driven by the breadcrumb's "Main" button, which is
   * its only caller -- saving and running do NOT come through here, they use
   * the pure `flushSubgraphEditing` and leave the user where they are
   * standing. Like `exitSubgraph`, one undo step for the whole exit.
   */
  exitAllSubgraphs: () => void;
  /** Rename the subgraph currently being edited. */
  renameSubgraph: (subgraphId: string, name: string) => void;
  deleteNode: (nodeId: string) => void;
  duplicateNode: (nodeId: string) => void;
  renameNode: (nodeId: string, newLabel: string) => void;
  applyLayout: (mode: LayoutMode) => void;
  /** Toggle ComfyUI-style bypass on one node (core#128). */
  toggleNodeBypass: (nodeId: string) => void;
  /**
   * Toggle bypass across the canvas selection. Returns false when nothing in
   * the selection can be bypassed, which is what lets Ctrl+B fall through to
   * the sidebar shortcut instead of doing nothing at all.
   */
  toggleBypassForSelection: () => boolean;
  /**
   * Merge a template's nodes/edges into the active tab (core#128).
   * Paste-style: fresh ids, placed clear of what is already on the canvas,
   * one undo step for the whole insertion.
   *
   * `subgraphs` (core#137) are the template's own definitions. Definition
   * ids are NOT remapped the way node ids are -- an id is what an instance
   * node names -- so a collision is resolved the way paste resolves it: the
   * definition already in this tab wins.
   *
   * `at` is a flow-space point to put the block's top-left corner on (#348),
   * for the one caller that knows better than the automatic placement: a
   * drag-and-drop, where the user released the pointer somewhere specific.
   * Omitted, the block lands below the existing graph as it always has.
   */
  insertGraph: (
    nodes: Node<NodeData>[],
    edges: Edge[],
    subgraphs?: SubgraphDefinition[],
    at?: { x: number; y: number },
    presets?: PresetDefinition[],
  ) => void;

  // note actions
  addNote: (kind: 'text' | 'image', position: { x: number; y: number }) => void;
  updateNoteData: (nodeId: string, updates: Partial<Pick<NodeData, 'noteContent' | 'noteColor' | 'boundToNodeId' | 'boundOffset' | 'noteWidth' | 'noteHeight'>>) => void;
  bindNoteToNode: (noteId: string, targetNodeId: string) => void;
  bindNoteToNearest: (noteId: string) => void;
  unbindNote: (noteId: string) => void;

  // undo/redo
  pushUndoSnapshot: () => void;
  pushUndoSnapshotFor: (tabId: string) => void;
  undo: () => void;
  redo: () => void;

  // clipboard (copy/paste)
  clipboard: {
    nodes: Node<NodeData>[];
    edges: Edge[];
    /**
     * Definitions for any subgraph instance in the copied block (core#137).
     * Without them a paste into ANOTHER tab lands an instance whose
     * definition does not exist there -- a node the canvas can draw and the
     * server refuses to run.
     */
    subgraphs?: SubgraphDefinition[];
    presets?: PresetDefinition[];
  } | null;
  copySelectedNodes: () => void;
  pasteNodes: () => void;

  // dirty tracking for partial re-execution
  markDirty: (nodeId: string) => void;
  clearDirty: () => void;
  getDirtyWithDownstream: () => string[];

  // execution actions (operate on active tab)
  setStatus: (s: ExecutionStatus) => void;
  addLog: (entry: Omit<LogEntry, 'timestamp'>) => void;
  clearLogs: () => void;

  // helpers
  getActiveTab: () => TabState;
  getTab: (id: string) => TabState | undefined;
  /**
   * The plugin write path: nodes, edges, segments and dirty marks in ONE
   * transition, so the revision advances once and no subscriber ever sees
   * nodes and edges disagree. The caller pushes its own undo snapshot first
   * (`pushUndoSnapshotFor`) -- that is what makes a batch one undo step.
   */
  commitDocument: (tabId: string, patch: DocumentCommit) => void;
  /** Set any subset of a tab's provenance flags. Absent keys are left alone. */
  setTabMeta: (
    tabId: string,
    meta: { readOnly?: boolean; source?: WorkspaceSource | null; transient?: boolean },
  ) => void;
  /**
   * Set any subset of a tab's run settings, addressed by tab id. Absent keys
   * are left alone.
   *
   * The toggles further down only ever address the ACTIVE tab, and a toggle
   * can only flip. The workspace importer restores settings onto tabs it
   * opened in the background, so it has to name the tab and state the value.
   */
  setTabRunSettings: (tabId: string, settings: Partial<TabRunSettings>) => void;

  // execution actions for specific tab (used by WS handlers)
  applyTabNodeUpdates: (updates: PendingNodeUpdates) => void;
  setTabNodeExecutionStatus: (tabId: string, nodeId: string, status: NodeData['executionStatus'], error?: string) => void;
  setTabNodeProgress: (tabId: string, nodeId: string, progress: NodeProgress) => void;
  setTabOutputSummary: (tabId: string, nodeId: string, summary: Record<string, OutputSummary>) => void;
  clearOutputSummaries: () => void;
  setTabStatus: (tabId: string, s: ExecutionStatus) => void;
  setTabRunQueue: (tabId: string, queue: RunQueueInfo | null) => void;
  addTabLog: (tabId: string, entry: Omit<LogEntry, 'timestamp'>) => void;

  // Teaching Inspector actions
  toggleRecord: () => void;
  setLastRunId: (tabId: string, runId: string | null) => void;
  setLastRunCursor: (tabId: string, cursor: number) => void;
  setActiveSegment: (segment: SegmentGroup | null) => void;
  addSegmentGroup: (segment: SegmentGroup) => void;
  removeSegmentGroup: (id: string) => void;
  setSegmentGroups: (segments: SegmentGroup[]) => void;
  // A1/A2/A3 toggles
  toggleVerbose: () => void;
  togglePersistWeights: () => void;
  toggleBackward: () => void;
  toggleAutoBackward: () => void;
  /** core#134: `null` clears the seed; a number makes the run reproducible. */
  setSeed: (seed: number | null) => void;
  toggleDeterministic: () => void;
}

/**
 * The notice a load raised for a tab whose graph has inputs with several
 * wires (#658), by tab id, so the fix that clears the last of them can take
 * it down: once nothing is left to fix, the notice would only mislead.
 */
const fanInNotices = new Map<string, string>();

function updateTab(tabs: TabState[], tabId: string, updater: (tab: TabState) => Partial<TabState>): TabState[] {
  return tabs.map((tab) => (tab.id === tabId ? { ...tab, ...updater(tab) } : tab));
}

/**
 * The boolean half of `TabRunSettings`; `seed` has a rule of its own.
 *
 * A table rather than a list so `satisfies` can make it exhaustive: an eighth
 * run setting is a compile error here, not a value `setTabRunSettings`
 * silently ignores.
 */
const RUN_FLAGS = {
  deterministic: true,
  recordOutputs: true,
  verboseMode: true,
  weightsPersistent: true,
  backwardMode: true,
  autoBackward: true,
} satisfies Record<Exclude<keyof TabRunSettings, 'seed'>, true>;

const RUN_FLAG_KEYS = Object.keys(RUN_FLAGS) as (keyof typeof RUN_FLAGS)[];

/**
 * What a seed is stored as. Decided here rather than at each call site so
 * every entry point agrees on what "no seed" is: null. A cleared field and a
 * half-typed one that parsed to NaN mean the same thing to a run.
 */
function normalizeSeed(seed: number | null): number | null {
  return seed === null || Number.isNaN(seed) ? null : Math.trunc(seed);
}

/**
 * Everything a tab remembers ABOUT the document it is showing, reset
 * (core#337). Spread by the two actions that replace a document -- `clear()`
 * and `loadGraphDocument` -- so the two cannot drift apart, which they had:
 * `clear()` nulled four of these fields and the atomic install nulled nine.
 *
 * All of it is keyed by NODE ID or names the run of the graph being replaced,
 * and node ids are not unique across graphs -- so leaving any of it behind
 * hands the incoming document the previous one's selection, its open modal,
 * or, worst, its captured output values drawn on a card that has never run.
 *
 * NOT here, deliberately: `nodeDetailRequest`, the monotonic tick the detail
 * modal watches to notice a SECOND deep link into the node it is already
 * showing (#129). It names no node and belongs to no document; resetting it
 * would make the next open look to that effect like nothing had happened.
 */
function clearedDocumentResidue(tab: TabState): Partial<TabState> {
  return {
    selectedNodeId: null,
    presetModalNodeId: null,
    layersModalNodeId: null,
    // The deep-link tab and port travel with the id they qualify -- kept,
    // they would aim the next open of the detail modal at a port belonging
    // to the graph that just closed.
    nodeDetailNodeId: null,
    nodeDetailTab: null,
    nodeDetailPort: null,
    vizModalNodeId: null,
    dirtyNodeIds: new Set<string>(),
    outputSummaries: {},
    innerRunStates: {},
    // A FINISHED run named the graph being replaced, and the Inspector, the
    // detail modal and the edge tooltip's "View stats" all read this field:
    // left behind, they fetch the previous graph's run for the new graph's
    // node ids while the cards beside them say "run this graph first". A run
    // still in flight is the one exception -- it is what Stop and the
    // re-attach name -- and that is the rule `buildPersistedTab` already
    // applies to this same field.
    lastRunId: tab.status === 'running' ? tab.lastRunId : null,
  };
}

/**
 * Point React Flow's own per-node `.selected` flag at exactly `id`,
 * deselecting every other node -- UNLESS `id` already names a member of an
 * existing multi-selection (two or more `.selected` nodes), in which case
 * the whole selection is left alone (#167).
 *
 * Used by the two PROGRAMMATIC selection paths, the ones React Flow itself
 * has no opinion about: `selectNodeExclusively` (a right-click, the
 * ResultsPanel's "click to highlight", or any other store-driven "make this
 * the selection") and `openNodeDetail` (the detail modal's arrow keys). That
 * makes `selectedNodeId` and `.selected` agree by construction on those two
 * paths. Deliberately NOT used by `setSelectedNodeId` (the plain-click
 * path) -- see its own comment for why running this on a click would be
 * actively wrong, not just redundant.
 *
 * The multi-selection exception exists because `.selected` is not only the
 * Delete-key target -- it is the app's OWN multi-selection, read by four
 * bulk operations (`collapseSelectionToSubgraph`, `toggleBypassForSelection`,
 * selection-scoped auto-layout, `copySelectedNodes`). Without it, right-
 * clicking a node inside a box-selection collapsed the selection down to
 * that one node before the context menu could read it -- which silently
 * removed `NodeContextMenu`'s only entry point to "Collapse to subgraph"
 * (#198) whenever it was opened via right-click. A lone selected node, or a
 * target outside the current selection, still narrows normally -- so the
 * modal's arrow-key target and a right-clicked non-member are unaffected,
 * which is what fixed #167 in the first place.
 */
function selectOnlyNode(nodes: Node<NodeData>[], id: string | null): Node<NodeData>[] {
  if (id !== null) {
    const selected = nodes.filter((n) => n.selected);
    if (selected.length >= 2 && selected.some((n) => n.id === id)) return nodes;
  }
  return nodes.map((n) => {
    const isTarget = n.id === id;
    return n.selected === isTarget ? n : { ...n, selected: isTarget };
  });
}

/**
 * Land a block of foreign nodes plus the definitions they name (core#137).
 *
 * Shared by paste and template insert, which are the same operation with
 * different sources -- and which had already drifted apart once, so one
 * implementation is the point.
 *
 * Node ids are remapped by the caller; DEFINITION ids are not, because an id
 * is what an instance node names. So a collision has to be resolved rather
 * than avoided, and the local definition wins: it is the one this tab's
 * other instances are sharing, and replacing it would edit them from a
 * clipboard. That decision then has a consequence the incoming nodes must
 * follow -- an instance cloned with the FOREIGN definition would keep the
 * foreign label and rendered ports while resolving to the local block, so
 * the canvas paints handles the block does not have. Re-render every
 * incoming instance from the definition that actually won.
 */
function mergeIncomingSubgraphs(
  existing: SubgraphDefinition[],
  incomingRaw: SubgraphDefinition[],
  incomingNodes: Node<NodeData>[],
): { subgraphs: SubgraphDefinition[]; nodes: Node<NodeData>[] } {
  // The second door for a list the store did not build: `insertGraph` gets
  // an example's definitions straight from the fetched file without passing
  // `setSubgraphs`, and paste reads the system clipboard. `existing` is
  // already normalized, by whichever door it came through.
  const incoming = normalizeSubgraphs(incomingRaw);
  const subgraphs = incoming.length
    ? [
        ...existing,
        ...incoming.filter((d) => !existing.some((e) => e.id === d.id)),
      ]
    : existing;
  const byId = new Map(subgraphs.map((d) => [d.id, d]));
  const nodes = incomingNodes.map((n) => {
    const sid = subgraphIdOf(n.data?.type);
    if (sid === null) return n;
    const definition = byId.get(sid);
    // A reference to a definition nobody carries is left exactly as it is:
    // it is already broken, and rewriting it would only hide that.
    if (!definition) return n;
    return {
      ...n,
      data: {
        ...n.data,
        label: definition.name || definition.id,
        definition: instanceDefinition(definition),
        subgraphId: definition.id,
      },
    };
  });
  return { subgraphs, nodes };
}

/**
 * Collapse and expand inside an open block keep the block boundary.
 *
 * The block open on screen is wired to the level above through its
 * interface, whose ports and trigger targets name inner nodes by id. No edge
 * on its canvas draws that boundary, and `collapseSelection` and
 * `expandInstance` read edges only. So an entry kept naming a node that had
 * just moved into a new block, or a card that had just been expanded, and
 * leaving the block dropped it (`definitionFromCanvas`) along with the wire
 * on its port at the level above (`pruneStaleBoundaryEdges`): Run then found
 * the node downstream unconnected.
 *
 * At the top level the edges are the whole boundary, and both helpers below
 * hand their result back unchanged.
 */
type BoundaryPort = SubgraphDefinition['interface']['inputs'][number];

function openBlockId(tab: TabState): string | null {
  const frame = tab.subgraphStack[tab.subgraphStack.length - 1];
  return frame ? frame.subgraphId : null;
}

/**
 * Collapse: an entry naming a selected node counts as one more edge across
 * the selection. The new block gets a port for it, or shares the one collapse
 * made for an edge on the same inner port, and the entry moves onto the new
 * card and that port. A trigger target moves into the new block's own list,
 * and the card takes its place.
 */
function collapseKeepingBlockBoundary(
  tab: TabState,
  selectedIds: string[],
  name: string | undefined,
): CollapseResult {
  const result = collapseSelection(tab.nodes, tab.edges, tab.subgraphs, selectedIds, { name });
  const openId = openBlockId(tab);
  const open = result.ok ? result.subgraphs.find((d) => d.id === openId) : undefined;
  if (!result.ok || !open) return result;
  const { instanceId } = result;
  const moved = new Set<string>(
    result.definition.nodes.map((n: { id: unknown }) => String(n.id)),
  );
  const inputs = [...result.definition.interface.inputs];
  const outputs = [...result.definition.interface.outputs];
  const triggerTargets = [...result.definition.interface.triggerTargets];
  let changed = false;
  const onNewCard = (
    ports: BoundaryPort[],
    entry: BoundaryPort,
    fallback: string,
  ): BoundaryPort => {
    if (!moved.has(entry.innerNode)) return entry;
    changed = true;
    let port = ports.find(
      (p) => p.innerNode === entry.innerNode && p.innerPort === entry.innerPort,
    );
    if (!port) {
      // Named as collapse names one: after the inner port, made unique.
      const taken = new Set(ports.map((p) => p.port));
      const base = entry.innerPort || fallback;
      let name = base;
      for (let n = 2; taken.has(name); n += 1) name = `${base}_${n}`;
      port = { ...entry, port: name };
      ports.push(port);
    }
    return { ...entry, innerNode: instanceId, innerPort: port.port };
  };
  const boundary = {
    inputs: open.interface.inputs.map((p) => onNewCard(inputs, p, 'in')),
    outputs: open.interface.outputs.map((p) => onNewCard(outputs, p, 'out')),
    triggerTargets: [
      ...new Set(
        open.interface.triggerTargets.map((id) => {
          if (!moved.has(id)) return id;
          changed = true;
          if (!triggerTargets.includes(id)) triggerTargets.push(id);
          return instanceId;
        }),
      ),
    ],
  };
  if (!changed) return result;
  const definition = {
    ...result.definition,
    interface: { inputs, outputs, triggerTargets },
  };
  return {
    ...result,
    definition,
    // The card was drawn from the interface before these ports joined it.
    nodes: refreshInstances(result.nodes, definition),
    subgraphs: result.subgraphs.map((d) =>
      d.id === definition.id
        ? definition
        : d.id === open.id
          ? { ...open, interface: boundary }
          : d,
    ),
  };
}

/**
 * Expand: an entry naming the expanded card moves to the inner node behind
 * its port, under the id expansion gave that node; a trigger target naming
 * the card becomes the nodes a trigger into the card starts
 * (`triggerStarts`), as Start's wire into the card does.
 *
 * The expanded definition also stays in the list. `expandInstance` drops it
 * when no node on the canvas still names it, but inside a block the canvas is
 * not the whole graph: a copy above or beside the open block may still use
 * it. Save leaves out every definition nothing reaches.
 */
function expandKeepingBlockBoundary(
  tab: TabState,
  cardId: string,
  resolve: Parameters<typeof expandInstance>[4],
): ReturnType<typeof expandInstance> {
  const result = expandInstance(tab.nodes, tab.edges, tab.subgraphs, cardId, resolve);
  const openId = openBlockId(tab);
  if (!result.ok || openId === null) return result;
  const card = tab.nodes.find((n) => n.id === cardId);
  const expanded = tab.subgraphs.find((d) => d.id === subgraphIdOf(card?.data?.type));
  const open = tab.subgraphs.find((d) => d.id === openId);
  if (!expanded || !open) return { ...result, subgraphs: tab.subgraphs };
  const restored = result.restoredIdOf ?? new Map<string, string>();
  let changed = false;
  const behindCard = (ports: BoundaryPort[], entry: BoundaryPort): BoundaryPort[] => {
    if (entry.innerNode !== cardId) return [entry];
    changed = true;
    const port = ports.find((p) => p.port === entry.innerPort);
    // A port the card did not have: leaving the block would drop it too.
    if (!port) return [];
    return [{
      ...entry,
      innerNode: restored.get(port.innerNode) ?? port.innerNode,
      innerPort: port.innerPort,
    }];
  };
  const started = triggerStarts(expanded).map((inner) => restored.get(inner) ?? inner);
  const boundary = {
    inputs: open.interface.inputs.flatMap((p) => behindCard(expanded.interface.inputs, p)),
    outputs: open.interface.outputs.flatMap((p) => behindCard(expanded.interface.outputs, p)),
    triggerTargets: [
      ...new Set(
        open.interface.triggerTargets.flatMap((id) => {
          if (id !== cardId) return [id];
          changed = true;
          return started;
        }),
      ),
    ],
  };
  return {
    ...result,
    subgraphs: changed
      ? tab.subgraphs.map((d) => (d.id === open.id ? { ...open, interface: boundary } : d))
      : tab.subgraphs,
  };
}

/**
 * Tell the node-def store what the nodes a fold is about to put into a block
 * declare SECRET, before the fold drops their definitions (#537 review).
 *
 * A node inside a block keeps no definition, so the strip learns its SECRET
 * params by its type: from the node lists, and from what this records. A node
 * can carry a definition no list this session has named -- autosave brings a
 * node back after a reload with the definition it was saved with, whether or
 * not the server still has its type -- and once it is folded in, nothing else
 * says which of its params is a key. Every fold calls this: collapse, leaving
 * a block, and the flush that each save, run and autosave does.
 */
function rememberFoldedSecrets(nodes: Node<NodeData>[]): void {
  for (const n of nodes) {
    const type = n.data?.type;
    if (typeof type !== 'string') continue;
    rememberNodeSecrets(type, n.data.definition);
    if (type.startsWith('preset:')) {
      rememberPresetNodeSecrets(type.slice('preset:'.length), n.data.presetDefinition);
    }
  }
}

/**
 * A canvas stashed on entry to a block, with the cards of every definition
 * that changed since then rebuilt from it (#620).
 *
 * Leaving a level used to rebuild only the cards of the block being left. A
 * block renamed or edited deeper in can have copies at this level too: a
 * second copy of an inner block on the top-level canvas kept its old name on
 * its card, and in the messages that name it, until a save and a reload.
 * `entry` is the definition list as it stood when the level was entered.
 * Definitions are replaced, never mutated, so one that is not the same object
 * has changed; comparing references keeps this cheap, and a definition
 * replaced by an equal one only gets its cards rebuilt as they were.
 */
function refreshChangedInstances(
  nodes: Node<NodeData>[],
  entry: readonly SubgraphDefinition[],
  current: readonly SubgraphDefinition[],
): Node<NodeData>[] {
  const before = new Map(entry.map((definition) => [definition.id, definition]));
  let next = nodes;
  for (const definition of current) {
    if (before.get(definition.id) !== definition) next = refreshInstances(next, definition);
  }
  return next;
}

/**
 * The tab as it would be with every sub-canvas closed (core#137).
 *
 * Pure as far as tabs go -- it does not touch the store; the one thing it
 * adds to is the node-def store's SECRET record (`rememberFoldedSecrets`),
 * which only grows. Save, autosave and Run all go through it, so a graph is
 * written and executed identically whether the user is at the top level or
 * three blocks deep. Returns the SAME object when nothing is open, so the
 * persistence cache's identity compare still hits.
 */
/**
 * What the last run summarised for canvas node `canvasId` on `tab`'s open
 * level. A node inside a block is summarised under its run id (#559), so two
 * copies of one block keep their own values, and a node at the top level
 * under its own.
 */
export function outputSummaryOf(
  tab: TabState | undefined,
  canvasId: string,
): Record<string, OutputSummary> | undefined {
  return tab?.outputSummaries[runNodePrefix(tab.subgraphStack) + canvasId];
}

export function flushSubgraphEditing(tab: TabState): TabState {
  // Optional-chained: tests and older persisted records build tab objects
  // without the field, and a save path is the wrong place to throw.
  if (!tab.subgraphStack?.length) return tab;
  let nodes = tab.nodes;
  let edges = tab.edges;
  let subgraphs = tab.subgraphs;
  for (let level = tab.subgraphStack.length - 1; level >= 0; level -= 1) {
    const frame = tab.subgraphStack[level];
    const definition = subgraphs.find((d) => d.id === frame.subgraphId);
    if (definition) {
      rememberFoldedSecrets(nodes);
      const updated = definitionFromCanvas(definition, nodes, edges);
      subgraphs = subgraphs.map((d) => (d.id === updated.id ? updated : d));
      // Every definition changed since this level was entered (#620).
      nodes = refreshChangedInstances(frame.nodes, frame.subgraphs, subgraphs);
      edges = pruneStaleBoundaryEdges(nodes, frame.edges, subgraphs);
    } else {
      nodes = frame.nodes;
      edges = frame.edges;
    }
  }
  return { ...tab, nodes, edges, subgraphs, subgraphStack: [] };
}

/**
 * The undo frame for a state that can produce one (#200 item 2).
 *
 * Takes anything structurally shaped like a frame, which is both producers:
 * a `TabState` (what `pushUndoSnapshot`, `undo` and `redo` capture) and a
 * `SubgraphFrame` (what the state was on entry to a block).
 *
 * One builder rather than the four near-copies those sites each kept. The
 * frame grew two fields in #200 item 2, and a producer that copies four of
 * five fields is exactly the half-restored step that item was filed about --
 * so there is now one place that can forget one, and it is typed.
 */
function undoFrameOf(state: UndoSnapshot): UndoSnapshot {
  return {
    nodes: [...state.nodes],
    edges: [...state.edges],
    presets: [...state.presets],
    subgraphs: [...state.subgraphs],
    segmentGroups: [...state.segmentGroups],
    // Not copied, unlike the arrays: a SegmentGroup is replaced wholesale on
    // every edit and never written through, so the reference IS the value --
    // the same property that lets the arrays above be shallow.
    activeSegment: state.activeSegment,
  };
}

/**
 * Clear Canvas: the document fields Clear resets besides the graph -- the
 * file binding, the description, the device and the read-only flag. Clear's
 * frame holds them as they were, so its undo brings back the whole tab:
 * without them the graph came back unbound, Save turned into Save As, and
 * writing it over its file dropped the description and the device. No other
 * frame holds them, because nothing else that changes them is an undo step.
 */
type DocumentFields = Pick<
  TabState,
  'description' | 'graphDevice' | 'currentGraphFile' | 'currentGraphName' | 'readOnly'
>;

function documentFieldsOf(tab: TabState): DocumentFields {
  return {
    description: tab.description,
    graphDevice: tab.graphDevice,
    currentGraphFile: tab.currentGraphFile,
    currentGraphName: tab.currentGraphName,
    readOnly: tab.readOnly,
  };
}

/**
 * Clear Canvas: the frame undo leaves for redo, and redo for undo, in answer
 * to the top of `stack`, the frame about to be applied. It holds the document
 * fields as they are now exactly when that frame holds them, so a redone Clear
 * unbinds the tab again and can be undone again.
 */
function answeringFrame(tab: TabState, stack: UndoSnapshot[]): UndoSnapshot {
  const frame = undoFrameOf(tab);
  return 'currentGraphFile' in stack[stack.length - 1]
    ? { ...frame, ...documentFieldsOf(tab) }
    : frame;
}

/**
 * Clear Canvas: `rebindGraphFile` for the bindings a tab's history holds, in
 * every level's stacks, those an open block keeps for the levels above it
 * included. Otherwise an undo could bring back a binding to a file renamed,
 * deleted or written over since, and the next Save would write there without
 * asking. Returns the same tab when no frame holds `from`.
 */
function rebindHistory(
  tab: TabState,
  from: string,
  to: { file: string; name: string | null } | null,
): TabState {
  // Optional-chained, like `flushSubgraphEditing`: tests build tab objects
  // without the stacks.
  const holds = (stack: UndoSnapshot[]) => stack?.some((f) => f.currentGraphFile === from) ?? false;
  const levels = tab.subgraphStack ?? [];
  if (
    !holds(tab.undoStack) &&
    !holds(tab.redoStack) &&
    !levels.some((level) => holds(level.undoStack) || holds(level.redoStack))
  ) {
    return tab;
  }
  const rebind = (stack: UndoSnapshot[]) =>
    holds(stack)
      ? stack.map((f) =>
          f.currentGraphFile === from
            ? { ...f, currentGraphFile: to?.file ?? null, currentGraphName: to?.name ?? null }
            : f)
      : stack;
  return {
    ...tab,
    undoStack: rebind(tab.undoStack),
    redoStack: rebind(tab.redoStack),
    subgraphStack: levels.map((level) => ({
      ...level,
      undoStack: rebind(level.undoStack),
      redoStack: rebind(level.redoStack),
    })),
  };
}

/**
 * Clear Canvas: every file a tab is bound to, now or after an undo or redo --
 * its own binding and the ones its history holds, where `rebindHistory` looks.
 * For a caller that matches bindings by something other than the exact stem.
 */
export function graphFilesHeldBy(tab: TabState): string[] {
  const frames = [
    ...(tab.undoStack ?? []),
    ...(tab.redoStack ?? []),
    ...(tab.subgraphStack ?? []).flatMap((level) => [...level.undoStack, ...level.redoStack]),
  ];
  return [tab.currentGraphFile, ...frames.map((f) => f.currentGraphFile)].filter(
    (file): file is string => typeof file === 'string',
  );
}

/** One overlay compared by value, `null`s included (#200 item 2). */
function sameSegment(a: SegmentGroup | null, b: SegmentGroup | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.id === b.id && a.headNodeId === b.headNodeId && a.tailNodeId === b.tailNodeId
  );
}

function samePresetOwnership(
  a: PresetDefinition[],
  b: PresetDefinition[],
): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  return a.every((definition, index) => definition === b[index]);
}

/**
 * The overlays compared by value, the way `sameSubgraphs` compares definitions
 * (#200 item 2 review).
 *
 * Element-wise and NOT by array identity, for the reason the comment on
 * `closeFrameHistory` gives about definitions: an undo taken inside a block
 * promotes the frame's own copy of the list to being the live one, so a visit
 * that created an overlay and then undid it ends with an array that is equal to
 * the pre-entry one and a different object. Identity would call that a change
 * and charge the user a phantom undo step for having looked.
 */
function sameOverlays(
  a: Pick<TabState, 'segmentGroups' | 'activeSegment'>,
  b: Pick<TabState, 'segmentGroups' | 'activeSegment'>,
): boolean {
  if (!sameSegment(a.activeSegment, b.activeSegment)) return false;
  if (a.segmentGroups === b.segmentGroups) return true;
  if (a.segmentGroups.length !== b.segmentGroups.length) return false;
  return a.segmentGroups.every((group, index) =>
    sameSegment(group, b.segmentGroups[index]),
  );
}

/**
 * The undo/redo stacks to restore when a sub-canvas closes (core#137 review).
 *
 * Leaving a block puts the OUTER history back -- an undo inside a block must
 * never reach past its own boundary, so the inner stack is thrown away. But
 * the visit also COMMITS what happened in there into the graph, and for a long
 * time it committed it with no undo entry behind it. The next Ctrl+Z then
 * skipped straight to whatever the user had done before entering, undid THAT,
 * and silently took the block edit along with it (a snapshot restores
 * `subgraphs` too). One button press, two changes reverted, neither of them
 * the one the user was looking at.
 *
 * So: if anything the frame carries actually changed in there, push exactly one
 * snapshot of the state as it was on ENTRY. Leaving a block is then one undoable
 * step, the same as collapse and expand already were, and the SECOND undo is
 * what reaches the outer edit.
 *
 * "Anything the frame carries" now includes the overlays (#200 item 2 review),
 * not just the definitions. A `deleteNode` inside a block prunes the segments
 * naming that inner node, and both Teaching Inspector buttons work from inside
 * one too: Compare Segment creates an overlay over two inner nodes, and Clear
 * active clears a top-level one. An overlay-only visit leaves every definition
 * byte-identical, so a `sameSubgraphs`-only test pushed nothing, threw away the
 * inner entry that overlay change had, and left the restored outer stack's top
 * frame holding the PRE-entry overlays -- so the next unrelated Ctrl+Z wiped
 * the overlay as a side effect of undoing something else. Exactly the bug this
 * function exists to prevent, one field later.
 *
 * Structural compares rather than identity checks in both halves: the exit path
 * rebuilds the definition from the canvas unconditionally (`definitionFromCanvas`
 * re-derives positions and re-serializes every edge, so it returns a fresh
 * object even when nothing moved) and an inner undo re-installs an equal-but-
 * fresh overlay array. Without them, merely LOOKING inside a block would cost
 * the user a phantom undo step.
 */
function closeFrameHistory(
  frame: SubgraphFrame,
  next: Pick<TabState, 'presets' | 'subgraphs' | 'segmentGroups' | 'activeSegment'>,
): Pick<TabState, 'undoStack' | 'redoStack'> {
  if (
    samePresetOwnership(frame.presets, next.presets) &&
    sameSubgraphs(frame.subgraphs, next.subgraphs) &&
    sameOverlays(frame, next)
  ) {
    return { undoStack: frame.undoStack, redoStack: frame.redoStack };
  }
  const snapshot = undoFrameOf(frame);
  return {
    undoStack: [...frame.undoStack.slice(-(MAX_UNDO - 1)), snapshot],
    // Same reason `pushUndoSnapshot` clears it: the redo entries describe a
    // future that branched off before this change and can no longer be
    // reached from here.
    redoStack: [],
  };
}

// ── Serialization helpers ──
//
// Node positions serialize as integers so drag micro-movements don't produce
// noisy floating-point diffs in saved / exported graph JSON. Loading still
// tolerates floats.
function roundPosition(p: { x: number; y: number } | undefined): { x: number; y: number } | undefined {
  // Tolerate a missing position (some callers/tests build nodes without one);
  // the previous serializer passed `n.position` through verbatim.
  if (!p) return p;
  return { x: Math.round(p.x), y: Math.round(p.y) };
}

// Like roundPosition but preserves an explicit `null` (a note's boundOffset is
// `{x,y} | null`, where null means "unbound"). Rounds sub-pixel drag offsets
// so serialized note data doesn't carry noisy floats.
function roundOffset(
  p: { x: number; y: number } | null | undefined,
): { x: number; y: number } | null | undefined {
  if (!p) return p;
  return { x: Math.round(p.x), y: Math.round(p.y) };
}

// Round an optional pixel dimension (note width/height), tolerating undefined.
function roundDimension(v: number | undefined): number | undefined {
  return typeof v === 'number' ? Math.round(v) : v;
}

// ── Bypass (core#128) ──
//
// One patch builder for both entry points (single node, whole selection) so
// the node write and the dirty marking always land in the SAME commit — two
// separate `set` calls would re-render the canvas twice per keypress.
function bypassPatch(
  tab: TabState,
  ids: ReadonlySet<string>,
  bypassed: boolean,
): Partial<TabState> {
  const dirtyNodeIds = new Set(tab.dirtyNodeIds);
  for (const id of ids) dirtyNodeIds.add(id);
  return {
    nodes: tab.nodes.map((n) =>
      ids.has(n.id) ? { ...n, data: { ...n.data, bypassed } } : n,
    ),
    dirtyNodeIds,
  };
}

/**
 * Attach each preset node to the definition its document owns under that
 * name (#541), and redraw the card from that definition.
 *
 * A pasted or inserted card arrives drawn from the definition it had where it
 * came from, typically the installed one. Swapping only the attachment left
 * the Node Config panel and the ports showing that definition while Configure
 * and the run used the document's -- the reason `mergeIncomingSubgraphs`
 * re-renders a pasted subgraph instance.
 *
 * Only what the definition draws is replaced. `internalParams` are the card's
 * own settings and stay. So does the label: every same-name definition draws
 * the same one, the preset's name, so a redraw could only undo a rename. Wires
 * are not touched either, as with a subgraph instance: one pasted onto a port
 * the attached definition lacks is kept as it came.
 *
 * The definition the card arrives with is dropped, and it can be the only one
 * that calls a slot the card holds SECRET -- a key typed against the source
 * document's own definition. So its SECRET slots are remembered first, as a
 * fold remembers what it drops (`rememberFoldedSecrets`), and the scrub keeps
 * blanking them.
 */
function normalizePresetAttachments(
  nodes: Node<NodeData>[],
  presets: PresetDefinition[],
): Node<NodeData>[] {
  if (!nodes.length || !presets.length) return nodes;
  const byName = new Map(
    presets.flatMap((definition) => {
      const name = presetDefinitionName(definition);
      return name === null ? [] : [[name, definition] as const];
    }),
  );
  return nodes.map((node) => {
    const type = node.data?.type;
    if (typeof type !== 'string' || !type.startsWith('preset:')) return node;
    const name = type.slice('preset:'.length);
    const definition = byName.get(name);
    if (!definition || node.data.presetDefinition === definition) return node;
    rememberPresetNodeSecrets(name, node.data.presetDefinition);
    return {
      ...node,
      data: {
        ...node.data,
        presetDefinition: definition,
        definition: presetCardDefinition(definition),
      },
    };
  });
}

/**
 * `mergeOwnedPresets` for the definitions foreign nodes arrive with: a paste's
 * clipboard and an inserted template (#541).
 *
 * An incoming definition whose name the document already owns loses to the
 * document's, which is the one its nodes run. The nodes it came with can still
 * hold values typed against it -- a copied block's inner cards, whose entries
 * carry no definition of their own to remember at re-attachment -- so its
 * SECRET slots are remembered before it is dropped, and the scrub keeps
 * blanking them. An incoming entry is adopted the way an opened document's
 * is (`withPresetDefaults`).
 */
function adoptIncomingPresets(
  owned: PresetDefinition[],
  incoming: PresetDefinition[],
): PresetDefinition[] {
  const adopted = withPresetDefaults(incoming);
  const merged = mergeOwnedPresets(owned, adopted);
  for (const definition of adopted) {
    const name = presetDefinitionName(definition);
    if (name === null) continue;
    if (merged.find((kept) => presetDefinitionName(kept) === name) !== definition) {
      rememberPresetNodeSecrets(name, definition);
    }
  }
  return merged;
}

/** Gap between the existing graph and an inserted template, in flow pixels. */
const INSERT_GAP = 96;

/**
 * Where to drop an inserted template so it lands clear of the current graph:
 * left-aligned with what is already there, one gap below its lowest node. The
 * template keeps its own internal layout — only the whole block moves.
 */
function insertionOffset(
  existing: Node<NodeData>[],
  incoming: Node<NodeData>[],
  at?: { x: number; y: number },
): { x: number; y: number } {
  const source = nodesBoundingBox(incoming as Node[]);
  // A named drop point (#348) answers the question outright: put the block's
  // top-left there. The existing graph is not consulted, so a drop CAN land
  // on top of a node that is already there -- which is the user's call to
  // make, and one Ctrl+Z away either way.
  if (at) return source ? { x: at.x - source.x, y: at.y - source.y } : { x: 0, y: 0 };
  const target = nodesBoundingBox(existing as Node[]);
  // An empty canvas (or a template with nothing in it) needs no move at all.
  if (!target || !source) return { x: 0, y: 0 };
  return {
    x: target.x - source.x,
    y: target.y + target.height + INSERT_GAP - source.y,
  };
}

/** A non-null, non-array object: the one shape a params map is read as. */
function isPlainRecord(value: unknown): value is Record<string, any> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

// Replace every SECRET-typed param value with '' so secrets (e.g. an LLM API
// key typed into the canvas) never reach a saved file or exported JSON. The
// node definition (attached by buildFlowNode / resolveSerializedNodes) tells
// us which params are secret. The backend save endpoint re-scrubs as
// defense-in-depth; this is the primary strip.
function stripSecretParams(
  params: Record<string, any>,
  definition: NodeDefinition | undefined,
): Record<string, any> {
  if (!params) return params;
  const secretNames = (definition?.params ?? [])
    .filter((p) => p.param_type === 'secret')
    .map((p) => p.name);
  if (secretNames.length === 0) return params;
  const cleaned = { ...params };
  for (const name of secretNames) {
    if (name in cleaned) cleaned[name] = '';
  }
  return cleaned;
}

// Blank SECRET-typed values embedded in a preset node's `internalParams`.
// A preset's `exposed_params` carry each exposed param's `param_def`, so a
// param exposed as `secret` (an OLD preset created before secrets were
// withheld from presets — see backend routes_presets) pins the exact
// (internal_node, param_name) slot to blank. New presets expose no secret at
// all, so nothing matches and internalParams passes through untouched. Only
// the secret slots are blanked; every other inner override persists. Returns
// the same reference when there is nothing to strip, so callers can cheaply
// detect a no-op.
function stripSecretInternalParams(
  internalParams: Record<string, Record<string, any>> | undefined,
  preset: PresetDefinition | PresetDefinition[] | undefined,
): Record<string, Record<string, any>> | undefined {
  if (!internalParams || !preset) return internalParams;
  const presets = Array.isArray(preset) ? preset : [preset];
  // A definition off a file can lack `exposed_params`, and a card's entry for
  // an inner node can be anything: both are read, never trusted.
  const secretSlots = presets.flatMap((definition) =>
    (Array.isArray(definition?.exposed_params) ? definition.exposed_params : []).filter(
      (ep) => ep?.param_def?.param_type === 'secret',
    ),
  );
  if (secretSlots.length === 0) return internalParams;
  let cleaned: Record<string, Record<string, any>> | null = null;
  for (const ep of secretSlots) {
    const inner = internalParams[ep.internal_node];
    if (isPlainRecord(inner) && ep.param_name in inner) {
      if (cleaned === null) {
        cleaned = Object.fromEntries(
          Object.entries(internalParams).map(([id, values]) => [
            id,
            isPlainRecord(values) ? { ...values } : values,
          ]),
        );
      }
      cleaned[ep.internal_node][ep.param_name] = '';
    }
  }
  return cleaned ?? internalParams;
}

/**
 * A preset definition as it is written (#541): autosave, Save, every export,
 * the clipboard and the Run message all carry this copy.
 *
 * An inner node's SECRET params come from the node list, the rule the server
 * scrubs a portable definition by (`scrub_preset_definition_secrets`), plus
 * the slots the definition itself exposes as SECRET on that node. A type the
 * list does not have at this moment -- it has not answered yet, its fetch
 * failed, or the plugin that supplies the type is disabled -- keeps every
 * value except the ones known to be keys (`knownSecretsOfDefinitionNode`), the
 * rule a node inside a block gets (`stripSubgraphSecrets`). Blanking every
 * value instead destroyed the definition: the document's copy is the one that
 * runs and the one the next Save writes, so reinstalling the preset could not
 * bring a setting back. Run sends the same copy. A server that does not know
 * the type either refuses the run ("Unknown node type" once the preset is
 * expanded) and keeps every value of that node out of the run it stores (#537).
 *
 * A definition the backend cannot read is kept rather than dropped, so that
 * the server refuses the graph by the preset's name instead of running an
 * installed one of that name. Only what can be read of it is stripped.
 */
function stripPresetDefinitionSecrets(
  presets: PresetDefinition[],
): PresetDefinition[] {
  let listChanged = false;
  const cleaned = presets.map((preset) => {
    const exposedList = Array.isArray(preset.exposed_params) ? preset.exposed_params : [];
    let changed = false;
    const nodes = Array.isArray(preset.nodes)
      ? preset.nodes.map((node) => {
          if (!isPlainRecord(node) || !isPlainRecord(node.params)) return node;
          const params = stripSecretParams(
            node.params,
            knownSecretsOfDefinitionNode(node, exposedList),
          );
          if (params === node.params) return node;
          changed = true;
          return { ...node, params };
        })
      : preset.nodes;
    const exposed_params = exposedList.map((exposed) => {
      if (exposed?.param_def?.param_type !== 'secret' || exposed.param_def.default === '') {
        return exposed;
      }
      changed = true;
      return {
        ...exposed,
        param_def: { ...exposed.param_def, default: '' },
      };
    });
    if (!changed) return preset;
    listChanged = true;
    // Only the lists that were there: an entry is written as it came.
    return {
      ...preset,
      ...(Array.isArray(preset.nodes) ? { nodes } : {}),
      ...(Array.isArray(preset.exposed_params) ? { exposed_params } : {}),
    };
  });
  return listChanged ? cleaned : presets;
}

/**
 * What is known to be a key on one inner node of a definition: the params its
 * type declares SECRET -- by the node list, or for a type the list does not
 * have, by what was declared SECRET on it earlier this session
 * (`rememberedSecrets`) -- and the definition's own exposed slots of SECRET
 * type on that node. As a definition, for `stripSecretParams`.
 */
function knownSecretsOfDefinitionNode(
  node: Record<string, any>,
  exposedParams: PresetDefinition['exposed_params'],
): NodeDefinition {
  const declared = serverDefinitionOf(node.type)
    ?? (typeof node.type === 'string' ? rememberedSecrets(node.type) : undefined);
  const exposed = exposedParams
    .filter((ep) => ep?.param_def?.param_type === 'secret' && ep.internal_node === node.id)
    .map((ep) => ({ ...ep.param_def!, name: ep.param_name }));
  return {
    node_name: typeof node.type === 'string' ? node.type : '',
    category: '', description: '', inputs: [], outputs: [],
    params: [...(declared?.params ?? []), ...exposed],
  };
}

function referencedPresetDefinitions(
  tab: Pick<TabState, 'nodes' | 'presets'>,
  subgraphs: SubgraphDefinition[],
): PresetDefinition[] {
  const installed = useNodeDefStore.getState().presets;
  const owned = new Map(
    effectivePresets(tab.presets ?? [], []).map((preset) => [preset.preset_name, preset]),
  );
  const global = new Map(
    effectivePresets(installed, []).map((preset) => [preset.preset_name, preset]),
  );
  const seen = new Set<string>();
  const referenced: PresetDefinition[] = [];
  const queue: Array<{ name: string; attached?: PresetDefinition; depth: number }> = [];
  const enqueue = (name: string, attached?: PresetDefinition, depth = 1) => {
    queue.push({ name, attached, depth });
  };
  for (const node of tab.nodes) {
    const type = node.data?.type;
    if (typeof type !== 'string' || !type.startsWith('preset:')) continue;
    // A record of an older build carried the card's definition as it stood;
    // one with no name is no definition, and the lists below answer instead.
    const attached = node.data.presetDefinition;
    enqueue(
      type.slice('preset:'.length),
      presetDefinitionName(attached) === null ? undefined : attached,
    );
  }
  for (const definition of subgraphs) {
    for (const raw of definition.nodes as Array<{ type?: unknown }>) {
      const type = typeof raw?.type === 'string' ? raw.type : '';
      if (type.startsWith('preset:')) enqueue(type.slice('preset:'.length));
    }
  }
  // A cursor, not `shift()`, which moves every queued entry on each call.
  for (let next = 0; next < queue.length; next += 1) {
    const { name, attached, depth } = queue[next];
    if (seen.has(name)) continue;
    const definition = attached ?? owned.get(name) ?? global.get(name);
    if (!definition) continue;
    seen.add(name);
    referenced.push(definition);
    // A definition the backend cannot read may have no `nodes` to follow.
    if (depth >= 10 || !Array.isArray(definition.nodes)) continue;
    for (const internal of definition.nodes) {
      const type = typeof internal?.type === 'string' ? internal.type : '';
      if (type.startsWith('preset:')) {
        enqueue(type.slice('preset:'.length), undefined, depth + 1);
      }
    }
  }
  return stripPresetDefinitionSecrets(referenced);
}

/**
 * Blank the SECRET values in one preset node's `internalParams` (#541).
 *
 * The one rule for a preset node wherever it is written: on the canvas
 * (`getSerializedGraphOf`, `stripNodeSecretsForPersist`) and inside a block
 * (`stripSubgraphSecrets`). The canvas paths used to ask only the definition
 * attached to the node. A card pasted at the top level of a document that owns
 * its name is attached to the document's definition, so a value typed against
 * the installed definition -- in a slot only that one declares SECRET -- went
 * into autosave and every export.
 *
 * A run uses one definition per name. The scrub takes every definition that
 * can give the name a meaning: the one attached to the node (a node inside a
 * block has none), the document's own (`ownedPresets`) and the installed one,
 * each the first of its list by that name -- plus the slots remembered this
 * session (`rememberedPresetSecrets`). Those cover a definition that has left
 * its list: the installed preset a pasted value was typed against can drop out
 * of the palette (a plugin disabled) while the document's definition, which
 * never declared that slot, stays. The remembered slots only ever blank;
 * nothing runs or draws from them. Every inner param whose type declares it
 * SECRET is blanked as well, exposed or not (`innerSecretSlots`), the rule the
 * server scrubs a preset node by.
 *
 * `keepSecrets` (Run) keeps the values the server blanks in the run it stores
 * and leaves out every other one. The server blanks a slot of `preset:<name>`
 * when a definition it consults puts a node at that inner id whose type it
 * declares the param SECRET on. It consults the entry for the name in the
 * `presets[]` the run sends (`sentPresets`), and its own installed preset --
 * which the palette's copy cannot vouch for: that preset can have changed or
 * gone on the server since this page fetched it (an uninstall in another
 * window), and a key kept on its word would then be stored as typed. So Run
 * keeps a value only where the sent definition places it and blanks every
 * other slot of the union, exposed or found by inner type: the trade-off the
 * remembered slots already make.
 */
function stripPresetNodeSecrets(
  internalParams: Record<string, Record<string, any>> | undefined,
  presetName: string,
  attached: PresetDefinition | undefined,
  ownedPresets: readonly PresetDefinition[] | undefined,
  keepSecrets: boolean,
  sentPresets?: readonly PresetDefinition[],
): Record<string, Record<string, any>> | undefined {
  const named = (list: readonly PresetDefinition[] | undefined) =>
    (Array.isArray(list) ? list : []).find((p) => presetDefinitionName(p) === presetName);
  const owned = named(ownedPresets);
  const installed = named(useNodeDefStore.getState().presets);
  const declaring = [
    ...new Set([attached, owned, installed, rememberedPresetSecrets(presetName)]),
  ].filter((candidate): candidate is PresetDefinition => isPlainRecord(candidate));
  if (!keepSecrets) {
    return stripSecretInternalParams(internalParams, [
      ...declaring,
      ...declaring.map(innerSecretSlots),
    ]);
  }
  const sent = named(sentPresets);
  const consulted = sent ? [sent] : [];
  return stripSecretInternalParams(
    internalParams,
    [...declaring, ...declaring.map(innerSecretSlots)].map((definition) =>
      presetSlotsTheServerMisses(definition, consulted),
    ),
  );
}

/**
 * `preset` with every `(inner id, param)` whose inner node's type declares
 * the param SECRET as its exposed slots, whether the definition exposes them
 * or not: the server's rule for a preset node's `internalParams`
 * (`_preset_secret_param_map`). An older or hand-made definition can carry a
 * key in a param it never exposed, and `addPresetNode` copies every inner
 * param into the card. A type the node list does not have goes by what was
 * declared SECRET on it earlier this session, as in a block.
 */
function innerSecretSlots(preset: PresetDefinition): PresetDefinition {
  const slots: PresetDefinition['exposed_params'] = [];
  for (const node of Array.isArray(preset.nodes) ? preset.nodes : []) {
    if (!isPlainRecord(node) || typeof node.id !== 'string') continue;
    const declared = serverDefinitionOf(node.type)
      ?? (typeof node.type === 'string' ? rememberedSecrets(node.type) : undefined);
    for (const p of declared?.params ?? []) {
      if (p.param_type !== 'secret') continue;
      slots.push({
        internal_node: node.id, param_name: p.name, display_name: p.name, group: '',
        param_def: p,
      });
    }
  }
  return { ...preset, exposed_params: slots };
}

/** The preset a canvas preset node's type names. */
function presetNameOf(data: NodeData): string {
  return typeof data.type === 'string' && data.type.startsWith('preset:')
    ? data.type.slice('preset:'.length)
    : data.presetDefinition?.preset_name ?? '';
}

// Blank every SECRET-typed value inside SUBGRAPH DEFINITIONS (core#137).
//
// A node that lives inside a collapsed block is an ordinary node holding an
// ordinary API key; nothing about being in a block makes it less of a secret.
// Two things make this a separate function rather than a reuse of the node
// strip above:
//
//  - a definition's entries are the SERIALIZED shape (`type` at the top
//    level, no attached `data.definition`), so the param schema has to be
//    resolved through the node registry the way `resolveSerializedNodes`
//    does, and a preset among them through the preset registry. A type or
//    preset the lists no longer name falls back to what was declared SECRET
//    on it earlier this session, by a list or by the definition a node
//    carried when it was folded in (`rememberedSecrets` and
//    `rememberedPresetSecrets` in the node-def store): the fetch that drops a
//    type does not make its key stop being a key;
//  - `subgraphs` is a FLAT list — a block inside a block is a
//    `subgraph:<id>` REFERENCE into this same list — so one pass over the
//    list reaches every node at every depth, with no recursion to get wrong.
//
// Returns the SAME array (and the same definition objects) when there is
// nothing to strip, so the persistence record cache stays a pointer compare.
function stripSubgraphSecrets(
  subgraphs: SubgraphDefinition[],
  keepSecrets = false,
  ownedPresets: PresetDefinition[] = [],
  sentPresets?: readonly PresetDefinition[],
): SubgraphDefinition[] {
  if (!subgraphs.length) return subgraphs;
  const { definitions } = useNodeDefStore.getState();
  const defByName = new Map(definitions.map((d) => [d.node_name, d]));
  let listChanged = false;
  const next = subgraphs.map((definition) => {
    let changed = false;
    const nodes = definition.nodes.map((raw: any) => {
      const type: string = raw?.type ?? '';
      const data = raw?.data;
      if (!data) return raw;
      // A type the node list has is one the server has, and the server blanks
      // its SECRET params in the run it stores (#251), so under `keepSecrets`
      // they stay as typed. Any other type is blanked by what was declared
      // SECRET on it earlier, by a list or by the node's own definition when
      // it was folded in -- a custom node since disabled in the Custom Nodes
      // manager, say, or one a reload brought back -- and Run blanks as much
      // of that as the server would miss (see `secretsTheServerMisses`).
      const listed = defByName.get(type);
      const secrets = listed ?? rememberedSecrets(type);
      const params = keepSecrets && listed
        ? data.params
        : stripSecretParams(
            data.params,
            keepSecrets ? secretsTheServerMisses(secrets, type) : secrets,
          );
      // A preset's slots go by its inner nodes' types, which the server may
      // have dropped. A preset the list no longer has (one an opened file
      // brought, after the next fetch) gets no definition into `presets[]`
      // from a block, and without one the server cannot place its slots, so
      // Run blanks every one.
      const internalParams = type.startsWith('preset:')
        ? stripPresetNodeSecrets(
            data.internalParams,
            type.slice('preset:'.length),
            // A node in a block carries no definition of its own.
            undefined,
            ownedPresets,
            keepSecrets,
            sentPresets,
          )
        : data.internalParams;
      if (params === data.params && internalParams === data.internalParams) {
        return raw;
      }
      changed = true;
      return {
        ...raw,
        data: {
          ...data,
          ...(params !== undefined ? { params } : {}),
          ...(internalParams !== undefined ? { internalParams } : {}),
        },
      };
    });
    if (!changed) return definition;
    listChanged = true;
    return { ...definition, nodes };
  });
  return listChanged ? next : subgraphs;
}

export function _stripSubgraphSecretsForTesting(
  subgraphs: SubgraphDefinition[],
  ownedPresets: PresetDefinition[],
): SubgraphDefinition[] {
  return stripSubgraphSecrets(subgraphs, false, ownedPresets);
}

// ── keepSecrets: what the Run message keeps ──
//
// Run keeps the SECRET values the user typed, because the run needs them, and
// the server blanks them in the copy of the run it stores (#251). The server
// can blank only what its own node registry calls SECRET, though. A node whose
// type it has dropped (a custom node disabled in the Custom Nodes manager, a
// plugin that is not loaded) still draws its fields from its old definition,
// so its key would reach the run history as typed, and the run then fails as
// an unknown type anyway. So Run blanks, as Save does, every SECRET value the
// server would miss, judged by the registry it last reported: `useNodeDefStore`,
// fetched from /api/nodes.

/**
 * The registry entry the server resolves `nodeType` to, by the rule of
 * `NodeRegistry.get` (`/api/nodes` reports each entry's registry key as its
 * `node_name`): the exact name wins; a name with no plugin prefix otherwise
 * finds the alphabetically first `<plugin>:<name>`, so an old graph's bare
 * `SecretChat` resolves to `c9:SecretChat`.
 */
function serverDefinitionOf(nodeType: string | undefined): NodeDefinition | undefined {
  // `typeof`, not truthiness: a definition's inner node off a file can carry
  // any value as its type.
  if (typeof nodeType !== 'string' || !nodeType) return undefined;
  const { definitions } = useNodeDefStore.getState();
  const exact = definitions.find((d) => d.node_name === nodeType);
  if (exact || nodeType.includes(':')) return exact;
  // Code-unit order, as Python sorts the keys; not `localeCompare`.
  return definitions
    .filter((d) => d.node_name.endsWith(`:${nodeType}`))
    .sort((a, b) => (a.node_name < b.node_name ? -1 : a.node_name > b.node_name ? 1 : 0))[0];
}

/** Whether the server's registry declares `param` SECRET on `nodeType`. */
function serverBlanksSecret(nodeType: string | undefined, param: string): boolean {
  return (serverDefinitionOf(nodeType)?.params ?? []).some(
    (p) => p.name === param && p.param_type === 'secret',
  );
}

/** `definition` cut down to the SECRET params the server would not blank. */
function secretsTheServerMisses(
  definition: NodeDefinition | undefined,
  nodeType: string | undefined,
): NodeDefinition | undefined {
  if (!definition) return definition;
  return {
    ...definition,
    params: (definition.params ?? []).filter(
      (p) => p.param_type === 'secret' && !serverBlanksSecret(nodeType, p.name),
    ),
  };
}

/**
 * `preset` cut down to the exposed SECRET slots the server would not blank in
 * the run it stores (#541). The server blanks `(inner id, param)` when one of
 * the definitions it consults for the name (`consulted`) puts a node at that
 * inner id whose type its registry declares the param SECRET on, each
 * definition judged by its own node types (`_preset_secret_param_map` in
 * `backend/app/core/secret_params.py`).
 */
function presetSlotsTheServerMisses(
  preset: PresetDefinition,
  consulted: readonly PresetDefinition[],
): PresetDefinition {
  const placed = (innerId: string, param: string) =>
    consulted.some((definition) =>
      (Array.isArray(definition.nodes) ? definition.nodes : []).some(
        (node) =>
          isPlainRecord(node) && node.id === innerId && serverBlanksSecret(node.type, param),
      ),
    );
  return {
    ...preset,
    exposed_params: (Array.isArray(preset.exposed_params) ? preset.exposed_params : []).filter(
      (ep) => ep?.param_def?.param_type === 'secret' && !placed(ep.internal_node, ep.param_name),
    ),
  };
}

// Return a copy of `nodes` with every SECRET-typed value blanked in both
// `data.params` (via the node definition) and, for preset nodes,
// `data.internalParams` (via `stripPresetNodeSecrets`). Every node is copied,
// because `data.presetDefinition` is left out: the record carries each
// definition once, in its `presets` (#541), and the restore attaches it
// again. What keeps an idle tab cheap is the record cache (`persistedTabsFor`).
// Used before writing to localStorage so a typed API key never survives a page
// refresh — honouring the field's "Session only" promise (a refresh drops
// typed keys).
function stripNodeSecretsForPersist(
  nodes: Node<NodeData>[],
  ownedPresets: PresetDefinition[] | undefined,
): Node<NodeData>[] {
  return nodes.map((n) => {
    const params = stripSecretParams(n.data.params, n.data.definition);
    const internalParams = n.data.isPreset
      ? stripPresetNodeSecrets(
          n.data.internalParams,
          presetNameOf(n.data),
          n.data.presetDefinition,
          ownedPresets,
          false,
        )
      : n.data.internalParams;
    const { presetDefinition: _presetDefinition, ...dataWithoutPresetDefinition } = n.data;
    return {
      ...n,
      data: {
        ...dataWithoutPresetDefinition,
        params,
        ...(n.data.isPreset ? { internalParams } : {}),
      },
    };
  });
}

// ── Persistence ──
//
// Two tiers since #125. IndexedDB is the store of record: one record per tab,
// structured-cloned rather than stringified, with no practical size limit.
// localStorage is what the app used before, and stays on as (a) the source
// the first IndexedDB load migrates FROM, and (b) the write target when
// IndexedDB is unavailable — private-browsing modes, sandboxed frames, and
// jsdom, which has none at all.
//
// Both tiers key off the same project-scoped `_storageKey()`, and both store
// the same `PersistedTab` shape, so the migration is a straight copy and a
// downgrade still finds the last blob localStorage held.

const STORAGE_KEY_BASE = 'codefyui-tabs';
/** Set once the flat scope's tabs were copied into a project (R2). */
const FLAT_TABS_CARRIED_KEY = 'codefyui-flat-tabs-carried';

// Persistence key is scoped to the active project so `--project B` never
// resurrects project A's tabs (ID10). Non-project mode keeps the bare base key
// -> byte-for-byte unchanged.
function _storageKey(): string {
  const pid = useProjectStore.getState().projectDir;
  return pid ? `${STORAGE_KEY_BASE}::${pid}` : STORAGE_KEY_BASE;
}

/** The same key, for the recovery screen that reads storage directly (#555). */
export function autosaveScope(): string {
  return _storageKey();
}

/**
 * One tab as it is written to storage. Exported because `tabPersistence`
 * stores these as individual IndexedDB records (#125) and needs the shape.
 */
export interface PersistedTab {
  id: string;
  name: string;
  description?: string;
  /** The graph's assigned device. Absent when the graph follows Settings. */
  graphDevice?: string | null;
  currentGraphFile?: string | null;
  /**
   * The display name of the graph in `currentGraphFile`. Absent on a tab
   * bound to nothing, and absent on every record 2.8.0 wrote -- that build
   * stored the stem alone. Such a record restores with a file and no name,
   * which `saveActiveGraph` answers by asking for one rather than by saving
   * the graph under its own stem and renaming it.
   */
  currentGraphName?: string | null;
  projectOrigin?: string | null;
  readOnly?: boolean;
  /**
   * The tab's compare-and-swap counter (#341). Absent on a record written
   * before this feature; such a record restores as 1, which is exactly what
   * a fresh tab has, so a plugin's stored `expectedRevision` from a previous
   * session fails closed rather than matching by accident.
   */
  revision?: number;
  /** Provenance for a tab a plugin opened and asked to keep (#341). */
  source?: WorkspaceSource;
  nodes: Node<NodeData>[];
  edges: Edge[];
  /** Portable definitions needed by this document. Absent in legacy records. */
  presets?: PresetDefinition[];
  segmentGroups?: SegmentGroup[];
  /**
   * Subgraph definitions (core#137). Absent on a graph that has none, so a
   * workspace nobody has collapsed anything in persists byte-identically.
   *
   * The EDITING STACK is deliberately not persisted: a reload puts you back
   * at the top level of the graph, with every block edit already folded
   * into its definition by flushSubgraphEditing.
   */
  subgraphs?: SubgraphDefinition[];
  recordOutputs?: boolean;
  /**
   * #121: the run this tab was watching, persisted ONLY while it might
   * still be alive (see saveTabs). On the next load the hook asks the
   * server whether it really is, and re-attaches if so — which is how
   * "close the tab, reopen it, the training is still going" works.
   */
  lastRunId?: string;
  verboseMode?: boolean;
  seed?: number | null;
  deterministic?: boolean;
  graphId?: string;
  // "Persist weights between runs", written only while it is on. The
  // key 2.8.8 used, `weightsPersistent`, is ignored on read: that build
  // wrote `true` into every record, so a choice cannot be told from the
  // old default.
  keepWeights?: boolean;
  backwardMode?: boolean;
  autoBackward?: boolean;
}

// Throttle the user-facing persistence warnings so a long editing session
// doesn't burst N toasts while storage stays broken. One per minute is plenty
// to surface "your work isn't being saved". Keyed by message, so a failing
// READ and a failing WRITE cannot silence each other — they are different
// problems with different advice.
const _lastPersistenceWarn = new Map<string, number>();

function warnPersistence(messageKey: TranslationKey): void {
  const now = Date.now();
  if (now - (_lastPersistenceWarn.get(messageKey) ?? 0) <= 60_000) return;
  // Opened before the toast is attempted, so a throwing i18n/toast layer
  // cannot turn this into a per-save retry loop.
  _lastPersistenceWarn.set(messageKey, now);
  try {
    useToastStore.getState().addToast(useI18n.getState().t(messageKey), 'error');
  } catch {
    /* toast/i18n not initialised yet — nothing useful to do here */
  }
}

/** Build the storage record for one tab. */
function buildPersistedTab(input: TabState): PersistedTab {
  // Autosave stores the whole graph, never the sub-canvas the user is looking
  // at: a refresh mid-edit must not turn a block's insides into the tab.
  const t = flushSubgraphEditing(input);
  const liveSubgraphIds = reachableSubgraphIds(t.nodes, t.subgraphs ?? []);
  const reachable = (t.subgraphs ?? []).filter((definition) =>
    liveSubgraphIds.has(definition.id),
  );
  const presets = referencedPresetDefinitions(t, reachable);
  const subgraphs = stripSubgraphSecrets(t.subgraphs ?? [], false, t.presets);
  return {
    id: t.id,
    name: t.name,
    revision: t.revision,
    // Only when set, so a tab the user opened persists byte-identically.
    ...(t.source ? { source: t.source } : {}),
    description: t.description,
    // Only persisted when set, so a tab that follows Settings keeps its
    // stored shape.
    ...(t.graphDevice != null ? { graphDevice: t.graphDevice } : {}),
    currentGraphFile: t.currentGraphFile,
    // Only persisted when set, following `graphDevice` above and
    // `projectOrigin` below: a tab bound to nothing writes the same record
    // 2.8.0 wrote for it, byte for byte, so nothing about adding this field
    // rewrites an existing workspace.
    ...(t.currentGraphName != null ? { currentGraphName: t.currentGraphName } : {}),
    // Only persisted when set, so non-project localStorage is byte-identical.
    ...(t.projectOrigin != null ? { projectOrigin: t.projectOrigin } : {}),
    // Only persisted when true, so an editable graph's localStorage shape
    // stays byte-identical to before this task.
    ...(t.readOnly ? { readOnly: true } : {}),
    // Never persist SECRET param values (typed API keys): they must not
    // survive a page refresh — the field is "Session only". Applied to
    // BOTH places this record carries nodes; stripping only the top level
    // means the promise above holds or not depending on whether the user
    // happened to collapse the node holding the key into a block.
    nodes: stripNodeSecretsForPersist(t.nodes, t.presets),
    edges: t.edges,
    ...(presets.length ? { presets } : {}),
    segmentGroups: t.segmentGroups,
    // Optional-chained like the flush above: a tab object built before this
    // field existed (a test double, an older persisted record) must still
    // persist rather than throw on the autosave path.
    ...(subgraphs.length ? { subgraphs } : {}),
    // Only while the run might still be in flight, so a finished run's
    // id never survives a reload: the Inspector's captured outputs live
    // in a process-lifetime store, and pointing it at a run whose
    // outputs are gone would replace "not run yet" with an empty view.
    // Keeps localStorage byte-identical for an idle tab, too.
    ...(t.status === 'running' && t.lastRunId ? { lastRunId: t.lastRunId } : {}),
    recordOutputs: t.recordOutputs,
    verboseMode: t.verboseMode,
    seed: t.seed,
    deterministic: t.deterministic,
    graphId: t.graphId,
    // Under the new key, and only while on (see `PersistedTab`).
    ...(t.weightsPersistent ? { keepWeights: true } : {}),
    backwardMode: t.backwardMode,
    autoBackward: t.autoBackward,
  };
}

// Last record built per tab, with the exact inputs it was built from (#125).
//
// `buildPersistedTab` walks every node (secret stripping), so before this
// cache a five-tab workspace re-walked all five graphs every 250ms because
// ONE of them moved a node. Every field a record reads is either an array the
// store replaces immutably on change — so a reference compare is exact — or a
// scalar, and the scalars are folded into one signature string. A cache hit
// returns the SAME record object, which is also how `tabPersistence`
// recognises a tab it has already made durable and skips writing it.
//
// The node-def store's two lists are inputs too (#541): which inner params are
// keys comes from the node list, and a preset the tab does not own is written
// from the installed one. Every fetch replaces them whole, so they compare by
// reference like the rest, and a record built before /api/nodes answered is
// rebuilt once it has.
interface TabRecordCacheEntry {
  nodes: Node<NodeData>[];
  edges: Edge[];
  presets: PresetDefinition[];
  segmentGroups: SegmentGroup[];
  subgraphs: SubgraphDefinition[];
  subgraphStack: TabState['subgraphStack'];
  definitions: NodeDefinition[];
  installedPresets: PresetDefinition[];
  scalars: string;
  record: PersistedTab;
}
let _recordCache = new Map<string, TabRecordCacheEntry>();

// JSON, not a joined string: `name`, `description` and the file/project paths
// are free text, and any separator character they could contain would let two
// different tabs produce the same signature — a save that never happens.
function scalarSignature(t: TabState): string {
  return JSON.stringify([
    t.name,
    t.description,
    // In the signature so a device change is a cache miss; without it the
    // record is reused and autosave never writes the new device.
    t.graphDevice ?? '',
    t.currentGraphFile ?? '',
    // In the signature for the change the stem cannot show: sanitizing is
    // lossy, so renaming "My Graph" to "My/Graph" leaves the stem `My_Graph`
    // exactly as it was. Without this the cached record is reused, autosave
    // never writes the new name, and the tab comes back after a reload still
    // saving the graph under the title it was renamed away from.
    t.currentGraphName ?? '',
    t.projectOrigin ?? '',
    t.readOnly ? '1' : '0',
    t.status,
    t.lastRunId ?? '',
    t.recordOutputs ? '1' : '0',
    t.verboseMode ? '1' : '0',
    t.graphId,
    t.weightsPersistent ? '1' : '0',
    t.backwardMode ? '1' : '0',
    t.autoBackward ? '1' : '0',
    t.seed ?? '',
    t.deterministic ? '1' : '0',
    String(t.revision),
    t.source ? JSON.stringify(t.source) : '',
  ]);
}

function persistedTabsFor(tabs: TabState[]): PersistedTab[] {
  const next = new Map<string, TabRecordCacheEntry>();
  const { definitions, presets: installedPresets } = useNodeDefStore.getState();
  // A transient tab is skipped whole (#341 section 4.8): an agent's candidate
  // is a proposal, and a proposal that quietly becomes a tab in tomorrow's
  // workspace is worse than one that vanishes. It also keeps a materialized
  // candidate carrying resolved secrets out of IndexedDB.
  const records = tabs.filter((t) => !t.transient).map((t) => {
    const scalars = scalarSignature(t);
    const cached = _recordCache.get(t.id);
    const entry: TabRecordCacheEntry =
      cached &&
      cached.nodes === t.nodes &&
      cached.edges === t.edges &&
      cached.presets === t.presets &&
      cached.segmentGroups === t.segmentGroups &&
      cached.subgraphs === t.subgraphs &&
      cached.subgraphStack === t.subgraphStack &&
      cached.definitions === definitions &&
      cached.installedPresets === installedPresets &&
      cached.scalars === scalars
        ? cached
        : {
            nodes: t.nodes,
            edges: t.edges,
            presets: t.presets,
            segmentGroups: t.segmentGroups,
            subgraphs: t.subgraphs,
            subgraphStack: t.subgraphStack,
            definitions,
            installedPresets,
            scalars,
            record: buildPersistedTab(t),
          };
    next.set(t.id, entry);
    return entry.record;
  });
  // Rebuilt rather than mutated so a closed tab's entry cannot linger.
  _recordCache = next;
  return records;
}

/** The pre-#125 write path: one JSON blob under the scoped key. */
function saveTabsToLocalStorage(records: PersistedTab[], activeTabId: string) {
  try {
    localStorage.setItem(
      _storageKey(),
      JSON.stringify({ activeTabId, tabs: records }),
    );
  } catch {
    // QuotaExceededError / SecurityError / private mode etc. The README
    // promises auto-save; failing silently lets the user lose work without
    // realising.
    warnPersistence('persistence.quotaError');
  }
}

// IndexedDB writes are asynchronous while the debounce that triggers them is
// not, so saves are chained rather than fired concurrently. Two overlapping
// writes would still both name the whole tab set (last one wins), but the
// durability bookkeeping in `tabPersistence` assumes it sees them in order.
let _idbWriteChain: Promise<void> = Promise.resolve();

// #164 follow-up: `saveTabs` retries IndexedDB on EVERY autosave, so a
// persistently broken database re-enters the catch below indefinitely --
// unlike `persistence.quotaError`, which only fires when the fallback write
// ALSO fails, and so is rare. `warnPersistence`'s own throttle is 60s, and
// error toasts never auto-dismiss, so the throttle alone would leave one new
// undismissed toast piling up every minute for the rest of the session. The
// downgrade is a one-time state transition, not a recurring event, so this
// latches it to one toast for the session regardless of how long the
// database stays broken -- deliberately never reset, even if a later save
// happens to succeed (a flaky database earns one warning, not a fresh one
// every time it flickers).
let _downgradeWarned = false;

function saveTabs(tabs: TabState[], activeTabId: string) {
  const records = persistedTabsFor(tabs);
  if (!idbAvailable()) {
    saveTabsToLocalStorage(records, activeTabId);
    return;
  }
  const scope = _storageKey();
  _idbWriteChain = _idbWriteChain
    .then(() => writeSnapshot(scope, records, activeTabId))
    .catch(() => {
      // IndexedDB was there a moment ago and is not now (a version upgrade
      // from another tab, a corrupted database, a browser that revoked
      // storage). Autosave is a promise to the user, so fall back to the
      // tier that may still work rather than dropping the save.
      saveTabsToLocalStorage(records, activeTabId);
      // The fallback above is silent by design (it has its own quotaError
      // notice for when IT fails), but the DOWNGRADE itself must not be
      // (#164): the user just quietly lost the generous IndexedDB ceiling
      // for the 5MB localStorage one, with nothing said about it until a
      // future save fails for real. A distinct key from quotaError /
      // storageUnavailable, so a read failure and a write failure never
      // suppress each other's warning. Latched (see `_downgradeWarned`)
      // rather than left to warnPersistence's 60s throttle alone, or a
      // database that stays broken would re-toast every minute forever.
      if (!_downgradeWarned) {
        _downgradeWarned = true;
        warnPersistence('persistence.downgraded');
      }
    });
}

/** Rebuild one `TabState` from its record, over a base carrying live fields. */
function tabFromPersisted(t: PersistedTab, base: TabState): TabState {
  const presets = withPresetDefaults(t.presets);
  // A record keeps a node as it was, and 2.8.7 kept an opened document's
  // nodes without the params they had defaults for (#556). At import time the
  // node list has not answered yet, so this fills nothing there and the list's
  // arrival does it (`fillParamDefaults`); a later restore has the list.
  const { definitions } = useNodeDefStore.getState();
  // A record carries `lastRunId` only for a run that was in flight when it
  // was written, and the re-attach repaints those nodes as the run goes on.
  // Any other record restores with no run id, so its nodes restore with no
  // run state either: a Completed or Failed badge next to an Inspector that
  // has nothing captured is two answers to one question (#714).
  const inFlight = typeof t.lastRunId === 'string';
  const restored = withParamDefaults(
    normalizePresetAttachments(t.nodes ?? [], presets),
    definitions,
  );
  const nodes = inFlight ? restored : withoutRunState(restored);
  return {
    ...base,
    name: t.name,
    description: t.description ?? '',
    graphDevice: t.graphDevice ?? null,
    currentGraphFile: t.currentGraphFile ?? null,
    // A record written before this field existed carries a file and no name.
    // It restores as null rather than as the stem, which is what routes that
    // tab through `saveActiveGraph`'s one-time name prompt instead of letting
    // its first save rename the graph it is bound to.
    currentGraphName: t.currentGraphName ?? null,
    projectOrigin: t.projectOrigin ?? null,
    readOnly: t.readOnly ?? false,
    // A record without the field is pre-#341: restore as 1 rather than as
    // whatever the placeholder tab happened to be carrying.
    revision: typeof t.revision === 'number' ? t.revision : 1,
    // Never persisted (#596), and never taken from `base`: hydration rebuilds
    // over the live tab with this id, whose `savedRevision` can equal the
    // record's revision while the graph is the record's, not the file's.
    savedRevision: null,
    savedFile: null,
    source: t.source ?? null,
    // A restored tab is, by definition, one that persisted.
    transient: false,
    nodes,
    presets,
    // Autosave stores each edge object as it stands, baked stroke and all, so
    // this is the one door a wire painted by an older palette comes back
    // through: a graph saved before #197 item 5 still draws its TRANSFORM
    // wires in the retired amber, next to port dots painted live from the new
    // one (core#325). The file and example readers do not need this — they go
    // through `resolveSerializedEdges`, which derives every stroke fresh.
    edges: migrateStaleEdgeStrokes(t.edges ?? [], nodes),
    segmentGroups: Array.isArray(t.segmentGroups) ? t.segmentGroups : [],
    // localStorage is user-editable and IndexedDB records outlive format
    // changes, so a restored record gets the same coercion an imported file
    // gets -- the alternative is a workspace that throws on every autosave
    // from the moment it is reopened.
    subgraphs: withSubgraphParamDefaults(normalizeSubgraphs(t.subgraphs), definitions),
    // Never restored from disk: a reload lands at the top level.
    subgraphStack: [],
    lastRunId: inFlight ? t.lastRunId! : null,
    // The run state of the nodes inside blocks, by the same rule: a block
    // entered after the restore paints from this map (#714).
    innerRunStates: inFlight ? base.innerRunStates : {},
    recordOutputs: t.recordOutputs ?? true,
    verboseMode: t.verboseMode ?? false,
    seed: t.seed ?? null,
    deterministic: t.deterministic ?? false,
    // Preserve persisted graphId — required so backend NodeStateStore
    // keeps weights linked to this tab across sessions. Falls back to
    // the freshly generated UUID for legacy tabs.
    graphId: t.graphId ?? base.graphId,
    // The new key only. A 2.8.8 record's `weightsPersistent: true` is
    // the old default written into every tab, so it restores as off, once;
    // a user who had turned the switch on deliberately turns it on again.
    weightsPersistent: t.keepWeights === true,
    backwardMode: t.backwardMode ?? false,
    autoBackward: t.autoBackward ?? false,
  };
}

/** Test seams: the persistence record round-trip, without the debounce. */
export const _buildPersistedTabForTesting = buildPersistedTab;
export const _tabFromPersistedForTesting = tabFromPersisted;
// Also a real export: the recovery screen restores records the way hydration does (#555).
export { tabFromPersisted };
export const _persistedTabsForTesting = persistedTabsFor;

function loadTabs(): { tabs: TabState[]; activeTabId: string } {
  try {
    const raw = localStorage.getItem(_storageKey());
    if (raw) {
      const data = JSON.parse(raw);
      if (Array.isArray(data.tabs)) {
        // An EMPTY array is a real answer, not a missing one: since the last
        // tab became closable, "no tabs open" is a state the user can put the
        // workspace into, and a reload owes them the welcome screen they left
        // rather than a tab they did not ask for. Only a missing or
        // unparseable record falls through to the fresh `Tab 1` below.
        const tabs: TabState[] = data.tabs.map((t: PersistedTab) =>
          tabFromPersisted(t, createTabState(t.id, t.name)),
        );
        const activeTabId = tabs.some((t) => t.id === data.activeTabId)
          ? data.activeTabId
          : tabs[0]?.id ?? NO_ACTIVE_TAB;
        return { tabs, activeTabId };
      }
    }
  } catch {
    // Corrupted data — fall through to default
  }
  const id = generateId();
  return { tabs: [createTabState(id, defaultTabName(1))], activeTabId: id };
}

/** The name a tab gets when nothing names it: "Tab 2", 「分頁 2」 (#684). */
function defaultTabName(n: number): string {
  return useI18n.getState().t('tabs.defaultName', { n });
}

/** The `set` a zustand state creator is handed, named so it can be wrapped. */
type TabSet = Parameters<StateCreator<TabStoreState>>[0];

/**
 * Test seam: the store's WRAPPED `set`, assigned once inside `create()`.
 *
 * `useTabStore.setState` is the RAW setter and skips the revision bump
 * entirely, so it cannot stand in for this. Exported as a `let` because the
 * value does not exist until the factory runs.
 */
export let _setForTesting: TabSet = () => {
  throw new Error('useTabStore has not been created yet');
};

/**
 * The plugin whose `applyOperations` produced the transition currently being
 * notified, or null (#341 section 4.5).
 *
 * Module-level rather than a store field because it is not state: it exists
 * for the duration of one `set`'s synchronous listener fan-out and is cleared
 * by the wrapper the moment that fan-out returns, so `workspace.onChanged`
 * can attach `origin` to a `graph` event without a plugin's write leaving a
 * trace anybody can read afterwards.
 */
let _lastCommitOrigin: { pluginId: string } | null = null;

export function lastCommitOrigin(): { pluginId: string } | null {
  return _lastCommitOrigin;
}

/** Test seam: pretend a commit came from `origin` for the next notification. */
export function _setCommitOriginForTesting(
  origin: { pluginId: string } | null,
): void {
  _lastCommitOrigin = origin;
}

/**
 * `nodes` with the run state in `states` painted on, for the level whose
 * canvas ids take `prefix` in a run (#559). Only the nodes `only` names, when
 * given; nodes with nothing to paint keep their identity, and so does the
 * array when none has.
 */
function paintInnerRunStates(
  nodes: Node<NodeData>[],
  prefix: string,
  states: Record<string, InnerRunState>,
  only?: ReadonlySet<string>,
): Node<NodeData>[] {
  let changed = false;
  const painted = nodes.map((n) => {
    const runId = prefix + n.id;
    if (only && !only.has(runId)) return n;
    const state = states[runId];
    if (!state) return n;
    changed = true;
    const data = { ...n.data };
    if (state.executionStatus !== undefined) {
      data.executionStatus = state.executionStatus;
      data.error = state.error;
    }
    if (state.progress !== undefined) data.progress = state.progress;
    return { ...n, data };
  });
  return changed ? painted : nodes;
}

/**
 * The inner half of `applyTabNodeUpdates` (#559): keep each patched node's
 * run state under its run id, and paint it on every open level that shows the
 * node -- the canvas on screen and the levels stashed between it and the top.
 * The top level is the outer half's: its ids are not run ids of inner nodes.
 * Null when the batch names no node inside a block.
 */
function applyInnerPatches(
  tab: TabState,
  patches: ReadonlyMap<string, import('./nodeUpdateQueue').PendingNodePatch>,
): Pick<TabState, 'innerRunStates' | 'nodes' | 'subgraphStack'> | null {
  let states: Record<string, InnerRunState> | null = null;
  for (const [runId, patch] of patches) {
    if (!patch.inner) continue;
    states ??= { ...tab.innerRunStates };
    const state = { ...states[runId] };
    if (patch.status) {
      state.executionStatus = patch.status.executionStatus;
      state.error = patch.status.error;
    }
    if (patch.progress) state.progress = patch.progress;
    states[runId] = state;
  }
  if (!states) return null;
  const only = new Set(
    [...patches].filter(([, patch]) => patch.inner).map(([runId]) => runId),
  );
  const stack = tab.subgraphStack ?? [];
  // Level i (i >= 1) is stashed in frame i, inside the blocks frames 0..i-1
  // entered; the canvas on screen is inside every one of them.
  const subgraphStack = stack.map((frame, level) =>
    level === 0
      ? frame
      : (() => {
          const nodes = paintInnerRunStates(
            frame.nodes, runNodePrefix(stack.slice(0, level)), states, only);
          return nodes === frame.nodes ? frame : { ...frame, nodes };
        })(),
  );
  const nodes = stack.length
    ? paintInnerRunStates(tab.nodes, runNodePrefix(stack), states, only)
    : tab.nodes;
  return { innerRunStates: states, nodes, subgraphStack };
}

/**
 * Node `data` keys that describe a RUN, not the document (#341, spec rule 3).
 *
 * `getSerializedGraph` writes each node's `data` field by field -- `params`,
 * `internalParams` for a preset, `bypassed` when muted, and the note fields
 * for a note -- so none of these three reaches a saved file, an export or a
 * plugin's `getGraph`. They exist only to paint a card while a run is in
 * flight, and they are written by the hottest path in the store:
 * `applyTabNodeUpdates` rebuilds `data` for every node named in every
 * batched WebSocket frame.
 *
 * Without this list, "revision changes when the document changes" would mean
 * "revision changes several times a second while training runs" -- every
 * plugin's compare-and-swap would expire on a graph the user never touched,
 * which is the same failure that made the comparison content-based in the
 * first place, one field deeper.
 */
const RUN_STATE_DATA_KEYS: ReadonlySet<string> = new Set([
  'executionStatus',
  'error',
  'progress',
]);

/**
 * `nodes` with every run-state key (`RUN_STATE_DATA_KEYS`) reset: status
 * back to idle, no error, no progress. Nodes that carry none of it keep their
 * object, so an idle graph restores reference-for-reference.
 */
function withoutRunState(nodes: Node<NodeData>[]): Node<NodeData>[] {
  return nodes.map((n) => {
    const data = n.data as Record<string, unknown> | undefined;
    if (data == null) return n;
    const stale = Object.keys(data).some(
      (key) => RUN_STATE_DATA_KEYS.has(key)
        && !(key === 'executionStatus' && data[key] === 'idle'),
    );
    if (!stale) return n;
    const clean: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(data)) {
      if (!RUN_STATE_DATA_KEYS.has(key)) clean[key] = value;
    }
    clean.executionStatus = 'idle';
    return { ...n, data: clean as unknown as NodeData };
  });
}

/**
 * Do two node `data` objects differ in anything the DOCUMENT keeps? (#341)
 *
 * Reached only when the two references differ, which is why it can afford to
 * walk keys: `data` is replaced wholesale by every writer in this store, so
 * the reference is still the fast path and this is the slow one.
 *
 * Shallow and reference-wise per key, exactly as the whole-object comparison
 * was: `params` is a fresh object on every param edit, `definition` and
 * `presetDefinition` are swapped rather than mutated. The only judgement here
 * is which keys to skip, and that list is `RUN_STATE_DATA_KEYS`.
 *
 * Key sets must otherwise match, so adding or removing a real field counts.
 * `setNodeExecutionStatus` writes `error` unconditionally -- `undefined` when
 * the node did not fail -- which ADDS an own `error` key to a node that never
 * had one; that is exactly why `error` is on the skip list rather than merely
 * compared.
 */
function nodeDataChanged(
  a: NodeData | undefined,
  b: NodeData | undefined,
): boolean {
  // A node reconstructed from a hand-edited localStorage record -- or built
  // by a test double -- can be missing `data` altogether. This runs inside
  // every `set`, so it coerces rather than throws: the same choice
  // `tabFromPersisted` makes one layer up, and for the same reason.
  if (a == null || b == null) return a !== b;
  let aKeys = 0;
  for (const key of Object.keys(a)) {
    if (RUN_STATE_DATA_KEYS.has(key)) continue;
    aKeys += 1;
    if (!Object.prototype.hasOwnProperty.call(b, key)) return true;
    if (a[key] !== b[key]) return true;
  }
  let bKeys = 0;
  for (const key of Object.keys(b)) {
    if (!RUN_STATE_DATA_KEYS.has(key)) bKeys += 1;
  }
  return aKeys !== bKeys;
}

/**
 * Did this tab's DOCUMENT change between two states? (#341)
 *
 * Four of the five fields an undo frame captures are the document --
 * `activeSegment`, the fifth, is a view choice about which stretch of the
 * graph is highlighted and is deliberately excluded, so a Teaching Inspector
 * focus click does not expire a plugin's compare-and-swap. But their array
 * references are not a usable signal, because React Flow rewrites `nodes` for
 * things that are not the document at all:
 *
 *   - selection -- `applyChange`'s `'select'` case sets `node.selected` on a
 *     fresh shallow copy of the node;
 *   - remeasuring -- a card culled by `onlyRenderVisibleElements` remounts
 *     when it scrolls back into view and reports its size as a `'dimensions'`
 *     change, which writes `measured`, `width` and `height`.
 *
 * A reference-comparing counter would therefore climb while the user simply
 * PANNED THE CANVAS, and every plugin's compare-and-swap would expire against
 * a graph nobody had touched. So this reads content.
 *
 * What it compares, and why each is safe (verified in @xyflow/react 12.10.1,
 * `applyChanges` / `applyChange`, dist/esm/index.mjs:583-696):
 *
 *   - `position` BY VALUE. A `'position'` change assigns the object React
 *     Flow built, so the reference always moves -- even for a drag that ends
 *     where it started, and even on the drag-start change that carries no
 *     coordinates at all.
 *   - `data` BY REFERENCE FIRST. No change type touches `data`, and every
 *     writer in this store replaces it (`{...n.data, ...}`), so an unchanged
 *     reference is proof of an unchanged document and a pointer move costs
 *     nothing. When the reference HAS moved, `nodeDataChanged` decides,
 *     because "the reference moved" is not the same question as "the
 *     document changed": a run rewrites `data` on every node it touches to
 *     paint status and progress, and none of that is saved with the graph.
 *   - `id`, `type`, `parentId` by value -- structural, and never touched by a
 *     change.
 *   - `selected`, `dragging`, `measured`, `width`, `height`, `resizing`,
 *     `zIndex` are deliberately ABSENT. They are the viewport's opinion about
 *     a node, not the graph's.
 *
 * Index-wise behind a length guard: `applyChanges` walks the array in place,
 * so `select`, `position` and `dimensions` never reorder; only `add` and
 * `remove` move anything, and both change the length or the ids at an index.
 * A genuine reorder that preserved every id counts as a change, which is the
 * conservative direction -- serialization writes nodes in array order.
 *
 * Exported for the plugin write path, which asks the same question of a batch
 * before it pushes an undo frame (#397). One rule for both is what keeps a
 * plugin's `committed: true` and "the revision moved" from ever disagreeing.
 */
export function documentChanged(prev: TabState, next: TabState): boolean {
  if (prev === next) return false;

  // The assigned device changes what Run submits and what Save writes, so a
  // plugin's compare-and-swap must expire on it. `description` stays out:
  // it changes the saved bytes and nothing about how the graph runs, and
  // that exclusion predates this field.
  if (prev.graphDevice !== next.graphDevice) return true;
  // The seed is saved and run with the graph too (`settings.seed`).
  if (prev.seed !== next.seed) return true;
  if (prev.presets !== next.presets) {
    if (prev.presets.length !== next.presets.length) return true;
    for (let i = 0; i < next.presets.length; i += 1) {
      if (prev.presets[i] !== next.presets[i]) return true;
    }
  }

  if (prev.nodes !== next.nodes) {
    if (prev.nodes.length !== next.nodes.length) return true;
    for (let i = 0; i < next.nodes.length; i += 1) {
      const a = prev.nodes[i];
      const b = next.nodes[i];
      if (a === b) continue;
      if (
        a.id !== b.id
        || a.type !== b.type
        || a.parentId !== b.parentId
        // Optional-chained for the same reason `nodeDataChanged` tolerates a
        // missing `data`: a node out of a hand-edited record may have no
        // `position`, and a comparison that runs on every `set` must not be
        // the thing that takes the workspace down. Absent on both sides
        // compares equal; absent on one is a change.
        || a.position?.x !== b.position?.x
        || a.position?.y !== b.position?.y
      ) {
        return true;
      }
      // Cheap scalars first; the key walk runs only for a node whose `data`
      // was actually replaced, and then only to ask whether a run wrote it.
      if (a.data !== b.data && nodeDataChanged(a.data, b.data)) return true;
    }
  }

  if (prev.edges !== next.edges) {
    if (prev.edges.length !== next.edges.length) return true;
    for (let i = 0; i < next.edges.length; i += 1) {
      const a = prev.edges[i];
      const b = next.edges[i];
      if (a === b) continue;
      if (
        a.id !== b.id
        || a.source !== b.source
        || a.target !== b.target
        || a.sourceHandle !== b.sourceHandle
        || a.targetHandle !== b.targetHandle
        || a.type !== b.type
        || a.data !== b.data
        || a.style !== b.style
      ) {
        return true;
      }
    }
  }

  // Definitions already have a by-value comparator, written for the undo
  // frame (#200 item 2); a second one here would be the same drift risk this
  // whole function exists to avoid.
  if (prev.subgraphs !== next.subgraphs && !sameSubgraphs(prev.subgraphs, next.subgraphs)) {
    return true;
  }

  if (prev.segmentGroups !== next.segmentGroups) {
    if (prev.segmentGroups.length !== next.segmentGroups.length) return true;
    for (let i = 0; i < next.segmentGroups.length; i += 1) {
      const a = prev.segmentGroups[i];
      const b = next.segmentGroups[i];
      if (a === b) continue;
      if (
        a.id !== b.id
        || a.headNodeId !== b.headNodeId
        || a.tailNodeId !== b.tailNodeId
      ) {
        return true;
      }
    }
  }

  return false;
}

/**
 * Advance `revision` on every tab whose document changed in this transition.
 *
 * ONE chokepoint rather than a bump in each of this file's dozens of mutating
 * actions: a counter maintained by hand in fifty places is a counter that is
 * wrong in one of them, and the one it is wrong in is the one a plugin's
 * compare-and-swap silently trusts. Bumping inside the same `set` also closes
 * the window a subscription-based bump would open, where subscribers briefly
 * see new content carrying the old number.
 *
 * The reference guards are what keep this cheap: `documentChanged` returns on
 * `prev === next` immediately, and each of the four field comparisons is
 * skipped entirely unless that field's array was replaced. A drag frame
 * therefore costs one pass over the nodes with six scalar compares each, on a
 * path that was already allocating a whole new array.
 *
 * A tab whose `revision` the transition ITSELF changed is left alone. That is
 * how the persistence loader states a restored tab's number
 * (`rehydrateForProject` installs tabs rebuilt by `tabFromPersisted`, whose
 * ids can collide with the ones already on screen) without the wrapper
 * overwriting it with `previous + 1`.
 */
function withRevisions(
  prev: TabStoreState,
  next: Partial<TabStoreState>,
): Partial<TabStoreState> {
  const tabs = next.tabs;
  if (!tabs || tabs === prev.tabs) return next;
  const before = new Map(prev.tabs.map((t) => [t.id, t] as const));
  let bumped = false;
  const withBumps = tabs.map((t) => {
    const was = before.get(t.id);
    // A brand-new tab keeps the number `createTabState` gave it.
    if (!was) return t;
    // The loader spoke; do not argue with it.
    if (t.revision !== was.revision) return t;
    if (!documentChanged(was, t)) return t;
    bumped = true;
    return { ...t, revision: was.revision + 1 };
  });
  return bumped ? { ...next, tabs: withBumps } : next;
}

/**
 * The revision `withRevisions` gives a tab that goes from `was` to `next` in
 * one transition: one more when the document changed, the same otherwise.
 *
 * Spelled out beside the wrapper for the commits that record a tab as
 * matching a file (`savedRevision`, #596): such a commit has to name the
 * revision it leaves the tab at, and naming it in that same commit, rather
 * than in a second `set` after it, is what keeps an install one emission.
 * The `savedRevision` tests fail if this and the wrapper ever disagree.
 */
function revisionAfter(was: TabState, next: TabState): number {
  return documentChanged(was, next) ? was.revision + 1 : was.revision;
}

/**
 * `updateTab` for a commit after which the tab matches a file (#596): the
 * patched tab also records, as `savedRevision`, the revision the commit
 * leaves it at, and as `savedFile` the binding it leaves. Hand the result
 * straight to `set`, so `withRevisions` compares the very tab objects this
 * did.
 */
function updateTabMatchingFile(
  tabs: TabState[],
  tabId: string,
  updater: (tab: TabState) => Partial<TabState>,
): TabState[] {
  return tabs.map((tab) => {
    if (tab.id !== tabId) return tab;
    const next = { ...tab, ...updater(tab) };
    return {
      ...next,
      savedRevision: revisionAfter(tab, next),
      savedFile: next.currentGraphFile,
    };
  });
}

/**
 * `updateTab` for a step into or out of a block. The step swaps the canvas,
 * so it moves `revision` (plugins hear it as a `graph` event, and a revision
 * read before it no longer matches), but it is not an edit: whatever changes
 * while a block is open moves the revision on its own. So a tab that matched
 * its file before the step still matches after it. Without this, a look
 * inside a block, or a save while a block is open, made the close x ask
 * whether to discard a graph its file holds.
 */
function updateTabKeepingFileMatch(
  tabs: TabState[],
  tabId: string,
  updater: (tab: TabState) => Partial<TabState>,
): TabState[] {
  return tabs.map((tab) => {
    if (tab.id !== tabId) return tab;
    const next = { ...tab, ...updater(tab) };
    if (tab.savedRevision !== tab.revision) return next;
    return { ...next, savedRevision: revisionAfter(tab, next) };
  });
}

const initialState = loadTabs();

export const useTabStore = create<TabStoreState>((rawSet, get) => {
  // Every `set` in the body below is this one.
  //
  // `replace` is FORWARDED rather than dropped. `TabSet` is zustand's
  // two-overload setter, so `set(x, true)` type-checks at every call site
  // whether or not this wrapper honours it; a wrapper that quietly ignored
  // the flag would turn "replace the state, dropping these keys" into a
  // merge that keeps them, with nothing failing to say so. Nothing in this
  // store passes it today -- the point is that the day something does, it
  // works. `withRevisions` needs no special case: it only ever rewrites
  // `tabs`, and a replace partial is by type the whole state, so the
  // comparison sees the same before/after tab lists either way.
  const set: TabSet = (partial, replace) => {
    const next = (state: TabStoreState) =>
      withRevisions(
        state,
        typeof partial === 'function' ? partial(state) : partial,
      );
    if (replace === true) {
      rawSet(next as (state: TabStoreState) => TabStoreState, true);
    } else {
      rawSet(next);
    }
    // Cleared AFTER `rawSet` returns, i.e. after zustand has finished
    // notifying synchronously -- which is the only window a subscriber can
    // read it in.
    _lastCommitOrigin = null;
  };
  // The wrapper is reachable from nowhere else: every action closes over it,
  // and none of them passes `replace`. Handing it to the test is the only way
  // to prove the flag survives the wrapping.
  _setForTesting = set;

  return {
  tabs: initialState.tabs,
  activeTabId: initialState.activeTabId,

  // ── Tab management ──

  createTab: (options) => {
    const id = generateId();
    const tabCount = get().tabs.length;
    set({
      tabs: [
        ...get().tabs,
        // A new tab starts with the seed of the tab that is active when it
        // is made, so "set the seed, then Import" keeps it when the Import
        // opens a tab of its own; a seed in the file still replaces it. With
        // no tab open there is none to copy.
        {
          ...createTabState(id, options?.title ?? defaultTabName(tabCount + 1)),
          seed: get().getTab(get().activeTabId)?.seed ?? null,
        },
      ],
      // `activate` defaults to true so `addTab` keeps its behaviour exactly.
      ...(options?.activate === false ? {} : { activeTabId: id }),
    });
    return id;
  },

  addTab: (name) => {
    get().createTab({ title: name, activate: true });
  },

  removeTab: (id) => {
    const { tabs, activeTabId } = get();

    const tab = tabs.find((t) => t.id === id);
    if (tab) tab.ws.disconnect();
    // The shared canvas keeps each tab's pan/zoom keyed by id (#125); a
    // closed tab's entry would otherwise outlive it for the whole session.
    forgetViewport(id);
    // A fit still waiting for the tab to come on screen goes with it (#522).
    useUIStore.getState().clearLayoutFit(id);

    const remaining = tabs.filter((t) => t.id !== id);
    // Closing the LAST tab is allowed, and leaves the workspace with no tab at
    // all: `App` renders the welcome screen for that state rather than an
    // editor with nothing to edit. Before, the guard above refused it, so the
    // only way out of a tab you were finished with was to keep it.
    //
    // The index arithmetic below reads `remaining[...]`, which is `undefined`
    // once the list is empty -- so the empty case is answered first, not left
    // to `Math.min(0, -1)`.
    if (remaining.length === 0) {
      set({ tabs: remaining, activeTabId: NO_ACTIVE_TAB });
      return;
    }
    const newActive = activeTabId === id
      ? remaining[Math.min(tabs.findIndex((t) => t.id === id), remaining.length - 1)].id
      : activeTabId;
    set({ tabs: remaining, activeTabId: newActive });
  },

  setActiveTab: (id) => set({ activeTabId: id }),

  renameTab: (id, name) =>
    set({ tabs: updateTab(get().tabs, id, () => ({ name })) }),

  setDescription: (description) =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ description })) }),

  // '' and null both clear the assignment, normalised here so every caller
  // (the toolbar select's empty option included) agrees on what "follow
  // Settings" is stored as. No undo snapshot, like `setSeed`.
  setGraphDevice: (device) =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, () => ({ graphDevice: device || null })),
    }),

  setCurrentGraphFile: (file, name) =>
    get().setTabGraphFile(get().activeTabId, file, name),

  setTabGraphFile: (tabId, file, name) =>
    set({
      tabs: updateTab(get().tabs, tabId, () => ({
        currentGraphFile: file,
        // No file, no name. An unbound tab that kept a name left
        // `saveActiveGraph`'s two-field test one field away from passing, and
        // the field it would have been passing on names a file the tab is no
        // longer bound to.
        currentGraphName: file === null ? null : name,
      })),
    }),

  refreshNodeDefinitions: (prefix) => {
    const defs = new Map(
      useNodeDefStore.getState().definitions.map((d) => [d.node_name, d] as const),
    );
    const held = get().tabs;
    const tabs = held.map((tab) => {
      let touched = false;
      const nodes = tab.nodes.map((node) => {
        const type = node.data?.type;
        if (typeof type !== 'string' || !type.startsWith(prefix)) return node;
        const definition = defs.get(type);
        if (!definition || node.data.definition === definition) return node;
        touched = true;
        return { ...node, data: { ...node.data, definition } };
      });
      return touched ? { ...tab, nodes } : tab;
    });
    if (tabs.some((tab, i) => tab !== held[i])) set({ tabs });
  },

  rebindGraphFile: (from, to, exceptTabId) => {
    // Clear Canvas: the bindings undo frames hold go the same way, first
    // (`rebindHistory`); the spared tab keeps its history as it keeps its own.
    const held = get().tabs;
    const rebound = held.map((tab) => (tab.id === exceptTabId ? tab : rebindHistory(tab, from, to)));
    if (rebound.some((tab, i) => tab !== held[i])) set({ tabs: rebound });
    const { tabs } = get();
    // One predicate for the guard below and for the write, so the two can
    // never disagree about which tabs this touches. `exceptTabId` is
    // undefined for the rename and delete callers, and no tab id is
    // undefined, so those keep rebinding every holder exactly as before.
    const affected = (tab: TabState) =>
      tab.currentGraphFile === from && tab.id !== exceptTabId;
    // Nothing written when no tab holds the file, which is most renames and
    // most deletes: a fresh `tabs` array re-renders every subscriber of the
    // list, and the canvas is one of them. The spared tab does not count as a
    // holder here either -- a Save As whose only other binding is the active
    // tab's own has nothing to clear.
    if (!tabs.some(affected)) return;
    set({
      tabs: tabs.map((tab) =>
        affected(tab)
          ? {
              ...tab,
              currentGraphFile: to?.file ?? null,
              // Moves with the file or goes null with it, never on its own:
              // a delete leaves no name to save under, and a rename's whole
              // reason for carrying one is that the next in-place save must
              // write the NEW title rather than the one the file had.
              currentGraphName: to?.name ?? null,
              // A rename relabels the tab as well: it is an explicit new name
              // for the graph, like Save As, which replaces the label too --
              // one the user typed included. A delete keeps the label, and so
              // does a name that is empty: the graph on screen is unchanged.
              name: to?.name || tab.name,
            }
          : tab),
    });
  },

  setTabReadOnly: (v) =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ readOnly: v })) }),

  rehydrateForProject: (projectId) => {
    // Non-project mode keeps the import-time base-key tabs untouched — its
    // scope was already hydrated at import, and re-reading the base key here
    // would throw away edits made since.
    if (projectId !== null) {
      const loaded = loadTabs(); // reads the now-scoped key
      set({ tabs: loaded.tabs, activeTabId: loaded.activeTabId });
      // The synchronous read above only sees localStorage. IndexedDB holds
      // this project's real tabs (and receives them if this is the first load
      // after the upgrade); it answers a round-trip later and wins.
      _startHydration();
    }
  },
  stampActiveTabProject: (projectId) =>
    get().stampTabProject(get().activeTabId, projectId),

  stampTabProject: (tabId, projectId) =>
    set({ tabs: updateTab(get().tabs, tabId, () => ({ projectOrigin: projectId })) }),

  // ── Helpers ──

  getActiveTab: () => {
    const { tabs, activeTabId } = get();
    return tabs.find((t) => t.id === activeTabId)!;
  },

  getTab: (id) => get().tabs.find((t) => t.id === id),

  setTabMeta: (tabId, meta) =>
    set({
      tabs: updateTab(get().tabs, tabId, () => ({
        ...(meta.readOnly !== undefined ? { readOnly: meta.readOnly } : {}),
        ...(meta.source !== undefined ? { source: meta.source } : {}),
        ...(meta.transient !== undefined ? { transient: meta.transient } : {}),
      })),
    }),

  setTabRunSettings: (tabId, settings) =>
    set({
      tabs: updateTab(get().tabs, tabId, () => {
        const next: Partial<TabRunSettings> = {};
        if (settings.seed !== undefined) next.seed = normalizeSeed(settings.seed);
        for (const key of RUN_FLAG_KEYS) {
          const value = settings[key];
          if (value !== undefined) next[key] = value;
        }
        return next;
      }),
    }),

  commitDocument: (tabId, patch) => {
    // Set BEFORE the `set`, read by subscribers during its synchronous
    // fan-out, cleared by the `set` wrapper the moment that returns.
    _lastCommitOrigin = patch.origin ?? null;
    set({
      tabs: updateTab(get().tabs, tabId, (tab) => {
        const dirtyNodeIds = new Set(tab.dirtyNodeIds);
        for (const id of patch.dirtyIds) dirtyNodeIds.add(id);
        // A detail modal or a selection naming a node this commit dropped is
        // the same desync the Delete key exposed, one write path over
        // (`onNodesChange`'s remove branch, #167): harmless while it renders
        // nothing, and a modal that pops back open by itself the moment an
        // undo restores the node. Decided by PRESENCE in the committed
        // document rather than against a list of removals, because a batch can
        // lose a node several ways -- `remove_node`, `clear_graph` -- and the
        // document is the one answer that covers all of them.
        const stillThere = (id: string | null) =>
          id !== null && patch.nodes.some((n) => n.id === id);
        return {
          nodes: patch.nodes,
          nodeDetailNodeId: stillThere(tab.nodeDetailNodeId)
            ? tab.nodeDetailNodeId
            : null,
          vizModalNodeId: stillThere(tab.vizModalNodeId) ? tab.vizModalNodeId : null,
          selectedNodeId: stillThere(tab.selectedNodeId)
            ? tab.selectedNodeId
            : null,
          edges: patch.edges,
          segmentGroups: patch.segmentGroups,
          dirtyNodeIds,
          // The same rule `removeSegmentGroup` follows: a highlight that
          // points into a list it is no longer in draws a bubble around
          // nothing.
          activeSegment:
            tab.activeSegment
            && !patch.segmentGroups.some((s) => s.id === tab.activeSegment!.id)
              ? null
              : tab.activeSegment,
        };
      }),
    });
  },

  pushUndoSnapshotFor: (tabId) => {
    const tab = get().getTab(tabId);
    if (!tab) return;
    const snapshot = undoFrameOf(tab);
    set({
      tabs: updateTab(get().tabs, tabId, (t) => ({
        undoStack: [...t.undoStack.slice(-(MAX_UNDO - 1)), snapshot],
        redoStack: [],
      })),
    });
  },

  // ── Flow actions (active tab) ──

  setNodes: (nodes) =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ nodes })) }),

  setEdges: (edges) =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ edges })) }),

  onNodesChange: (changes) => {
    // Snapshot at drag start for undo (not every pixel)
    const hasDragStart = changes.some(
      (c) => c.type === 'position' && (c as any).dragging === true
    );
    if (hasDragStart) {
      // Check if we already snapshotted for this drag session
      const tab = get().getActiveTab();
      const wasDragging = tab.nodes.some((n) => n.dragging);
      if (!wasDragging) {
        get().pushUndoSnapshot();
      }
    }
    // React Flow sends a deletion's wires to `onEdgesChange` just before its
    // nodes come here; `pushRemovalStep` makes the two one undo step.
    const hasRemove = changes.some((c) => c.type === 'remove');
    if (hasRemove) {
      pushRemovalStep(get);
    }
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => {
        let updatedNodes = applyNodeChanges(changes, tab.nodes) as Node<NodeData>[];

        // Collect IDs of nodes that had position changes (not notes)
        // Narrow via type predicate so `id` is safely accessible — the
        // `NodeChange` union includes `NodeAddChange` which lacks `id`.
        const posChanges = changes.filter(
          (c): c is Extract<NodeChange, { type: 'position' }> =>
            c.type === 'position' && (c as { position?: unknown }).position != null,
        );
        // Bound notes ride along with their parent, which costs up to two more
        // passes over the WHOLE array on every pointer move of a drag — and
        // `map` allocates a fresh array even when it returns every element
        // unchanged. Most graphs (certainly the large ones that make a drag
        // frame expensive) have no bound note at all, so check once and skip
        // both passes: `some` short-circuits and allocates nothing (#125).
        const hasBoundNotes =
          posChanges.length > 0 &&
          updatedNodes.some(
            (n) => n.type === 'noteNode' && n.data.boundToNodeId && n.data.boundOffset,
          );
        if (hasBoundNotes) {
          const movedIds = new Set(posChanges.map((c) => c.id));

          // 1) If a bound note was dragged, update its offset relative to parent
          updatedNodes = updatedNodes.map((n) => {
            if (n.type !== 'noteNode' || !n.data.boundToNodeId || !n.data.boundOffset) return n;
            if (!movedIds.has(n.id)) return n;
            // Note itself was moved — recalculate offset
            const parent = updatedNodes.find((p) => p.id === n.data.boundToNodeId);
            if (!parent) return n;
            return {
              ...n,
              data: {
                ...n.data,
                boundOffset: {
                  x: n.position.x - parent.position.x,
                  y: n.position.y - parent.position.y,
                },
              },
            };
          });

          // 2) If a computational node moved, reposition all its bound notes
          const movedComputational = new Set(
            [...movedIds].filter((id) => {
              const node = updatedNodes.find((n) => n.id === id);
              return node && node.type !== 'noteNode';
            })
          );
          if (movedComputational.size > 0) {
            updatedNodes = updatedNodes.map((n) => {
              if (n.type !== 'noteNode' || !n.data.boundToNodeId || !n.data.boundOffset) return n;
              if (!movedComputational.has(n.data.boundToNodeId)) return n;
              // Skip if the note itself was also moved (user is dragging the note)
              if (movedIds.has(n.id)) return n;
              const parent = updatedNodes.find((p) => p.id === n.data.boundToNodeId);
              // boundToNodeId was just confirmed present in updatedNodes above
              /* v8 ignore start */
              if (!parent) return n;
              /* v8 ignore stop */
              return {
                ...n,
                position: {
                  x: parent.position.x + n.data.boundOffset.x,
                  y: parent.position.y + n.data.boundOffset.y,
                },
              };
            });
          }
        }

        // When a node is removed, unbind notes that were bound to it — and
        // close a detail modal that was showing it.
        //
        // The modal has to be closed HERE, not only in `deleteNode`: React
        // Flow's own Delete key never calls that action, it emits a `remove`
        // change straight into this reducer. Left stale, `nodeDetailNodeId`
        // points at a node that no longer exists — harmless while it renders
        // nothing, but an undo that restores the node would pop the modal
        // back open on its own.
        //
        // `selectedNodeId` gets the same treatment (#167): it is the other
        // half of the same desync the Delete key exposed, just read instead
        // of written. Left stale, it would name a node that no longer
        // exists to every reader of the field (bypass/copy fallbacks,
        // future callers) even though React Flow itself has no opinion left
        // — nothing is `.selected` once its node is gone.
        let nodeDetailNodeId = tab.nodeDetailNodeId;
        let vizModalNodeId = tab.vizModalNodeId;
        let selectedNodeId = tab.selectedNodeId;
        // A segment whose head or tail is gone can never resolve a path, so
        // `deleteNode` drops it. React Flow's own Delete key never reaches
        // that action -- it emits a `remove` change straight into this
        // reducer -- so until now the primary delete gesture left a dangling
        // group behind, rendering nothing and still being written to the file
        // on the next save. Same pruning, same place the notes are unbound
        // (#341 section 5.5).
        let segmentGroups = tab.segmentGroups;
        let activeSegment = tab.activeSegment;
        if (hasRemove) {
          const removedIds = new Set(
            changes.filter((c) => c.type === 'remove').map((c) => c.id)
          );
          updatedNodes = updatedNodes.map((n) => {
            if (n.type !== 'noteNode' || !n.data.boundToNodeId) return n;
            if (!removedIds.has(n.data.boundToNodeId)) return n;
            return { ...n, data: { ...n.data, boundToNodeId: null, boundOffset: null } };
          });
          if (nodeDetailNodeId !== null && removedIds.has(nodeDetailNodeId)) {
            nodeDetailNodeId = null;
          }
          if (vizModalNodeId !== null && removedIds.has(vizModalNodeId)) {
            vizModalNodeId = null;
          }
          if (selectedNodeId !== null && removedIds.has(selectedNodeId)) {
            selectedNodeId = null;
          }
          const kept = tab.segmentGroups.filter(
            (s) => !removedIds.has(s.headNodeId) && !removedIds.has(s.tailNodeId),
          );
          // A delete that touches no segment hands back the SAME array. The
          // revision counter compares segments by value and would not be
          // fooled either way, but the persistence record cache compares
          // references -- so a fresh array here is a rewritten IndexedDB
          // record on every Delete keystroke, for nothing.
          if (kept.length !== tab.segmentGroups.length) {
            segmentGroups = kept;
            if (activeSegment && !kept.some((s) => s.id === activeSegment!.id)) {
              activeSegment = null;
            }
          }
        }

        return {
          nodes: updatedNodes,
          nodeDetailNodeId,
          vizModalNodeId,
          selectedNodeId,
          segmentGroups,
          activeSegment,
        };
      }),
    });
  },

  onEdgesChange: (changes) => {
    const hasRemove = changes.some((c) => c.type === 'remove');
    if (hasRemove) {
      // A deleted node's wires come here just before the node itself goes
      // to `onNodesChange`: one undo step for the two (`removalUndo.ts`).
      pushRemovalStep(get);
    }
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        edges: applyEdgeChanges(changes, tab.edges),
      })),
    });
  },

  onConnect: (connection) => {
    get().pushUndoSnapshot();
    const edge: Edge = {
      id: generateId(),
      source: connection.source,
      target: connection.target,
      sourceHandle: connection.sourceHandle ?? undefined,
      targetHandle: connection.targetHandle ?? undefined,
      animated: false,
      style: { stroke: '#555', strokeWidth: 2 },
    };
    if (connection.target) get().markDirty(connection.target);
    // A data input takes one source (#562): the wire already feeding this
    // input, if any, goes in the same undo step as the new one arrives.
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => {
        // A wire on a Switch's last empty input adds another (#655), in the
        // same undo step as the wire.
        const target = tab.nodes.find((n) => n.id === connection.target);
        const grown = grownSwitchParams(target, connection.targetHandle);
        return {
          edges: [...withoutOccupants(tab.edges, connection), edge],
          ...(grown && target
            ? {
                nodes: tab.nodes.map((n) =>
                  n.id === target.id ? { ...n, data: { ...n.data, params: grown } } : n,
                ),
              }
            : {}),
        };
      }),
    });
  },

  addNode: (definition, position) => {
    get().pushUndoSnapshot();
    const node = buildFlowNode(definition, position);
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        nodes: [...tab.nodes, node],
      })),
    });
  },

  addPresetNode: (preset, position) => {
    get().pushUndoSnapshot();
    const tab = get().getActiveTab();
    const owned = tab.presets.find((definition) =>
      presetDefinitionName(definition) === preset.preset_name,
    );
    // A palette entry a document's reader added is adopted the way that
    // document's own list was (`withPresetDefaults`).
    const effective = owned ?? withPresetDefaults([preset])[0];
    const internalParams: Record<string, Record<string, any>> = {};
    // A definition the backend cannot read can lack `nodes`. Its card is added
    // all the same, and a run refuses it by the preset's name.
    for (const n of Array.isArray(effective.nodes) ? effective.nodes : []) {
      if (isPlainRecord(n)) internalParams[n.id] = { ...n.params };
    }
    const definition = presetCardDefinition(effective);
    const node: Node<NodeData> = {
      id: generateId(),
      type: 'presetNode',
      position,
      data: {
        label: effective.preset_name,
        type: `preset:${effective.preset_name}`,
        params: {},
        definition,
        isPreset: true,
        presetDefinition: effective,
        internalParams,
        executionStatus: 'idle',
      },
    };
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        nodes: [...tab.nodes, node],
        presets: mergeOwnedPresets(tab.presets, [effective]),
      })),
    });
  },

  updateNodeParams: (nodeId, params) => {
    // paramEdit: a run of edits to one node is ONE undo step; the rule and
    // its reasons are in `paramEditUndo.ts`. An edit that changes nothing
    // writes nothing, so re-picking the option a select already shows leaves
    // no step behind that undoes to the very same graph. It still counts as a
    // keystroke of a run that is going on.
    const tab = get().getTab(get().activeTabId);
    const node = tab?.nodes.find((n) => n.id === nodeId);
    if (!tab || !node) return;
    const current = node.data.params ?? {};
    if (Object.keys(params).every((key) => Object.is(params[key], current[key]))) {
      paramEditKeepAlive(tab.id, nodeId, tab, Date.now());
      return;
    }
    get().markDirty(nodeId);

    // Deleting edges is not something a param edit is expected to do, so it
    // always opens a step of its own BEFORE the write, even in the middle of
    // a run: dropping a script from 8 ports to 1 destroys up to 7 edges, and
    // one Ctrl+Z must bring back exactly those. Decided ahead of the write
    // because `pushUndoSnapshot` captures the CURRENT tab and must see the
    // edges intact.
    const stale = staleEdges(node, { ...current, ...params }, tab.edges);
    const now = Date.now();
    const continues = paramEditContinues(tab.id, nodeId, tab, now);
    if (stale.size > 0 || !continues) get().pushUndoSnapshot();
    markParamEdit(tab.id, nodeId, get().getTab(tab.id)?.undoStack ?? [], now);

    const orphaned = new Set<string>();
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => {
        const node = tab.nodes.find((n) => n.id === nodeId);
        const nextParams = { ...(node?.data.params ?? {}), ...params };
        const nodes = tab.nodes.map((n) =>
          n.id === nodeId
            ? { ...n, data: { ...n.data, params: nextParams } }
            : n
        );
        // A param can change the node's own PORT SET (Split's `chunks`,
        // PythonScript's `input_ports`/`output_ports`, ComposeTransform's
        // `steps`). An edge left hanging off a handle that no longer renders
        // is invisible on the canvas but very much alive in the graph JSON,
        // and the backend validator rejects the whole run for it. Drop those
        // edges here — the one choke point every param edit from every
        // surface goes through.
        const stale = staleEdges(node, nextParams, tab.edges);
        if (stale.size === 0) return { nodes };
        for (const edge of tab.edges) {
          // A consumer that just lost its input is dirty in its own right:
          // once the edge is gone the dirty walk cannot reach it from here.
          if (stale.has(edge.id) && edge.target !== nodeId) orphaned.add(edge.target);
        }
        return { nodes, edges: tab.edges.filter((e) => !stale.has(e.id)) };
      }),
    });
    for (const target of orphaned) get().markDirty(target);
  },

  updatePresetInternalParam: (nodeId, internalNodeId, paramName, value) =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        nodes: tab.nodes.map((n) => {
          if (n.id !== nodeId) return n;
          const prev = n.data.internalParams ?? {};
          return {
            ...n,
            data: {
              ...n.data,
              internalParams: {
                ...prev,
                [internalNodeId]: {
                  ...prev[internalNodeId],
                  [paramName]: value,
                },
              },
            },
          };
        }),
      })),
    }),

  // The plain-click path (FlowCanvas#handleNodeClick) ONLY. Deliberately
  // does NOT sync `.selected` -- contrast `selectNodeExclusively` below.
  //
  // React Flow already applies every click's FULL selection effect to
  // `.selected`, via its own `onNodesChange` dispatch, before `onNodeClick`
  // (and therefore this action) ever runs -- verified against the installed
  // `@xyflow/react` source for all three cases: a plain click (replaces the
  // selection), a shift+click that ADDS to one, and a shift+click that
  // REMOVES a member from one.
  //
  // Re-deriving `.selected` from just `id` here would fight that -- and for
  // a shift+click REMOVAL specifically, it would get it backwards rather
  // than merely redundant: the node the user just removed is, by the time
  // this runs, the one node in the array that is NOT `.selected`, which is
  // indistinguishable from "a stale click landed on a node outside the
  // current selection" (the exact shape `selectNodeExclusively` exists to
  // correct for a right-click). `selectOnlyNode` cannot tell those two
  // apart from the nodes array alone, so it would re-select the node the
  // user just removed and deselect the rest -- the opposite of the click
  // (#167 follow-up). Staying raw for every click side-steps the ambiguity
  // entirely: a click's own selection effect is never touched twice.
  setSelectedNodeId: (id) =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ selectedNodeId: id })) }),

  // Right-click, the ResultsPanel's "click to highlight", the pane-click
  // clear, and anything else that is NOT a plain click and so gets no help
  // from React Flow's own selection handling (#167). Goes through
  // `selectOnlyNode` so `.selected` agrees with `selectedNodeId` by
  // construction -- see that helper's comment for the multi-selection
  // exception, and `setSelectedNodeId` above for why the click path is a
  // separate action rather than sharing this one.
  selectNodeExclusively: (id) =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        selectedNodeId: id,
        nodes: selectOnlyNode(tab.nodes, id),
      })),
    }),

  openPresetModal: (id) =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ presetModalNodeId: id })) }),

  closePresetModal: () =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ presetModalNodeId: null })) }),

  openLayersModal: (id) =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ layersModalNodeId: id })) }),

  closeLayersModal: () =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ layersModalNodeId: null })) }),

  // Opening the detail modal also selects the node, in ONE commit. Every entry
  // point (double-click, context menu, Enter, the modal's own prev/next
  // arrows) therefore leaves the canvas, the config panel and the Inspector
  // pointing at the same node the modal is showing — which is what makes
  // stepping through a graph with the arrow keys read as a walkthrough.
  // `target` deep-links a tab and a port (#129: the edge tooltip's "View
  // stats"). Both are written unconditionally — an omitted target CLEARS
  // them, so opening a node normally after following a deep link lands on the
  // default tab rather than wherever the link went.
  openNodeDetail: (id, target) =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        nodeDetailNodeId: id,
        selectedNodeId: id,
        nodes: selectOnlyNode(tab.nodes, id),
        nodeDetailTab: target?.tab ?? null,
        nodeDetailPort: target?.port ?? null,
        nodeDetailRequest: tab.nodeDetailRequest + 1,
      })),
    }),

  closeNodeDetail: () =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, () => ({
        nodeDetailNodeId: null,
        nodeDetailTab: null,
        nodeDetailPort: null,
      })),
    }),

  openVizModal: (id) =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ vizModalNodeId: id })) }),

  closeVizModal: () =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ vizModalNodeId: null })) }),

  updateNodeLayers: (nodeId, layersJson) => {
    const node = get().getTab(get().activeTabId)?.nodes.find((n) => n.id === nodeId);
    // An Apply is one undo step, like a paramEdit run; an Apply that changed
    // nothing is no step and no write.
    if (node && node.data.params?.layers !== layersJson) {
      get().pushUndoSnapshot();
      set({
        tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
          nodes: tab.nodes.map((n) =>
            n.id === nodeId
              ? { ...n, data: { ...n.data, params: { ...n.data.params, layers: layersJson } } }
              : n
          ),
        })),
      });
    }
  },

  setNodeExecutionStatus: (nodeId, status, error) =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        nodes: tab.nodes.map((n) =>
          n.id === nodeId
            ? { ...n, data: { ...n.data, executionStatus: status, error } }
            : n
        ),
      })),
    }),

  clearExecutionStatus: () =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => {
        // Applied to the canvas on screen and, while a block is open, to the
        // stashed top level (below).
        const cleared = (nodes: Node<NodeData>[]) => nodes.map((n) => ({
          ...n,
          // `progress` too (#486): a run starts here, and the last run's final
          // frame would otherwise sit under the new run's running border --
          // its epoch bar, or the text it had written -- until the new run's
          // first frame arrives. Run state, so the revision does not move.
          data: {
            ...n.data,
            executionStatus: 'idle' as const,
            error: undefined,
            progress: undefined,
          },
        }));
        // Every level stashed while a block is open too: the run reports to
        // the top level and to the blocks open below it
        // (`applyTabNodeUpdates`), and its last run's statuses would otherwise
        // greet the user on the way out. The inner nodes' states go with
        // them (#559), so a block opened later starts clean as well.
        const stack = tab.subgraphStack ?? [];
        return {
          nodes: cleared(tab.nodes),
          innerRunStates: {},
          ...(stack.length
            ? { subgraphStack: stack.map((frame) => ({ ...frame, nodes: cleared(frame.nodes) })) }
            : {}),
        };
      }),
    }),

  insertSwitchesForFanIn: (targets) => {
    const tab = get().getActiveTab();
    const switchDefinition = useNodeDefStore
      .getState()
      .definitions.find((d) => d.node_name === 'Switch');
    if (!tab || !switchDefinition) return 0;
    const wanted = targets && new Set(targets.map((t) => `${t.nodeId}\n${t.port}`));
    const fanIns = fanInInputs(tab.edges).filter(
      (f) => !wanted || wanted.has(`${f.target}\n${f.handle}`),
    );
    let nodes = tab.nodes;
    let edges = tab.edges;
    let lastSwitch: string | null = null;
    const fed: string[] = [];
    for (const fanIn of fanIns) {
      const next = withSwitchFor(nodes, edges, fanIn, switchDefinition);
      if (!next) continue;
      ({ nodes, edges } = next);
      lastSwitch = next.switchId;
      fed.push(fanIn.target);
    }
    if (lastSwitch === null) return 0;
    get().pushUndoSnapshot();
    for (const id of fed) get().markDirty(id);
    set({ tabs: updateTab(get().tabs, tab.id, () => ({ nodes, edges })) });
    const notice = fanInNotices.get(tab.id);
    if (notice !== undefined && fanInInputs(edges).length === 0) {
      useToastStore.getState().removeToast(notice);
      fanInNotices.delete(tab.id);
    }
    get().selectNodeExclusively(lastSwitch);
    return nodes.length - tab.nodes.length;
  },

  clear: () => {
    // Flush the sub-canvas editing stack BEFORE snapshotting, exactly as
    // `getSerializedGraph` and `buildPersistedTab` do. Without it the
    // snapshot captured whatever block the user happened to be standing
    // inside, and the outer graph -- which lived nowhere else -- was gone
    // for good: one undo after File > Clear replaced the user's graph with
    // the block's insides. `File > Clear` is in a menu with no
    // `subgraphStack` gating, so "the user is inside a block" is not a
    // state this action can assume away.
    const active = get().getActiveTab();
    const flushed = flushSubgraphEditing(active);
    // Identity: `flushSubgraphEditing` returns its argument untouched when
    // there is no stack, so this is a no-op from the top level.
    if (flushed !== active) {
      set({
        tabs: updateTab(get().tabs, get().activeTabId, () => ({
          nodes: flushed.nodes,
          edges: flushed.edges,
          subgraphs: flushed.subgraphs,
          subgraphStack: [],
          // Clear Canvas: and the top level's own history back, as Exit all
          // (`exitAllSubgraphs`) leaves it. The block's history goes with the
          // block; kept, its frames were applied to the whole graph by undo.
          ...closeFrameHistory(active.subgraphStack[0], flushed),
        })),
      });
    }
    // Clear Canvas: the push `pushUndoSnapshot` makes, with the document
    // fields reset below added to the frame (`documentFieldsOf`), so one undo
    // brings back the whole tab.
    const before = get().getActiveTab();
    const frame = { ...undoFrameOf(before), ...documentFieldsOf(before) };
    const undoStack = [...before.undoStack.slice(-(MAX_UNDO - 1)), frame];
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ undoStack, redoStack: [] })) });
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        nodes: [],
        edges: [],
        // Portable and block definitions belong to the graph that was cleared.
        presets: [],
        // Definitions belong to the graph that was cleared, and the editing
        // stack points into nodes that no longer exist.
        subgraphs: [],
        subgraphStack: [],
        // Clearing the canvas replaces the document just as opening one does,
        // so it leaves the same residue behind -- through the same helper, so
        // the two cannot drift.
        ...clearedDocumentResidue(tab),
        // A cleared canvas is a fresh, unbound graph. Drop the metadata tied
        // to the previously-open graph so the next save doesn't silently
        // overwrite that file with stale description / segment overlays.
        description: '',
        graphDevice: null,
        currentGraphFile: null,
        // With the file, for the reason the store's own setter pairs them:
        // a name left behind names a file this tab no longer writes to.
        currentGraphName: null,
        segmentGroups: [],
        activeSegment: null,
        // An empty graph is trivially current-format -- never leave a tab
        // that became read-only from a newer-format load stuck refusing
        // Save forever after Clear (ID8 fast-follow, task 16 review
        // Adjudication B / Important finding 1).
        readOnly: false,
      })),
    });
  },

  getSerializedGraph: ({ keepSecrets = false } = {}) => {
    // `getTab`, not `getActiveTab`: the latter asserts its lookup with `!`,
    // and there really can be no active tab -- the welcome screen is that
    // state. A PLUGIN observes it: its panel stays mounted across the close,
    // and `graph.getGraph()` is typically read in a mount effect or a memo,
    // so an undefined tab reaching `getSerializedGraphOf` threw a TypeError
    // inside third-party render code (caught in the browser with the
    // self-learning panel open while closing the last tab).
    //
    // An empty graph is the honest answer rather than a convenient one:
    // nothing is open, so nothing is in it -- the same reasoning
    // `currentGraphView` already applies one field over.
    const { activeTabId, getTab } = get();
    const tab = getTab(activeTabId);
    if (!tab) {
      return { nodes: [], edges: [], presets: [], segmentGroups: [], subgraphs: [] };
    }
    return get().getSerializedGraphOf(tab, { keepSecrets });
  },

  getSerializedGraphOf: (input, { keepSecrets = false } = {}) => {
    // A tab whose canvas is showing a subgraph's insides still SAVES and
    // RUNS the whole graph: flatten the editing stack first, so what is
    // serialized never depends on where the user happens to be standing.
    // Taking the tab as an argument rather than reading the active one is
    // what lets a plugin snapshot a background tab (#341 section 4.3) -- and
    // it costs nothing, because `flushSubgraphEditing` was already pure.
    const tab = flushSubgraphEditing(input);
    // Computed AFTER the flush, so a block the user is editing right now --
    // whose instance is back on the canvas only because the flush put it
    // there -- is never mistaken for an orphan and dropped mid-edit.
    //
    // Optional-chained like the flush and the persist path: tests and older
    // persisted records build tab objects with no `subgraphs` field at all,
    // and serialization -- which every Run goes through -- is the last place
    // that should throw over a missing optional.
    const liveSubgraphIds = reachableSubgraphIds(tab.nodes, tab.subgraphs ?? []);
    const reachable = (tab.subgraphs ?? []).filter((d) => liveSubgraphIds.has(d.id));
    // The definitions this graph sends, ahead of the strip below: under
    // `keepSecrets` each is one of the two the server consults when it blanks
    // a preset's slots in the run it stores. Only the node TYPES of the
    // definitions are read, which the strip does not change.
    const presets = referencedPresetDefinitions(tab, reachable);
    // SECRET values are blanked here, on the nodes below and in a preset's
    // `internalParams`. `keepSecrets` (Run) keeps the ones the server will
    // blank in the run it stores; see `secretsTheServerMisses` and
    // `stripPresetNodeSecrets`.
    const subgraphs = stripSubgraphSecrets(
      reachable,
      keepSecrets,
      tab.presets ?? [],
      presets,
    );

    const nodes = tab.nodes.map((n) => {
      // Note nodes: serialize with note-specific fields
      if (n.type === 'noteNode') {
        return {
          id: n.id,
          type: 'note',
          position: roundPosition(n.position),
          data: {
            noteKind: n.data.noteKind,
            noteContent: n.data.noteContent,
            noteColor: n.data.noteColor,
            boundToNodeId: n.data.boundToNodeId,
            boundOffset: roundOffset(n.data.boundOffset),
            noteWidth: roundDimension(n.data.noteWidth),
            noteHeight: roundDimension(n.data.noteHeight),
          },
        };
      }

      return {
        id: n.id,
        type: n.data.type,
        position: roundPosition(n.position),
        data: {
          params: stripSecretParams(
            n.data.params,
            keepSecrets ? secretsTheServerMisses(n.data.definition, n.data.type) : n.data.definition,
          ),
          ...(n.data.isPreset
            ? {
                internalParams: stripPresetNodeSecrets(
                  n.data.internalParams,
                  presetNameOf(n.data),
                  n.data.presetDefinition,
                  tab.presets,
                  keepSecrets,
                  presets,
                ),
              }
            : {}),
          // Written only when muted (core#128), so a graph nobody has
          // bypassed anything in serializes byte-identically to before.
          ...(n.data.bypassed ? { bypassed: true } : {}),
          // Written only when the user (or an agent, via set_node_meta) has
          // actually renamed the node (#342). `n.data.type` is exactly what
          // the reader falls back to -- `label: raw.data?.label ?? nodeType`,
          // utils/index.ts:505 -- so comparing against it both guarantees the
          // round-trip and keeps an unrenamed graph's bytes unchanged.
          //
          // Deliberately skipped for a subgraph instance and a preset, whose
          // labels come from the definition each time they are read and whose
          // `data.type` therefore never equals the label: emitting for them
          // would rewrite existing files to say something the reader ignores.
          //
          // `typeof n.data.type === 'string'` is not belt-and-braces: a node
          // can reach here with no `type` at all (the field above writes it
          // through unchecked), and serialization -- which every Run goes
          // through -- is the last place that should throw over a missing
          // optional. Such a node has no fallback for the reader to restore
          // from either, so it is left exactly as it serialized before.
          ...(!n.data.isPreset
            && typeof n.data.type === 'string'
            && !n.data.type.startsWith(SUBGRAPH_TYPE_PREFIX)
            && typeof n.data.label === 'string'
            && n.data.label !== ''
            && n.data.label !== n.data.type
            ? { label: n.data.label }
            : {}),
        },
      };
    });

    return {
      nodes,
      edges: tab.edges.map((e) => {
        const isTrigger = e.type === 'triggerEdge' || (e.data as any)?.type === 'trigger';
        return {
          id: e.id,
          source: e.source,
          target: e.target,
          sourceHandle: e.sourceHandle ?? '',
          targetHandle: e.targetHandle ?? '',
          ...(isTrigger ? { type: 'trigger' } : {}),
        };
      }),
      presets,
      segmentGroups: tab.segmentGroups,
      // Only the definitions something can still reach (core#137 review).
      //
      // Deleting the last instance of a block does NOT drop its definition,
      // and deliberately so -- the definition has to stay in memory or
      // undoing the delete would bring back an instance whose block is gone.
      // But there are several ways to delete a node (deleteNode, the Delete
      // key through onNodesChange, clear) and pruning at each of them is how
      // you end up with the invariant true on some paths and false on
      // others. Pruning HERE, at the one boundary every save and every run
      // passes through, covers all of them at once.
      //
      // Transitive, because a definition can hold an instance of another:
      // a block reachable only from INSIDE a reachable block is still live.
      //
      // Always an ARRAY, never undefined. `createTabState` and
      // `tabFromPersisted` -- the only two places a tab object is built --
      // give every real tab a `subgraphs` list, so the coalesce only covers
      // hand-built tab doubles in tests. A public serializer that answers
      // `undefined` because some test object was malformed pushes an
      // `| undefined` into the types of every caller, which is exactly how
      // `Toolbar.handleExportSubgraph` ended up dereferencing a
      // possibly-undefined list.
      //
      // SECRET params inside a definition are blanked by the same rule the
      // top-level nodes above follow: a key does not stop being a key
      // because the node holding it was collapsed into a block.
      subgraphs,
      // The device and the seed, each only when set, in a `settings`
      // block written only when one is -- like `bypassed` above, a graph with
      // neither serializes byte-identically to before. A seed the backend
      // would refuse (the field takes any number) is left out, so it cannot
      // fail a Save; Run and Export still refuse it through the seed they
      // send on their own.
      ...(tab.graphDevice || isRunSeed(tab.seed)
        ? {
            settings: {
              ...(tab.graphDevice ? { device: tab.graphDevice } : {}),
              ...(isRunSeed(tab.seed) ? { seed: tab.seed } : {}),
            },
          }
        : {}),
    };
  },

  // ── Subgraphs (core#137) ──
  //
  // Every action here computes the whole next state and commits it with ONE
  // `set`, after ONE `pushUndoSnapshot()`. That is the only way this store
  // makes a multi-part change a single undo step, and it is what the
  // acceptance criterion "undo restores across collapse/expand" needs.
  //
  // readOnly policy for the six actions below -- deliberate, not accidental:
  //
  //   collapseSelectionToSubgraph, expandSubgraphInstance, renameSubgraph
  //     User-initiated MUTATIONS of the graph. Guarded. Two of the three
  //     were guarded and one was not, which is worse than guarding none:
  //     inconsistent guards advertise a protection that does not exist.
  //
  //   enterSubgraph, exitSubgraph
  //     NAVIGATION. Never guarded. Blocking entry would stop a user READING
  //     a block on a graph they are allowed to open, and blocking exit would
  //     trap them inside one with no way back to the top level.
  //
  //   setSubgraphs
  //     DESERIALIZATION, called by the load path. Never guarded -- guarding
  //     it would make a read-only graph fail to open at all, since readOnly
  //     is set by the very load that then has to install the definitions.
  //
  // Note this is a UI-affordance gate, matching how `readOnly` works
  // everywhere else in this store (a save-time gate; `deleteNode` and
  // `updateNodeParams` are not guarded either). It is not a security
  // boundary, and nothing here should be mistaken for one.

  // CONTRACT, because this is a trap otherwise: call this only AFTER
  // `setNodes`/`setEdges` have installed the graph these definitions belong
  // to. It drops `subgraphStack` without putting a canvas back, so calling
  // it while the user is inside a block leaves the block's INSIDES on screen
  // as if they were the whole graph.
  //
  // No document reader calls this any more (#200 item 8): all three go
  // through `loadGraphDocument` below, which installs nodes, edges and
  // definitions in ONE `set` and so has no order to get wrong. What is left
  // here is the narrow primitive -- "replace only the definition list" --
  // and the contract stays written down because it is still a live trap for
  // anything that reaches for it. Prefer `loadGraphDocument` for anything
  // that is installing a graph.
  //
  // Deliberately does NOT flush the stack itself, which would look like the
  // safer choice and is not: `flushSubgraphEditing` writes whatever is on
  // the canvas back into the definition being edited, and by the time this
  // runs the canvas is already the NEW graph -- it would overwrite the
  // incoming definition with the incoming top level.
  setSubgraphs: (subgraphs) =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, () => ({
        // Every caller is a document reader handing over a list parsed out
        // of a file, and none of them validates the entries -- see
        // `normalizeSubgraphs`. This is the one door they all come through,
        // so the shape is settled here rather than in the four places that
        // later walk it.
        subgraphs: normalizeSubgraphs(subgraphs),
        // A load replaces the graph, so any open sub-canvas was editing a
        // definition that is gone.
        subgraphStack: [],
      })),
    }),

  // ── Installing a whole document (#200 items 4 and 8) ──
  //
  // Three readers open a graph document: `Toolbar.handleLoadGraph`,
  // `Toolbar.handleImportFile` and `openExample.applyToActiveTab`. Each used
  // to hand-sequence five or six setters, and a sequence written out three
  // times is only ever as right as its worst copy: the third one dropped
  // `description` and skipped the format-version gate, so an example whose
  // `format_version` was newer than this build opened EDITABLE -- failing
  // OPEN, the one direction that gate must never fail -- with the previous
  // graph's description still on the tab.
  //
  // The order of that sequence was load-bearing too, and lived only in the
  // comment above `setSubgraphs`. Here there is no order: every field of the
  // tab is computed and committed in ONE `set`, so no subscriber ever
  // observes a half-installed graph and no caller can sequence it wrongly.
  //
  // The save binding (`currentGraphFile`) joined the update in #200 item 9.
  // It looked like it did not belong here -- it is not read off the file --
  // but leaving it outside was the same shape of bug one field over: the
  // example reader never assigned it, so a template opened into a tab bound
  // to foo.json inherited foo.json as its save target and the next Save
  // overwrote that file, silently, without the overwrite prompt (the prompt
  // is skipped precisely BECAUSE the tab claims to be bound to it). Which
  // file a graph writes to is part of installing a graph, so `boundFile` is
  // required rather than optional.
  //
  // Undo is deliberately untouched, matching what all three readers did
  // before: opening a document pushes no snapshot and clears no stack.
  // #200 item 2 has since put `segmentGroups`/`activeSegment` in every frame,
  // so an open is closer to being undoable than it was -- but not there yet:
  // a frame still carries no `description`, no `readOnly` and no tab name, and
  // an undo that restored the previous graph's nodes under the new graph's
  // description would be a worse lie than not offering the step at all.
  loadGraphDocument: (doc) => get().loadGraphDocumentInto(get().activeTabId, doc),

  loadGraphDocumentInto: (tabId, doc) => {
    // Computed here, not by the caller: a reader that forgets the gate is
    // exactly the bug this action closes, and `formatVersion` is untrusted
    // input off a file, so a missing or non-numeric field reads as current.
    const readOnly = isFormatTooNew(doc.formatVersion);
    const name =
      typeof doc.name === 'string' && doc.name.trim() ? doc.name.trim() : null;
    // An entry missing only fields the server fills in gets the same defaults
    // (`withPresetDefaults`). Any other is kept as it came, one the backend
    // cannot read included: the server refuses a graph that uses it by the
    // preset's name, where dropping it here would hand the name to an
    // installed definition. Every reader of the list reads it defensively.
    const documentPresets = Array.isArray(doc.presets) ? doc.presets : [];
    const presets = withPresetDefaults(documentPresets);
    // A file can leave out params a palette drop would have filled (#556).
    // They are filled here, inside the install's one commit, so opening a
    // document still takes one revision step, no undo frame and no dirty
    // mark. Inner nodes of a block get the same, before any visit can take
    // its entry copy of the definition.
    const { definitions } = useNodeDefStore.getState();
    set({
      // The tab now shows what was opened, defaults filled in included, so
      // it records the revision this commit leaves it at as its
      // `savedRevision` (#596): closing it unchanged asks nothing.
      tabs: updateTabMatchingFile(get().tabs, tabId, (tab) => ({
        // A card attached to an entry filled in above runs and draws the
        // filled one; the readers fill before they resolve, so this is rare.
        nodes: withParamDefaults(
          presets === documentPresets
            ? doc.nodes
            : normalizePresetAttachments(doc.nodes, presets),
          definitions,
        ),
        edges: doc.edges,
        presets,
        // Normalized on the way in, as `setSubgraphs` does: every reader
        // hands over a list parsed out of a file and none of them validates
        // the entries.
        subgraphs: withSubgraphParamDefaults(
          normalizeSubgraphs(doc.subgraphs ?? []),
          definitions,
        ),
        // The document IS the top level, so an open sub-canvas was editing a
        // definition this load just replaced. Not flushed, for the reason
        // `setSubgraphs` records: a flush would write the incoming top level
        // back into the incoming definition.
        subgraphStack: [],
        // Written even when the document ships none of them. Both are
        // persisted through save, so a leftover from the graph that was here
        // is not merely cosmetic: it gets written to disk as if it belonged
        // to the graph that replaced it. `activeSegment` follows its list
        // for the same reason `clear()` nulls it -- an overlay naming
        // head/tail ids the new graph does not have.
        segmentGroups: doc.segmentGroups ?? [],
        activeSegment: null,
        // The rest of the per-document residue (core#337), shared verbatim
        // with `clear()` -- see `clearedDocumentResidue` for what is in it,
        // what is deliberately not, and why leaving it behind is not merely
        // untidy.
        ...clearedDocumentResidue(tab),
        description: doc.description ?? '',
        // Same rule as `description`: written on every load, so the previous
        // graph's device cannot ride along into the next Save or Run.
        graphDevice: doc.device ?? null,
        // The opposite rule for the seed: only a seed the document
        // carries replaces the tab's (see `GraphDocument.seed`). `!= null`,
        // because 0 is a seed.
        ...(doc.seed != null ? { seed: doc.seed } : {}),
        readOnly,
        // The save target, stated by the reader and never inherited (#200
        // item 9). This is the field whose absence made an example opened
        // into a tab bound to foo.json overwrite foo.json on the next Save:
        // the graph on screen had been replaced and the binding had not.
        currentGraphFile: doc.boundFile,
        // Paired with the file, and forced to null when there is no file.
        // This is the one door every document reader goes through, so the
        // pairing is enforced here once instead of being trusted to each of
        // them -- and it is what lets `openExample`, `importGraphFile` and
        // the plugin API keep saying `boundFile: null` and nothing else.
        currentGraphName: doc.boundFile === null ? null : (doc.boundName ?? null),
        // Only when the document names one: a tab that was never renamed
        // keeps the label the user is looking at.
        ...(name ? { name } : {}),
      })),
    });
    // Repaired on read (a folder graph): said once, and the tab stays unsaved
    // so the repair is a change the user saves, never one made behind them.
    if (doc.storageRepairs && doc.storageRepairs > 0) {
      get().forgetTabMatch([tabId]);
      useToastStore.getState().addToast(
        useI18n.getState().t('graphs.repairedOnLoad', { count: doc.storageRepairs }),
        'warning',
      );
    }
    // A graph saved before an input took one wire (#658) opens as it is;
    // Run refuses it, so say so now and offer the fix.
    const fanIns = fanInInputs(doc.edges);
    const stale = fanInNotices.get(tabId);
    if (stale !== undefined) {
      useToastStore.getState().removeToast(stale);
      fanInNotices.delete(tabId);
    }
    if (fanIns.length > 0) {
      const { t } = useI18n.getState();
      const notice = useToastStore.getState().addToast(
        t('graphValidation.fanInOnLoad', { count: fanIns.length }),
        'warning',
        {
          action: {
            label: t('graphValidation.insertSwitches'),
            onClick: () => {
              if (get().activeTabId === tabId) get().insertSwitchesForFanIn();
            },
          },
          sticky: true,
        },
      );
      fanInNotices.set(tabId, notice);
    }
    return readOnly;
  },

  // The node list can answer after the tabs it describes are open: the
  // restore runs at import, before /api/nodes does, and a document opened
  // while the list was loading resolved its nodes against an empty one. So
  // the list's arrival, and every later change to it (Reload, a plugin
  // installed), fills each open tab by the rule a load applies (#556).
  //
  // No undo frame and no dirty mark: nobody edited anything. The revision
  // does move -- through the wrapped `set`, like any other commit -- because
  // the document a plugin last read did change.
  fillParamDefaults: () => {
    const { definitions } = useNodeDefStore.getState();
    let changed = false;
    const tabs = get().tabs.map((tab) => {
      // A block open on screen is folded back into its definition on the way
      // out and compared with the copy taken on entry (`closeFrameHistory`);
      // filling either side now would charge the user an undo step for the
      // visit. Such a tab is filled on its next load or restore.
      if (tab.subgraphStack?.length) return tab;
      const nodes = withParamDefaults(tab.nodes, definitions);
      const subgraphs = withSubgraphParamDefaults(tab.subgraphs, definitions);
      if (nodes === tab.nodes && subgraphs === tab.subgraphs) return tab;
      changed = true;
      const filled = { ...tab, nodes, subgraphs };
      // Nobody's edit, so a tab that matched its file still does (#596): its
      // `savedRevision` moves with the revision this commit gives it. An
      // edited tab stays edited.
      return tab.savedRevision === tab.revision
        ? { ...filled, savedRevision: revisionAfter(tab, filled) }
        : filled;
    });
    if (changed) set({ tabs });
  },

  // Writes `savedRevision` (#596), and as `savedFile` the binding the tab
  // has now -- called after the save has bound it. Addressed by tab id, like
  // `setTabGraphFile`: a save finishes after its dialogs and its request, by
  // which time another tab may be the active one.
  markTabSaved: (tabId, revision) =>
    set({
      tabs: updateTab(get().tabs, tabId, (tab) => ({
        savedRevision: revision,
        savedFile: tab.currentGraphFile,
      })),
    }),

  removeDroppedEdges: (tabId, dropped) => {
    const tab = get().tabs.find((t) => t.id === tabId);
    if (!tab || dropped.length === 0 || tab.subgraphStack?.length) return;
    const top = new Set(dropped.filter((d) => d.block === null).map((d) => d.id));
    const byBlock = new Map<string, Set<string>>();
    for (const d of dropped) {
      if (d.block === null) continue;
      if (!byBlock.has(d.block)) byBlock.set(d.block, new Set());
      byBlock.get(d.block)!.add(d.id);
    }
    const edges = tab.edges.filter((e) => !top.has(e.id));
    const subgraphs = tab.subgraphs.map((sg) => {
      const ids = byBlock.get(sg.id);
      return ids ? { ...sg, edges: sg.edges.filter((e: { id: string }) => !ids.has(e.id)) } : sg;
    });
    if (edges.length === tab.edges.length && byBlock.size === 0) return;
    const matched = tab.savedRevision === tab.revision;
    set({ tabs: updateTab(get().tabs, tabId, () => ({ edges, subgraphs })) });
    if (matched) {
      const after = get().tabs.find((t) => t.id === tabId);
      if (after) get().markTabSaved(tabId, after.revision);
    }
  },

  forgetTabMatch: (tabIds) => {
    const ids = new Set(tabIds);
    const matched = (tab: TabState) =>
      ids.has(tab.id) && (tab.savedRevision != null || tab.savedFile != null);
    // Nothing written when no listed tab holds a match: a fresh `tabs` array
    // re-renders every subscriber of the list, the canvas among them.
    if (!get().tabs.some(matched)) return;
    set({
      tabs: get().tabs.map((tab) =>
        matched(tab) ? { ...tab, savedRevision: null, savedFile: null } : tab),
    });
  },

  collapseSelectionToSubgraph: (name) => {
    const tab = get().getActiveTab();
    if (tab.readOnly) {
      return { ok: false, reason: 'read-only', blockers: [] } as CollapseResult;
    }
    const selectedIds = tab.nodes.filter((n) => n.selected).map((n) => n.id);
    // Inside an open block, the cut also crosses the block boundary, which
    // the block's interface holds rather than an edge on this canvas.
    const result = collapseKeepingBlockBoundary(tab, selectedIds, name);
    if (!result.ok) return result;
    // The ids that just moved off the canvas and into the definition. From
    // the rest of the tab's point of view they are GONE, so everything
    // `deleteNode` cleans up when a node disappears has to be cleaned up
    // here too -- a Teaching Inspector segment can never resolve a path once
    // an endpoint lives inside a block, and it is persisted through save, so
    // leaving it behind writes a permanently broken segment to disk.
    const swallowed = new Set<string>(
      result.definition.nodes.map((n: { id: unknown }) => String(n.id)),
    );
    // Their definitions go with them, and some no list may name.
    const swallowedNodes = tab.nodes.filter((n) => swallowed.has(n.id));
    rememberFoldedSecrets(swallowedNodes);
    const swallowedPresets = swallowedNodes.flatMap((node) =>
      node.data.isPreset && node.data.presetDefinition
        ? [node.data.presetDefinition]
        : [],
    );
    const nodes = result.nodes.map((n) =>
      n.type === 'noteNode' && n.data.boundToNodeId && swallowed.has(n.data.boundToNodeId)
        ? { ...n, data: { ...n.data, boundToNodeId: null, boundOffset: null } }
        : n,
    );
    get().pushUndoSnapshot();
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (t) => ({
        nodes,
        edges: result.edges,
        presets: mergeOwnedPresets(t.presets, swallowedPresets),
        subgraphs: result.subgraphs,
        selectedNodeId: result.instanceId,
        segmentGroups: t.segmentGroups.filter(
          (s) => !swallowed.has(s.headNodeId) && !swallowed.has(s.tailNodeId),
        ),
        activeSegment:
          t.activeSegment &&
          (swallowed.has(t.activeSegment.headNodeId) ||
            swallowed.has(t.activeSegment.tailNodeId))
            ? null
            : t.activeSegment,
        // The last thing on `deleteNode`'s cleanup list: a detail modal
        // showing a node that just moved inside a block has nothing left to
        // render on this canvas.
        nodeDetailNodeId:
          t.nodeDetailNodeId && swallowed.has(t.nodeDetailNodeId)
            ? null
            : t.nodeDetailNodeId,
        vizModalNodeId:
          t.vizModalNodeId && swallowed.has(t.vizModalNodeId) ? null : t.vizModalNodeId,
        // A collapsed block is one node again, so everything it contained
        // stops being a candidate for partial re-execution under its old id.
        dirtyNodeIds: new Set([result.instanceId]),
      })),
    });
    return result;
  },

  expandSubgraphInstance: (nodeId) => {
    const tab = get().getActiveTab();
    if (tab.readOnly) return false;
    const defs = useNodeDefStore.getState().definitions;
    const presets = effectivePresets(
      tab.presets,
      useNodeDefStore.getState().presets,
    );
    // Inside an open block, the card may stand on the block boundary, which
    // the block's interface holds rather than an edge on this canvas.
    const result = expandKeepingBlockBoundary(
      tab,
      nodeId,
      (raw) => resolveSerializedNodes(raw, defs, presets, tab.subgraphs),
    );
    if (!result.ok) return false;
    // The INSTANCE node is the one that disappears here -- the exact mirror
    // of collapse, where the members disappear. Everything `deleteNode`
    // cleans up when a node vanishes has to be cleaned up on both sides of
    // that mirror, or expanding a block leaves a Teaching Inspector segment
    // that can never resolve a path (and `segmentGroups` is persisted, so
    // the broken segment is written to disk) plus a note bound to an id
    // nothing wears any more.
    const nodes = result.nodes.map((n) =>
      n.type === 'noteNode' && n.data.boundToNodeId === nodeId
        ? { ...n, data: { ...n.data, boundToNodeId: null, boundOffset: null } }
        : n,
    );
    get().pushUndoSnapshot();
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (t) => ({
        nodes,
        edges: result.edges,
        subgraphs: result.subgraphs,
        selectedNodeId: null,
        segmentGroups: t.segmentGroups.filter(
          (s) => s.headNodeId !== nodeId && s.tailNodeId !== nodeId,
        ),
        activeSegment:
          t.activeSegment &&
          (t.activeSegment.headNodeId === nodeId ||
            t.activeSegment.tailNodeId === nodeId)
            ? null
            : t.activeSegment,
        nodeDetailNodeId:
          t.nodeDetailNodeId === nodeId ? null : t.nodeDetailNodeId,
        vizModalNodeId: t.vizModalNodeId === nodeId ? null : t.vizModalNodeId,
        dirtyNodeIds: new Set(result.restoredIds),
      })),
    });
    return true;
  },

  enterSubgraph: (nodeId) => {
    const tab = get().getActiveTab();
    const instance = tab.nodes.find((n) => n.id === nodeId);
    const subgraphId = subgraphIdOf(instance?.data?.type);
    const definition = tab.subgraphs.find((d) => d.id === subgraphId);
    if (!instance || !definition) return false;
    const defs = useNodeDefStore.getState().definitions;
    const presets = effectivePresets(
      tab.presets,
      useNodeDefStore.getState().presets,
    );
    const resolved = resolveSerializedNodes(
      definition.nodes,
      defs,
      presets,
      tab.subgraphs,
    );
    const innerEdges = resolveSerializedEdges(definition.edges, resolved);
    // Lay the block out on FIRST entry when it has no positions to open at.
    //
    // A definition built by collapse always carries positions, but one that
    // came from an externally-authored project, a hand-written file, or a
    // backend merge that never opened the sub-canvas may not -- and
    // `resolveSerializedNodes` defaults a missing position to {0,0}, so
    // without this every node opens stacked on the origin, unreadable and
    // unpickable. The backend deliberately does not flag `layout_missing`
    // for a sub-canvas on the grounds that the frontend lays one out on
    // entry; this is the code that makes that true.
    //
    // The check is against the RAW definition entries, not the resolved
    // nodes: by then the missing positions have already been defaulted to
    // {0,0}, which is indistinguishable from a block genuinely authored at
    // the origin. A single positionless node triggers a full relayout rather
    // than a partial one -- half a layout is not a layout.
    const needsLayout =
      definition.nodes.length > 0 &&
      definition.nodes.some((raw: { position?: { x?: unknown; y?: unknown } }) =>
        !(
          typeof raw?.position?.x === 'number' &&
          Number.isFinite(raw.position.x) &&
          typeof raw?.position?.y === 'number' &&
          Number.isFinite(raw.position.y)
        ),
      );
    const inner = needsLayout
      ? (autoLayout(resolved, innerEdges, 'all') as Node<NodeData>[])
      : resolved;
    const frame: SubgraphFrame = {
      subgraphId: definition.id,
      instanceId: nodeId,
      nodes: tab.nodes,
      edges: tab.edges,
      presets: tab.presets,
      undoStack: tab.undoStack,
      redoStack: tab.redoStack,
      selectedNodeId: tab.selectedNodeId,
      subgraphs: tab.subgraphs,
      // Captured, not swapped: the overlays stay visible to the store while a
      // block is open (#200 item 2). This is only what the exit frame needs.
      segmentGroups: tab.segmentGroups,
      activeSegment: tab.activeSegment,
    };
    set({
      // A step, not an edit: a saved tab stays saved while a block is open.
      tabs: updateTabKeepingFileMatch(get().tabs, get().activeTabId, (t) => ({
        subgraphStack: [...t.subgraphStack, frame],
        // What the last run reported for these nodes, in THIS copy of the
        // block (#559): a run's ids carry the entered instances.
        nodes: paintInnerRunStates(
          inner,
          runNodePrefix([...t.subgraphStack, frame]),
          t.innerRunStates ?? {},
        ),
        edges: innerEdges,
        // A fresh history per level: an undo inside a block must never reach
        // past its own boundary and start rewriting the graph that contains
        // it. The outer stacks are restored on the way back out.
        undoStack: [],
        redoStack: [],
        selectedNodeId: null,
      })),
    });
    return true;
  },

  exitSubgraph: () => {
    const tab = get().getActiveTab();
    if (tab.subgraphStack.length === 0) return;
    const frame = tab.subgraphStack[tab.subgraphStack.length - 1];
    const definition = tab.subgraphs.find((d) => d.id === frame.subgraphId);
    let nodes = frame.nodes;
    let edges = frame.edges;
    let subgraphs = tab.subgraphs;
    if (definition) {
      rememberFoldedSecrets(tab.nodes);
      const updated = definitionFromCanvas(definition, tab.nodes, tab.edges);
      subgraphs = subgraphs.map((d) => (d.id === updated.id ? updated : d));
      // Instances render their ports FROM the interface, so refreshing them
      // here is what makes an edit to one definition show up on every
      // instance of it -- the reuse the whole feature exists for. Every
      // definition changed since this level was entered, not only this one:
      // a block renamed deeper in can have copies here too (#620).
      nodes = refreshChangedInstances(frame.nodes, frame.subgraphs, subgraphs);
      edges = pruneStaleBoundaryEdges(nodes, frame.edges, subgraphs);
    }
    // `{ ...tab, subgraphs }` rather than the definition list alone: the exit
    // frame has to be pushed for an overlay-only visit too (#200 item 2
    // review), and `tab` is where the post-visit overlays are -- an overlay
    // mutated inside a block is written to the tab, not swapped per level.
    const history = closeFrameHistory(frame, { ...tab, subgraphs });
    set({
      // A step, not an edit: what changed while a block is open counted then.
      tabs: updateTabKeepingFileMatch(get().tabs, get().activeTabId, (t) => ({
        subgraphStack: t.subgraphStack.slice(0, -1),
        nodes,
        edges,
        subgraphs,
        ...history,
        selectedNodeId: frame.selectedNodeId,
        dirtyNodeIds: new Set(
          nodes
            .filter((n) => subgraphIdOf(n.data?.type) === frame.subgraphId)
            .map((n) => n.id),
        ),
      })),
    });
  },

  exitAllSubgraphs: () => {
    const tab = get().getActiveTab();
    if (tab.subgraphStack.length === 0) return;
    const flushed = flushSubgraphEditing(tab);
    // ONE snapshot for the whole exit, not one per level: the user pressed a
    // single button, so a single Ctrl+Z is what they expect to reverse it.
    // `flushed` carries both halves the compare needs: the folded-in definitions
    // and the tab's current overlays, which a flush does not touch.
    const history = closeFrameHistory(tab.subgraphStack[0], flushed);
    set({
      // A step, not an edit: what changed while a block is open counted then.
      tabs: updateTabKeepingFileMatch(get().tabs, get().activeTabId, () => ({
        nodes: flushed.nodes,
        edges: flushed.edges,
        subgraphs: flushed.subgraphs,
        subgraphStack: [],
        ...history,
        selectedNodeId: null,
      })),
    });
  },

  renameSubgraph: (subgraphId, name) => {
    const trimmed = name.trim();
    if (!trimmed) return;
    const tab = get().getActiveTab();
    if (tab.readOnly) return;
    if (!tab.subgraphs.some((d) => d.id === subgraphId)) return;
    get().pushUndoSnapshot();
    const subgraphs = tab.subgraphs.map((d) =>
      d.id === subgraphId ? { ...d, name: trimmed } : d,
    );
    const renamed = subgraphs.find((d) => d.id === subgraphId)!;
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (t) => ({
        subgraphs,
        nodes: refreshInstances(t.nodes, renamed),
        // The canvases stashed in `subgraphStack` keep their cards as they
        // are (#620). A frame is also the "before" picture that leaving the
        // block pushes as one undo step, beside the definitions as they were
        // on entry: with the new name written into its cards, undoing the
        // visit put the old name back on the definition and left the new one
        // on every card. Leaving refreshes those cards, and save, run and
        // autosave serialize a flushed copy, as the validation messages read
        // one.
      })),
    });
  },

  deleteNode: (nodeId) => {
    get().pushUndoSnapshot();
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        nodes: tab.nodes
          .filter((n) => n.id !== nodeId)
          // Unbind notes that were bound to the deleted node
          .map((n) =>
            n.type === 'noteNode' && n.data.boundToNodeId === nodeId
              ? { ...n, data: { ...n.data, boundToNodeId: null, boundOffset: null } }
              : n
          ),
        edges: tab.edges.filter((e) => e.source !== nodeId && e.target !== nodeId),
        selectedNodeId: tab.selectedNodeId === nodeId ? null : tab.selectedNodeId,
        // A detail modal showing the node that just vanished has nothing left
        // to render, so close it rather than leave an empty shell on screen.
        nodeDetailNodeId:
          tab.nodeDetailNodeId === nodeId ? null : tab.nodeDetailNodeId,
        vizModalNodeId: tab.vizModalNodeId === nodeId ? null : tab.vizModalNodeId,
        // Drop any Teaching Inspector segment whose head/tail was this node —
        // it can never resolve a path once an endpoint is gone.
        segmentGroups: tab.segmentGroups.filter(
          (s) => s.headNodeId !== nodeId && s.tailNodeId !== nodeId,
        ),
        activeSegment:
          tab.activeSegment &&
          (tab.activeSegment.headNodeId === nodeId ||
            tab.activeSegment.tailNodeId === nodeId)
            ? null
            : tab.activeSegment,
      })),
    });
  },

  duplicateNode: (nodeId) => {
    get().pushUndoSnapshot();
    const tab = get().getActiveTab();
    const original = tab.nodes.find((n) => n.id === nodeId);
    if (!original) return;
    const newNode: Node<NodeData> = {
      ...original,
      id: generateId(),
      position: { x: original.position.x + 40, y: original.position.y + 40 },
      selected: false,
      data: { ...original.data, executionStatus: 'idle', error: undefined },
    };
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (t) => ({
        nodes: [...t.nodes, newNode],
      })),
    });
  },

  renameNode: (nodeId, newLabel) => {
    get().pushUndoSnapshot();
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        nodes: tab.nodes.map((n) =>
          n.id === nodeId ? { ...n, data: { ...n.data, label: newLabel } } : n
        ),
      })),
    });
  },

  // ── Bypass (core#128) ──

  toggleNodeBypass: (nodeId) => {
    const tab = get().getActiveTab();
    const node = tab.nodes.find((n) => n.id === nodeId);
    if (!node || !isBypassable(node)) return;
    get().pushUndoSnapshot();
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (t) =>
        bypassPatch(t, new Set([nodeId]), !node.data.bypassed),
      ),
    });
  },

  toggleBypassForSelection: () => {
    const tab = get().getActiveTab();
    // React Flow's own multi-selection first. A plain click sets BOTH
    // `selected` and `selectedNodeId`, so the fallback only matters for
    // selections made programmatically (a modal, a test, a plugin).
    const marked = tab.nodes.filter((n) => n.selected);
    const pool = marked.length > 0
      ? marked
      : tab.nodes.filter((n) => n.id === tab.selectedNodeId);
    const targets = pool.filter(isBypassable);
    if (targets.length === 0) return false;
    // A mixed selection becomes uniform: mute everything unless all of it is
    // already muted, in which case the whole selection comes back. Same rule
    // ComfyUI applies, and it makes the shortcut its own inverse.
    const bypassed = targets.some((n) => !n.data.bypassed);
    const ids = new Set(targets.map((n) => n.id));
    get().pushUndoSnapshot();
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (t) =>
        bypassPatch(t, ids, bypassed),
      ),
    });
    return true;
  },

  // ── Template insertion (core#128) ──

  insertGraph: (
    incomingNodes,
    incomingEdges,
    incomingSubgraphs = [],
    at,
    incomingPresets = [],
  ) => {
    if (incomingNodes.length === 0) return;
    const tab = get().getActiveTab();
    get().pushUndoSnapshot();

    // Every incoming id is remapped, unconditionally. A template ships
    // whatever ids its author saved ("node_1", "conv"), and two templates —
    // or a template and the current graph — routinely collide; reusing an
    // incoming id would silently replace the node already wearing it.
    const idMap = new Map<string, string>();
    for (const node of incomingNodes) idMap.set(node.id, generateId());

    const offset = insertionOffset(tab.nodes, incomingNodes, at);

    const newNodes: Node<NodeData>[] = incomingNodes.map((node) => {
      const data: NodeData = { ...node.data, executionStatus: 'idle', error: undefined };
      if (node.type === 'noteNode' && data.boundToNodeId) {
        const remapped = idMap.get(data.boundToNodeId);
        data.boundToNodeId = remapped ?? null;
        if (!remapped) data.boundOffset = null;
      }
      return {
        ...node,
        id: idMap.get(node.id)!,
        position: {
          x: node.position.x + offset.x,
          y: node.position.y + offset.y,
        },
        selected: true,
        data,
      };
    });

    const newEdges: Edge[] = incomingEdges
      // An edge naming a node the template did not ship would dangle over the
      // existing graph, so it is dropped rather than remapped to nothing.
      .filter((e) => idMap.has(e.source) && idMap.has(e.target))
      .map((e) => ({
        ...e,
        id: generateId(),
        source: idMap.get(e.source)!,
        target: idMap.get(e.target)!,
      }));

    // Selecting exactly what was inserted (and nothing else) is what makes
    // "insert, then drag/lay-out the new block" work as one gesture — the
    // same thing paste does.
    //
    // A template is a document too: what it arrives with is completed the way
    // an opened one's nodes are (#556), inside this insert's one undo step.
    const { definitions } = useNodeDefStore.getState();
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (t) => {
        const merged = mergeIncomingSubgraphs(
          t.subgraphs,
          withSubgraphParamDefaults(incomingSubgraphs, definitions),
          withParamDefaults(newNodes, definitions),
        );
        const presets = adoptIncomingPresets(t.presets, incomingPresets);
        return {
          nodes: [
            ...t.nodes.map((n) => ({ ...n, selected: false })),
            ...normalizePresetAttachments(merged.nodes, presets),
          ],
          edges: [...t.edges, ...newEdges],
          presets,
          subgraphs: merged.subgraphs,
        };
      }),
    });

    // The block is placed below the existing graph, which on a canvas the
    // user has panned or zoomed into can be entirely off-screen — an insert
    // that looks like it did nothing. Reuse auto-layout's one-shot fit
    // request so the viewport lands on what just arrived.
    //
    // Skipped for a drop (#348), and only for a drop: the pointer was on
    // screen when it was released, so the block cannot have landed out of
    // sight — and moving the camera would pull the canvas out from under the
    // gesture that just finished, which reads as the drop having gone
    // somewhere else.
    if (at) return;
    const inserted = nodesBoundingBox(newNodes as Node[]);
    if (inserted && inserted.width > 0 && inserted.height > 0) {
      useUIStore.getState().requestLayoutFit(get().activeTabId, inserted);
    }
  },

  // ── Note actions ──

  addNote: (kind, position) => {
    get().pushUndoSnapshot();
    const node = buildNoteNode({ kind, position });
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        nodes: [...tab.nodes, node],
      })),
    });
  },

  updateNoteData: (nodeId, updates) => {
    // A note edit is undoable (#400). It was the one text the user could type
    // into a graph and not take back -- while the SAME edit made by a
    // plugin's `update_note` went through the ops batch and could be.
    //
    // One snapshot per call is one undo step per finished edit, the shape
    // `renameNode` has: every caller commits at a boundary (blur, the
    // unmount rescue in NoteNode, a colour picked from the context menu, an
    // image chosen), never per keystroke, so there is nothing to coalesce.
    //
    // Guarded on the edit actually changing something, which the callers do
    // NOT guarantee: blur commits whether or not anything was typed, so
    // double-clicking a note to read it and clicking away would otherwise
    // spend an undo slot on a step that restores the state it was already in
    // -- and the stack is capped, so dead frames push real history out.
    // Shallow comparison: only `boundOffset` is an object, and no caller
    // passes it through here; a fresh one would compare unequal and take the
    // snapshot, which is the safe side to err on.
    {
      const note = get().getActiveTab().nodes.find((n) => n.id === nodeId);
      const changed =
        !!note
        && (Object.keys(updates) as (keyof typeof updates)[]).some(
          (key) => note.data[key] !== updates[key],
        );
      if (changed) get().pushUndoSnapshot();
    }
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        nodes: tab.nodes.map((n) =>
          n.id === nodeId ? { ...n, data: { ...n.data, ...updates } } : n
        ),
      })),
    });
  },

  bindNoteToNode: (noteId, targetNodeId) => {
    get().pushUndoSnapshot();
    const tab = get().getActiveTab();
    const note = tab.nodes.find((n) => n.id === noteId);
    const target = tab.nodes.find((n) => n.id === targetNodeId);
    if (!note || !target) return;
    const offset = {
      x: note.position.x - target.position.x,
      y: note.position.y - target.position.y,
    };
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (t) => ({
        nodes: t.nodes.map((n) =>
          n.id === noteId
            ? { ...n, data: { ...n.data, boundToNodeId: targetNodeId, boundOffset: offset } }
            : n
        ),
      })),
    });
  },

  bindNoteToNearest: (noteId) => {
    const tab = get().getActiveTab();
    const note = tab.nodes.find((n) => n.id === noteId);
    if (!note) return;
    const cx = note.position.x + (note.measured?.width ?? 200) / 2;
    const cy = note.position.y + (note.measured?.height ?? 80) / 2;
    let bestId: string | null = null;
    let bestDist = Infinity;
    for (const n of tab.nodes) {
      if (n.type === 'noteNode') continue;
      const nx = n.position.x + (n.measured?.width ?? 200) / 2;
      const ny = n.position.y + (n.measured?.height ?? 80) / 2;
      const d = (cx - nx) ** 2 + (cy - ny) ** 2;
      if (d < bestDist) {
        bestDist = d;
        bestId = n.id;
      }
    }
    if (bestId) get().bindNoteToNode(noteId, bestId);
  },

  unbindNote: (noteId) => {
    get().pushUndoSnapshot();
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        nodes: tab.nodes.map((n) =>
          n.id === noteId
            ? { ...n, data: { ...n.data, boundToNodeId: null, boundOffset: null } }
            : n
        ),
      })),
    });
  },

  applyLayout: (mode) => {
    const tabId = get().activeTabId;
    if (!tabId) return;
    const activeTab = get().getActiveTab();
    const selectedIds = new Set(
      activeTab.nodes.filter((n) => n.selected).map((n) => n.id),
    );
    const { nodes: laidNodes, targetIds } = autoLayoutWithTargets(
      activeTab.nodes as Node[],
      activeTab.edges as Edge[],
      mode,
      selectedIds,
    );
    const newNodes = laidNodes as Node<NodeData>[];
    get().pushUndoSnapshot();
    set((state) => ({
      tabs: state.tabs.map((tab) =>
        tab.id === tabId ? { ...tab, nodes: newNodes } : tab,
      ),
    }));
    // Ask the canvas to re-fit the viewport to what was laid out (scoped so
    // "selected" mode focuses the selection). Bound notes follow their parents
    // during layout, so include them or they could end up cropped off-screen.
    // The request carries the bounding box computed from the fresh store nodes
    // so the canvas never races React Flow's internal position sync.
    if (targetIds.size > 0) {
      const fitIds = new Set(targetIds);
      for (const n of newNodes) {
        const boundTo = n.data.boundToNodeId;
        if (n.type === 'noteNode' && boundTo && fitIds.has(boundTo)) {
          fitIds.add(n.id);
        }
      }
      const bounds = nodesBoundingBox(
        newNodes.filter((n) => fitIds.has(n.id)) as Node[],
      );
      if (bounds && bounds.width > 0 && bounds.height > 0) {
        useUIStore.getState().requestLayoutFit(tabId, bounds);
      }
    }
    // Warn if there are unbound notes on the canvas
    const hasUnboundNotes = newNodes.some(
      (n) => n.type === 'noteNode' && !n.data.boundToNodeId
    );
    if (hasUnboundNotes) {
      useToastStore.getState().addToast(
        useI18n.getState().t('note.layoutWarning'),
        'warning',
      );
    }
  },

  // ── Undo/Redo ──
  //
  // Snapshots are SHALLOW array copies, not deep clones (#125).
  //
  // Why the deep clone was unnecessary: every writer in this store replaces
  // what it changes rather than mutating it — `nodes.map(n => ({...n, data:
  // {...n.data, ...}}))` and friends, without exception — and React Flow does
  // the same with the arrays we hand it (`applyNodeChanges` builds a new
  // array, shallow-copies only the elements a change touches, and never
  // writes through `element.data`). So a node object reachable from a
  // snapshot can never be modified in place; the only way its contents can
  // change is by the live array being replaced, which leaves the snapshot's
  // array pointing at the old objects. Copying the ARRAY is what the
  // snapshot needs, and that is all it needs.
  //
  // Why it was actively harmful: at ~1 KB of JSON per node, a 300-node graph
  // paid a full stringify + parse on every drag start and every delete —
  // on the interaction's critical path. It was also lossy (JSON drops
  // `undefined`-valued keys such as `data.error`) and it detached each node's
  // `data.definition` from the shared registry object. And because deep
  // clones fail React Flow's `userNode === internals.userNode` identity
  // check, every undo forced it to re-adopt all N nodes; shallow snapshots
  // restore untouched nodes by identity.
  //
  // A fresh `[...]` rather than the bare reference: the arrays are never
  // mutated, so aliasing is harmless today, but `undo()` promotes a
  // snapshot's array to being the live one and a copy costs a pointer memcpy.

  pushUndoSnapshot: () => {
    get().pushUndoSnapshotFor(get().activeTabId);
  },

  // Both consumers SPREAD the frame rather than listing its fields (#200
  // item 2): every field of an `UndoSnapshot` is a field of a `TabState` with
  // the same name and type, so `...prev` applies exactly what was captured and
  // a future sixth field is restored the moment it is captured -- instead of
  // being carried in every frame and quietly ignored here, which is the shape
  // of the bug item 2 describes.
  undo: () => {
    // paramEdit: with no tab open (Ctrl+Z on the welcome screen) there is
    // nothing to undo; `getActiveTab`'s `!` used to throw here.
    const tab = get().getTab(get().activeTabId);
    if (!tab || tab.undoStack.length === 0) return;
    // Clear Canvas: with the document fields when the frame undone has them.
    const current = answeringFrame(tab, tab.undoStack);
    const prev = tab.undoStack[tab.undoStack.length - 1];
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (t) => ({
        ...prev,
        undoStack: t.undoStack.slice(0, -1),
        redoStack: [...t.redoStack, current],
      })),
    });
  },

  redo: () => {
    // paramEdit: no tab open, nothing to redo (see `undo`).
    const tab = get().getTab(get().activeTabId);
    if (!tab || tab.redoStack.length === 0) return;
    // Clear Canvas: with the document fields when the frame redone has them.
    const current = answeringFrame(tab, tab.redoStack);
    const next = tab.redoStack[tab.redoStack.length - 1];
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (t) => ({
        ...next,
        redoStack: t.redoStack.slice(0, -1),
        undoStack: [...t.undoStack, current],
      })),
    });
  },

  // ── Clipboard (copy/paste) ──

  clipboard: null,

  copySelectedNodes: () => {
    const tab = get().getActiveTab();
    const selected = tab.nodes.filter((n) => n.selected);
    if (selected.length === 0) return;
    const selectedIds = new Set(selected.map((n) => n.id));
    const internalEdges = tab.edges.filter(
      (e) => selectedIds.has(e.source) && selectedIds.has(e.target)
    );
    // TRANSITIVE (core#137 review): a copied instance's definition can itself
    // contain instances of other definitions, to any depth. Collecting only
    // the ids the SELECTED CANVAS NODES name leaves those behind, and a paste
    // into another tab then lands a definition referencing a `subgraph:<id>`
    // that does not exist there -- a node the canvas happily draws and the
    // server refuses to run.
    const copiedSubgraphIds = reachableSubgraphIds(selected, tab.subgraphs);
    const copiedSubgraphs = tab.subgraphs.filter((definition) =>
      copiedSubgraphIds.has(definition.id),
    );
    const presets = referencedPresetDefinitions(
      { nodes: selected, presets: tab.presets },
      copiedSubgraphs,
    );
    set({
      clipboard: {
        nodes: JSON.parse(JSON.stringify(selected)),
        edges: JSON.parse(JSON.stringify(internalEdges)),
        subgraphs: JSON.parse(JSON.stringify(copiedSubgraphs)),
        presets: JSON.parse(JSON.stringify(presets)),
      },
    });
  },

  pasteNodes: () => {
    const { clipboard } = get();
    if (!clipboard || clipboard.nodes.length === 0) return;
    get().pushUndoSnapshot();

    const idMap = new Map<string, string>();
    clipboard.nodes.forEach((n) => idMap.set(n.id, generateId()));

    const newNodes: Node<NodeData>[] = clipboard.nodes.map((n) => {
      const cloned = JSON.parse(JSON.stringify(n));
      const data = { ...cloned.data, executionStatus: 'idle' as const, error: undefined };
      // Remap note binding: if bound parent was also copied, remap; otherwise clear
      if (cloned.type === 'noteNode' && data.boundToNodeId) {
        const remapped = idMap.get(data.boundToNodeId);
        data.boundToNodeId = remapped ?? null;
        if (!remapped) data.boundOffset = null;
      }
      return {
        ...cloned,
        id: idMap.get(n.id)!,
        position: { x: n.position.x + 50, y: n.position.y + 50 },
        selected: true,
        data,
      };
    });

    const newEdges: Edge[] = clipboard.edges.map((e) => ({
      ...JSON.parse(JSON.stringify(e)),
      id: generateId(),
      source: idMap.get(e.source) ?? e.source,
      target: idMap.get(e.target) ?? e.target,
    }));

    // A clipboard taken before the node list answered holds nodes without
    // their defaults; a paste completes them like a load would (#556).
    const { definitions } = useNodeDefStore.getState();
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => {
        const merged = mergeIncomingSubgraphs(
          tab.subgraphs,
          withSubgraphParamDefaults(clipboard.subgraphs ?? [], definitions),
          withParamDefaults(newNodes, definitions),
        );
        const presets = adoptIncomingPresets(tab.presets, clipboard.presets ?? []);
        return {
          nodes: [
            ...tab.nodes.map((n) => ({ ...n, selected: false })),
            ...normalizePresetAttachments(merged.nodes, presets),
          ],
          edges: [...tab.edges, ...newEdges],
          presets,
          subgraphs: merged.subgraphs,
        };
      }),
    });
  },

  // ── Dirty tracking (partial re-execution) ──

  markDirty: (nodeId) =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => {
        const next = new Set(tab.dirtyNodeIds);
        next.add(nodeId);
        return { dirtyNodeIds: next };
      }),
    }),

  clearDirty: () =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, () => ({
        dirtyNodeIds: new Set(),
      })),
    }),

  getDirtyWithDownstream: () => {
    const tab = get().getActiveTab();
    if (tab.dirtyNodeIds.size === 0) return [];

    // Build adjacency: source -> targets
    const adj = new Map<string, string[]>();
    // The whole graph's wires and nodes, also while a block is open: a run
    // sends the whole graph, so the hint walks what a run from the top level
    // walks, not the open block's canvas.
    const graph = flushSubgraphEditing(tab);
    for (const edge of graph.edges) {
      if (!adj.has(edge.source)) adj.set(edge.source, []);
      adj.get(edge.source)!.push(edge.target);
    }

    // BFS from all dirty nodes
    const result = new Set<string>(tab.dirtyNodeIds);
    const queue = [...tab.dirtyNodeIds];
    while (queue.length > 0) {
      const nid = queue.shift()!;
      for (const downstream of adj.get(nid) ?? []) {
        if (!result.has(downstream)) {
          result.add(downstream);
          queue.push(downstream);
        }
      }
    }
    // Bypassed nodes are dropped from the RESULT but not from the walk
    // (core#128). This list becomes the backend's `changed_nodes` — a
    // force-re-execute hint — and a bypassed node is never executed, so
    // naming one says nothing.
    //
    // `markDirty` upstream of this stays unconditional, and that is REQUIRED,
    // not merely conservative: a param can change a bypassed node's own PORT
    // SET (define_outputs_dynamic — Split's `chunks` is the live example), so
    // editing a muted node's params can change which input each output
    // forwards, and therefore what its consumers receive. Skipping the mark
    // would leave those consumers on cached values computed from the old
    // pass-through. Dirtiness travelling THROUGH the node is the same story,
    // which is why the BFS above is unfiltered.
    const bypassed = new Set(
      // The whole graph's nodes, as above, while a block is open too.
      graph.nodes.filter((n) => n.data.bypassed).map((n) => n.id),
    );
    return [...result].filter((id) => !bypassed.has(id));
  },

  // ── Execution actions (active tab) ──

  setStatus: (s) =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ status: s })) }),

  addLog: (entry) =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        logs: appendLog(tab.logs, { ...entry, timestamp: Date.now() }),
      })),
    }),

  clearLogs: () =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ logs: [] })) }),

  // ── Tab-specific execution actions (WS handlers target a specific tab) ──

  // The single write path for streamed execution state (#125). One call
  // rebuilds each affected tab's nodes array exactly once, no matter how
  // many nodes or how many events the batch covers, and leaves untouched
  // nodes referentially identical so React Flow re-diffs only what moved.
  // Live runs reach it through `nodeUpdateQueue`, which buffers a frame's
  // worth of events into one batch.
  applyTabNodeUpdates: (updates) =>
    set((state) => {
      let anyTabChanged = false;
      const tabs = state.tabs.map((tab) => {
        const patches = updates.get(tab.id);
        if (!patches || patches.size === 0) return tab;
        let changed = false;
        // A run's ids are the top level's: a block's nodes report under its
        // outermost card. So while a block is open (a run started there, or
        // one still running when it was opened) they go to the top-level
        // canvas stashed in the first frame, not to the block on screen.
        const top = tab.subgraphStack?.[0];
        const nodes = (top ? top.nodes : tab.nodes).map((n) => {
          const patch = patches.get(n.id);
          if (!patch || patch.inner) return n;
          changed = true;
          const data = { ...n.data };
          if (patch.status) {
            data.executionStatus = patch.status.executionStatus;
            data.error = patch.status.error;
          }
          if (patch.progress) data.progress = patch.progress;
          return { ...n, data };
        });
        const inner = applyInnerPatches(tab, patches);
        if (!changed && !inner) return tab;
        anyTabChanged = true;
        const stack = inner?.subgraphStack ?? tab.subgraphStack ?? [];
        const next = inner ? { ...tab, ...inner } : tab;
        if (!changed) return next;
        // The top-level canvas patched above, stashed while a block is open.
        return top
          ? { ...next, subgraphStack: [{ ...stack[0], nodes }, ...stack.slice(1)] }
          : { ...next, nodes };
      });
      // A batch naming only stale tabs/nodes (a run whose graph was edited
      // mid-flight) leaves `tabs` out of the patch entirely, so the array
      // reference every selector reads is preserved. Zustand still runs its
      // listeners — an empty patch is not a no-op at that level — but no
      // selector sees a change, so nothing re-renders and React Flow is not
      // handed a new nodes array to diff.
      return anyTabChanged ? { tabs } : {};
    }),

  // Immediate single-node forms over the same applier. Nothing in the live
  // app calls them any more — the WS handler batches through
  // `nodeUpdateQueue` — and they are kept deliberately, for two callers that
  // are not the live path: the perf harness drives them as its pre-#125
  // comparison (writing straight through, once per event, which is what these
  // measure), and tests that assert on one node's outcome should not have to
  // build a nested Map to set it up. Retire them only if both go away.
  setTabNodeExecutionStatus: (tabId, nodeId, status, error) =>
    get().applyTabNodeUpdates(
      new Map([[tabId, new Map([[nodeId, { status: { executionStatus: status, error } }]])]]),
    ),

  setTabNodeProgress: (tabId, nodeId, progress) =>
    get().applyTabNodeUpdates(new Map([[tabId, new Map([[nodeId, { progress }]])]])),

  setTabOutputSummary: (tabId, nodeId, summary) =>
    set({
      tabs: updateTab(get().tabs, tabId, (tab) => ({
        outputSummaries: { ...tab.outputSummaries, [nodeId]: summary },
      })),
    }),

  clearOutputSummaries: () =>
    set({ tabs: updateTab(get().tabs, get().activeTabId, () => ({ outputSummaries: {} })) }),

  setTabStatus: (tabId, s) =>
    set({ tabs: updateTab(get().tabs, tabId, () => ({ status: s, runQueue: null })) }),

  setTabRunQueue: (tabId, queue) =>
    set({ tabs: updateTab(get().tabs, tabId, () => ({ runQueue: queue })) }),

  addTabLog: (tabId, entry) =>
    set({
      tabs: updateTab(get().tabs, tabId, (tab) => ({
        logs: appendLog(tab.logs, { ...entry, timestamp: Date.now() }),
      })),
    }),

  // ── Teaching Inspector actions ──

  toggleRecord: () =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        recordOutputs: !tab.recordOutputs,
      })),
    }),

  // Both setters below are called on EVERY WebSocket frame (#121 tracks the
  // run and cursor each one carries), so both short-circuit to an untouched
  // `tabs` array when there is nothing to change. `updateTab` maps, and a
  // map always yields a new array and a new tab object — which every
  // component selecting on those would see as a change, once per frame, for
  // no reason.
  setLastRunId: (tabId, runId) =>
    set((state) => {
      const tab = state.tabs.find((t) => t.id === tabId);
      if (!tab || tab.lastRunId === runId) return {};
      // A new run always starts the cursor over: cursors are per run, so
      // carrying the previous one forward would make a resume skip the
      // beginning of the new run's log.
      return {
        tabs: updateTab(state.tabs, tabId, () => ({
          lastRunId: runId,
          lastRunCursor: 0,
        })),
      };
    }),

  setLastRunCursor: (tabId, cursor) =>
    set((state) => {
      // Monotonic: frames arrive in cursor order, but a stale frame from a
      // previous attachment must never rewind the resume point.
      const tab = state.tabs.find((t) => t.id === tabId);
      if (!tab || cursor <= tab.lastRunCursor) return {};
      return { tabs: updateTab(state.tabs, tabId, () => ({ lastRunCursor: cursor })) };
    }),

  // No snapshot: focusing a segment is a change of VIEW, like selecting a
  // node, and the canvas has never spent an undo step on one (#200 item 2).
  // The highlight still travels inside every frame, because the two actions
  // below need it restored alongside the list it points into -- so a Ctrl+Z
  // that reverses a create or a delete also puts the focus back where the
  // user had it, rather than leaving a bubble pointing at nothing.
  setActiveSegment: (segment) =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, () => ({ activeSegment: segment })),
    }),

  // Creating and removing an overlay ARE undoable steps (#200 item 2). Both
  // are single deliberate clicks -- Settings > Compare Segment, and the x on
  // the bubble -- and `segmentGroups` is persisted through save, so a mis-click
  // on the x used to be an unrecoverable edit to the graph document with no
  // way back short of reloading the file.
  addSegmentGroup: (segment) => {
    get().pushUndoSnapshot();
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        segmentGroups: [...tab.segmentGroups.filter((s) => s.id !== segment.id), segment],
      })),
    });
  },

  removeSegmentGroup: (id) => {
    get().pushUndoSnapshot();
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        segmentGroups: tab.segmentGroups.filter((s) => s.id !== id),
        activeSegment: tab.activeSegment?.id === id ? null : tab.activeSegment,
      })),
    });
  },

  // The bulk setter stays snapshot-free: it installs a whole document's
  // overlays, and opening a document is deliberately not an undo step (see
  // `loadGraphDocument`). A snapshot here would offer to undo "the graph you
  // just opened" back to the one before it, which the frame cannot deliver --
  // it carries no description, no file binding and no read-only flag.
  setSegmentGroups: (segments) =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, () => ({
        segmentGroups: segments,
      })),
    }),

  // ── Educational toggles (A1/A2/A3) ──

  toggleVerbose: () =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        verboseMode: !tab.verboseMode,
      })),
    }),

  togglePersistWeights: () =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        weightsPersistent: !tab.weightsPersistent,
      })),
    }),

  toggleBackward: () =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        backwardMode: !tab.backwardMode,
      })),
    }),

  toggleAutoBackward: () =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        autoBackward: !tab.autoBackward,
      })),
    }),

  // ── Reproducibility (core#134) ──

  setSeed: (seed) =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, () => ({
        seed: normalizeSeed(seed),
      })),
    }),

  toggleDeterministic: () =>
    set({
      tabs: updateTab(get().tabs, get().activeTabId, (tab) => ({
        deterministic: !tab.deterministic,
      })),
    }),
  };
});

// ── Loading the IndexedDB tier ──
//
// `loadTabs()` above runs at import and reads localStorage, because the store
// has to exist before React renders and IndexedDB cannot be read
// synchronously. That result is a placeholder in the IndexedDB era: whatever
// the pre-#125 build last wrote, which may be nothing, and which is not
// updated any more once IndexedDB takes over. Hydration below is what makes
// the real state appear, one IndexedDB round-trip later.

/** What a hydration attempt did, for tests and for the caller's logging. */
export type HydrationOutcome =
  /** No IndexedDB here (jsdom, private mode, sandboxed frame). */
  | 'unavailable'
  /** IndexedDB held this scope's tabs; the store now shows them. */
  | 'loaded'
  /** Nothing in IndexedDB yet; localStorage's tabs were copied across. */
  | 'migrated'
  /** Nothing in either tier; the default tab was written as the seed. */
  | 'seeded'
  /** The storage scope moved while reading; the result was thrown away. */
  | 'superseded'
  /**
   * The first project opened after projects arrived had no tabs of its own;
   * the tabs of the pre-project (flat) scope were COPIED into it (phase 4A,
   * R2). The flat scope keeps them.
   */
  | 'carried'
  /** IndexedDB is present but unusable; localStorage stays authoritative. */
  | 'failed';

// How many hydrations are in flight. A debounced save that fires inside that
// window would write the PRE-hydration tabs over the records being read — the
// classic rehydrate/autosave race — so it defers instead. A counter rather
// than a flag because the import-time hydration can still be running when a
// resolved project starts a second one, and the first to finish must not
// declare the window closed.
let _hydrationsInFlight = 0;

/**
 * Bring the tab tree in line with IndexedDB for the current storage scope,
 * migrating localStorage's contents on the first run that finds it empty.
 *
 * Called at import for the base scope and again once a project resolves, and
 * exported so tests can await it.
 *
 * Never rejects — but a failure here is NOT benign, and the toast it raises
 * is the only thing that says so. Once a workspace has migrated, localStorage
 * is frozen at migration-day content: it is still read, never written. So a
 * failed READ (Firefox private mode, a corrupted database, storage evicted
 * under pressure — `idbAvailable()` is true in all three) puts those old tabs
 * on screen, accepts edits against them, routes the saves to the localStorage
 * fallback, and lets the next healthy session load IndexedDB and discard the
 * lot. The user has to know to export before that happens.
 */
export async function hydrateTabsFromPersistence(): Promise<HydrationOutcome> {
  if (!idbAvailable()) return 'unavailable';
  const scope = _storageKey();
  _hydrationsInFlight += 1;
  try {
    const snapshot = await readSnapshot(scope);

    // The scope can move out from under this read. The base scope's hydration
    // starts at import; a resolved project switches the scope as soon as
    // /api/health answers, which can easily beat an IndexedDB round-trip.
    // Applying now would replace the project's graphs with the base ones —
    // and on the migrate branch it would write the project's tabs INTO the
    // base scope. Both are silent data loss, so a stale read is discarded.
    if (scope !== _storageKey()) return 'superseded';

    if (snapshot) {
      // Reuse the live tab object for any id already on screen. A tab's
      // record covers what is on disk; its socket, logs, undo stacks and
      // run cursor are session state that hydration has no business
      // recreating — and re-creating the socket would strand the WS
      // handlers `useGraphExecution` already attached to the old one.
      const existing = new Map(
        useTabStore.getState().tabs.map((t) => [t.id, t] as const),
      );
      const tabs = snapshot.tabs.map((rec) =>
        tabFromPersisted(rec, existing.get(rec.id) ?? createTabState(rec.id, rec.name)),
      );
      useTabStore.setState({ tabs, activeTabId: snapshot.activeTabId });
      return 'loaded';
    }

    // Nothing under this scope in IndexedDB. Whatever `loadTabs()` put in the
    // store IS the pre-#125 state (or a fresh default), so writing it across
    // is the migration — one copy, on the first load after upgrading.
    const hadLegacy = localStorage.getItem(scope) !== null;
    if (!hadLegacy && scope !== STORAGE_KEY_BASE) {
      const carried = await carryFlatTabs(scope);
      if (carried !== null) return carried;
    }
    const state = useTabStore.getState();
    await writeSnapshot(scope, persistedTabsFor(state.tabs), state.activeTabId);
    // The legacy blob is deliberately left where it is: an in-place downgrade
    // to a build without this code still opens the graph it last saw, and the
    // load path above still reads it for one release. It stops being updated
    // from here on, so IndexedDB is the only tier that stays current.
    return hadLegacy ? 'migrated' : 'seeded';
  } catch {
    // See the note above: silence here reads to the user as "nothing to
    // restore" and costs them the session's work at the next healthy load.
    warnPersistence('persistence.storageUnavailable');
    return 'failed';
  } finally {
    _hydrationsInFlight -= 1;
  }
}

/**
 * Copy the flat scope's tabs into the first project scope that has none
 * (phase 4A, R2).
 *
 * Before projects, every tab lived in the flat scope (`codefyui-tabs`). The
 * first start after upgrading can open the default project instead, whose
 * scope is empty: without this, the unsaved work of the last session would
 * seem gone (it is still in the flat scope, but nothing shows it). Copied,
 * never moved, and only once per browser (a marker in localStorage), so a
 * project created later starts with its own empty tabs.
 */
async function carryFlatTabs(scope: string): Promise<HydrationOutcome | null> {
  try {
    if (localStorage.getItem(FLAT_TABS_CARRIED_KEY) !== null) return null;
  } catch {
    return null;
  }
  const flat = await readSnapshot(STORAGE_KEY_BASE);
  if (scope !== _storageKey()) return 'superseded';
  const markDone = () => {
    try {
      localStorage.setItem(FLAT_TABS_CARRIED_KEY, scope);
    } catch {
      /* asked again next load; harmless, the scope is no longer empty */
    }
  };
  const worth = flat?.tabs.filter((rec) => rec.nodes.length > 0 || rec.currentGraphFile) ?? [];
  if (!flat || worth.length === 0) {
    markDone();
    return null;
  }
  const tabs = flat.tabs.map((rec) => tabFromPersisted(rec, createTabState(rec.id, rec.name)));
  useTabStore.setState({ tabs, activeTabId: flat.activeTabId });
  await writeSnapshot(scope, persistedTabsFor(tabs), flat.activeTabId);
  markDone();
  useToastStore.getState().addToast(
    useI18n.getState().t('projects.tabsCarried', { count: worth.length }), 'info');
  return 'carried';
}

// The most recent hydration, so callers (and tests) can wait for the tab tree
// to be real rather than guessing at a timeout.
let _lastHydration: Promise<HydrationOutcome> = Promise.resolve('unavailable');

function _startHydration(): void {
  _lastHydration = hydrateTabsFromPersistence();
}

/**
 * Resolves once the newest hydration attempt has settled.
 *
 * Hydration writes `{tabs, activeTabId}` wholesale. A tab written before it
 * settles is overwritten by the saved ones, and a question asked of the tabs
 * before then is answered by the placeholder the editor boots with. Two
 * production callers await this first, for both halves of that:
 *
 *  - `importWorkspaceFile` appends the file's tabs, and closes the lone empty
 *    tab it found -- which, asked too early, is only the placeholder.
 *  - `openGraphData` in `importGraphFile` (#550) fills the active tab when it
 *    is empty and opens a new one otherwise, so both the question and the
 *    write it decides have to come after hydration.
 *
 * Neither checks the outcome: acting on a bad one is
 * `hydrateTabsFromPersistence`'s own job (it raises the toast at the point of
 * failure, where the reason is still in scope), so a caller only has to wait,
 * never to check. It also lets tests be deterministic about a step that is
 * otherwise only observable as "the tabs changed a bit later".
 */
export function whenTabsHydrated(): Promise<HydrationOutcome> {
  return _lastHydration;
}

// ── Auto-save ──
//
// React Flow fires a state change per pointer event during a drag, and
// status updates from the backend stream tick it many times per run. Writing
// the whole tab tree on every tick wastes CPU and can stutter visibly on
// large graphs. We collapse a burst of changes into a single trailing-edge
// save; the actual `saveTabs` call reads fresh state at fire time so we never
// persist a stale snapshot.
const SAVE_DEBOUNCE_MS = 250;
// Set once the app-level error boundary has caught a render error (#555).
// The state that crashed rendering would otherwise be saved over the last
// good one 250 ms later, and every reload would crash the same way.
let _autosaveSuspended = false;

/** Stop autosave for the rest of this page's life, a save already pending included. */
export function suspendAutosave(): void {
  _autosaveSuspended = true;
  if (_saveTimer !== null) {
    clearTimeout(_saveTimer);
    _saveTimer = null;
  }
}

let _saveTimer: ReturnType<typeof setTimeout> | null = null;

function _scheduleSave() {
  if (_autosaveSuspended) return;
  if (_saveTimer !== null) clearTimeout(_saveTimer);
  _saveTimer = setTimeout(() => {
    _saveTimer = null;
    if (_hydrationsInFlight > 0) {
      // Re-arm rather than save. Hydration always settles (it swallows its
      // own failures), so this defers by one window, not forever.
      _scheduleSave();
      return;
    }
    const s = useTabStore.getState();
    saveTabs(s.tabs, s.activeTabId);
  }, SAVE_DEBOUNCE_MS);
}

useTabStore.subscribe(() => {
  _scheduleSave();
});

// A record is stripped by the node list and the installed presets as well
// (see the record cache), and the first autosave of a session can run before
// /api/nodes answers. A list that arrives later has to reach the records
// already written, edited or not, so its arrival schedules a save the way an
// edit does, and the cache rebuilds each record rather than reusing it.
useNodeDefStore.subscribe((state, previous) => {
  if (state.definitions !== previous.definitions || state.presets !== previous.presets) {
    _scheduleSave();
  }
});

// The same arrival completes the params the open tabs' nodes were missing
// (#556). A tab it fills is an ordinary commit, which the autosave picks up.
useNodeDefStore.subscribe((state, previous) => {
  if (state.definitions !== previous.definitions) {
    useTabStore.getState().fillParamDefaults();
  }
});

// Start the IndexedDB read for the base scope immediately, so a non-project
// session has its real tabs before the first paint of the canvas rather than
// after a REST round-trip. Project mode repeats this from
// `rehydrateForProject` once the scope is actually known.
_startHydration();
