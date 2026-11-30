import type { Node } from '@xyflow/react';
import { useNodeDefStore } from '../store/nodeDefStore';
import { useTabStore } from '../store/tabStore';
import { useProjectStore } from '../store/projectStore';
import { useUIStore } from '../store/uiStore';
import { canFillTab } from './tabFill';
import type { GraphDocument } from '../store/tabStore';
import type {
  NodeData,
  PresetDefinition,
  SegmentGroup,
  SubgraphDefinition,
} from '../types';
import { resolveSerializedNodes, resolveSerializedEdges } from '.';
import { autoLayout, nodesBoundingBox, stackUnboundNotes } from './autoLayout';
import { readGraphDevice, readGraphSeed } from './graphSettings';
import { serverMessageText } from './serverMessages';
import {
  effectivePresets,
  mergeUnknownPresetsIntoPalette,
  withPresetDefaults,
} from './presetOwnership';

/**
 * Reading a SAVED GRAPH -- one of the project's own files -- into a document.
 *
 * Two readers, and they must never drift apart: the Graphs panel opening a
 * row into a tab of its own, and the Source Control tab offering to reload a
 * tab after a discard put an older version of `graphs/foo.graph.json` back on
 * disk -- the tab holding it is showing something that no longer exists, and
 * the offer has to read the file exactly the way opening one does. Written
 * out twice they would have diverged on the details nobody notices until
 * they are wrong: the preset merge, the subgraph resolution, the layout pass
 * for a project graph whose layout file is missing.
 *
 * `openExample.ts` is the sibling for examples and templates; this file is
 * for files the user owns. The difference that matters is the binding: an
 * example is bound to nothing, and a saved graph is bound to itself.
 */

const BASE_URL = '/api';

/**
 * The graph file has been deleted, moved, or renamed since the tab opened it.
 *
 * Its own class because it is not a failure to report the way a 500 is: the
 * tab that was showing the graph is still valid, its author simply has
 * nothing to reload it from, and the caller says so in a sentence instead of
 * an error line.
 */
export class GraphMissingError extends Error {
  // A field rather than an assignment in the constructor, so it survives the
  // minified build's `new.target.name` (the reason `ApiError` spells its own
  // name out).
  override name = 'GraphMissingError';

  constructor(readonly file: string) {
    super(`No saved graph named ${file}`);
  }
}

/**
 * A saved graph as it arrives off the wire.
 *
 * Every field optional and none of them trusted: this is a file on disk,
 * possibly written by an older build, possibly hand-edited. `format_version`
 * stays `unknown` because the read-only verdict is
 * `loadGraphDocumentInto`'s to make, not this reader's.
 */
export interface SavedGraphPayload {
  nodes?: unknown[];
  edges?: unknown[];
  /**
   * What the graph calls itself inside the file -- the name
   * `GET /api/graph/list` reports for it, and the name an in-place save has
   * to write back so that saving a graph does not rename it. `unknown` like
   * `settings` and `format_version` below, so the guard that reads it is a
   * real one: this field comes off disk and may be missing, or a number, or
   * anything else a hand-edited file holds.
   */
  name?: unknown;
  presets?: PresetDefinition[];
  subgraphs?: SubgraphDefinition[];
  segmentGroups?: SegmentGroup[];
  description?: string;
  /** The file's `settings` block, read through `readGraphDevice` and `readGraphSeed`. */
  settings?: unknown;
  /**
   * Project mode: `layout/<name>.layout.json` was missing or did not cover
   * every node, so the positions have to be computed before the graph
   * reaches the canvas.
   */
  layout_missing?: boolean;
  format_version?: unknown;
  /** A folder graph the server repaired to read; see `GraphDocument.storageRepairs`. */
  storage_repairs?: unknown;
}

/**
 * Turn an already-fetched saved graph into the document to install.
 *
 * Split from the fetch the way `resolveExample` is: what needed extracting
 * was this -- the forty lines between the response and the one install call,
 * which are the part every reader has to repeat exactly. Exported on its own
 * so those forty lines can be tested against a payload rather than against a
 * stubbed network.
 *
 * Not pure, and deliberately so: a saved graph may carry presets the running
 * server has never seen, and its nodes only resolve against them, so the
 * unknown ones are merged into the node-def store here (by name, never
 * clobbering an installed definition) exactly as `resolveExample` does.
 *
 * `boundFile` is the caller's binding decision -- the file a later plain
 * Save overwrites in place, or null for "ask where this should go". It is
 * the one thing not read out of the document, which is why `GraphDocument`
 * requires it. The name that file is saved UNDER is read out of the
 * document, as `boundName`; the store pairs the two and drops the name when
 * there is no file to go with it.
 */
export function resolveSavedGraph(
  data: SavedGraphPayload,
  boundFile: string | null,
): GraphDocument {
  const store = useNodeDefStore.getState();
  const savedPresets = withPresetDefaults(data.presets);
  const mergedPresets = mergeUnknownPresetsIntoPalette(store.presets, savedPresets);
  const resolvingPresets = effectivePresets(savedPresets, store.presets);
  const loadedSubgraphs: SubgraphDefinition[] = Array.isArray(data.subgraphs)
    ? data.subgraphs
    : [];
  const resolvedNodes = resolveSerializedNodes(
    data.nodes ?? [],
    store.definitions,
    resolvingPresets,
    loadedSubgraphs,
  );
  const resolvedEdges = resolveSerializedEdges(data.edges ?? [], resolvedNodes);
  // Missing/incomplete layout (project mode): dagre-lay-out ALL nodes
  // directly -- NOT via applyLayout, which pushes an undo snapshot and a
  // toast -- then deterministically place unbound notes. The next save
  // persists the computed layout (spec 6.3). Laid out BEFORE the install, so
  // the graph reaches the canvas already positioned.
  const laidOutNodes = data.layout_missing
    ? (stackUnboundNotes(
        autoLayout(resolvedNodes, resolvedEdges, 'all'),
      ) as Node<NodeData>[])
    : resolvedNodes;
  if (savedPresets.length > 0) {
    useNodeDefStore.setState({ presets: mergedPresets });
  }
  return {
    nodes: laidOutNodes,
    edges: resolvedEdges,
    boundFile,
    // The name of the GRAPH IN THAT FILE, which is not the tab label below
    // and is the field a reader will assume it is. `POST /api/graph/save`
    // writes the whole payload back, `name` included, so an in-place save
    // has to send this exact string or it renames the graph it overwrites --
    // "My Graph" becomes "My_Graph", the sanitized stem, and stays that way.
    // The stem cannot stand in for it either: sanitizing is lossy, so
    // `My_Graph` could have come from "My Graph", "My/Graph" or "My.Graph"
    // and nothing on the tab could tell them apart afterwards.
    boundName: typeof data.name === 'string' ? data.name : null,
    presets: savedPresets,
    subgraphs: loadedSubgraphs,
    segmentGroups: Array.isArray(data.segmentGroups) ? data.segmentGroups : [],
    description: typeof data.description === 'string' ? data.description : '',
    device: readGraphDevice(data.settings),
    seed: readGraphSeed(data.settings),
    formatVersion: data.format_version,
    storageRepairs: Array.isArray(data.storage_repairs) ? data.storage_repairs.length : 0,
    // `name` is deliberately absent, and it is NOT the same field as
    // `boundName` above -- the next reader here will think it is. `name` is
    // the TAB LABEL, which the user may have typed themselves; a saved graph
    // is bound to its file by `currentGraphFile`, not by the label, so a load
    // must not rename a tab the user named. `boundName` is the name of the
    // FILE the tab saves back into, which the user did not type here and
    // which the file is the only source of.
  };
}

/**
 * Read one saved graph off the server and resolve it.
 *
 * Fetched here rather than through `rest.loadGraph` for one reason: that
 * function throws a plain `Error` carrying the status TEXT, so a caller
 * cannot tell "the file is gone" from "the server broke". Both readers have
 * to tell them apart -- a graph deleted by the commit being reloaded is a
 * sentence, and a 500 is an error line -- so the 404 becomes
 * `GraphMissingError` here.
 */
export async function readSavedGraphDocument(
  file: string,
  boundFile: string | null,
): Promise<GraphDocument> {
  const res = await fetch(`${BASE_URL}/graph/load/${encodeURIComponent(file)}`);
  if (res.status === 404) throw new GraphMissingError(file);
  // The same message `loadGraph` produces, so a failure that is not a 404
  // still reads the way every other load failure in the app reads.
  if (!res.ok) {
    // A coded refusal (a graph a newer CodefyUI saved, say) says why.
    const worded = serverMessageText(await res.json().catch(() => null));
    throw new Error(worded ?? `Load failed: ${res.statusText}`);
  }
  return resolveSavedGraph((await res.json()) as SavedGraphPayload, boundFile);
}

/**
 * Re-read the file a tab is bound to and install it into THAT tab.
 *
 * Addressed by tab id, not "the active tab": the caller is the Source
 * Control tab reacting to a write that changed several files at once, and
 * the tabs it reloads are usually not the one in front of the user.
 *
 * The tab stays bound to the file it is being reloaded from -- that is the
 * whole point of the reload -- and keeps its label. A tab closed between the
 * offer and the click is a no-op rather than an error: the store's update
 * walks the open tabs and finds nothing to write.
 *
 * Throws `GraphMissingError` when the file is no longer on disk, which the
 * caller reports as "it is gone" while leaving the tab exactly as it is:
 * whatever the graph on screen is, it is the only copy left.
 *
 * Returns `loadGraphDocumentInto`'s verdict -- true when the file was
 * written by a newer CodefyUI, which has just put the tab into read-only.
 */
export async function reloadTabFromDisk(
  tabId: string,
  file: string,
): Promise<boolean> {
  const doc = await readSavedGraphDocument(file, file);
  return useTabStore.getState().loadGraphDocumentInto(tabId, doc);
}


/** Files whose read is in flight, so a second open of one is turned away. */
const openingFiles = new Set<string>();

export type OpenSavedGraphOutcome =
  /** Read into `tabId`, which is now bound to the file. */
  | { kind: 'opened'; tabId: string; filled: boolean; tooNew: boolean; formatVersion: unknown }
  /**
   * Already open in `tabId` (raised when `activate`). `raced`: bound by
   * something else while the read was in the air. `wasActive`: it was the
   * tab in front already, so nothing on screen moved.
   */
  | { kind: 'already'; tabId: string; raced: boolean; wasActive: boolean }
  /** The same file is being opened right now. */
  | { kind: 'busy' }
  /** A new tab was needed and there are `limit` already. */
  | { kind: 'too_many_tabs'; limit: number };

/**
 * Open one saved graph the way a click on its Graphs panel row does -- the
 * panel and the plugin API's `workspace.openSavedGraph` both come here
 * (round 6 H4), so the two cannot drift.
 *
 * - Open in a tab already: that tab is raised, never re-read (it may hold
 *   unsaved edits, and two tabs bound to one file each overwrite the other).
 * - A second open of a file whose read is in flight is turned away. The
 *   set is module-wide rather than per panel: the Graphs panel unmounts
 *   mid-read when the user switches sidebar tabs, and a remounted panel's
 *   second click must still find the first read.
 * - Raising a background tab is silent (the canvas changing answers it);
 *   `wasActive` lets the panel say "already open" when nothing moved, and
 *   only when that answers a click rather than settles a race (`raced`).
 * - Read BEFORE any tab exists, so an unreadable graph leaves no empty tab;
 *   checked again once the read is back, for a binding made meanwhile.
 * - Into the tab in front when an Import would fill it (`canFillTab`) and
 *   `activate` is on, else into a new tab, bound to the file, stamped with
 *   the open project.
 *
 * Throws `GraphMissingError` for a file that is gone, and the read's error
 * for anything else. `maxTabs` refuses before creating a tab past it.
 */
export async function openSavedGraphTab(
  graph: { file: string; name: string },
  options: { activate?: boolean; maxTabs?: number } = {},
): Promise<OpenSavedGraphOutcome> {
  const activate = options.activate ?? true;
  const already = (raced: boolean): OpenSavedGraphOutcome | null => {
    const state = useTabStore.getState();
    const open = state.tabs.find((tb) => tb.currentGraphFile === graph.file);
    if (open === undefined) return null;
    const wasActive = state.activeTabId === open.id;
    if (activate && !wasActive) state.setActiveTab(open.id);
    return { kind: 'already', tabId: open.id, raced, wasActive };
  };
  const before = already(false);
  if (before) return before;
  if (openingFiles.has(graph.file)) return { kind: 'busy' };
  openingFiles.add(graph.file);
  try {
    const doc = await readSavedGraphDocument(graph.file, graph.file);
    const raced = already(true);
    if (raced) return raced;
    const { activeTabId, getTab, tabs } = useTabStore.getState();
    const fill = activate && canFillTab(getTab(activeTabId)) ? activeTabId : null;
    if (fill === null && options.maxTabs !== undefined && tabs.length >= options.maxTabs) {
      return { kind: 'too_many_tabs', limit: options.maxTabs };
    }
    const tabId = fill ?? useTabStore.getState().createTab({ title: graph.name, activate });
    const tooNew = useTabStore.getState().loadGraphDocumentInto(tabId, { ...doc, name: graph.name });
    // The filled tab keeps the view it had, which after a pan can show
    // nothing of this graph; a new tab is framed as it comes forward.
    if (fill !== null) {
      const bounds = nodesBoundingBox(doc.nodes);
      if (bounds !== null) useUIStore.getState().requestLayoutFit(fill, bounds);
    }
    // The stamp is what the Source Control tab's reload offers read.
    const projectDir = useProjectStore.getState().projectDir;
    if (projectDir !== null) useTabStore.getState().stampTabProject(tabId, projectDir);
    return { kind: 'opened', tabId, filled: fill !== null, tooNew, formatVersion: doc.formatVersion };
  } finally {
    // Also on a throw, so a failed read does not wedge the file shut.
    openingFiles.delete(graph.file);
  }
}
