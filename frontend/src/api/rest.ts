import type { NodeDefinition, GraphSaveData, GraphSettings, PresetDefinition } from '../types';
import { rememberAppVersion } from '../utils/appVersion';
import { apiFetch } from './_auth';
import { serverMessageText } from '../utils/serverMessages';

const BASE_URL = '/api';

export async function fetchNodeDefinitions(): Promise<NodeDefinition[]> {
  const res = await fetch(`${BASE_URL}/nodes`);
  if (!res.ok) throw new Error(`Failed to fetch node definitions: ${res.statusText}`);
  return res.json();
}

/**
 * One node's definition, straight from the registry.
 *
 * The palette already holds every definition, but the Node Detail Modal's Docs
 * tab asks the server again so a node whose plugin was reloaded (or whose
 * device options changed with the hardware) documents what the backend will
 * actually run — not what the page happened to load at boot. Callers seed the
 * view from the local copy first and treat a failure here as "keep the local
 * one", so the tab still works offline.
 */
export async function fetchNodeDefinition(nodeName: string): Promise<NodeDefinition> {
  const res = await fetch(`${BASE_URL}/nodes/${encodeURIComponent(nodeName)}`);
  if (!res.ok) throw new Error(`Failed to fetch node definition: ${res.statusText}`);
  return res.json();
}

export async function fetchPresetDefinitions(): Promise<PresetDefinition[]> {
  const res = await fetch(`${BASE_URL}/presets`);
  if (!res.ok) throw new Error(`Failed to fetch presets: ${res.statusText}`);
  return res.json();
}

/**
 * One cache store's line in the health payload's `caches` block.
 *
 * Deliberately an open map of numbers rather than a named-field interface: the
 * three stores do NOT share a shape. `bytes` is the only key all of them
 * carry; the budget is `max_bytes` for the run-output and node-state stores
 * but `max_bytes_each` for the execution cache (there is one instance per
 * WebSocket, so a single total has no single ceiling), and the item count is
 * `entries` / `runs` / `modules` respectively. A store added backend-side
 * therefore needs no change here (#193 item 2).
 */
export type CacheUsage = Record<string, number>;

export interface HealthInfo {
  status: string;
  /** The running server's version. Unconditional since #135 -- normalized to
   *  `null` only so a pre-#135 server, or a partial test double, renders a
   *  placeholder instead of "undefined". */
  version: string | null;
  nodes_loaded: number;
  presets_loaded: number;
  /** Per-store memory usage, keyed by store name (`execution_cache`,
   *  `run_output_store`, `node_state_store`). Empty when the server reports
   *  none -- see `CacheUsage` for why the inner shape is open. */
  caches: Record<string, CacheUsage>;
  project: string | null;
  /**
   * Identity of the running PROCESS, regenerated on every boot.
   *
   * A restart-mode pack install has to tell "the old server answered again"
   * from "a new server came up", and a reachable /api/health proves only the
   * first -- the old process answers right up until it exits. A CHANGED
   * boot_id is the proof. Optional because a server older than the Package
   * Center omits the key entirely.
   */
  boot_id?: string;
}

/**
 * /api/health, including the additive `project` field (spec ID4).
 *
 * The backend (backend/app/main.py) OMITS the `project` key entirely in
 * non-project mode -- it is never sent as `null`. Normalize that gap here so
 * `HealthInfo.project` is always exactly `string | null`, never `undefined`:
 * `useProjectStore.setProject` / `isProjectMode` key off a strict
 * `!== null` check, which `undefined` would satisfy and misreport project
 * mode as active.
 *
 * `caches` is normalized to `{}` rather than left absent for the same reason:
 * the settings panel maps over it on every render, and a missing key would be
 * a crash rather than an empty list. The backend also omits an individual
 * store that is not running (a test client reaches the endpoint with nothing
 * on `app.state`), so an empty map is a reachable, valid answer.
 */
export async function fetchHealth(): Promise<HealthInfo> {
  const res = await fetch(`${BASE_URL}/health`);
  if (!res.ok) throw new Error(`Health failed: ${res.statusText}`);
  const data = await res.json();
  const version: string | null = data.version ?? null;
  // Kept for the one caller that must not wait on the network: the workspace
  // export stamps `app_version` from it and downloads at once.
  rememberAppVersion(version);
  return {
    status: data.status,
    version,
    nodes_loaded: data.nodes_loaded,
    presets_loaded: data.presets_loaded,
    caches: data.caches ?? {},
    project: data.project ?? null,
    boot_id: data.boot_id ?? undefined,
  };
}

/** Memory facts for one device (#767); display only. `null` byte counts
 * mean the probe could not say. */
export interface DeviceMemory {
  total_bytes: number | null;
  free_bytes: number | null;
  /** `nvml`, `torch.cuda`, `torch.mps` or `psutil`. */
  source: string;
}

export interface DeviceInfo {
  value: string;
  label: string;
  detail: string;
  available: boolean;
  /** Absent from older servers; `null` when no probe answered. */
  memory?: DeviceMemory | null;
}

export interface DevicesResponse {
  default: string;
  devices: DeviceInfo[];
}

/** Compute devices available for graph execution (CPU + any GPU backend,
 * with NVIDIA-CUDA / AMD-ROCm / Apple-MPS labels). Read once through
 * `useDeviceOptions`; the Settings select and the graph toolbar select
 * render this list. */
export async function fetchDevices(): Promise<DevicesResponse> {
  const res = await fetch(`${BASE_URL}/system/devices`);
  if (!res.ok) throw new Error(`Failed to fetch devices: ${res.statusText}`);
  return res.json();
}

/**
 * A row's status. `disconnected` (#783) is a worker's run whose worker
 * dropped off the network: still active, waiting for it to reconnect.
 * Plugins never see it (`plugins/api.ts` reads it as `running`).
 */
export type RunStatus =
  | 'queued'
  | 'running'
  | 'disconnected'
  | 'succeeded'
  | 'failed'
  | 'cancelled'
  | 'interrupted';

/** Mirrors the backend's `ACTIVE_STATUSES` — a run that still has a future. */
export const ACTIVE_RUN_STATUSES: readonly RunStatus[] = ['queued', 'running', 'disconnected'];

/**
 * Where an active worker run's worker stands (#783). The times are Unix
 * seconds, set while it is disconnected: since when, and until when the
 * run waits for it before it is marked interrupted.
 */
export interface RunWorkerStatus {
  worker_id: string;
  state: 'connected' | 'disconnected';
  disconnected_at: number | null;
  resume_deadline: number | null;
}

/** Mirrors the backend's `TERMINAL_STATUSES` — the rows Delete accepts. */
export const TERMINAL_RUN_STATUSES: readonly RunStatus[] = [
  'succeeded',
  'failed',
  'cancelled',
  'interrupted',
];

/**
 * One row of `exec_runs` as the list endpoint returns it (#120/#123).
 *
 * Timestamps are ISO-8601 UTC with a trailing `Z` (`utc_now_iso`), so
 * `new Date(...)` parses them directly.
 */
export interface RunSummary {
  id: string;
  name: string | null;
  /**
   * The data root and the project the run was created in (phase 4A); both
   * null for a run from before projects. A run of another project lists,
   * but its files answer 409 `run_project_not_open` until it is opened.
   */
  data_root?: string | null;
  project_dir?: string | null;
  status: RunStatus;
  error: string | null;
  /** Submit options verbatim — `device`, `seed`, `record_outputs`, … */
  options: Record<string, unknown>;
  /** The device queue this run belongs to; null until the scheduler starts it. */
  queue_key: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  git_commit: string | null;
  git_dirty: boolean | null;
  plugin_pins: Record<string, unknown> | null;
  /**
   * sha256 of the environment that STARTED the run (#344): the canonical
   * JSON of `GET /api/system/fingerprint`'s document as it stood then.
   * `null` until the run starts, and for runs from before the server
   * recorded it. Optional because the plugin contract's `RunSummary` does
   * not carry it (yet); the server always sends it.
   */
  fingerprint_digest?: string | null;
  /**
   * What the run asked for next to what it got: `requested.device` /
   * `seed` / `deterministic` (+ the graph's own settings) and
   * `resolved.device` / `seed` / `deterministic` / `numerics`. Same
   * lifecycle as `fingerprint_digest`.
   */
  execution_facts?: Record<string, unknown> | null;
  /**
   * The run's node provenance records (#344), on `GET /api/runs/{id}`
   * only: list rows do not carry them. `[]` for a run without the
   * `provenance` option; absent from an older server.
   */
  provenance?: NodeProvenance[];
  /**
   * 1-based place in this run's OWN device queue (#123).
   *
   * `null` is a real answer, not zero: the run is not queued, or the queue
   * is deeper than the server's scan limit and it declined to guess. Render
   * a dash for it — never a 0.
   */
  queue_position: number | null;
  /**
   * Last recorded value of every series, e.g. `{ train_loss: 0.31 }`.
   *
   * Answered for the whole page in one grouped query so the table can print
   * a final loss per row without a metrics request per row. `{}` for a run
   * that recorded nothing; a series whose last point diverged (NaN) is
   * omitted rather than reported as 0.
   */
  final_metrics: Record<string, number>;
  /**
   * Which nodes logged each series, e.g. `{ val_loss: ['trainer_a',
   * 'trainer_b'] }`; `null` is the run-level series (#641). `final_metrics`
   * collapses a name several nodes log into one number, and this keeps them
   * apart. Optional: a server before #641 does not send it.
   */
  metric_producers?: Record<string, Array<string | null>>;
  /** Whether THIS server process is currently driving the run. */
  active: boolean;
  /** Present when this run is one child of a sweep. */
  sweep_id?: string | null;
  /** Zero-based compiled variant index within its sweep. */
  sweep_variant?: number | null;
  /**
   * Where the run executes (#769 / #772): `local` (this server process), a
   * worker's name once placed, or `any` while an `any` run waits. A row
   * from before #769 reads `local`. Optional: a server before #769 does not
   * send it.
   */
  worker_id?: string;
  /**
   * The run's device set (`options.target.devices`), e.g. `['cuda:0',
   * 'cuda:1']`, or `null` when the run named a single `device`. The run's
   * queue is still `queue_key`.
   */
  devices?: string[] | null;
  /**
   * Why a queued run is not starting beyond its place in line (#772), e.g.
   * `waiting for worker gpu-box to reconnect`; `null` otherwise. Optional:
   * a server before #772 does not send it.
   */
  queue_reason?: string | null;
  /**
   * A waiting run's current memory budget (#794): an accepted estimate, or
   * the measured one it was raised to; `null` otherwise (a running run's is
   * `execution_facts.memory_budget`). Optional: an older server omits it.
   */
  queued_budget?: { bytes: number; source: string; from_run?: string; raised_from?: number } | null;
  /**
   * `queue_reason` as a code and its parameters (#841), which the Runs list
   * words in the active language; `null` when there is no reason. Optional:
   * a server before #841 does not send them, and the English sentence is
   * shown then.
   */
  queue_reason_code?: string | null;
  queue_reason_params?: Record<string, unknown> | null;
  /**
   * An active worker run's connection to its worker (#783); `null` for
   * every other run. Optional: a server before #783 does not send it.
   */
  worker_status?: RunWorkerStatus | null;
}

/**
 * One node's record of the data or weights it read (#344), for a run
 * submitted with the `provenance` option. Every key is always present; a
 * fact that is not known is `null`. `content.method` says what the digest
 * is: `sha256` is the content, `stat` is path, size and modified time
 * hashed together.
 */
export interface NodeProvenance {
  schema_version: number;
  node_id: string;
  node_type: string;
  kind: 'dataset' | 'model';
  mode: 'identity' | 'content';
  source: {
    type: string | null;
    name: string | null;
    location: string | null;
    path: string | null;
    subset: string | null;
  };
  split: string | null;
  revision: { requested: string | null; resolved: string | null; kind: string | null };
  content: {
    method: 'stat' | 'sha256';
    digest: string | null;
    exists: boolean;
    files: number;
    bytes: number;
    latest_mtime: string | null;
    truncated: boolean;
    unreadable: number;
  } | null;
  rows: number | null;
  notes: string[];
}

/** A single run, as `GET /api/runs/{id}` returns it — the row plus a cursor. */
export interface RunInfo extends RunSummary {
  /** Highest event cursor issued so far — where a follower should resume. */
  last_cursor: number;
}

export interface RunListPage {
  runs: RunSummary[];
  /** Unpaged count for the active filter, so a table can size itself. */
  total: number;
  limit: number;
  offset: number;
}

/**
 * Fetch one run, or `null` when the server has never heard of it.
 *
 * A 404 is an ordinary answer here rather than an error: the caller is a
 * page-load re-attach check (#121) asking "is the run this tab was watching
 * still going?", and a run pruned by retention, or one from a previous
 * install, is simply a "no".
 *
 * This and the other two run readers go through `apiFetch` rather than bare
 * `fetch`. It is a pass-through for GET today (reads are gated by the
 * Host-header middleware, not the token), but `api.runs` — the plugin facade
 * (#132) — is built on them, and its contract is that the HOST attaches
 * whatever authentication a request needs. Routing through the one auth-aware
 * client is what keeps that true if reads ever become token-gated, without a
 * plugin ever seeing the token.
 */
export async function getRun(runId: string): Promise<RunInfo | null> {
  const res = await apiFetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}`);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`Failed to fetch run: ${res.statusText}`);
  return res.json();
}

/** Which runs the list shows: the open project's, or every project's. */
export type RunScope = 'project' | 'all';

/** Newest-first page of runs, optionally narrowed to a set of statuses. */
export async function listRuns(
  opts: {
    status?: readonly RunStatus[];
    limit?: number;
    offset?: number;
    /** `project` (the server's default): the open project's runs only. */
    scope?: RunScope;
  } = {},
): Promise<RunListPage> {
  const params = new URLSearchParams();
  // `?status=` repeats rather than joining with commas — that is the shape
  // FastAPI's `list[str] = Query(...)` binds.
  for (const status of opts.status ?? []) params.append('status', status);
  if (opts.limit !== undefined) params.set('limit', String(opts.limit));
  if (opts.offset !== undefined) params.set('offset', String(opts.offset));
  if (opts.scope !== undefined) params.set('scope', opts.scope);
  const query = params.toString();
  const res = await apiFetch(`${BASE_URL}/runs${query ? `?${query}` : ''}`);
  if (!res.ok) throw new Error(`Failed to list runs: ${res.statusText}`);
  return res.json();
}

/**
 * Ask a run to stop. Cooperative, so the returned `status` may still say
 * `running` — `cancelled` reports whether the request did anything.
 */
export async function cancelRun(
  runId: string,
): Promise<{ run_id: string; status: RunStatus; cancelled: boolean }> {
  const res = await apiFetch(
    `${BASE_URL}/runs/${encodeURIComponent(runId)}/cancel`,
    { method: 'POST' },
  );
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Cancel failed: ${res.statusText}`);
  }
  return res.json();
}

/**
 * Delete a finished run and everything hanging off it.
 *
 * The server refuses a queued or running row with a 409 — history is
 * deletable, live state is not.
 */
export async function deleteRun(
  runId: string,
): Promise<{ run_id: string; deleted: boolean }> {
  const res = await apiFetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Delete failed: ${res.statusText}`);
  }
  return res.json();
}

/**
 * Where a queued run executes (#769 / #772): `local` (this server), `any`
 * (the first connected worker with room, this server last) or a worker's
 * name. `devices` is the device set: physical ids of one kind. Absent, the
 * run's `device` option decides.
 */
export interface RunTarget {
  worker: string;
  devices?: string[];
  /** The run's memory budget per device, for a card shared by memory (#788). */
  memory_gib?: number;
  /** Wait when the budget does not fit a shared card now (#788). */
  wait?: boolean;
  /** `one-shot`: any one-shot worker, and nothing else (#790). */
  pool?: 'one-shot';
}

/**
 * `POST /api/runs/estimate` (#788, #794): the budget a run of the graph gets
 * by default. `source: 'history'`: the last peak of the same graph on the
 * same kind and number of devices (`options.device`,
 * `options.target.devices`) times 1.2. `source: 'estimate'`: no such run;
 * a static estimate from the graph's parameter counts and batch size
 * (`static`), never a measured peak. All null when there is neither; a
 * `low` confidence static estimate is reported in `static` and never used
 * as the default.
 */
export interface MemoryEstimate {
  suggested_gib: number | null;
  source: string | null;
  peak_bytes: number | null;
  from_run: string | null;
  /** `measured` (history), `medium` / `low` (the static estimate's), or null. */
  confidence?: string | null;
  /** Earlier peaks of the graph on these devices, newest first. */
  history?: { run_id: string; peak_bytes: number; finished_at: string | null }[];
  static_estimate_bytes?: number | null;
  /**
   * The static estimate in GiB (rounded up) when it is usable (`medium`),
   * for the dialog to offer; the server never applies it on its own (#794).
   */
  estimate_gib?: number | null;
  static?: StaticMemoryEstimate | null;
}

/** How a static memory estimate was reached (#794). */
export interface StaticMemoryEstimate {
  bytes: number;
  confidence: string;
  parameters: number;
  trainable_parameters: number;
  training: boolean;
  optimizer: string | null;
  /** Bytes held per parameter, in float32 units: weights + gradients + optimizer state. */
  multiplier: number;
  batch_size: number;
  eval_batch_size: number;
  precision: string;
  weights_bytes: number;
  activation_bytes: number;
  workspace_bytes: number;
  models: {
    type: string;
    parameters: number;
    activations_known: boolean;
    probe_input: number[][] | null;
    /** The graph does not give this model's input size: the probe's is a guess. */
    shape_guessed?: boolean;
  }[];
  /** Model node types the estimate could not count. */
  uncounted: string[];
  notes: string[];
  batch_assumed: boolean;
  /** The pass the activation term is mostly from: `training` (at `batch_size`), `evaluation` (at `eval_batch_size`), or `none`. */
  activation_phase: string;
}

export async function estimateMemory(
  graph: Record<string, unknown>,
  options: Record<string, unknown>,
): Promise<MemoryEstimate> {
  const res = await apiFetch(`${BASE_URL}/runs/estimate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ graph, options }),
  });
  if (!res.ok) return detailError(res, 'Memory estimate failed');
  return res.json();
}

export interface SubmitRunRequest {
  /** A serialized graph, with its session secrets (the run needs them in memory; the server drops them before persisting). */
  graph: Record<string, unknown>;
  /** `target`, `device`, `seed`, `deterministic`, `record_outputs`, ... */
  options: Record<string, unknown> & { target?: RunTarget };
  name: string | null;
}

export interface SubmitRunResponse {
  run_id: string;
  /** `running` when it started at once, `queued` when it joined a FIFO. */
  status: RunStatus;
}

/**
 * Submit a run on the queued lane (`POST /api/runs`), as `cdui run` does.
 * Returns once the run is scheduled. A refusal (400: a target the server
 * cannot place, 503: the run service is not up) throws an `ApiError`
 * carrying the server's sentence.
 */
export async function submitRun(request: SubmitRunRequest): Promise<SubmitRunResponse> {
  const res = await apiFetch(`${BASE_URL}/runs`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
  });
  if (!res.ok) return detailError(res, 'Failed to submit run');
  return res.json();
}

export type SweepValue = number | boolean | string;
export type SweepMethod = 'grid' | 'random';
export type SweepState = 'running' | 'cancelling' | 'finished' | 'failed';

export interface SweepRange {
  min: number;
  max: number;
  count: number;
  scale: 'linear' | 'log';
  type: 'int' | 'float';
}

export interface SweepParam {
  node_id: string;
  param: string;
  values?: SweepValue[] | null;
  range?: SweepRange | null;
}

export interface SweepSpec {
  method: SweepMethod;
  seed: number | null;
  samples: number | null;
  params: SweepParam[];
}

export interface SweepObjective {
  metric: string;
  direction: 'minimize' | 'maximize';
  /**
   * The node whose `metric` series ranks the sweep, a flattened inner id
   * included (#641). Absent or null: the name alone selects, which ranks
   * while exactly one node logs it.
   */
  node_id?: string | null;
}

export interface CreateSweepRequest {
  base_graph: Record<string, unknown>;
  sweep_spec: SweepSpec;
  objective: SweepObjective;
  options: Record<string, unknown> | null;
  name: string | null;
  seed_variants: boolean;
}

export interface SweepParamDomain {
  node_id: string;
  param: string;
  domain: SweepValue[];
}

export interface SweepVariantParam {
  node_id: string;
  param: string;
  value: SweepValue;
}

export interface SweepVariant {
  index: number;
  domain_index: number;
  run_id: string | null;
  status: RunStatus | 'missing' | null;
  params: SweepVariantParam[];
  seed: number | null;
  objective: number | null;
  /** The node the objective was read from; null when none was (#641). */
  objective_node_id?: string | null;
  /**
   * Set when a name-only objective was logged by several nodes in this run:
   * those nodes, `null` for the run-level series. Such a variant is unranked.
   */
  ambiguous_producers?: Array<string | null> | null;
  rank?: number | null;
  run_exists?: boolean;
  final_metrics?: Record<string, number>;
  /**
   * The node whose values `final_metrics` prefer (#841): every series the
   * run logged, with this node's own last value for each name it logged
   * (the objective's node). `null` for the plain run-wide summary, where a
   * name several nodes log shows the last one written (an unharvested
   * name-only variant, a run-level or an ambiguous objective). Absent with
   * `final_metrics`, and from a server before #841.
   */
  final_metrics_node_id?: string | null;
  /**
   * Where the variant's run is placed (#777), while that run exists:
   * `local`, a worker's name, or `any` until an `any` variant starts; its
   * device set (or null); and its queue key (`cpu`, `gpu-box/cuda:0`).
   */
  worker_id?: string;
  devices?: string[] | null;
  queue_key?: string;
}

export interface CreateSweepVariant {
  index: number;
  domain_index: number;
  run_id: string;
  status: RunStatus;
  params: SweepVariantParam[];
  seed: number | null;
}

export interface CreateSweepResponse {
  sweep_id: string;
  state: SweepState;
  method: SweepMethod;
  seed: number | null;
  seed_variants: boolean;
  objective: SweepObjective;
  total_combinations: number;
  params: SweepParamDomain[];
  variants: CreateSweepVariant[];
}

export interface SweepDetail {
  sweep_id: string;
  name: string | null;
  state: SweepState;
  method: SweepMethod;
  seed: number | null;
  seed_variants: boolean;
  objective: SweepObjective;
  created_at: string;
  finished_at: string | null;
  error: string | null;
  counts: Record<RunStatus | 'missing', number>;
  params: SweepParamDomain[];
  variants: SweepVariant[];
  best: { index: number; run_id: string | null; objective: number | null } | null;
  objective_warning?: string;
}

export interface CancelSweepVariant {
  index: number;
  run_id: string | null;
  status: RunStatus | 'missing';
  cancelled: boolean;
}

export interface CancelSweepResponse {
  sweep_id: string;
  state: SweepState;
  cancelled: number;
  already_finished: number;
  variants: CancelSweepVariant[];
}

/**
 * A refused sweep or run request, as an `ApiError` so a caller can
 * tell a 404 (the sweep is gone) from a failure worth retrying. FastAPI's 422 carries a list
 * of `{loc, msg}` entries, read here as `field: message` lines; `loc` starts
 * with `body`, which names no field.
 */
async function detailError(res: Response, fallback: string): Promise<never> {
  const raw = await res.json().catch(() => null);
  const body = raw !== null && typeof raw === 'object' ? raw as Record<string, unknown> : null;
  const detail = body?.detail;
  let message = `${fallback}: ${res.statusText}`;
  const worded = serverMessageText(body);
  if (worded) {
    message = worded;
  } else if (typeof detail === 'string') {
    message = detail;
  } else if (Array.isArray(detail)) {
    const lines = detail.map((entry: { loc?: unknown; msg?: unknown }) => {
      const loc = Array.isArray(entry?.loc)
        ? entry.loc.filter((part, index) => !(index === 0 && part === 'body')).join('.')
        : '';
      const msg = typeof entry?.msg === 'string' ? entry.msg : JSON.stringify(entry);
      return loc ? `${loc}: ${msg}` : msg;
    });
    if (lines.length > 0) message = lines.join('; ');
  }
  throw new ApiError(res.status, message, body);
}

export async function createSweep(
  request: CreateSweepRequest,
): Promise<CreateSweepResponse> {
  const res = await apiFetch(`${BASE_URL}/sweeps`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
  });
  if (!res.ok) return detailError(res, 'Failed to create sweep');
  return res.json();
}

export async function getSweep(
  sweepId: string,
  signal?: AbortSignal,
): Promise<SweepDetail> {
  const url = `${BASE_URL}/sweeps/${encodeURIComponent(sweepId)}`;
  const res = signal ? await apiFetch(url, { signal }) : await apiFetch(url);
  if (!res.ok) return detailError(res, 'Failed to fetch sweep');
  return res.json();
}

export async function cancelSweep(sweepId: string): Promise<CancelSweepResponse> {
  const res = await apiFetch(
    `${BASE_URL}/sweeps/${encodeURIComponent(sweepId)}/cancel`,
    { method: 'POST' },
  );
  if (!res.ok) return detailError(res, 'Failed to cancel sweep');
  return res.json();
}

export async function downloadSweepCsv(sweepId: string): Promise<void> {
  const res = await fetch(
    `${BASE_URL}/sweeps/${encodeURIComponent(sweepId)}?format=csv`,
  );
  if (!res.ok) return detailError(res, 'Failed to download sweep CSV');
  if (!res.headers.get('content-type')?.toLowerCase().startsWith('text/csv')) {
    throw new Error('Sweep export response is not CSV');
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `sweep-${sweepId}-comparison.csv`;
  document.body.appendChild(anchor);
  try {
    anchor.click();
  } finally {
    anchor.remove();
    URL.revokeObjectURL(url);
  }
}

/** One durable row of `exec_run_events`, as `/events` serialises it. */
export interface RunEvent {
  cursor: number;
  type: string;
  payload: any;
  ts: string;
}

export interface RunEventsPage {
  run_id: string;
  status: RunStatus;
  active: boolean;
  events: RunEvent[];
  /** Where to resume; never moves backwards on an empty page. */
  cursor: number;
}

/**
 * Events strictly after `cursor`, oldest first.
 *
 * `wait` turns this into a long poll: the request parks server-side and
 * returns the moment an event lands, the run ends, or the deadline passes.
 * Pass a `signal` so a closing panel can abandon a parked request instead of
 * holding a connection open until it times out.
 */
export async function getRunEvents(
  runId: string,
  opts: { cursor?: number; wait?: number; limit?: number; signal?: AbortSignal } = {},
): Promise<RunEventsPage> {
  const params = new URLSearchParams();
  if (opts.cursor !== undefined) params.set('cursor', String(opts.cursor));
  if (opts.wait !== undefined) params.set('wait', String(opts.wait));
  if (opts.limit !== undefined) params.set('limit', String(opts.limit));
  const query = params.toString();
  const res = await fetch(
    `${BASE_URL}/runs/${encodeURIComponent(runId)}/events${query ? `?${query}` : ''}`,
    { signal: opts.signal },
  );
  if (!res.ok) throw new Error(`Failed to fetch run events: ${res.statusText}`);
  return res.json();
}

export interface RunMetricPoint {
  node_id: string | null;
  name: string;
  step: number;
  /** null for a non-finite value (a diverged loss) — a gap, not a zero. */
  value: number | null;
  /**
   * When the point was recorded, ISO-8601 UTC.
   *
   * `/metrics` has always returned it; it was simply undeclared until the
   * plugin contract started publishing this type (#132), and an undeclared
   * field reaching plugin authors through a typed facade is how it becomes
   * load-bearing by accident. Optional because the live `metric` event shares
   * this type and carries only what a chart plots against `step`.
   */
  ts?: string;
}

export interface RunMetrics {
  run_id: string;
  /** Every series name in the run, so a legend needs no scan of the points. */
  names: string[];
  metrics: RunMetricPoint[];
}

/** Recorded scalar series, ordered `(name, step)` — chart order. */
export async function getRunMetrics(
  runId: string,
  name?: string,
  signal?: AbortSignal,
): Promise<RunMetrics> {
  const query = name ? `?name=${encodeURIComponent(name)}` : '';
  const url = `${BASE_URL}/runs/${encodeURIComponent(runId)}/metrics${query}`;
  const res = signal ? await apiFetch(url, { signal }) : await apiFetch(url);
  if (!res.ok) throw new Error(`Failed to fetch run metrics: ${res.statusText}`);
  return res.json();
}

/** One `exec_run_artifacts` row — a file the run wrote and wants remembered. */
export interface RunArtifact {
  /**
   * The `exec_run_artifacts` row id. A client that learned of an artifact
   * from the event log rather than this endpoint may substitute a prefixed
   * synthetic key, which is why this is not `number`.
   */
  id: number | string;
  /** Open vocabulary: `checkpoint`, `export`, `image`, or a node pack's own. */
  kind: string;
  /**
   * Where the file is on this server. `null` for a file a worker wrote on a
   * shared mount this server does not hold: then only `mount_label` and
   * `relative_path` say where it is, and neither is a path on this machine.
   */
  path: string | null;
  meta: Record<string, unknown> | null;
  created_at: string;
  /**
   * `local` (an absolute path), `mount` (a file on a shared mount),
   * `transfer` (a worker uploaded it to this server, #785) or `s3` (a
   * worker uploaded it to the S3 bucket, #791: `path` is its `s3://` URI).
   * The last two download from
   * `/api/runs/{id}/artifacts/{artifact_id}/download`.
   */
  backend?: string;
  mount_label?: string | null;
  /**
   * The stored path under `mount_label`, for a `mount` row; the key under
   * this server's data root, for a `transfer` row; the object key, for an
   * `s3` row.
   */
  relative_path?: string | null;
  /** The worker whose run wrote the file; `local` is this server. */
  worker_id?: string;
  /** The bucket of an `s3` row (#791); `null` on every other row. */
  bucket?: string | null;
}

/**
 * Files the run recorded, oldest first.
 *
 * Artifacts also ride the event log, but mining that only works for a client
 * that watched the whole run — the panel opens on runs it never saw.
 */
export async function getRunArtifacts(
  runId: string,
  kind?: string,
): Promise<{ run_id: string; artifacts: RunArtifact[] }> {
  const query = kind ? `?kind=${encodeURIComponent(kind)}` : '';
  const res = await fetch(
    `${BASE_URL}/runs/${encodeURIComponent(runId)}/artifacts${query}`,
  );
  if (!res.ok) throw new Error(`Failed to fetch run artifacts: ${res.statusText}`);
  return res.json();
}

/**
 * Download a run's metrics as CSV.
 *
 * Goes through fetch + a blob rather than pointing the browser at the URL:
 * an error then surfaces as a rejected promise the panel can show, instead
 * of a blank tab containing a JSON `detail`.
 */
export async function downloadRunMetricsCsv(runId: string): Promise<void> {
  const res = await fetch(
    `${BASE_URL}/runs/${encodeURIComponent(runId)}/metrics?format=csv`,
  );
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Download failed: ${res.statusText}`);
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `run-${runId}-metrics.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/** Verdict on one in-canvas script, from `POST /api/nodes/script/validate`. */
export interface ScriptValidation {
  ok: boolean;
  error: string | null;
  /** 1-based line the rejection points at, when the server knows it. */
  line: number | null;
  /** Whether a module-level `def run(...)` exists yet. */
  defines_run: boolean;
  /** The server's Tier-0 import allowlist, so the UI never hard-codes it. */
  allowed_modules: string[];
}

/**
 * Check a PythonScript body against the server's Tier-0 policy (core#131).
 *
 * The gate is an AST walk, so it can only live on the server; the editor
 * calls this while the user types so a rejected import is a banner rather
 * than a failed run. A policy REJECTION comes back as `ok: false` with 200 —
 * only a transport failure throws.
 */
export async function validateScript(code: string): Promise<ScriptValidation> {
  const res = await apiFetch(`${BASE_URL}/nodes/script/validate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ code }),
  });
  if (!res.ok) throw new Error(`Script validation failed: ${res.statusText}`);
  return res.json();
}

/**
 * One finding of `POST /api/graph/validate`, beside the `errors` line it
 * repeats as `message`. `code` names the check (null for a check that has no
 * code yet), `node_id` the node it is about -- a canvas id, or a
 * `<block>/<inner>` / `<card>__<inner>` id for a node inside one -- and
 * `params` the values its sentence names. See `utils/validationToasts.ts`.
 */
export interface ValidationIssue {
  message: string;
  code: string | null;
  node_id: string | null;
  params: Record<string, unknown>;
}

/** `issues` is absent from a server older than ValidationIssue. */
export async function validateGraph(
  nodes: any[],
  edges: any[],
  presets: any[] = [],
  subgraphs: any[] = [],
): Promise<{ valid: boolean; errors: string[]; issues?: ValidationIssue[] }> {
  const res = await apiFetch(`${BASE_URL}/graph/validate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    // Subgraph definitions are graph-local (core#137): there is no registry
    // to fall back on, so validation only sees inside a block if we send it.
    body: JSON.stringify({ nodes, edges, presets, subgraphs }),
  });
  if (!res.ok) throw new Error(`Validation failed: ${res.statusText}`);
  return res.json();
}

/**
 * Write a graph to `GRAPHS_DIR` (or, in project mode, to the project's
 * `graphs/`).
 *
 * `name` is the graph's TITLE. `file` is the ADDRESS it is written to, and
 * the two are separate fields because the server used to derive one from the
 * other: `name` was sanitized into the file stem AND stored in the file as
 * its title, and no single string can be both. Sending the stem renamed
 * every graph whose title needed sanitizing ("My Graph" -> "My_Graph") the
 * first time it was saved; sending the title wrote to
 * `sanitize(title)`, which for a file whose stem is not `sanitize(its own
 * title)` is A DIFFERENT FILE -- a tab bound to `Beta.json` holding a graph
 * called "Alpha" overwrote `Alpha.json`, and in project mode deleted it.
 *
 * So `file` is an address on the REQUEST, not a property of the graph: the
 * server never writes it into the saved document, and it is deliberately
 * absent from `GraphSaveData`, which describes what the file contains.
 * Omitting it asks for exactly the old behaviour -- the address is derived
 * from `name` -- which is what an unbound, freshly-named graph wants.
 */
export interface GraphSaveResult {
  message?: string;
  /** Absolute path of the file written, for logs and diagnostics. */
  path?: string;
  /**
   * The stem the server ACTUALLY wrote, after its own sanitization.
   *
   * Callers bind the tab to this rather than re-deriving it, because the two
   * sanitizers do not agree: `sanitizeGraphName` tests `[\p{L}\p{N}]` against
   * Node's ICU tables while the backend's `_sanitize_name` uses CPython's
   * `str.isalnum()`, and the two carry different Unicode versions -- 14,049
   * code points apart, 16 of them in the BMP. The write target is safe either
   * way, since the server re-sanitizes whatever `file` it is handed; the
   * binding is what breaks, ending up on a stem `GET /api/graph/list` will
   * never report, invisible to every exact-match comparison in the app. What
   * that same gap did to the pre-save overwrite check was worse, and is
   * `GraphExistsError` below.
   *
   * Optional because this describes what arrives over the wire: a frontend
   * built from source can meet a backend older than the field, the same gap
   * `SavedGraphSummary.modified` is optional for and the same one
   * `renameGraph`'s caller in the Graphs panel already falls back across.
   */
  file?: string;
  /**
   * What a folder save could not keep: an edge to a node that is not in the
   * graph, or a second edge between the same two ports. One line each.
   */
  dropped?: string[];
  /** The edges among `dropped`, by id (`block` null for the top level). */
  dropped_edges?: { block: string | null; id: string }[];
}

/**
 * The refusal `POST /api/graph/save` answers when the address it derived from
 * the title already holds a DIFFERENT graph and the request asked to be
 * guarded rather than to overwrite -- `overwrite: false`, which every first
 * attempt from this build sends (#455).
 *
 * A class of its own because the caller has to tell it from a failure: an
 * ordinary error is a toast, this one is a QUESTION -- "replace <name>?" --
 * and the answer to yes is the same request again with `overwrite: true`. The
 * client cannot ask this question itself; deriving the stem locally is what
 * #455 is, since `sanitizeGraphName` and the backend's `_sanitize_name` read
 * two different Unicode versions and disagree on 14,049 code points.
 *
 * `name` deliberately shadows `Error.name`, unlike every other error in this
 * file: it is the TITLE of the graph about to be overwritten, the only form of
 * that graph the user has ever seen and the only thing worth putting in a
 * dialog. Nothing is lost by it -- this class is identified by `instanceof`,
 * never by its `name`, and the message below carries the stem for a log.
 */
/** A write refused because another window switched the server's project. */
export class ProjectChangedError extends Error {
  constructor(message: string) {
    super(message);
    Object.setPrototypeOf(this, ProjectChangedError.prototype);
    this.name = 'ProjectChangedError';
  }
}

export class GraphExistsError extends Error {
  constructor(
    /**
     * The stem the SERVER resolved the title to, in the server's spelling.
     * The retry sends this back as `file`, so the write lands on exactly the
     * file the dialog named rather than on a stem re-derived here.
     */
    public readonly file: string,
    /** The title stored inside that file. */
    name: string,
  ) {
    super(`Graph exists: ${file}`);
    // `extends Error` loses this class's prototype under a downlevel target,
    // and `instanceof` is the whole of how the save path tells a question
    // apart from a failure. Cheap insurance against the build target moving.
    Object.setPrototypeOf(this, GraphExistsError.prototype);
    this.name = name;
  }
}

/**
 * `overwrite` has three states on the wire, and a caller that wants the
 * guard has to send all three of them at the right moments:
 *
 * - `false` — "I know this can come back 409 and I have a user to ask." Every
 *   first attempt from this build says this, including the addressed ones.
 * - `true` — the answer to a {@link GraphExistsError} the user accepted.
 * - ABSENT — "I have never heard of the guard", which the server answers by
 *   writing, exactly as `/save` behaved before the field existed. That is
 *   what keeps a dist older than 2.8.1 saving against a newer backend: `file`
 *   did not exist there either, so its every Ctrl+S names no address and
 *   would otherwise be refused with a 409 it has no code to answer. Nothing
 *   in this build may leave the field off for that reason.
 *
 * The server only ever guards a request that names NO `file`, because one
 * carrying its own address is asserting where it wants to go.
 */
export async function saveGraph(
  data: GraphSaveData & { file?: string; overwrite?: boolean },
): Promise<GraphSaveResult> {
  const res = await apiFetch(`${BASE_URL}/graph/save`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
  if (!res.ok) {
    // The taken-name refusal (#455) is the only 409 this route raises today,
    // but every step of reading it stays defensive: a 409 raised elsewhere in
    // the stack carries a plain-string `detail`, and a proxy or a dead server
    // answers with no JSON at all. Neither may surface as a SyntaxError
    // thrown over the top of the real failure.
    const body: unknown = await res.json().catch(() => null);
    if (res.status === 409) {
      const detail = (body as { detail?: unknown } | null)?.detail;
      // Another window switched the server to a different project: this
      // window's save would land in it, and was refused.
      if (
        typeof detail === 'object' && detail !== null
        && (detail as { code?: unknown }).code === 'project_changed'
      ) {
        const message = (detail as { message?: unknown }).message;
        throw new ProjectChangedError(typeof message === 'string' ? message : 'project changed');
      }
      if (
        typeof detail === 'object' &&
        detail !== null &&
        (detail as { error?: unknown }).error === 'graph_exists'
      ) {
        const taken = detail as { file?: unknown; name?: unknown };
        // Only when the stem is actually there. A retry addressed to `""`
        // reads on the route as "no address given", which is precisely the
        // silent overwrite this refusal exists to stop -- so a body without
        // one is reported as an ordinary failure instead of acted on.
        if (typeof taken.file === 'string' && taken.file) {
          throw new GraphExistsError(
            taken.file,
            // The server falls back to the stem for a file it cannot read a
            // title out of; so does this, rather than putting "undefined" in
            // front of the user.
            typeof taken.name === 'string' && taken.name ? taken.name : taken.file,
          );
        }
      }
    }
    // A coded refusal (an empty, too long or reserved name; a graph a newer
    // CodefyUI saved) says why; every other failure reads as it did.
    throw new Error(serverMessageText(body) ?? `Save failed: ${res.statusText}`);
  }
  return res.json();
}

export async function loadGraph(name: string) {
  const res = await fetch(`${BASE_URL}/graph/load/${encodeURIComponent(name)}`);
  if (!res.ok) throw new Error(`Load failed: ${res.statusText}`);
  return res.json();
}

/**
 * One row of `GET /api/graph/list` — a graph saved server-side under
 * `GRAPHS_DIR`.
 *
 * `name` is what the file calls itself; `file` is the base name every other
 * route addresses it by (`/graph/load/{file}`, `/graph/{file}`), and the two
 * diverge as soon as a graph's title stops matching the file it was first
 * saved as.
 */
export interface SavedGraphSummary {
  name: string;
  file: string;
  /**
   * Last write, epoch SECONDS — `st_mtime`, not the milliseconds `Date` takes,
   * so multiply before constructing one.
   *
   * Optional because this describes what arrives over the wire: a frontend
   * built from source can meet a backend older than the Graphs panel, which
   * omits the key entirely. A list with nothing to sort by is a degraded
   * order, not a crash.
   */
  modified?: number;
  /**
   * Stored by a newer CodefyUI in a layout this one cannot read: listed so
   * it is not invisible, but it cannot be opened, renamed or saved over.
   */
  newer?: boolean;
  /**
   * Why this graph cannot be opened: it cannot be read (bad JSON, a link out
   * of the project, a file over the size limit) or exists in two forms.
   * Listed rather than left out, so it does not seem to have vanished.
   */
  error?: string;
}

export async function listGraphs(): Promise<SavedGraphSummary[]> {
  const res = await fetch(`${BASE_URL}/graph/list`);
  if (!res.ok) throw new Error(`List failed: ${res.statusText}`);
  return res.json();
}

/**
 * Delete a saved graph by its `file` base name.
 *
 * Through `apiFetch` rather than bare `fetch` for the reason `saveGraph` is:
 * this mutates, and the auth_guard middleware refuses a DELETE under `/api`
 * that does not echo the session token.
 *
 * The server's `detail` wins over the status text because the failures worth
 * reading here already say what they are — a 404 for a graph another tab
 * deleted first, a 409 naming both halves of a canonical/legacy collision.
 * "Delete failed: Conflict" would throw that away.
 */
export async function deleteGraph(name: string) {
  const res = await apiFetch(`${BASE_URL}/graph/${encodeURIComponent(name)}`, {
    method: 'DELETE',
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(serverMessageText(body) ?? body.detail ?? `Delete failed: ${res.statusText}`);
  }
  return res.json();
}

/**
 * Rename a saved graph. `from` is the `file` base name; `to` is the new
 * display name, which the server writes into the file as its `name` and
 * sanitizes into the `file` it returns — so the caller must take the new base
 * name from the response rather than assume it is `to`.
 *
 * Detail-first for the same reason as `deleteGraph`, and more so: a 409
 * collision and the refusal of the reserved `.graph` / `.layout` suffixes are
 * only actionable as the server's own text.
 */
export async function renameGraph(from: string, to: string) {
  const res = await apiFetch(`${BASE_URL}/graph/rename`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ from, to }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(serverMessageText(body) ?? body.detail ?? `Rename failed: ${res.statusText}`);
  }
  return res.json();
}

/**
 * Advice the export route sends beside the script (#557); the script is the
 * same with or without it. `absolute_path`: a file param whose absolute path
 * ties the script to this computer. `ddp_strategy` (#792): a TrainingLoop
 * with strategy=ddp, which the script trains in one process (`param` is
 * `strategy`, `value` is `ddp`). A client skips any code it does not know.
 */
export interface ExportWarning {
  code: string;
  /** The node as the script names it: `blk/csv` for one inside a block. */
  node_id: string;
  /** What the canvas calls the node: its rename, else its type. */
  label: string;
  param: string;
  value: string;
  /** The presets and blocks the node sits in, outermost first. */
  containers: { node_id: string; label: string }[];
}

export interface ExportResult {
  script: string;
  /** Absent from a server older than #557. */
  warnings?: ExportWarning[];
}

export async function exportGraph(
  nodes: any[],
  edges: any[],
  name?: string,
  presets?: PresetDefinition[],
  // core#136: the canvas's reproducibility settings travel with the export
  // and become the exported script's --seed / --deterministic defaults.
  // Without them an exported augmenting graph drew fresh entropy on every
  // invocation, while the docs promised the same crops every time.
  run?: { seed?: number | null; deterministic?: boolean },
  // core#137: subgraph definitions are graph-local -- the instance node only
  // carries `subgraph:<id>`, and there is no server-side registry to look the
  // id up in. Omit these and `prepare_executable_graph` rejects the whole
  // export with `Unknown subgraph: <id>`, so every graph containing a
  // collapsed block was un-exportable from the UI.
  subgraphs?: any[],
  // The graph's `settings` block, when it assigns a device or a seed:
  // the exported script bakes the device in as the `--device` default, and
  // the seed as the `--seed` default when `run` carries none. Absent for a
  // graph with neither, so its request body stays as it was.
  settings?: GraphSettings,
) {
  const body: {
    nodes: any[];
    edges: any[];
    name?: string;
    presets?: PresetDefinition[];
    seed?: number | null;
    deterministic?: boolean;
    subgraphs?: any[];
    settings?: GraphSettings;
  } = { nodes, edges };
  if (name) body.name = name;
  if (presets && presets.length > 0) body.presets = presets;
  // Same only-when-present rule as `presets`: the backend defaults the field
  // to `[]`, so a graph with no blocks keeps posting the body it always did.
  if (subgraphs && subgraphs.length > 0) body.subgraphs = subgraphs;
  if (run?.seed !== undefined && run.seed !== null) body.seed = run.seed;
  if (run?.deterministic) body.deterministic = true;
  if (settings) body.settings = settings;
  const res = await apiFetch(`${BASE_URL}/graph/export`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const errorBody = await res.json();
      if (typeof errorBody.detail === 'string') detail = errorBody.detail;
      else if (Array.isArray(errorBody.detail)) detail = errorBody.detail.join('; ');
    } catch {
      // Preserve the HTTP status text when the response is not JSON.
    }
    throw new Error(`Export failed: ${detail}`);
  }
  return res.json() as Promise<ExportResult>;
}

/** A2: clear persisted layer weights kept by the backend NodeStateStore.
 * Pass `node_ids` to scope the reset to specific nodes, omit to reset
 * the entire graph. Returns `{ graph_id, scope, evicted }`.
 */
export async function resetWeights(graphId: string, nodeIds?: string[]) {
  const res = await apiFetch(`${BASE_URL}/execution/state/reset`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      graph_id: graphId,
      ...(nodeIds && nodeIds.length > 0 ? { node_ids: nodeIds } : {}),
    }),
  });
  if (!res.ok) throw new Error(`Reset weights failed: ${res.statusText}`);
  return res.json() as Promise<{ graph_id: string; scope: string; evicted: number }>;
}

/**
 * Save the canvas as a reusable preset (Export as Subgraph).
 *
 * Refuses through `apiError`, so the CODED refusals reach the caller whole
 * (#476). `POST /presets/create` answers an unstorable name with `{detail:
 * {code, ...fields}}` and deliberately no `message` -- the sentence belongs to
 * whoever is talking to the user, in their language -- and the old
 * `throw new Error(body.detail ?? ...)` stringified that dict: the toolbar
 * toasted `Export failed: [object Object]` at a user whose only mistake was a
 * slash in a name. `errorDetail(err)` now reads the code and the field beside
 * it (`character`, `reserved`, `filename`), and `Toolbar.tsx` writes the
 * sentence from them.
 *
 * The prose refusals this route also answers with (a subgraph instance, the
 * engine's sentence about a card or a muted node) come back unchanged, as
 * `err.message`.
 *
 * `presets` are the graph's own definitions: a card on the canvas is copied
 * into the preset from the one the graph has for it (#618).
 */
export async function createPreset(data: {
  name: string;
  description?: string;
  category?: string;
  tags?: string[];
  nodes: any[];
  edges: any[];
  presets?: PresetDefinition[];
}): Promise<PresetDefinition> {
  const res = await apiFetch(`${BASE_URL}/presets/create`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
  // No "Export failed:" prefix here any more: the toolbar's own
  // `toolbar.export.fail` already says that, and prefixing twice read
  // "Export failed: Export failed: Internal Server Error".
  if (!res.ok) throw await apiError(res);
  return res.json();
}

// ── Examples ──

export interface ExampleSummary {
  name: string;
  description: string;
  category: string;
  path: string;
  node_count: number;
  edge_count: number;
  /**
   * Where the example ships from: `builtin`, or `plugin:<id>` for one a
   * plugin pack contributed. The gallery (core#128) shows it so an example
   * can be traced back to the pack that has to stay installed for it to work.
   *
   * Optional because this type describes what arrives over the wire, not a
   * guarantee: a frontend built from source can meet an older prebuilt
   * backend. Every consumer already treats a missing value as "built-in".
   */
  source?: string;
  /**
   * Where the example sits in the gallery, from the optional `gallery` block
   * in its `graph.json`. `main_tag` is the category it is filed under (the
   * server decides `plugin` for a pack example and `other` for a built-in
   * that declares nothing), `tags` lists the main tag first and then the
   * free tags, `family` sub-groups the architectures, and `order` sorts
   * inside a main tag. Optional because an older backend does not send
   * `main_tag`/`tags`; `utils/exampleSections` falls back to `section` then.
   */
  main_tag?: string | null;
  tags?: string[] | null;
  /** Deprecated: equal to `main_tag` on a current server. */
  section?: string | null;
  family?: string | null;
  order?: number | null;
}

/** One main tag as `GET /api/examples/tags` lists it, in gallery order. */
export interface ExampleMainTagCount {
  id: string;
  /** 1-based rank: the gallery order, most practical first. */
  order: number;
  count: number;
}

export interface ExampleTagCount {
  id: string;
  count: number;
}

/** `GET /api/examples/tags`: the main tags that have examples, in gallery
 * order, and every free tag with how many examples carry it. */
export interface ExampleTagsResponse {
  main_tags: ExampleMainTagCount[];
  tags: ExampleTagCount[];
}

export async function listExampleTags(): Promise<ExampleTagsResponse> {
  const res = await fetch(`${BASE_URL}/examples/tags`);
  if (!res.ok) throw new Error(`Failed to list example tags: ${res.statusText}`);
  return res.json();
}

export async function listExamples(): Promise<ExampleSummary[]> {
  const res = await fetch(`${BASE_URL}/examples/list`);
  if (!res.ok) throw new Error(`Failed to list examples: ${res.statusText}`);
  return res.json();
}

export async function loadExample(path: string) {
  const res = await fetch(`${BASE_URL}/examples/load?path=${encodeURIComponent(path)}`);
  if (!res.ok) {
    // Keep the body: a coded refusal (example not found, unreadable, plugin
    // not installed) is worded by the caller in the UI language.
    const raw = await res.json().catch(() => null);
    const body = raw !== null && typeof raw === 'object' && !Array.isArray(raw)
      ? raw as Record<string, unknown>
      : null;
    throw new ApiError(res.status, `Failed to load example: ${res.statusText}`, body);
  }
  return res.json();
}

// ── Learning Paths ──

/** One string in both UI languages, as `examples/learning_paths.json` stores it. */
export interface LearnText {
  en: string;
  'zh-TW': string;
}

export interface LearnCheck {
  q: LearnText;
  a: LearnText;
}

/** One lesson: an existing example plus what to learn and try in it. */
export interface Lesson {
  id: string;
  /** The example's path, exactly as `GET /api/examples/list` names it. */
  example: string;
  title: LearnText;
  objectives: LearnText[];
  try: LearnText[];
  check: LearnCheck[];
  /** `download`, `gpu` or `plugin:<id>`; empty for built-in nodes and bundled data. */
  requires: string[];
}

export interface LearningPath {
  id: string;
  level: 'beginner' | 'intermediate' | 'advanced';
  title: LearnText;
  summary: LearnText;
  lessons: Lesson[];
}

/** `GET /api/examples/learning-paths`: `[]` when the file is missing or invalid. */
export async function listLearningPaths(): Promise<LearningPath[]> {
  const res = await fetch(`${BASE_URL}/examples/learning-paths`);
  if (!res.ok) throw new Error(`Failed to list learning paths: ${res.statusText}`);
  return res.json();
}

// ── Plugins ──

/** One installed plugin pack, as listed by `GET /api/plugins`.
 *
 * The endpoint returns disabled packs too (with `enabled: false` and an empty
 * `nodes` list, since a disabled pack is not in the registry), so the sidebar
 * can show them greyed out instead of pretending they are not installed. Only
 * the fields the UI renders are typed here; the endpoint returns more.
 */
export interface PluginSummary {
  id: string;
  name: string;
  version: string;
  description: string;
  enabled: boolean;
  nodes: string[];
  source_kind?: string;
}

export async function listPlugins(): Promise<PluginSummary[]> {
  const res = await fetch(`${BASE_URL}/plugins`);
  if (!res.ok) throw new Error(`Failed to list plugins: ${res.statusText}`);
  return res.json();
}

export async function reloadNodes() {
  const res = await apiFetch(`${BASE_URL}/nodes/reload`, { method: 'POST' });
  if (!res.ok) throw new Error(`Reload failed: ${res.statusText}`);
  return res.json();
}


// LLM / Codex auth

export type CodexAuthStatus =
  | { status: 'logged_out' }
  | { status: 'pending' }
  | { status: 'logged_in'; email?: string };

export async function fetchCodexStatus(): Promise<CodexAuthStatus> {
  const res = await fetch(`${BASE_URL}/llm/codex/status`);
  if (!res.ok) throw new Error(`Codex status failed: ${res.statusText}`);
  return res.json();
}

export async function startCodexLogin(): Promise<{ auth_url: string }> {
  const res = await apiFetch(`${BASE_URL}/llm/codex/login`, { method: 'POST' });
  if (!res.ok) throw new Error(`Codex login failed: ${res.statusText}`);
  return res.json();
}

export async function logoutCodex(): Promise<{ status: 'logged_out' }> {
  const res = await apiFetch(`${BASE_URL}/llm/codex/logout`, { method: 'POST' });
  if (!res.ok) throw new Error(`Codex logout failed: ${res.statusText}`);
  return res.json();
}
// ── Custom Node Manager ──

export interface CustomNodeInfo {
  filename: string;
  enabled: boolean;
  nodes: string[];
}

export async function listCustomNodes(): Promise<CustomNodeInfo[]> {
  const res = await fetch(`${BASE_URL}/custom-nodes`);
  if (!res.ok) throw new Error(`Failed to list custom nodes: ${res.statusText}`);
  return res.json();
}

export async function toggleCustomNode(filename: string) {
  const res = await apiFetch(`${BASE_URL}/custom-nodes/toggle`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ filename }),
  });
  if (!res.ok) throw new Error(`Toggle failed: ${res.statusText}`);
  return res.json();
}

export async function uploadCustomNode(file: File) {
  const form = new FormData();
  form.append('file', file);
  const res = await apiFetch(`${BASE_URL}/custom-nodes/upload`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    // #520: the detail says why the upload was refused (a name Windows
    // cannot store, the Tier-0 gate's message), as the other uploads show.
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Upload failed: ${res.statusText}`);
  }
  return res.json();
}

export async function deleteCustomNode(filename: string) {
  const res = await apiFetch(`${BASE_URL}/custom-nodes/${encodeURIComponent(filename)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(`Delete failed: ${res.statusText}`);
  return res.json();
}

// ── Model Files ──

export interface ModelFileInfo {
  filename: string;
  size: number;
}

export async function listModelFiles(): Promise<ModelFileInfo[]> {
  const res = await fetch(`${BASE_URL}/models`);
  if (!res.ok) throw new Error(`Failed to list model files: ${res.statusText}`);
  return res.json();
}

export async function uploadModelFile(file: File): Promise<ModelFileInfo> {
  const form = new FormData();
  form.append('file', file);
  const res = await apiFetch(`${BASE_URL}/models/upload`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Upload failed: ${res.statusText}`);
  }
  return res.json();
}

export async function deleteModelFile(filename: string) {
  const res = await apiFetch(`${BASE_URL}/models/${encodeURIComponent(filename)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(`Delete failed: ${res.statusText}`);
  return res.json();
}

export async function downloadModelFile(filename: string) {
  // Preserve slashes for nested paths (e.g. runs/exp1/model.pt)
  const urlPath = filename.split('/').map(encodeURIComponent).join('/');
  const res = await fetch(`${BASE_URL}/models/download/${urlPath}`);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Download failed: ${res.statusText}`);
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  // Only the basename — the browser shouldn't recreate sub-directories locally
  // .pop() on a split result is always a string (possibly ''), never undefined
  /* v8 ignore start */
  a.download = filename.split('/').pop() ?? filename;
  /* v8 ignore stop */
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// ── Image Files ──

export interface ImageFileInfo {
  filename: string;
  size: number;
}

// ── Data files (CSV / TSV / TXT / JSON) — backs the `data_file` param type ──
export interface DataFileInfo {
  filename: string;
  size: number;
}

export async function listDataFiles(): Promise<DataFileInfo[]> {
  const res = await fetch(`${BASE_URL}/files`);
  if (!res.ok) throw new Error(`Failed to list data files: ${res.statusText}`);
  return res.json();
}

export async function uploadDataFile(file: File): Promise<DataFileInfo> {
  const form = new FormData();
  form.append('file', file);
  const res = await apiFetch(`${BASE_URL}/files/upload`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Upload failed: ${res.statusText}`);
  }
  return res.json();
}

export async function deleteDataFile(filename: string) {
  const res = await apiFetch(`${BASE_URL}/files/${encodeURIComponent(filename)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(`Delete failed: ${res.statusText}`);
  return res.json();
}

export async function downloadDataFile(filename: string) {
  const urlPath = filename.split('/').map(encodeURIComponent).join('/');
  const res = await fetch(`${BASE_URL}/files/download/${urlPath}`);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Download failed: ${res.statusText}`);
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename.split('/').pop() as string;
  a.click();
  URL.revokeObjectURL(url);
}

export async function listImageFiles(): Promise<ImageFileInfo[]> {
  const res = await fetch(`${BASE_URL}/images`);
  if (!res.ok) throw new Error(`Failed to list image files: ${res.statusText}`);
  return res.json();
}

export async function uploadImageFile(file: File): Promise<ImageFileInfo> {
  const form = new FormData();
  form.append('file', file);
  const res = await apiFetch(`${BASE_URL}/images/upload`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Upload failed: ${res.statusText}`);
  }
  return res.json();
}

export async function deleteImageFile(filename: string) {
  const res = await apiFetch(`${BASE_URL}/images/${encodeURIComponent(filename)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(`Delete failed: ${res.statusText}`);
  return res.json();
}

export async function downloadImageFile(filename: string) {
  const urlPath = filename.split('/').map(encodeURIComponent).join('/');
  const res = await fetch(`${BASE_URL}/images/download/${urlPath}`);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Download failed: ${res.statusText}`);
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  // .pop() on a split result is always a string (possibly ''), never undefined
  /* v8 ignore start */
  a.download = filename.split('/').pop() ?? filename;
  /* v8 ignore stop */
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// ── Shared: refused requests, and jobs to follow ─────────────────────────

/**
 * An `/api` call the server refused, with the status AND the parsed body kept.
 *
 * The Package Center and the Plugin Center both answer with a status-coded
 * error vocabulary -- 403 remote, 404 gone, 409 busy, 507 out of disk -- and
 * each status carries extra keys the panel shows. `body` is the parsed JSON,
 * so none of that has to be recovered from the message -- but the two centers
 * put those keys in different places, and reading the wrong one gets
 * `undefined` rather than an error: a pack route answers a FLAT body
 * (`{detail: "...", command, blocked_by}`), a plugin route nests everything
 * under `detail` (`{detail: {code, missing_capabilities}}`), which is what
 * `errorDetail()` below reads.
 */
export class ApiError extends Error {
  /**
   * The parsed error body, or null when it was not JSON.
   *
   * Assignable rather than `readonly`: a caller (a test building a refusal to
   * hand a store, say) constructs the error first and attaches the body it
   * should carry second.
   */
  body: Record<string, unknown> | null;

  constructor(
    public readonly status: number,
    message: string,
    body: Record<string, unknown> | null = null,
  ) {
    super(message);
    // Spelled out rather than taken from `new.target.name`, which is the
    // MINIFIED identifier in a built bundle: what the console shows a user
    // reporting a bug has to be the name in this file, not `e2`. A subclass
    // restates its own (see `PackApiError`).
    this.name = 'ApiError';
    this.body = body;
  }
}

/**
 * Read a refused response once, for every error factory below.
 *
 * The two bodies the backend sends are `{detail: "text"}` and `{detail:
 * {code, ...}}`. `code` is what a panel switches on, so a coded detail with
 * no `message` still yields something worth showing rather than a bare
 * "Conflict".
 */
async function readApiError(
  res: Response,
): Promise<{ message: string; body: Record<string, unknown> | null }> {
  const raw = await res.json().catch(() => null);
  const body =
    raw !== null && typeof raw === 'object' ? (raw as Record<string, unknown>) : null;
  const detail = body?.detail;
  if (typeof detail === 'string') return { message: detail, body };
  if (detail !== null && typeof detail === 'object') {
    const coded = detail as Record<string, unknown>;
    const message = coded.message ?? coded.code;
    if (typeof message === 'string') return { message, body };
  }
  return { message: res.statusText, body };
}

/** Build the error for a refused request, body and all. */
export async function apiError(res: Response): Promise<ApiError> {
  const { message, body } = await readApiError(res);
  return new ApiError(res.status, message, body);
}

/**
 * The coded object out of a refusal: the keys a plugin route puts under
 * `detail`, or null when there are none.
 *
 * Here rather than in each store because the nesting is the trap. `detail` is
 * a plain object only for a coded refusal -- `{detail: {code:
 * consent_required, missing_capabilities: [...]}}` -- and is the whole message
 * for a plain one (`{detail: "Not Found"}`), so a caller that reached for
 * `err.body?.missing_capabilities` the way the pack routes allow would read
 * one level too high and get `undefined` with no error to say why.
 */
export function errorDetail(err: unknown): Record<string, unknown> | null {
  if (!(err instanceof ApiError) || err.body === null) return null;
  const detail = err.body.detail;
  if (detail === null || typeof detail !== 'object' || Array.isArray(detail)) {
    return null;
  }
  return detail as Record<string, unknown>;
}

/**
 * Where a background job -- a pack install, a plugin install or update -- has
 * got to. `needs_restart` is a job that finished everything it could do from
 * inside the running server.
 */
export type JobStatus =
  | 'running'
  | 'done'
  | 'failed'
  | 'cancelled'
  | 'needs_restart';

/**
 * One line of a job's log.
 *
 * Deliberately open rather than a union: the payload keys differ per `type`
 * (`log{line}`, `progress{item, bytes_done, ...}`, `job_done{sha, nodes}`),
 * and a closed union would have to be edited every time the backend grows a
 * step. Consumers narrow on `type`.
 */
export interface JobEvent {
  type: string;
  /** 1-based and monotonic. Resume from the PAGE's cursor, not from this. */
  cursor?: number;
  ts?: string;
  [k: string]: unknown;
}

/** One page of a job's events, oldest first. */
export interface JobEventsPage {
  job_id: string;
  status: JobStatus;
  events: JobEvent[];
  /** Where to resume; never moves backwards on an empty page. */
  cursor: number;
  /**
   * Events the server's bounded buffer dropped before THIS reader asked:
   * `null` (or absent, from an older backend) unless the cursor sent was
   * behind the oldest event still kept. Measured against that cursor, so a
   * follower that kept up never sees one.
   */
  gap?: JobEventsGap | null;
}

/** What a reader that fell behind the job's event buffer missed. */
export interface JobEventsGap {
  /** The oldest cursor still kept: the page starts here. */
  first_cursor: number;
  /** How many events lay between the cursor sent and `first_cursor`. */
  dropped: number;
}

/**
 * Where a job-events poll goes. One builder for both centers: the two routes
 * differ by a single path segment and their query does not differ at all, so
 * a second copy could only ever drift -- an omitted `limit` on one side, an
 * unencoded id on the other.
 */
function jobEventsUrl(
  base: string,
  jobId: string,
  opts: { cursor?: number; wait?: number; limit?: number },
): string {
  const params = new URLSearchParams();
  if (opts.cursor !== undefined) params.set('cursor', String(opts.cursor));
  if (opts.wait !== undefined) params.set('wait', String(opts.wait));
  if (opts.limit !== undefined) params.set('limit', String(opts.limit));
  const query = params.toString();
  return `${base}/jobs/${encodeURIComponent(jobId)}/events${query ? `?${query}` : ''}`;
}

// ── Optional packs / Package Center ──────────────────────────────────────

/**
 * How a pack installs. `live` finishes inside the running server; `restart`
 * is a wheel swap (the GPU PyTorch pack) that no process can do to the
 * interpreter it is running on, so the server hands back a command instead.
 */
export type PackInstallMode = 'live' | 'restart';

export type PackStatus =
  | 'not_installed'
  | 'partial'
  | 'installed'
  | 'installing'
  | 'needs_restart';

export type PackItemStatus = 'missing' | 'present' | 'downloading';

/**
 * The pack panel's name for `JobStatus`. One alias rather than a second copy
 * of the union, so the two centers cannot drift apart.
 */
export type PackJobStatus = JobStatus;

/**
 * How the server was launched (`CODEFYUI_MANAGED`). `unknown` is a bare
 * `uvicorn app.main:app`: nothing supervises it, so nothing can restart it
 * for the user.
 */
export type LaunchMode = 'start' | 'dev' | 'unknown';

/** One downloadable file inside a pack -- a Hugging Face repo or a plain URL. */
export interface PackItem {
  id: string;
  kind: 'hf' | 'asset';
  /**
   * Both keys are always present with one of them null: the backend
   * deliberately serialises ONE item shape rather than one per `kind`.
   */
  repo_id: string | null;
  url: string | null;
  size_bytes: number;
  license: string | null;
  status: PackItemStatus;
}

export interface PackSummary {
  id: string;
  title: string;
  description: string;
  install_mode: PackInstallMode;
  status: PackStatus;
  pip_ready: boolean;
  usable: boolean;
  depends_on: string[];
  /** Packs that must be installed first. Non-empty means an install is
   *  refused with a 400 naming exactly these. */
  blocked_by: string[];
  pip: { spec: string }[];
  items: PackItem[];
  /** Bytes still to FETCH -- an already-downloaded item contributes nothing,
   *  which makes this 0 for an installed pack without a special case. */
  size_bytes_total: number;
  install_command: string | null;
}

/** What this machine can offer for the GPU PyTorch pack. */
export interface PackGpuInfo {
  detected_label: string | null;
  recommended_variant: string | null;
  /** null when the installed wheel cannot be told, which is not "none". */
  installed_variant: string | null;
  variants: string[];
  install_command: string | null;
}

/** The install running right now. A FINISHED job keeps its events but is not
 *  reported here. */
export interface PackJobRef {
  job_id: string;
  pack_id: string;
}

export interface PackCatalog {
  packs: PackSummary[];
  active_job: PackJobRef | null;
  /**
   * What the last restart-mode job left behind, so the panel can report an
   * install that finished while it was not running. Left as an open map: it
   * is a record this client only echoes, and the backend already treats a
   * corrupt one as no record at all.
   */
  last_restart_job: Record<string, unknown> | null;
  remote_install_allowed: boolean;
  launch_mode: LaunchMode;
  /**
   * Whether the server can install a restart-mode pack and relaunch itself.
   *
   * Narrower than `launch_mode === 'start'`, and the only thing worth asking:
   * the server also wants its launcher still on disk and its kill switch off
   * before it will promise to come back. So this is what the panel gates the
   * "Install and restart" button on — the server is the authority on whether
   * it can restart, not the mode it happens to have been started in.
   */
  restart_available: boolean;
  gpu: PackGpuInfo | null;
}

/**
 * One line of a pack install job's log: a `JobEvent` plus the two keys the
 * restart contract adds.
 */
export interface PackJobEvent extends JobEvent {
  /**
   * `needs_restart` only: which helper finishes the install (`torch`, `pip`).
   *
   * Named here rather than left to the index signature because it is part of
   * the restart contract a reader of this file is trying to find, and `string`
   * rather than a union for the same reason `type` is: a newer backend may
   * grow a kind, and the consumer narrows on the ones it knows.
   */
  kind?: string;
  /**
   * `needs_restart` only, and only on a LIVE install the resolver stopped:
   * the mode that CAN finish it (`restart` today). ABSENT — not null — when
   * the server cannot restart itself, so its presence is the whole check.
   */
  retry_mode?: string;
}

/** A page of pack events -- `JobEventsPage` narrowed to `PackJobEvent`. */
export interface PackJobEventsPage extends JobEventsPage {
  events: PackJobEvent[];
}

/**
 * A `/api/packs` call the server refused.
 *
 * Its own class rather than a bare `ApiError` so that the pack store's
 * `err instanceof PackApiError` keeps meaning "a PACK call refused" now that
 * the Plugin Center throws the same base error.
 *
 * The name is a field rather than a line in a constructor this class does not
 * otherwise need: a field initializer runs after `super()`, so it wins over
 * the base's own assignment.
 */
export class PackApiError extends ApiError {
  override name = 'PackApiError';
}

/** Build the error for a refused pack request, body and all. */
async function packApiError(res: Response): Promise<PackApiError> {
  const { message, body } = await readApiError(res);
  return new PackApiError(res.status, message, body);
}

/**
 * The whole catalog: every pack, what is installed, and what this machine can
 * install. The one route the panel polls.
 *
 * Normalized field by field rather than passed through, because the panel
 * maps over `packs`, `items`, `pip` and `blocked_by` on every repaint: an
 * absent key has to arrive as an empty list, not as a crash mid-render.
 * `remote_install_allowed` defaults to ALLOWED for the same reason the UI
 * never enforces it -- the server refuses a remote install itself, with a 403
 * this then reports, so a missing key must not hide a button that works.
 */
export async function listPacks(): Promise<PackCatalog> {
  const res = await fetch(`${BASE_URL}/packs`);
  if (!res.ok) throw await packApiError(res);
  const data = await res.json();
  const launchMode = data.launch_mode;
  return {
    packs: (data.packs ?? []).map(
      (pack: any): PackSummary => ({
        id: pack.id,
        title: pack.title,
        description: pack.description,
        install_mode: pack.install_mode,
        status: pack.status ?? 'not_installed',
        pip_ready: pack.pip_ready ?? false,
        usable: pack.usable ?? false,
        depends_on: pack.depends_on ?? [],
        blocked_by: pack.blocked_by ?? [],
        pip: pack.pip ?? [],
        items: pack.items ?? [],
        size_bytes_total: pack.size_bytes_total ?? 0,
        install_command: pack.install_command ?? null,
      }),
    ),
    active_job: data.active_job ?? null,
    last_restart_job: data.last_restart_job ?? null,
    remote_install_allowed: data.remote_install_allowed ?? true,
    launch_mode:
      launchMode === 'start' || launchMode === 'dev' ? launchMode : 'unknown',
    // The opposite default to `remote_install_allowed` above, for the same
    // reason: a server too old to answer this cannot restart itself, and a
    // button that promises one would hand the user a 409 instead of a
    // command. Absent — or any non-boolean — is NO.
    restart_available: data.restart_available === true,
    gpu: data.gpu ?? null,
  };
}

/**
 * Start installing a pack. 202 and a `job_id` to follow with
 * `getPackJobEvents`.
 *
 * `items` omitted means the whole pack, minus what is already downloaded.
 * `JSON.stringify` drops undefined values, so a caller spreading a partly
 * filled options object sends only the keys it actually set -- which matters
 * because the backend's request model forbids anything it did not declare.
 */
export async function installPack(
  packId: string,
  body: { items?: string[]; mode?: PackInstallMode; variant?: string } = {},
): Promise<{ job_id: string }> {
  const res = await apiFetch(
    `${BASE_URL}/packs/${encodeURIComponent(packId)}/install`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    },
  );
  if (!res.ok) throw await packApiError(res);
  return res.json();
}

/**
 * Ask the running install to stop. `cancelled` reports whether the request
 * did anything -- false for a job that had already finished, which is a
 * normal answer rather than an error.
 */
export async function cancelPackJob(
  jobId: string,
): Promise<{ job_id: string; cancelled: boolean }> {
  const res = await apiFetch(
    `${BASE_URL}/packs/jobs/${encodeURIComponent(jobId)}/cancel`,
    { method: 'POST' },
  );
  if (!res.ok) throw await packApiError(res);
  return res.json();
}

/**
 * A job's events strictly after `cursor`, oldest first.
 *
 * `wait` turns this into a long poll, exactly like `getRunEvents`: the
 * request parks server-side and returns the moment an event lands, the job
 * ends, or the deadline passes. Pass a `signal` so a closing panel can
 * abandon a parked request instead of holding a connection open.
 */
export async function getPackJobEvents(
  jobId: string,
  opts: { cursor?: number; wait?: number; limit?: number; signal?: AbortSignal } = {},
): Promise<PackJobEventsPage> {
  const res = await fetch(
    jobEventsUrl(`${BASE_URL}/packs`, jobId, opts), { signal: opts.signal },
  );
  if (!res.ok) throw await packApiError(res);
  return res.json();
}

/**
 * Delete one downloaded model. `removed` false means the sentinel was
 * cleared but bytes are still on disk (Windows keeps an open file), which
 * the caller is entitled to report rather than promise the space back.
 *
 * Items only: nothing removes a pack's pip packages, here or anywhere.
 */
export async function removePackItem(
  packId: string,
  itemId: string,
): Promise<{ pack_id: string; item_id: string; removed: boolean }> {
  const res = await apiFetch(
    `${BASE_URL}/packs/${encodeURIComponent(packId)}/items/${encodeURIComponent(itemId)}`,
    { method: 'DELETE' },
  );
  if (!res.ok) throw await packApiError(res);
  return res.json();
}

// ── Plugin Center ────────────────────────────────────────────────────────

/**
 * Where an INSTALLED plugin's files came from. `local` is a folder linked in
 * place (`cdui plugin link`); `local_copy` is a folder or archive that was
 * COPIED in through the install flow; `git_url` is a repository cloned from
 * an HTTPS git host other than GitHub.
 */
export type PluginSourceKind =
  'builtin' | 'github_url' | 'local' | 'local_copy' | 'git_url';

/**
 * Where a catalog entry stands right now. `removed` is a builtin the user
 * uninstalled (tombstoned, so it does not come back on the next reload);
 * `missing_files` is a plugin the registry knows about whose directory is
 * gone.
 */
export type PluginStatus =
  | 'installed'
  | 'disabled'
  | 'available'
  | 'removed'
  | 'installing'
  | 'missing_files';

/**
 * What a catalog entry IS. `builtin` ships with CodefyUI, `github` is
 * installable from a repository, `external` is already on disk and has no
 * source this client could re-fetch.
 */
export type PluginKind = 'builtin' | 'github' | 'external';

/** The two things a plugin job can be doing. */
export type PluginJobKind = 'install' | 'update';

/**
 * The install or update running right now, across the whole server. A
 * FINISHED job keeps its events but is not reported here.
 */
export interface PluginJobRef {
  job_id: string;
  plugin_id: string;
  kind: PluginJobKind;
  status?: JobStatus;
  current_step?: string | null;
}

/** One row of `GET /api/plugins/catalog`: installed, installable, or gone. */
export interface PluginCatalogEntry {
  id: string;
  name: string;
  description: string;
  kind: PluginKind;
  /** Published by the CodefyUI project rather than by a third party. */
  official: boolean;
  status: PluginStatus;
  /** null for an entry that is not installed. */
  source_kind: PluginSourceKind | null;
  /** What a user would type to install this: a name, a repo, or a path. */
  source: string;
  repo: string | null;
  ref: string | null;
  sha: string | null;
  url: string | null;
  homepage: string;
  version: string | null;
  installed_at: string | null;
  enabled: boolean;
  chapters: string[];
  lessons: string[];
  tags: string[];
  /** The node types this plugin registers. Empty while it is disabled. */
  nodes: string[];
  /** How many nodes it registers WHEN enabled -- `nodes.length` is not it. */
  node_count: number;
  capabilities: string[];
  trusted_modules: string[];
  python_deps: Record<string, string>;
  has_frontend: boolean;
  /** The install needs the user to accept capabilities before it can run. */
  consent_required: boolean;
  frontend_entry: string | null;
  /** The job targeting THIS plugin, if any -- narrower than `active_job`. */
  job: { job_id: string; status: JobStatus; current_step: string | null } | null;
}

export interface PluginCatalog {
  entries: PluginCatalogEntry[];
  active_job: PluginJobRef | null;
  remote_install_allowed: boolean;
  /**
   * Bumped every time the node registry reloads. The panel compares it with
   * what it last saw to know that an install actually landed.
   */
  generation: number;
}

/**
 * What `POST /api/plugins/inspect` found at a source, and what installing it
 * would cost -- the whole consent screen in one object.
 */
export interface PluginInspection {
  /** Hand this back to `installPlugin`; the server forgets it after
   *  `expires_at`, which is a 404 `inspection_expired`. */
  inspection_id: string;
  expires_at: string;
  /**
   * An `external` plugin has no source to inspect, so it never appears.
   * `local` is a folder or archive on the server's disk, `git` a repository
   * on another HTTPS git host.
   */
  kind: 'builtin' | 'github' | 'local' | 'git';
  /** The same two values as a job's kind: a fresh install, or an update. */
  mode: PluginJobKind;
  plugin_id: string;
  /** The builtin catalog name this resolved to, when it was one. */
  catalog_id: string | null;
  official: boolean;
  source: string;
  url: string | null;
  ref: string | null;
  sha: string | null;
  name: string;
  version: string;
  description: string;
  homepage: string;
  /** The manifest as read, echoed whole: this client only shows it. */
  manifest: Record<string, unknown>;
  capabilities: string[];
  allowed_modules: string[];
  python_deps: Record<string, string>;
  has_frontend: boolean;
  chapters: string[];
  lessons: string[];
  consent_required: boolean;
  /** What is on disk today, for an update; null for a fresh install. */
  installed: {
    /**
     * null for a builtin: the lockfile records a commit only for what came
     * from a repository, so a card that reads `sha.slice(0, 7)` unguarded
     * crashes on the first installed built-in pack.
     */
    sha: string | null;
    version: string;
    capabilities: string[];
    trusted_modules: string[];
    enabled: boolean;
    /** null for a legacy lockfile entry, which recorded `''`. */
    source_kind: PluginSourceKind | null;
  } | null;
  up_to_date: boolean;
  /** What this version asks for that the installed one did not: the ONLY
   *  thing an update has to ask the user about. */
  capabilities_added: string[];
  allowed_modules_added: string[];
  warnings: string[];
  /** A local source's path on the server; null for every other kind. */
  path: string | null;
  /** Whether a local source is a folder or an archive; null otherwise. */
  source_form: 'folder' | 'archive' | null;
  /** sha256 the install is pinned to (the archive's, or the copied tree's). */
  digest: string | null;
}

/**
 * The body of `POST /api/plugins/install`.
 *
 * `accept_capabilities` echoes back exactly what the user ticked -- the
 * server refuses with `consent_required` if anything is missing rather than
 * trusting a blanket yes.
 */
export interface PluginInstallRequest {
  inspection_id: string;
  accept_capabilities?: string[];
  trust_author?: boolean;
  force?: boolean;
}

export interface PluginUninstallResult {
  id: string;
  /**
   * Typed `boolean` rather than the literal `true` the route always answers
   * with: a client that hand-mirrors a contract should still let its caller
   * check, not be told by the compiler that there is nothing to check.
   */
  removed: boolean;
  /** A builtin's files stay; a marker keeps it from coming back on reload. */
  tombstoned: boolean;
  /** null when the server could not tell -- Windows keeps an open file. */
  files_removed: boolean | null;
  /**
   * Nothing uninstalls a plugin's pip packages. These are the ones it
   * declared that nothing else still needs (#414).
   */
  python_deps_left: string[];
  uninstall_command: string | null;
  /**
   * The command that puts the plugin back, built from where it was installed
   * from: its catalog name, its `owner/repo@ref`, or `cdui plugin link` for a
   * linked folder that is still there. null when no command can (#506).
   */
  reinstall_hint: string | null;
}

/**
 * The three answers `POST /api/plugins/{id}/update` can give, told apart by
 * HTTP status first (202 started a job) and then by the 200 body's `status`.
 */
export type PluginUpdateResult =
  | { kind: 'job'; job_id: string }
  | { kind: 'up_to_date'; sha: string }
  | {
      kind: 'needs_consent';
      inspection: PluginInspection;
      capabilities_added: string[];
      allowed_modules_added: string[];
    };

/**
 * A catalog entry as it ARRIVES: every key optional, and the enum-ish ones
 * widened to `string`, because deciding what an absent or unrecognised value
 * means is exactly what normalising is.
 */
type RawCatalogEntry = Omit<
  Partial<PluginCatalogEntry>,
  'status' | 'kind' | 'source_kind'
> & {
  status?: string;
  kind?: string;
  source_kind?: string | null;
};

type RawCatalog = {
  entries?: RawCatalogEntry[];
  active_job?: PluginJobRef | null;
  remote_install_allowed?: boolean;
  generation?: number;
};

const PLUGIN_STATUSES: readonly string[] = [
  'installed',
  'disabled',
  'available',
  'removed',
  'installing',
  'missing_files',
];
const PLUGIN_KINDS: readonly string[] = ['builtin', 'github', 'external'];
const PLUGIN_SOURCE_KINDS: readonly string[] = [
  'builtin', 'github_url', 'local', 'local_copy', 'git_url',
];

/**
 * One catalog row, field by field.
 *
 * Normalised rather than passed through for the same reason `listPacks` is:
 * the panel maps over `chapters`, `nodes` and `capabilities` on every
 * repaint, so an absent key has to arrive as an empty list rather than as a
 * crash mid-render. A value outside its union becomes the safe member --
 * `available` is a plugin the user can install, `external` is one with no
 * source to re-fetch -- so a newer server's vocabulary degrades instead of
 * rendering as an unhandled case.
 */
function normalizePluginEntry(raw: RawCatalogEntry): PluginCatalogEntry {
  const status: PluginStatus = PLUGIN_STATUSES.includes(raw.status ?? '')
    ? (raw.status as PluginStatus)
    : 'available';
  return {
    id: raw.id ?? '',
    name: raw.name ?? '',
    description: raw.description ?? '',
    kind: PLUGIN_KINDS.includes(raw.kind ?? '')
      ? (raw.kind as PluginKind)
      : 'external',
    official: raw.official ?? false,
    status,
    source_kind: PLUGIN_SOURCE_KINDS.includes(raw.source_kind ?? '')
      ? (raw.source_kind as PluginSourceKind)
      : null,
    source: raw.source ?? '',
    repo: raw.repo ?? null,
    ref: raw.ref ?? null,
    sha: raw.sha ?? null,
    url: raw.url ?? null,
    homepage: raw.homepage ?? '',
    version: raw.version ?? null,
    installed_at: raw.installed_at ?? null,
    // A server that does not say gets the only answer its status supports:
    // `installed` is enabled, and every other status is not.
    enabled: raw.enabled ?? status === 'installed',
    chapters: raw.chapters ?? [],
    lessons: raw.lessons ?? [],
    tags: raw.tags ?? [],
    nodes: raw.nodes ?? [],
    node_count: raw.node_count ?? 0,
    capabilities: raw.capabilities ?? [],
    trusted_modules: raw.trusted_modules ?? [],
    python_deps: raw.python_deps ?? {},
    has_frontend: raw.has_frontend ?? false,
    consent_required: raw.consent_required ?? false,
    frontend_entry: raw.frontend_entry ?? null,
    job: raw.job ?? null,
  };
}

/**
 * Every plugin this server knows about: installed, installable, and gone.
 * The one route the Plugin Center polls.
 *
 * A 404 here is a server too old to have the route at all, which the store
 * reads as "no Plugin Center" rather than as a failure to report.
 * `remote_install_allowed` defaults to ALLOWED for the same reason it does in
 * `listPacks`: the server is what refuses a remote install, with a 403 this
 * then reports, so a missing key must not hide a button that works.
 */
export async function listPluginCatalog(): Promise<PluginCatalog> {
  const res = await fetch(`${BASE_URL}/plugins/catalog`);
  if (!res.ok) throw await apiError(res);
  const data = (await res.json()) as RawCatalog;
  return {
    entries: (data.entries ?? []).map(normalizePluginEntry),
    active_job: data.active_job ?? null,
    remote_install_allowed: data.remote_install_allowed ?? true,
    generation: data.generation ?? 0,
  };
}

/**
 * The `installed` block as it arrives: the lockfile's own dict, which the
 * server passes through unmodified. Every field can be absent, `sha` is null
 * for a builtin, and `source_kind` is `''` in an entry written before that
 * field had a vocabulary.
 */
type RawInstalled = Omit<
  Partial<NonNullable<PluginInspection['installed']>>,
  'source_kind'
> & { source_kind?: string | null };

/** An inspection as it arrives, with the enum-ish fields widened. */
type RawInspection = Omit<
  Partial<PluginInspection>,
  'kind' | 'mode' | 'installed' | 'source_form'
> & {
  kind?: string;
  mode?: string;
  installed?: RawInstalled | null;
  source_form?: string | null;
};

/** The inspection kinds this build can draw; anything else reads as `github`. */
const INSPECTION_KINDS: readonly string[] = ['builtin', 'local', 'git'];

function normalizeInstalled(raw: RawInstalled | null | undefined) {
  if (raw === null || raw === undefined) return null;
  return {
    // '' is not a commit. Folded to null so the review card's "is there a sha
    // to show" question has one answer instead of two.
    sha: raw.sha ? raw.sha : null,
    version: raw.version ?? '',
    capabilities: raw.capabilities ?? [],
    trusted_modules: raw.trusted_modules ?? [],
    // A record with no switch in it predates disabling: it is on.
    enabled: raw.enabled ?? true,
    source_kind: PLUGIN_SOURCE_KINDS.includes(raw.source_kind ?? '')
      ? (raw.source_kind as PluginSourceKind)
      : null,
  };
}

/**
 * One inspection, field by field -- the review card's whole input.
 *
 * Normalised for the reason the catalog rows are: the card maps over
 * `capabilities`, `allowed_modules`, `python_deps` and `chapters` on every
 * repaint, and it slices `installed.sha` down to seven characters. An absent
 * key has to arrive as an empty list and a missing commit as `null`, or a
 * consent screen crashes halfway through rendering the thing it is asking the
 * user to agree to.
 */
function normalizePluginInspection(raw: RawInspection): PluginInspection {
  return {
    inspection_id: raw.inspection_id ?? '',
    expires_at: raw.expires_at ?? '',
    // A source this build cannot name is still one it can install from a
    // repository; `builtin` is the narrower claim, so it has to be said.
    kind: INSPECTION_KINDS.includes(raw.kind ?? '')
      ? (raw.kind as PluginInspection['kind'])
      : 'github',
    // Same narrowing as the store's `jobKind`: anything a newer backend
    // invents reads as a fresh install rather than as an update of nothing.
    mode: raw.mode === 'update' ? 'update' : 'install',
    plugin_id: raw.plugin_id ?? '',
    catalog_id: raw.catalog_id ?? null,
    official: raw.official ?? false,
    source: raw.source ?? '',
    url: raw.url ?? null,
    ref: raw.ref ?? null,
    sha: raw.sha ?? null,
    name: raw.name ?? '',
    version: raw.version ?? '',
    description: raw.description ?? '',
    homepage: raw.homepage ?? '',
    manifest: raw.manifest ?? {},
    capabilities: raw.capabilities ?? [],
    allowed_modules: raw.allowed_modules ?? [],
    python_deps: raw.python_deps ?? {},
    has_frontend: raw.has_frontend ?? false,
    chapters: raw.chapters ?? [],
    lessons: raw.lessons ?? [],
    consent_required: raw.consent_required ?? false,
    installed: normalizeInstalled(raw.installed),
    up_to_date: raw.up_to_date ?? false,
    capabilities_added: raw.capabilities_added ?? [],
    allowed_modules_added: raw.allowed_modules_added ?? [],
    warnings: raw.warnings ?? [],
    path: raw.path ?? null,
    source_form: raw.source_form === 'folder' || raw.source_form === 'archive'
      ? raw.source_form
      : null,
    digest: raw.digest ?? null,
  };
}

/**
 * Resolve a source -- a builtin name, a GitHub URL, a local path -- and
 * report what installing it would mean, WITHOUT installing anything.
 *
 * The `inspection_id` it hands back is what `installPlugin` acts on, so the
 * user consents to exactly the manifest that was read rather than to whatever
 * the source holds by the time the install starts.
 */
export async function inspectPluginSource(source: string): Promise<PluginInspection> {
  const res = await apiFetch(`${BASE_URL}/plugins/inspect`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ source }),
  });
  if (!res.ok) throw await apiError(res);
  return normalizePluginInspection((await res.json()) as RawInspection);
}

/**
 * Start installing an inspected plugin. 202 and a `job_id` to follow with
 * `getPluginJobEvents`.
 *
 * `JSON.stringify` drops undefined values, so a caller spreading a partly
 * filled request sends only the keys it actually set -- which matters because
 * the backend's request model forbids anything it did not declare.
 */
export async function installPlugin(
  body: PluginInstallRequest,
): Promise<{ job_id: string }> {
  const res = await apiFetch(`${BASE_URL}/plugins/install`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw await apiError(res);
  return res.json();
}

/** The 200 and 202 bodies of `/update`, before they are told apart. */
type RawUpdateResponse = {
  job_id?: string;
  status?: string;
  sha?: string;
  inspection?: RawInspection;
  capabilities_added?: string[];
  allowed_modules_added?: string[];
};

/**
 * Update an installed plugin to its source's newest commit.
 *
 * Three answers, so a union rather than a shape the caller has to re-derive:
 * a job started (202), there was nothing to do, or the new version asks for
 * capabilities the user has not accepted and the panel must ask first.
 */
export async function updatePlugin(pluginId: string): Promise<PluginUpdateResult> {
  const res = await apiFetch(
    `${BASE_URL}/plugins/${encodeURIComponent(pluginId)}/update`,
    { method: 'POST' },
  );
  if (!res.ok) throw await apiError(res);
  const data = (await res.json()) as RawUpdateResponse;
  // An answer this client cannot act on. Reported rather than guessed at:
  // every guess ("there was nothing to do", "a job is running", "follow the
  // job with no id") would leave the panel telling the user something that
  // did not happen.
  const unexpected = (detail: string) => new ApiError(
    res.status, `Unexpected update response: ${detail}`, data,
  );

  // 202 is the ONLY status that means a job started; both 200s carry a
  // `status` that says which of the other two answers this is.
  if (res.status === 202) {
    // An empty id is worse than no answer: it would seed a follower on
    // `/api/plugins/jobs//events`, which burns its whole retry budget before
    // ending the install nobody started as `lost`.
    if (!data.job_id) throw unexpected('202 without job_id');
    return { kind: 'job', job_id: data.job_id };
  }
  if (data.status === 'up_to_date') {
    if (!data.sha) throw unexpected('up_to_date without sha');
    return { kind: 'up_to_date', sha: data.sha };
  }
  if (data.status === 'needs_consent' && data.inspection !== undefined) {
    return {
      kind: 'needs_consent',
      // The same review card renders this as renders a fresh install's, so it
      // is normalised the same way rather than trusted because it arrived on
      // a different route.
      inspection: normalizePluginInspection(data.inspection),
      capabilities_added: data.capabilities_added ?? [],
      allowed_modules_added: data.allowed_modules_added ?? [],
    };
  }
  throw unexpected(String(data.status));
}

/**
 * Remove a plugin. A builtin cannot be deleted, only tombstoned so it does
 * not come back on the next reload -- `tombstoned` says which happened.
 *
 * Nothing removes a plugin's pip packages, here or anywhere:
 * `python_deps_left` and `uninstall_command` are what the panel shows instead.
 */
export async function uninstallPlugin(
  pluginId: string,
): Promise<PluginUninstallResult> {
  const res = await apiFetch(`${BASE_URL}/plugins/${encodeURIComponent(pluginId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw await apiError(res);
  return res.json();
}

/**
 * Enable or disable an installed plugin. Two routes rather than a body, which
 * is what the backend has offered since the plugin system shipped.
 */
export async function setPluginEnabled(
  pluginId: string,
  enabled: boolean,
): Promise<{ id: string; enabled: boolean }> {
  const res = await apiFetch(
    `${BASE_URL}/plugins/${encodeURIComponent(pluginId)}/${enabled ? 'enable' : 'disable'}`,
    { method: 'POST' },
  );
  if (!res.ok) throw await apiError(res);
  return res.json();
}

/**
 * A plugin job's events strictly after `cursor`, oldest first.
 *
 * `wait` turns this into a long poll exactly as it does for a pack job: the
 * request parks server-side and returns the moment an event lands, the job
 * ends, or the deadline passes. Pass a `signal` so a closing panel can
 * abandon a parked request instead of holding a connection open.
 */
export async function getPluginJobEvents(
  jobId: string,
  opts: { cursor?: number; wait?: number; limit?: number; signal?: AbortSignal } = {},
): Promise<JobEventsPage> {
  const res = await fetch(
    jobEventsUrl(`${BASE_URL}/plugins`, jobId, opts), { signal: opts.signal },
  );
  if (!res.ok) throw await apiError(res);
  return res.json();
}

/**
 * Ask the running plugin job to stop. `cancelled` reports whether the request
 * did anything -- false for a job that had already finished, which is a
 * normal answer rather than an error.
 */
export async function cancelPluginJob(
  jobId: string,
): Promise<{ job_id: string; cancelled: boolean }> {
  const res = await apiFetch(
    `${BASE_URL}/plugins/jobs/${encodeURIComponent(jobId)}/cancel`,
    { method: 'POST' },
  );
  if (!res.ok) throw await apiError(res);
  return res.json();
}
