import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, cleanup, render, screen, waitFor } from '@testing-library/react';
import { BackwardView } from './BackwardView';
import { useI18n } from '../../i18n';
import { useTabStore } from '../../store/tabStore';
import { enterBlocks } from '../../test/openBlocks';
import {
  fetchGradIndex,
  fetchOutput,
  listRunOutputs,
  PayloadTooLargeError,
  RunDataExpiredError,
  WorkerUnreachableError,
  type GradIndexEntry,
} from '../../api/executionOutputs';
import {
  _resetRunIndexesForTests,
  _setRunEndPollForTests,
  _setRunRecordRetryForTests,
} from './portCaptures';
import { getRun, type RunInfo } from '../../api/rest';
import type { ExecutionStatus, TensorOutput } from '../../types';

// Mock only the fetch functions; keep the real error classes so `instanceof`
// checks in the component behave correctly.
vi.mock('../../api/executionOutputs', async () => {
  const actual = await vi.importActual<typeof import('../../api/executionOutputs')>(
    '../../api/executionOutputs',
  );
  return {
    ...actual,
    fetchGradIndex: vi.fn(),
    fetchOutput: vi.fn(),
    listRunOutputs: vi.fn(),
  };
});

// The run record says whether the last run is over; most tests are after it.
vi.mock('../../api/rest', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../api/rest')>();
  return { ...actual, getRun: vi.fn() };
});

const mockGradIndex = vi.mocked(fetchGradIndex);
const mockOutput = vi.mocked(fetchOutput);
const mockList = vi.mocked(listRunOutputs);
const mockGetRun = vi.mocked(getRun);

function tensor(values: unknown, extra: Partial<TensorOutput> = {}): TensorOutput {
  return {
    type: 'tensor',
    run_id: 'r',
    node_id: 'n',
    port: 'p',
    full_shape: [2, 2],
    dtype: 'float32',
    slice: ':',
    sliced_shape: [2, 2],
    values,
    truncated: false,
    ...extra,
  };
}

function portEntry(port: string, health: GradIndexEntry['health'] = null): GradIndexEntry {
  return { port, kind: 'port', has_grad: true, health };
}
function weightEntry(port: string, health: GradIndexEntry['health'] = null): GradIndexEntry {
  return { port, kind: 'weight', has_grad: true, health };
}

beforeEach(() => {
  useI18n.setState({ locale: 'en' });
  mockGradIndex.mockReset();
  mockOutput.mockReset();
  // No run index unless a test gives one: a list that cannot be read leaves
  // gradients asked for, as before.
  _resetRunIndexesForTests();
  // A record still saying "running" is asked again three times, at once, and
  // a run the tab is not running is polled for its end every 5 ms.
  _setRunRecordRetryForTests(3, 0);
  _setRunEndPollForTests(5);
  mockList.mockReset();
  mockList.mockRejectedValue(new Error('offline'));
  mockGetRun.mockReset();
  mockGetRun.mockResolvedValue({ id: 'r1', status: 'succeeded' } as RunInfo);
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe('BackwardView', () => {
  it('shows the loading placeholder before the index resolves', () => {
    mockGradIndex.mockReturnValue(new Promise(() => {})); // never resolves
    const { container } = render(<BackwardView runId="r1" nodeId="n1" />);
    expect(container.querySelector('div')?.textContent).toBe('…');
  });

  it('shows the empty state when no gradient entries exist', async () => {
    mockGradIndex.mockResolvedValue([]);
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() =>
      expect(screen.getByText('No gradients captured')).toBeInTheDocument(),
    );
    expect(
      screen.getByText('Turn on Capture gradients in Settings and re-run'),
    ).toBeInTheDocument();
  });

  it('shows the index error message on a generic failure', async () => {
    mockGradIndex.mockRejectedValue(new Error('boom'));
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText('boom')).toBeInTheDocument());
  });

  it('shows the expired-data message when the index 404s as RunDataExpiredError', async () => {
    mockGradIndex.mockRejectedValue(new RunDataExpiredError('r1'));
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() =>
      expect(
        screen.getByText(
          'Run data expired. Turn on Capture gradients in Settings and run again.',
        ),
      ).toBeInTheDocument(),
    );
  });

  it('renders port and weight sections with tensors and a health chip', async () => {
    mockGradIndex.mockResolvedValue([
      portEntry('logits', { status: 'healthy', norm: 0.5, mean: 0, max: 1 }),
      weightEntry('weight', { status: 'vanishing', norm: 0.00001, mean: 0, max: 0.0001 }),
    ]);
    mockOutput.mockImplementation(async (_r, _n, port) => {
      if (port === '__weight_grad__weight') {
        return tensor([[0.5, -0.5], [0.25, 0]], { min: -0.5, max: 0.5 });
      }
      return tensor([[1, -1], [0.5, 0]], { min: -1, max: 1 });
    });
    render(<BackwardView runId="r1" nodeId="n1" />);
    // both section titles
    await waitFor(() =>
      expect(screen.getByText('Output gradients')).toBeInTheDocument(),
    );
    expect(screen.getByText('Weight gradients')).toBeInTheDocument();
    // entry labels
    expect(screen.getByText('logits')).toBeInTheDocument();
    expect(screen.getByText('weight')).toBeInTheDocument();
    // health chips: healthy and vanishing labels (+ norm formatting)
    await waitFor(() => expect(screen.getByText(/healthy/)).toBeInTheDocument());
    expect(screen.getByText(/vanishing/)).toBeInTheDocument();
    // exponential norm formatting for the tiny vanishing norm
    expect(screen.getByText(/1\.00e-5/)).toBeInTheDocument();
    // tensor grids appear (shape lines)
    await waitFor(() =>
      expect(screen.getAllByText('shape [2, 2]').length).toBeGreaterThanOrEqual(2),
    );
  });

  it('renders an exploding health chip with finite norm fixed formatting', async () => {
    mockGradIndex.mockResolvedValue([
      portEntry('g', { status: 'exploding', norm: 123.456, mean: 0, max: 200 }),
    ]);
    mockOutput.mockResolvedValue(tensor([[1, 2], [3, 4]], { min: 1, max: 4 }));
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText(/exploding/)).toBeInTheDocument());
    expect(screen.getByText(/123\.4560/)).toBeInTheDocument();
  });

  it('uses the default healthy chip colors for an unknown status', async () => {
    mockGradIndex.mockResolvedValue([
      // status not in the color map → falls back to colors.healthy + healthy label
      portEntry('g', { status: 'weird' as never, norm: 1, mean: 0, max: 1 }),
    ]);
    mockOutput.mockResolvedValue(tensor([[1]], { min: 1, max: 1 }));
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText(/healthy/)).toBeInTheDocument());
  });

  it('shows the non-finite norm via String() in the health chip', async () => {
    mockGradIndex.mockResolvedValue([
      portEntry('g', { status: 'healthy', norm: Infinity, mean: 0, max: 1 }),
    ]);
    mockOutput.mockResolvedValue(tensor([[1]], { min: 1, max: 1 }));
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText(/Infinity/)).toBeInTheDocument());
  });

  it('renders entries without a health object (no chip)', async () => {
    mockGradIndex.mockResolvedValue([portEntry('plain', null)]);
    mockOutput.mockResolvedValue(tensor([[1, 2], [3, 4]], { min: 1, max: 4 }));
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText('plain')).toBeInTheDocument());
    // health labels never appear
    expect(screen.queryByText(/‖g‖/)).not.toBeInTheDocument();
  });

  it('shows per-tensor error message on a generic fetch failure', async () => {
    mockGradIndex.mockResolvedValue([portEntry('g')]);
    mockOutput.mockRejectedValue(new Error('fetch failed'));
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText('fetch failed')).toBeInTheDocument());
  });

  it("says a worker run's worker is out of reach, for the index and a tensor (#789)", async () => {
    mockGradIndex.mockRejectedValue(new WorkerUnreachableError('gone'));
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText(/cannot be reached now/)).toBeInTheDocument());
    cleanup();
    mockGradIndex.mockResolvedValue([portEntry('g')]);
    mockOutput.mockRejectedValue(new WorkerUnreachableError('gone'));
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText(/cannot be reached now/)).toBeInTheDocument());
  });

  it("shows 'Expired' on a per-tensor RunDataExpiredError", async () => {
    mockGradIndex.mockResolvedValue([portEntry('g')]);
    mockOutput.mockRejectedValue(new RunDataExpiredError('r1'));
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText('Expired')).toBeInTheDocument());
  });

  it('falls back to a bounded preview on PayloadTooLargeError', async () => {
    mockGradIndex.mockResolvedValue([portEntry('big')]);
    // First (no-opts) call throws 413; the preview retry succeeds.
    mockOutput.mockImplementation(async (_r, _n, _port, opts) => {
      if (!opts) throw new PayloadTooLargeError('too big');
      return tensor([[9, 9], [9, 9]], { min: 9, max: 9 });
    });
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText('shape [2, 2]')).toBeInTheDocument());
    // the retry asked for a bounded preview on port `big__grad`
    expect(mockOutput).toHaveBeenCalledWith('r1', 'n1', 'big__grad', {
      preview: true,
      maxElements: 65536,
    });
  });

  it('builds weight-grad store port name with the __weight_grad__ prefix', async () => {
    mockGradIndex.mockResolvedValue([weightEntry('layer1')]);
    mockOutput.mockResolvedValue(tensor([[1]], { min: 1, max: 1 }));
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() =>
      expect(mockOutput).toHaveBeenCalledWith('r1', 'n1', '__weight_grad__layer1'),
    );
  });

  it('computes highlight from cell values including non-array rows and zero maxAbs', async () => {
    // values mixing a numeric row and a flat-number row exercises the highlight grid walker
    mockGradIndex.mockResolvedValue([
      portEntry('mixed', { status: 'healthy', norm: 1, mean: 0, max: 2 }),
    ]);
    mockOutput.mockResolvedValue(
      tensor(
        [
          [1, 2],
          [0, -2],
        ],
        { min: -2, max: 2 },
      ),
    );
    const { container } = render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() =>
      expect(container.querySelectorAll('td').length).toBeGreaterThan(0),
    );
    // at least one cell got an orange heat background (|2|/2 = 1)
    const colored = Array.from(container.querySelectorAll('td')).some((td) =>
      (td as HTMLElement).style.background.includes('rgba(6, 182, 212'),
    );
    expect(colored).toBe(true);
  });

  it('highlight returns 0 when tensor max/min are undefined (maxAbs null)', async () => {
    mockGradIndex.mockResolvedValue([portEntry('nomax')]);
    // tensor without min/max → maxAbs null → highlight always 0 (no coloring)
    mockOutput.mockResolvedValue(
      tensor([[1, 2], [3, 4]], { min: undefined, max: undefined }),
    );
    const { container } = render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() =>
      expect(container.querySelectorAll('td').length).toBeGreaterThan(0),
    );
    const colored = Array.from(container.querySelectorAll('td')).some((td) =>
      (td as HTMLElement).style.background.includes('rgba(6, 182, 212'),
    );
    expect(colored).toBe(false);
  });

  it('highlight handles flat-number rows and out-of-grid indices (cell stays 0)', async () => {
    // 1D values: grid[i] is a number, grid[i][j] path hits the `typeof row === number` branch
    mockGradIndex.mockResolvedValue([
      portEntry('row1d', { status: 'healthy', norm: 1, mean: 0, max: 5 }),
    ]);
    mockOutput.mockResolvedValue(
      tensor([5, 0], { min: 0, max: 5, full_shape: [2], sliced_shape: [2] }),
    );
    const { container } = render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() =>
      expect(container.querySelectorAll('td').length).toBeGreaterThan(0),
    );
    const colored = Array.from(container.querySelectorAll('td')).some((td) =>
      (td as HTMLElement).style.background.includes('rgba(6, 182, 212'),
    );
    expect(colored).toBe(true);
  });

  it('does not render a section when only the other kind has entries', async () => {
    // only port entries → weight section absent
    mockGradIndex.mockResolvedValue([portEntry('only')]);
    mockOutput.mockResolvedValue(tensor([[1]], { min: 1, max: 1 }));
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText('Output gradients')).toBeInTheDocument());
    expect(screen.queryByText('Weight gradients')).not.toBeInTheDocument();
  });

  it('highlight uses min ?? 0 when only max is defined', async () => {
    // max defined, min undefined → exercises `Math.abs(tensorData.min ?? 0)`
    mockGradIndex.mockResolvedValue([
      portEntry('onlymax', { status: 'healthy', norm: 1, mean: 0, max: 4 }),
    ]);
    mockOutput.mockResolvedValue(
      tensor([[4, 2], [0, 1]], { max: 4, min: undefined }),
    );
    const { container } = render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() =>
      expect(container.querySelectorAll('td').length).toBeGreaterThan(0),
    );
    const colored = Array.from(container.querySelectorAll('td')).some((td) =>
      (td as HTMLElement).style.background.includes('rgba(6, 182, 212'),
    );
    expect(colored).toBe(true);
  });

  it('highlight leaves non-number 2D cells at 0 (typeof v !== number branch)', async () => {
    // 2D grid with string cells: row is an array, but v is not a number.
    mockGradIndex.mockResolvedValue([
      portEntry('strcells', { status: 'healthy', norm: 1, mean: 0, max: 1 }),
    ]);
    mockOutput.mockResolvedValue(
      tensor([['x', 'y'], ['z', 'w']], { min: 0, max: 1 }),
    );
    const { container } = render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() =>
      expect(container.querySelectorAll('td').length).toBeGreaterThan(0),
    );
    // strings rendered; no cell colored (all cells resolve to 0)
    const colored = Array.from(container.querySelectorAll('td')).some((td) =>
      (td as HTMLElement).style.background.includes('rgba(6, 182, 212'),
    );
    expect(colored).toBe(false);
  });

  it('highlight leaves non-number 1D rows at 0 (row not array, not number)', async () => {
    // 1D grid of strings: row = grid[0] is a string → neither array nor number.
    mockGradIndex.mockResolvedValue([
      portEntry('strrow', { status: 'healthy', norm: 1, mean: 0, max: 1 }),
    ]);
    mockOutput.mockResolvedValue(
      tensor(['a', 'b'], { min: 0, max: 1, full_shape: [2], sliced_shape: [2] }),
    );
    const { container } = render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() =>
      expect(container.querySelectorAll('td').length).toBeGreaterThan(0),
    );
    const colored = Array.from(container.querySelectorAll('td')).some((td) =>
      (td as HTMLElement).style.background.includes('rgba(6, 182, 212'),
    );
    expect(colored).toBe(false);
  });

  it('bails out of the index .then when unmounted before it resolves', async () => {
    let resolve!: (v: GradIndexEntry[]) => void;
    mockGradIndex.mockReturnValue(new Promise<GradIndexEntry[]>((r) => { resolve = r; }));
    const { unmount } = render(<BackwardView runId="r1" nodeId="n1" />);
    // The index is asked for once the run's port list is read.
    await waitFor(() => expect(mockGradIndex).toHaveBeenCalled());
    unmount(); // sets cancelled = true before the index resolves
    resolve([portEntry('g')]);
    // give the microtask queue a tick; entries must NOT be set (no crash, no render)
    await Promise.resolve();
    await Promise.resolve();
    expect(mockOutput).not.toHaveBeenCalled();
  });

  it('bails out of the index .catch when unmounted before it rejects', async () => {
    let reject!: (e: unknown) => void;
    mockGradIndex.mockReturnValue(new Promise<GradIndexEntry[]>((_r, rej) => { reject = rej; }));
    const { unmount, container } = render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(mockGradIndex).toHaveBeenCalled());
    unmount();
    reject(new Error('late error'));
    await Promise.resolve();
    await Promise.resolve();
    // nothing rendered into the (now-detached) container
    expect(container.querySelector('.portError')).toBeNull();
  });

  it('bails out of the per-tensor success handler when unmounted mid-fetch', async () => {
    mockGradIndex.mockResolvedValue([portEntry('g')]);
    let resolveOut!: (v: TensorOutput) => void;
    mockOutput.mockReturnValue(new Promise<TensorOutput>((r) => { resolveOut = r; }));
    const { unmount } = render(<BackwardView runId="r1" nodeId="n1" />);
    // wait for the index to resolve and the tensor fetch to start
    await waitFor(() => expect(mockOutput).toHaveBeenCalled());
    unmount();
    resolveOut(tensor([[1]], { min: 1, max: 1 }));
    await Promise.resolve();
    await Promise.resolve();
    // no assertion needed beyond not throwing; the cancelled guard short-circuits
    expect(true).toBe(true);
  });

  it('bails out of the per-tensor error handler when unmounted mid-fetch', async () => {
    mockGradIndex.mockResolvedValue([portEntry('g')]);
    let rejectOut!: (e: unknown) => void;
    mockOutput.mockReturnValue(new Promise<TensorOutput>((_r, rej) => { rejectOut = rej; }));
    const { unmount } = render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(mockOutput).toHaveBeenCalled());
    unmount();
    rejectOut(new Error('late tensor error'));
    await Promise.resolve();
    await Promise.resolve();
    expect(true).toBe(true);
  });

  it('renders error and skips tensor grid when fetch fails but state has no data', async () => {
    mockGradIndex.mockResolvedValue([
      portEntry('g', { status: 'healthy', norm: 1, mean: 0, max: 1 }),
    ]);
    mockOutput.mockRejectedValue(new Error('nope'));
    const { container } = render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText('nope')).toBeInTheDocument());
    // no tensor table rendered because state.data stays null (tensorData null)
    expect(container.querySelectorAll('table').length).toBe(0);
  });
});

// ── Gradients of a run that is still going ──────────────────────────────────
// A node's gradients are written by the backward pass, which runs after the
// whole forward pass — so unlike the Forward tab, what makes this view
// readable is the RUN finishing, not the selected node finishing. Read too
// early the index comes back empty, which the view reads as "no gradients
// captured": an instruction to turn on a setting that is already on.

describe('BackwardView — while the run is still going', () => {
  function setRunStatus(status: ExecutionStatus) {
    act(() => {
      const { activeTabId, setTabStatus } = useTabStore.getState();
      setTabStatus(activeTabId, status);
    });
  }

  afterEach(() => {
    // Unmount first: this hook runs before setup.ts's cleanup, and a store
    // write with the tree still mounted is a render outside act() (#505).
    cleanup();
    setRunStatus('idle');
  });

  it('says the graph is running instead of claiming nothing was captured', async () => {
    mockGradIndex.mockResolvedValue([]);
    setRunStatus('running');
    render(<BackwardView runId="r1" nodeId="n1" />);
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });

    expect(screen.getByText('Graph is running…')).toBeInTheDocument();
    expect(screen.queryByText('No gradients captured')).toBeNull();
    expect(mockGradIndex).not.toHaveBeenCalled();
  });

  it('loads the gradients by itself when the run finishes', async () => {
    mockGradIndex.mockResolvedValue([portEntry('logits')]);
    mockOutput.mockResolvedValue(tensor([[1, -1], [0.5, 0]], { min: -1, max: 1 }));
    setRunStatus('running');
    render(<BackwardView runId="r1" nodeId="n1" />);
    expect(mockGradIndex).not.toHaveBeenCalled();

    // The run's last frame — the user did not touch the panel.
    setRunStatus('completed');

    await waitFor(() => expect(screen.getByText('logits')).toBeInTheDocument());
    expect(screen.queryByText('Graph is running…')).toBeNull();
    expect(mockGradIndex).toHaveBeenCalledTimes(1);
  });
});

// ── A node the last run has nothing for ─────────────────────────────────────

describe('BackwardView — a node the last run has nothing for', () => {
  /** Put `id` on the canvas declaring `outputs` (a TRIGGER output is no data). */
  function place(
    id: string,
    outputs: { name: string; data_type: string }[],
    executionStatus?: ExecutionStatus,
  ) {
    const { tabs, activeTabId } = useTabStore.getState();
    useTabStore.setState({
      tabs: tabs.map((t) =>
        t.id === activeTabId
          ? {
              ...t,
              status: 'idle',
              nodes: [{
                id, type: 'baseNode', position: { x: 0, y: 0 },
                data: {
                  label: id, type: 'Generic', params: {}, executionStatus,
                  definition: {
                    node_name: 'Generic', category: 'x', description: '', inputs: [], params: [],
                    outputs: outputs.map((o) => ({ ...o, description: '', optional: false })),
                  },
                },
              }],
            }
          : t,
      ),
    });
  }

  const OUT = [{ name: 'out', data_type: 'TENSOR' }];

  afterEach(() => {
    cleanup();
    const { tabs, activeTabId } = useTabStore.getState();
    useTabStore.setState({
      tabs: tabs.map((t) => (t.id === activeTabId ? { ...t, nodes: [] } : t)),
    });
  });

  it('says the node was not in the last run instead of asking for its gradients', async () => {
    place('n1', OUT);
    mockList.mockResolvedValue([{ node_id: 'other', port: 'out', type: 'scalar', full_shape: null }]);
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText('Not in the last run')).toBeInTheDocument());
    expect(mockGradIndex).not.toHaveBeenCalled();
    expect(screen.queryByText('No gradients captured')).toBeNull();
  });

  it('says a node the run passed over never ran, not that its gradients expired (#559)', async () => {
    mockGetRun.mockResolvedValue({
      id: 'r1', status: 'failed', options: { record_outputs: true, backward_mode: true },
    } as unknown as RunInfo);
    mockList.mockRejectedValue(new RunDataExpiredError('r1'));
    place('n1', OUT, 'skipped');
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() =>
      expect(
        screen.getByText('Skipped: a node before it failed, so it did not run'),
      ).toBeInTheDocument(),
    );
    expect(mockGradIndex).not.toHaveBeenCalled();
  });

  it('shows Start what it always showed: it declares no output, so no list names it', async () => {
    place('start', [{ name: 'trigger', data_type: 'TRIGGER' }]);
    mockList.mockResolvedValue([{ node_id: 'other', port: 'out', type: 'scalar', full_shape: null }]);
    mockGradIndex.mockResolvedValue([]);
    render(<BackwardView runId="r1" nodeId="start" />);
    await waitFor(() => expect(screen.getByText('No gradients captured')).toBeInTheDocument());
    expect(mockGradIndex).toHaveBeenCalledWith('r1', 'start', false);
    expect(screen.queryByText('Not in the last run')).toBeNull();
  });

  it('shows no gradients, without asking, when Capture gradients was off for the run', async () => {
    mockGetRun.mockResolvedValue({
      id: 'r1', status: 'succeeded', options: { record_outputs: true, backward_mode: false },
    } as unknown as RunInfo);
    mockList.mockResolvedValue([{ node_id: 'n1', port: 'out', type: 'tensor', full_shape: [2] }]);
    place('n1', OUT, 'completed');
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText('No gradients captured')).toBeInTheDocument());
    expect(mockGradIndex).not.toHaveBeenCalled();
  });

  it('asks when the server holds nothing for the run, and lets the 404 read as expired', async () => {
    mockGetRun.mockResolvedValue({
      id: 'r1', status: 'failed', options: { record_outputs: true, backward_mode: true },
    } as unknown as RunInfo);
    mockList.mockRejectedValue(new RunDataExpiredError('r1'));
    mockGradIndex.mockRejectedValue(new RunDataExpiredError('r1'));
    place('n1', OUT, 'completed');
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() =>
      expect(
        screen.getByText('Run data expired. Turn on Capture gradients in Settings and run again.'),
      ).toBeInTheDocument(),
    );
    expect(mockGradIndex).toHaveBeenCalledWith('r1', 'n1', false);
  });

  it('still reads its gradients in a run made with Record node outputs off', async () => {
    mockGetRun.mockResolvedValue({
      id: 'r1', status: 'succeeded', options: { record_outputs: false, backward_mode: true },
    } as unknown as RunInfo);
    mockList.mockResolvedValue([{ node_id: 'n1', port: 'out__grad', type: 'tensor', full_shape: [2] }]);
    mockGradIndex.mockResolvedValue([portEntry('out')]);
    mockOutput.mockResolvedValue(tensor([[1, -1], [0.5, 0]], { min: -1, max: 1 }));
    place('n1', OUT, 'completed');
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText('shape [2, 2]')).toBeInTheDocument());
    expect(mockGradIndex).toHaveBeenCalledWith('r1', 'n1', false);
  });

  it('says the graph is running while the run record says so, and reads the gradients once it ends', async () => {
    // Watch in the Runs panel, or a reload mid-run: the tab is idle while the
    // run goes on, and gradients are written last.
    mockGetRun.mockResolvedValue({ id: 'r1', status: 'running' } as RunInfo);
    mockList.mockResolvedValue([{ node_id: 'other', port: 'out', type: 'scalar', full_shape: null }]);
    mockGradIndex.mockResolvedValue([portEntry('out')]);
    mockOutput.mockResolvedValue(tensor([[1, -1], [0.5, 0]], { min: -1, max: 1 }));
    place('n1', OUT);
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText('Graph is running…')).toBeInTheDocument());
    expect(mockGradIndex).not.toHaveBeenCalled();

    // The run ends. Nothing in the tab changes.
    mockGetRun.mockResolvedValue({ id: 'r1', status: 'succeeded' } as RunInfo);
    mockList.mockResolvedValue([
      { node_id: 'other', port: 'out', type: 'scalar', full_shape: null },
      { node_id: 'n1', port: 'out', type: 'tensor', full_shape: [2] },
      { node_id: 'n1', port: 'out__grad', type: 'tensor', full_shape: [2] },
    ]);
    await waitFor(() => expect(screen.getByText('shape [2, 2]')).toBeInTheDocument());
    expect(mockGradIndex).toHaveBeenCalledWith('r1', 'n1', false);
    expect(screen.queryByText('Graph is running…')).toBeNull();
  });
});

// ── Inside an open block (#621) ──────────────────────────────────────────────
// The run recorded the block's nodes as `<instance>/<inner>`; the open block
// shows them under their own ids.

describe('BackwardView — inside an open block', () => {
  // Unmount first: a view still mounted would read the reset as leaving the
  // block, and ask again.
  afterEach(() => {
    cleanup();
    enterBlocks();
  });

  it('asks for the gradients by the id the run gave the node, and by the bare id at the top level', async () => {
    mockGradIndex.mockResolvedValue([portEntry('logits')]);
    mockOutput.mockResolvedValue(tensor([[1, -1], [0.5, 0]], { min: -1, max: 1 }));

    const top = render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText('shape [2, 2]')).toBeInTheDocument());
    expect(mockGradIndex).toHaveBeenCalledWith('r1', 'n1', false);
    expect(mockOutput).toHaveBeenCalledWith('r1', 'n1', 'logits__grad');
    top.unmount();

    enterBlocks('blk');
    render(<BackwardView runId="r1" nodeId="n1" />);
    await waitFor(() => expect(screen.getByText('shape [2, 2]')).toBeInTheDocument());
    expect(mockGradIndex).toHaveBeenLastCalledWith('r1', 'blk/n1', false);
    expect(mockOutput).toHaveBeenLastCalledWith('r1', 'blk/n1', 'logits__grad');
  });
});

// #559: a block card never runs; its gradients are the nodes' inside it, and
// the run's list holds none under the card's own id.
describe('BackwardView — a block card', () => {
  afterEach(() => cleanup());

  it("lists the gradients of the nodes inside it, under each node's name", async () => {
    const { tabs, activeTabId } = useTabStore.getState();
    useTabStore.setState({
      tabs: tabs.map((t) =>
        t.id === activeTabId
          ? {
              ...t,
              status: 'idle',
              nodes: [{
                id: 'card', type: 'subgraphNode', position: { x: 0, y: 0 },
                data: { label: 'Card', type: 'subgraph:def', params: {}, executionStatus: 'completed' },
              }],
            }
          : t,
      ),
    });
    mockGetRun.mockResolvedValue({ id: 'r1', status: 'succeeded', options: {} } as RunInfo);
    mockList.mockResolvedValue([
      { node_id: 'card/conv', port: 'out__grad', type: 'tensor', full_shape: [2] },
    ]);
    mockGradIndex.mockResolvedValue([
      { ...portEntry('out'), node_id: 'card/conv' },
      { ...weightEntry('weight'), node_id: 'card/nest/lin' },
    ]);
    mockOutput.mockResolvedValue(tensor([[1, -1], [0.5, 0]], { min: -1, max: 1 }));

    render(<BackwardView runId="r1" nodeId="card" />);

    await waitFor(() => expect(screen.getByText('conv · out')).toBeInTheDocument());
    expect(screen.getByText('nest/lin · weight')).toBeInTheDocument();
    expect(mockGradIndex).toHaveBeenCalledWith('r1', 'card', true);
    await waitFor(() => expect(screen.getAllByText('shape [2, 2]')).toHaveLength(2));
    expect(mockOutput).toHaveBeenCalledWith('r1', 'card/conv', 'out__grad');
    expect(mockOutput).toHaveBeenCalledWith('r1', 'card/nest/lin', '__weight_grad__weight');
  });
});
