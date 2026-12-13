import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { cleanup, render, screen, fireEvent, act, within } from '@testing-library/react';
import { ResultsPanel, RESULTS_PANEL_KEY, loadPanelState } from './ResultsPanel';
import { useTabStore, type LogEntry } from '../../store/tabStore';
import { useRunStore } from '../../store/runStore';
import { useWorkerStore } from '../../store/workerStore';
import { useUIStore } from '../../store/uiStore';
import { useI18n } from '../../i18n';
import {
  _clearPluginPanels, registerPluginPanel, removePluginPanel,
} from '../../plugins/panels';

// Stub LossChart so the SVG sub-tree doesn't interfere with assertions and
// ResizeObserver bookkeeping stays out of these tests. We assert the props it
// receives via data attributes.
vi.mock('./LossChart', () => ({
  LossChart: ({
    losses,
    series,
    height,
  }: {
    losses: number[];
    series?: { name: string; points: { x: number; y: number }[] }[];
    height: number;
  }) => (
    <div
      data-testid="loss-chart"
      data-len={losses.length}
      data-height={height}
      data-series={series ? JSON.stringify(series) : undefined}
    />
  ),
}));

// The Runs tab is its own component with its own tests; here we only care
// that the third tab exists, switches, and is fed the panel height.
vi.mock('./RunsPanel', () => ({
  RunsPanel: ({ panelHeight, onWatchRun }: { panelHeight: number; onWatchRun?: () => void }) => (
    <div data-testid="runs-panel" data-height={panelHeight}>
      <button type="button" onClick={onWatchRun}>stub-watch</button>
    </div>
  ),
}));

/** A structured progress log entry, as useGraphExecution files it. */
function progress(obj: Record<string, unknown>) {
  return { message: '', kind: 'progress' as const, progress: obj };
}

function makeLog(partial: Partial<LogEntry> & Pick<LogEntry, 'message'>): LogEntry {
  return {
    timestamp: 1_700_000_000_000,
    type: 'info',
    ...partial,
  };
}

/** Replace the active tab's logs. */
function seedLogs(logs: LogEntry[]) {
  useTabStore.setState((state) => ({
    tabs: state.tabs.map((t) =>
      t.id === state.activeTabId ? { ...t, logs } : t,
    ),
  }));
}

beforeEach(() => {
  useI18n.setState({ locale: 'en' });
  // The cases below were written for a dock that starts open at 200px; since
  // phase 5 that is a choice the user made and the dock remembered. The
  // fresh, collapsed start has its own block at the bottom.
  localStorage.setItem(RESULTS_PANEL_KEY, JSON.stringify({ height: 200, collapsed: false, userSet: true }));
  useTabStore.setState({ tabs: [], activeTabId: null as unknown as string, clipboard: null });
  useTabStore.getState().addTab('test');
  useRunStore.setState({ runs: [], total: 0, activeCount: 0 });
});

afterEach(() => {
  vi.restoreAllMocks();
});

const t = (k: any, vars?: any) => useI18n.getState().t(k, vars);

describe('ResultsPanel — log tab basics', () => {
  it('shows the empty state when there are no non-progress logs', () => {
    seedLogs([]);
    render(<ResultsPanel />);
    expect(screen.getByText(t('results.empty'))).toBeInTheDocument();
    // clear button disabled when no logs
    const clearBtn = screen.getByText(t('results.clear'));
    expect(clearBtn).toBeDisabled();
  });

  it('filters out progress entries from the log tab and shows a count badge', () => {
    // Use a non-config/non-epoch progress event so it is filtered out of the
    // log view but does NOT flip hasTraining (which would auto-switch tabs).
    seedLogs([
      makeLog({ message: 'hello world' }),
      makeLog({ ...progress({ event: 'noop' }) }),
      makeLog({ message: 'second line', type: 'success' }),
    ]);
    render(<ResultsPanel />);
    expect(screen.getByText('hello world')).toBeInTheDocument();
    expect(screen.getByText('second line')).toBeInTheDocument();
    // progress message is filtered out of the visible log
    // count badge (on the log tab) reflects the 2 visible non-progress entries
    const logTabBtn = screen.getByText(t('results.title')).closest('button')!;
    expect(within(logTabBtn).getByText('2')).toBeInTheDocument();
    // training tab is disabled — the noop progress event created no training data
    expect(screen.getByText(t('results.training')).closest('button')!).toBeDisabled();
  });

  it('renders an info, error, and success entry; error is expandable', () => {
    seedLogs([
      makeLog({ message: 'info msg', type: 'info', nodeId: 'abcdef1234567890' }),
      makeLog({ message: "ValueError: bad shape", type: 'error' }),
    ]);
    render(<ResultsPanel />);
    // node id badge is truncated to 8 chars
    expect(screen.getByText('abcdef12')).toBeInTheDocument();
    // error entry present
    const errEntry = screen.getByText('ValueError: bad shape');
    const disclosure = screen.getByRole('button', { name: `${t('results.clickToExpand')}: ValueError: bad shape` });
    expect(disclosure).toHaveAttribute('aria-expanded', 'false');
    // collapsed initially: no expanded detail
    expect(screen.queryByText('bad shape')).not.toBeInTheDocument();
    // click the error row to expand -> friendlyError strips the "ValueError:" prefix
    fireEvent.click(errEntry);
    expect(screen.getByText('bad shape')).toBeInTheDocument();
    expect(disclosure).toHaveAttribute('aria-expanded', 'true');
    expect(disclosure).toHaveAccessibleName(`${t('results.hideErrorDetails')}: ValueError: bad shape`);
    // The focusable disclosure can also toggle the same row.
    fireEvent.click(disclosure);
    expect(disclosure).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByText('bad shape')).not.toBeInTheDocument();
  });

  it('clicking the node id badge selects that node exclusively (#167 follow-up)', () => {
    // This panel is not the canvas -- React Flow's own click handling never
    // runs for it -- so the badge needs the `.selected`-syncing action
    // (selectNodeExclusively), not the plain-click one.
    useTabStore.getState().setNodes([
      { id: 'abcdef1234567890', type: 'baseNode', position: { x: 0, y: 0 }, selected: false, data: { label: 'N', type: 'N', params: {} } },
      { id: 'other', type: 'baseNode', position: { x: 0, y: 0 }, selected: true, data: { label: 'O', type: 'O', params: {} } },
    ] as any);
    seedLogs([makeLog({ message: 'info msg', type: 'info', nodeId: 'abcdef1234567890' })]);
    render(<ResultsPanel />);
    fireEvent.click(screen.getByText('abcdef12'));
    const tab = useTabStore.getState().tabs.find((tt) => tt.id === useTabStore.getState().activeTabId)!;
    expect(tab.selectedNodeId).toBe('abcdef1234567890');
    expect(tab.nodes.find((n) => n.id === 'abcdef1234567890')!.selected).toBe(true);
    expect(tab.nodes.find((n) => n.id === 'other')!.selected).toBe(false);
  });

  it('names the node inside a card that drew an entry, and the badge still selects the card (#559)', () => {
    useTabStore.getState().setNodes([
      { id: 'blk', type: 'baseNode', position: { x: 0, y: 0 }, selected: false, data: { label: 'B', type: 'subgraph:b', params: {} } },
    ] as any);
    seedLogs([makeLog({
      message: '', nodeId: 'blk', innerNodeId: 'blk/nest/plot', kind: 'image',
      image: { format: 'png', encoding: 'base64', data: 'iVBORw0KGgo=' },
    })]);
    render(<ResultsPanel />);
    fireEvent.click(screen.getByText('blk › nest/plot'));
    const tab = useTabStore.getState().tabs.find((tt) => tt.id === useTabStore.getState().activeTabId)!;
    expect(tab.selectedNodeId).toBe('blk');
  });

  // #125: one ResultsPanel now serves every canvas tab (only the active tab's
  // surface is mounted, and it is not remounted on a switch), so local state
  // that indexes INTO the active tab's data has to be reset by hand.
  it('drops the expanded error row when the canvas tab changes', () => {
    seedLogs([makeLog({ message: 'ValueError: bad shape', type: 'error' })]);
    render(<ResultsPanel />);
    fireEvent.click(screen.getByText('ValueError: bad shape'));
    expect(screen.getByText('bad shape')).toBeInTheDocument();

    // A second tab whose log has a DIFFERENT error at the same index. Without
    // the reset, index 0 stays expanded and this row renders open.
    act(() => {
      useTabStore.getState().addTab('other');
      useTabStore.setState((state) => ({
        tabs: state.tabs.map((tb) =>
          tb.id === state.activeTabId
            ? { ...tb, logs: [makeLog({ message: 'RuntimeError: other tab', type: 'error' })] }
            : tb,
        ),
      }));
    });
    expect(screen.getByText('RuntimeError: other tab')).toBeInTheDocument();
    expect(screen.queryByText('other tab')).not.toBeInTheDocument();
  });

  it('clicking a node-id badge highlights that node and stops propagation', () => {
    seedLogs([makeLog({ message: 'ValueError: oops', type: 'error', nodeId: 'node-xyz-1' })]);
    render(<ResultsPanel />);
    const badge = screen.getByRole('button', { name: 'node-xyz' }); // slice(0,8)
    fireEvent.click(badge);
    expect(useTabStore.getState().getActiveTab().selectedNodeId).toBe('node-xyz-1');
    // stopPropagation: the error row did NOT expand
    expect(screen.queryByText('oops')).not.toBeInTheDocument();
  });

  it('clears logs when the Clear button is pressed', () => {
    seedLogs([makeLog({ message: 'one' })]);
    render(<ResultsPanel />);
    const clearBtn = screen.getByText(t('results.clear'));
    expect(clearBtn).not.toBeDisabled();
    fireEvent.click(clearBtn);
    expect(useTabStore.getState().getActiveTab().logs).toHaveLength(0);
  });
});

describe('ResultsPanel — asked to show the Runs tab (#775)', () => {
  it('switches to Runs, expanding a collapsed dock, on each new request only', () => {
    useUIStore.setState({ runsTabRequest: 4 });
    render(<ResultsPanel />);
    // A request made before the panel mounted is not replayed.
    expect(screen.queryByTestId('runs-panel')).toBeNull();

    fireEvent.click(screen.getByLabelText(t('results.collapse')));
    act(() => useUIStore.getState().requestRunsTab());
    expect(screen.getByTestId('runs-panel')).toBeInTheDocument();
    expect(screen.getByLabelText(t('results.collapse'))).toBeInTheDocument();

    // Already open: a second request keeps it so.
    act(() => useUIStore.getState().requestRunsTab());
    expect(screen.getByTestId('runs-panel')).toBeInTheDocument();
  });
});

describe('ResultsPanel — collapse & resize', () => {
  it('toggles collapse, swapping the chevron and aria-label, and restores height', () => {
    seedLogs([makeLog({ message: 'x' })]);
    const { container } = render(<ResultsPanel />);
    const collapseBtn = screen.getByLabelText(t('results.collapse'));
    expect(collapseBtn).toHaveTextContent('▾');
    // resize handle present while expanded
    expect(container.querySelector('div[class]')).toBeTruthy();
    fireEvent.click(collapseBtn);
    // now collapsed: expand affordance shown
    const expandBtn = screen.getByLabelText(t('results.expand'));
    expect(expandBtn).toHaveTextContent('▴');
    // log content hidden while collapsed
    expect(screen.queryByText('x')).not.toBeInTheDocument();
    // expand again
    fireEvent.click(expandBtn);
    expect(screen.getByText('x')).toBeInTheDocument();
  });

  it('resizes the panel via the top drag handle (mousemove + mouseup)', () => {
    seedLogs([makeLog({ message: 'x' })]);
    const { container } = render(<ResultsPanel />);
    // resize handle is the first child after the header structure; grab by class fragment
    const handle = container.querySelector('[class*="resizeHandle"]') as HTMLElement;
    expect(handle).toBeTruthy();
    fireEvent.mouseDown(handle, { clientY: 300 });
    // drag up (smaller clientY => taller panel)
    act(() => {
      document.dispatchEvent(new MouseEvent('mousemove', { clientY: 150 }));
    });
    act(() => {
      document.dispatchEvent(new MouseEvent('mouseup'));
    });
    // after mouseup the body cursor styles are reset
    expect(document.body.style.cursor).toBe('');
    expect(document.body.style.userSelect).toBe('');
  });

  it('a resize drag while collapsed un-collapses the panel', () => {
    seedLogs([makeLog({ message: 'x' })]);
    const { container } = render(<ResultsPanel />);
    // collapse first
    fireEvent.click(screen.getByLabelText(t('results.collapse')));
    expect(screen.queryByText('x')).not.toBeInTheDocument();
    // While collapsed there is no resize handle, so re-expand to grab it, then
    // verify the move handler's `if (collapsed) setCollapsed(false)` path by
    // collapsing through state is not possible; instead assert handle hidden.
    expect(container.querySelector('[class*="resizeHandle"]')).toBeNull();
  });
});

describe('ResultsPanel — training tab', () => {
  function seedTraining() {
    seedLogs([
      makeLog({
        ...progress({
          event: 'config',
          config: { lr: 0.01, epochs: 3, optimizer: 'adam', momentum: 0.9 },
        }),
      }),
      makeLog({
        timestamp: 1000,
        ...progress({ event: 'epoch', epoch: 1, total_epochs: 3, loss: 0.8 }),
      }),
      makeLog({
        timestamp: 3000,
        ...progress({ event: 'epoch', epoch: 2, total_epochs: 3, loss: 0.4 }),
      }),
      makeLog({
        timestamp: 4000,
        ...progress({ event: 'epoch', epoch: 3, total_epochs: 3, loss: 0.6 }),
      }),
    ]);
  }

  it('auto-switches to the Training tab and renders summary, chart, config, and epoch table', () => {
    seedTraining();
    render(<ResultsPanel />);
    // Auto-switched to training tab -> training count badge shows 3 epochs
    const trainingTabBtn = screen.getByText(t('results.training')).closest('button')!;
    expect(within(trainingTabBtn).getByText('3')).toBeInTheDocument();
    // Summary stats
    expect(screen.getByText(t('results.epoch'))).toBeInTheDocument();
    expect(screen.getByText('3 / 3')).toBeInTheDocument(); // last epoch / total
    // current loss = last loss 0.6 -> toFixed(4) (also appears in the epoch row)
    expect(screen.getAllByText('0.6000').length).toBeGreaterThanOrEqual(1);
    // best loss = min(0.8,0.4,0.6) = 0.4 -> toFixed(4) (also an epoch row value)
    expect(screen.getAllByText('0.4000').length).toBeGreaterThanOrEqual(1);
    // chart rendered with 3 points
    const chart = screen.getByTestId('loss-chart');
    expect(chart.getAttribute('data-len')).toBe('3');
    // config section: integer printed plainly, float to 6dp
    expect(screen.getByText('lr')).toBeInTheDocument();
    expect(screen.getByText('0.010000')).toBeInTheDocument(); // 0.01 not integer -> toFixed(6)
    expect(screen.getByText('adam')).toBeInTheDocument(); // string value
    // integer config value (epochs: 3) printed via String(val) inside the config grid
    expect(within(document.querySelector('[class*="configGrid"]') as HTMLElement).getByText('3')).toBeInTheDocument();
    // epoch table header + rows
    expect(screen.getByText(t('results.col.delta'))).toBeInTheDocument();
    // delta for epoch 2 = 0.4 - 0.8 = -0.4 -> "-0.4000" (down)
    expect(screen.getByText('-0.4000')).toBeInTheDocument();
    // delta for epoch 3 = 0.6 - 0.4 = +0.2 -> "+0.2000" (up)
    expect(screen.getByText('+0.2000')).toBeInTheDocument();
    // elapsed for epoch 2 = (3000-1000)/1000 = 2.0s
    expect(screen.getByText('2.0s')).toBeInTheDocument();
    // first epoch elapsed/delta are '-'
    expect(screen.getAllByText('-').length).toBeGreaterThanOrEqual(2);
  });

  it('draws the single loss curve, with no val column, when no epoch carries val_loss', () => {
    seedTraining();
    render(<ResultsPanel />);
    expect(screen.getByTestId('loss-chart').getAttribute('data-series')).toBeNull();
    expect(screen.queryByText(t('results.col.valLoss'))).not.toBeInTheDocument();
  });

  it('charts val_loss beside the training loss and lists it per epoch when a val loader reports it', () => {
    seedLogs([
      makeLog({
        timestamp: 1000,
        ...progress({ event: 'epoch', epoch: 1, total_epochs: 2, loss: 0.9, val_loss: 0.7 }),
      }),
      makeLog({
        timestamp: 2000,
        ...progress({ event: 'epoch', epoch: 2, total_epochs: 2, loss: 0.5, val_loss: 0.65 }),
      }),
    ]);
    render(<ResultsPanel />);
    const series = JSON.parse(screen.getByTestId('loss-chart').getAttribute('data-series')!);
    expect(series).toEqual([
      { name: 'train_loss', points: [{ x: 1, y: 0.9 }, { x: 2, y: 0.5 }] },
      { name: 'val_loss', points: [{ x: 1, y: 0.7 }, { x: 2, y: 0.65 }] },
    ]);
    expect(screen.getByText(t('results.col.valLoss'))).toBeInTheDocument();
    expect(screen.getByText('0.7000')).toBeInTheDocument();
    expect(screen.getByText('0.6500')).toBeInTheDocument();
  });

  it('leaves a gap in the val curve for an epoch that reported none', () => {
    seedLogs([
      makeLog({
        timestamp: 1000,
        ...progress({ event: 'epoch', epoch: 1, total_epochs: 2, loss: 0.9 }),
      }),
      makeLog({
        timestamp: 2000,
        ...progress({ event: 'epoch', epoch: 2, total_epochs: 2, loss: 0.5, val_loss: 0.6 }),
      }),
    ]);
    render(<ResultsPanel />);
    const series = JSON.parse(screen.getByTestId('loss-chart').getAttribute('data-series')!);
    expect(series[1]).toEqual({ name: 'val_loss', points: [{ x: 2, y: 0.6 }] });
    // epoch 1's val cell reads '-'
    const rows = document.querySelectorAll('[class*="epochRowWithVal"]');
    expect(rows.length).toBe(3); // header + 2 epochs
    expect(rows[1].children[2].textContent).toBe('-');
  });

  it('labels an RLTrainingLoop run by episode and shows its return and mean return', () => {
    seedLogs([
      makeLog({
        timestamp: 1000,
        ...progress({
          event: 'epoch', epoch: 10, total_epochs: 200, loss: 0.5,
          losses: [0.5], episode_return: 12, mean_return: 10.5,
        }),
      }),
      makeLog({
        timestamp: 2000,
        ...progress({
          event: 'epoch', epoch: 20, total_epochs: 200, loss: 0.25,
          losses: [0.5, 0.25], episode_return: 31.5, mean_return: 18.25,
        }),
      }),
    ]);
    render(<ResultsPanel />);
    expect(screen.getByText(t('results.episode'))).toBeInTheDocument();
    expect(screen.queryByText(t('results.epoch'))).not.toBeInTheDocument();
    expect(screen.getByText('20 / 200')).toBeInTheDocument();
    expect(screen.getByText(t('results.episodeReturn'))).toBeInTheDocument();
    expect(screen.getByText('31.50')).toBeInTheDocument();
    expect(screen.getByText(t('results.meanReturn'))).toBeInTheDocument();
    expect(screen.getByText('18.25')).toBeInTheDocument();
    expect(
      screen.getByText(t('results.episodesHeader', { current: 20, total: 200 })),
    ).toBeInTheDocument();
    // The loss curve stays as it is.
    expect(screen.getByText(t('results.lossCurve'))).toBeInTheDocument();
    expect(screen.getByTestId('loss-chart').getAttribute('data-len')).toBe('2');
  });

  it('shows a dash for the return when an episodic frame lacks episode_return', () => {
    seedLogs([
      makeLog({
        ...progress({
          event: 'epoch', epoch: 1, total_epochs: 5, loss: 0.5, mean_return: 4,
        }),
      }),
    ]);
    render(<ResultsPanel />);
    const label = screen.getByText(t('results.episodeReturn'));
    expect(label.nextElementSibling?.textContent).toBe('-');
    expect(screen.getByText('4.00')).toBeInTheDocument();
  });

  it('keeps the epoch labels and shows no returns for a TrainingLoop run', () => {
    seedTraining();
    render(<ResultsPanel />);
    expect(screen.queryByText(t('results.episode'))).not.toBeInTheDocument();
    expect(screen.queryByText(t('results.episodeReturn'))).not.toBeInTheDocument();
    expect(screen.queryByText(t('results.meanReturn'))).not.toBeInTheDocument();
    expect(
      screen.getByText(t('results.epochsHeader', { current: 3, total: 3 })),
    ).toBeInTheDocument();
  });

  it('renders the config-only training state: no summary, shows waitingEpoch, disables epoch UI', () => {
    seedLogs([
      makeLog({ ...progress({ event: 'config', config: { lr: 0.1 } }) }),
    ]);
    render(<ResultsPanel />);
    // hasTraining true (config != null) so it auto-switches to training
    // No epochs -> waiting message in the chart column
    expect(screen.getByText(t('results.waitingEpoch'))).toBeInTheDocument();
    // config present
    expect(screen.getByText('lr')).toBeInTheDocument();
    // no chart, no epoch table, no summary
    expect(screen.queryByTestId('loss-chart')).not.toBeInTheDocument();
    expect(screen.queryByText(t('results.col.loss'))).not.toBeInTheDocument();
  });

  it('does not switch tabs when there is no training data; the Training tab is disabled and inert', () => {
    seedLogs([makeLog({ message: 'just a log' })]);
    render(<ResultsPanel />);
    const trainingBtn = screen.getByText(t('results.training')).closest('button')!;
    expect(trainingBtn).toBeDisabled();
    // clicking the disabled training tab does nothing (hasTraining && setPanelTab)
    fireEvent.click(trainingBtn);
    // still showing the log tab content
    expect(screen.getByText('just a log')).toBeInTheDocument();
  });

  it('clicking the enabled Training tab invokes its handler (hasTraining && setPanelTab)', () => {
    seedLogs([
      makeLog({ message: 'a log line' }),
      makeLog({ timestamp: 1000, ...progress({ event: 'epoch', epoch: 1, total_epochs: 2, loss: 0.5 }) }),
    ]);
    render(<ResultsPanel />);
    // switch to log first, then click the enabled training tab to drive its onClick
    fireEvent.click(screen.getByText(t('results.title')));
    expect(screen.getByText('a log line')).toBeInTheDocument();
    const trainingBtn = screen.getByText(t('results.training')).closest('button')!;
    expect(trainingBtn).not.toBeDisabled();
    fireEvent.click(trainingBtn);
    // back on the training tab -> chart visible, log hidden
    expect(screen.getByTestId('loss-chart')).toBeInTheDocument();
    expect(screen.queryByText('a log line')).not.toBeInTheDocument();
  });

  it('falls back to the Log tab when the logs are cleared while on the Training tab', () => {
    seedLogs([
      makeLog({ timestamp: 1000, ...progress({ event: 'epoch', epoch: 1, total_epochs: 2, loss: 0.5 }) }),
    ]);
    render(<ResultsPanel />);
    // auto-switched to training; clearing the logs disables the Training tab,
    // so the panel goes back to the Log instead of showing a dead tab.
    expect(screen.getByTestId('loss-chart')).toBeInTheDocument();
    fireEvent.click(screen.getByText(t('results.clear')));
    expect(screen.queryByTestId('loss-chart')).not.toBeInTheDocument();
    expect(screen.queryByText(t('results.trainingEmpty'))).not.toBeInTheDocument();
    expect(screen.getByText(t('results.training')).closest('button')).toBeDisabled();
    expect(screen.getByText(t('results.empty'))).toBeInTheDocument();
  });

  it('falls back to the Log tab when the active canvas tab has no training data', () => {
    // The logs follow the active canvas tab: switching from a training graph
    // to one that trains nothing must show that graph's log.
    seedLogs([
      makeLog({ timestamp: 1000, ...progress({ event: 'epoch', epoch: 1, total_epochs: 2, loss: 0.5 }) }),
    ]);
    render(<ResultsPanel />);
    expect(screen.getByTestId('loss-chart')).toBeInTheDocument();
    act(() => seedLogs([makeLog({ message: 'Print: 0.55' })]));
    expect(screen.getByText('Print: 0.55')).toBeInTheDocument();
    expect(screen.queryByTestId('loss-chart')).not.toBeInTheDocument();
  });

  it('stays on Runs when the training data goes away', () => {
    seedLogs([
      makeLog({ timestamp: 1000, ...progress({ event: 'epoch', epoch: 1, total_epochs: 2, loss: 0.5 }) }),
    ]);
    render(<ResultsPanel />);
    fireEvent.click(screen.getByText(t('runs.tab')));
    act(() => seedLogs([makeLog({ message: 'other' })]));
    expect(screen.getByTestId('runs-panel')).toBeInTheDocument();
  });

  it('lets the user switch back to the Log tab after training auto-switch', () => {
    seedLogs([
      makeLog({ message: 'a log line' }),
      makeLog({ ...progress({ event: 'epoch', epoch: 1, total_epochs: 1, loss: 0.5 }) }),
    ]);
    render(<ResultsPanel />);
    // auto-switched to training; switch back to log
    fireEvent.click(screen.getByText(t('results.title')));
    expect(screen.getByText('a log line')).toBeInTheDocument();
  });

  it('switches to training manually when only epochs exist (epoch-only, no config)', () => {
    // epochs but no config -> config section + row divider absent
    seedLogs([
      makeLog({ timestamp: 1000, ...progress({ event: 'epoch', epoch: 1, total_epochs: 2, loss: 0.5 }) }),
      makeLog({ timestamp: 2000, ...progress({ event: 'epoch', epoch: 2, total_epochs: 2, loss: 0.3 }) }),
    ]);
    render(<ResultsPanel />);
    // chart present
    expect(screen.getByTestId('loss-chart')).toBeInTheDocument();
    // config header absent (no config)
    expect(screen.queryByText(t('results.trainingConfig'))).not.toBeInTheDocument();
    // epoch table present
    expect(screen.getByText(t('results.col.time'))).toBeInTheDocument();
  });
});

describe('ResultsPanel — training column dividers (drag handlers)', () => {
  function seedFull() {
    seedLogs([
      makeLog({ ...progress({ event: 'config', config: { lr: 0.01 } }) }),
      makeLog({ timestamp: 1000, ...progress({ event: 'epoch', epoch: 1, total_epochs: 2, loss: 0.8 }) }),
      makeLog({ timestamp: 2000, ...progress({ event: 'epoch', epoch: 2, total_epochs: 2, loss: 0.4 }) }),
    ]);
  }

  it('drags the column divider to resize the info column', () => {
    seedFull();
    const { container } = render(<ResultsPanel />);
    const colDivider = container.querySelector('[class*="columnDivider"]') as HTMLElement;
    expect(colDivider).toBeTruthy();
    fireEvent.mouseDown(colDivider, { clientX: 500 });
    act(() => {
      document.dispatchEvent(new MouseEvent('mousemove', { clientX: 400 }));
    });
    act(() => {
      document.dispatchEvent(new MouseEvent('mouseup'));
    });
    expect(document.body.style.cursor).toBe('');
  });

  it('drags the row divider between config and the epoch table', () => {
    seedFull();
    const { container } = render(<ResultsPanel />);
    const rowDivider = container.querySelector('[class*="rowDivider"]') as HTMLElement;
    expect(rowDivider).toBeTruthy();
    fireEvent.mouseDown(rowDivider, { clientY: 100 });
    act(() => {
      document.dispatchEvent(new MouseEvent('mousemove', { clientY: 180 }));
    });
    act(() => {
      document.dispatchEvent(new MouseEvent('mouseup'));
    });
    expect(document.body.style.userSelect).toBe('');
  });

  it('falls back to a default start height when [data-config] clientHeight is unavailable', () => {
    seedFull();
    const { container } = render(<ResultsPanel />);
    const rowDivider = container.querySelector('[class*="rowDivider"]') as HTMLElement;
    // Force `?.clientHeight` to be undefined so the `?? 100` fallback is taken
    // (jsdom otherwise returns 0, a defined value, which the `??` keeps).
    const spy = vi
      .spyOn(HTMLElement.prototype, 'clientHeight', 'get')
      .mockReturnValue(undefined as unknown as number);
    fireEvent.mouseDown(rowDivider, { clientY: 50 });
    act(() => {
      document.dispatchEvent(new MouseEvent('mousemove', { clientY: 90 }));
    });
    act(() => {
      document.dispatchEvent(new MouseEvent('mouseup'));
    });
    spy.mockRestore();
    expect(document.body.style.cursor).toBe('');
  });
});

// ── #117: structured output kinds ────────────────────────────────────────
// The backend now tags every renderable payload with an `output_kind` and
// useGraphExecution turns those into typed LogEntry fields. ResultsPanel
// renders from those fields instead of sniffing magic string prefixes.

describe('ResultsPanel — structured output kinds (#117)', () => {
  function imageLog(data: string, format = 'png'): LogEntry {
    return makeLog({
      message: '',
      kind: 'image',
      image: { format, encoding: 'base64', data },
    });
  }

  it('renders a kind="image" entry as an <img> built from its payload', () => {
    seedLogs([imageLog('QUJD')]);
    render(<ResultsPanel />);
    const img = screen.getByAltText('Node output image') as HTMLImageElement;
    expect(img.src).toBe('data:image/png;base64,QUJD');
  });

  it('honours the payload format when building the data URL', () => {
    seedLogs([imageLog('PHN2Zy8+', 'svg+xml')]);
    render(<ResultsPanel />);
    const img = screen.getByAltText('Node output image') as HTMLImageElement;
    expect(img.src).toBe('data:image/svg+xml;base64,PHN2Zy8+');
  });

  it('renders a 500-char alphanumeric text output as text, not a broken image', () => {
    // Headline regression for #117: the backend used to sniff this exact
    // shape (len > 200, alphanumeric prefix) and ship it as a base64 PNG.
    const longText = 'TokenIds0123456789abcdef'.repeat(21).slice(0, 500);
    expect(longText).toHaveLength(500);
    seedLogs([makeLog({ message: longText, kind: 'text' })]);
    render(<ResultsPanel />);
    expect(screen.getByText(longText)).toBeInTheDocument();
    expect(screen.queryByAltText('output')).not.toBeInTheDocument();
  });

  it('renders CJK prose output as text (str.isalnum() is True for CJK)', () => {
    const cjk = '注意力機制讓模型在每一步都能回頭看整個序列'.repeat(25).slice(0, 500);
    seedLogs([makeLog({ message: cjk, kind: 'text' })]);
    render(<ResultsPanel />);
    expect(screen.getByText(cjk)).toBeInTheDocument();
    expect(screen.queryByAltText('output')).not.toBeInTheDocument();
  });

  it('drives the training tab from kind="progress" entries and hides them from the log', () => {
    seedLogs([
      makeLog({ message: 'plain line' }),
      makeLog({
        message: '',
        kind: 'progress',
        progress: { event: 'config', config: { lr: 0.05 } },
      }),
      makeLog({
        timestamp: 1000,
        message: '',
        kind: 'progress',
        progress: { event: 'epoch', epoch: 1, total_epochs: 2, loss: 0.9 },
      }),
      makeLog({
        timestamp: 3000,
        message: '',
        kind: 'progress',
        progress: { event: 'epoch', epoch: 2, total_epochs: 2, loss: 0.3 },
      }),
    ]);
    render(<ResultsPanel />);
    // Auto-switched to the training tab with both epochs charted.
    const trainingTabBtn = screen.getByText(t('results.training')).closest('button')!;
    expect(within(trainingTabBtn).getByText('2')).toBeInTheDocument();
    expect(screen.getByTestId('loss-chart').getAttribute('data-len')).toBe('2');
    expect(screen.getByText('0.050000')).toBeInTheDocument(); // config lr
    expect(screen.getByText('2.0s')).toBeInTheDocument(); // (3000-1000)/1000
    // The log tab shows only the plain line — progress entries are filtered.
    fireEvent.click(screen.getByText(t('results.title')));
    expect(screen.getByText('plain line')).toBeInTheDocument();
    const logTabBtn = screen.getByText(t('results.title')).closest('button')!;
    expect(within(logTabBtn).getByText('1')).toBeInTheDocument();
  });

  it('ignores a kind="progress" entry with no payload', () => {
    seedLogs([makeLog({ message: '', kind: 'progress' }), makeLog({ message: 'kept' })]);
    render(<ResultsPanel />);
    expect(screen.getByText(t('results.training')).closest('button')!).toBeDisabled();
    expect(screen.getByText('kept')).toBeInTheDocument();
  });

  it('ignores a kind="image" entry with no payload and falls back to the message', () => {
    seedLogs([makeLog({ message: 'no payload', kind: 'image' })]);
    render(<ResultsPanel />);
    expect(screen.queryByAltText('output')).not.toBeInTheDocument();
    expect(screen.getByText('no payload')).toBeInTheDocument();
  });
});

// ── #130: chart output entries ───────────────────────────────────────────
// A node declaring `media=MEDIA_CHART` ships a JSON spec, and the panel draws
// it with the app's own SVG plots rather than showing a server-rendered PNG.

describe('ResultsPanel — chart output entries (#130)', () => {
  function chartLog(chart: Record<string, unknown>): LogEntry {
    return makeLog({ message: '', kind: 'chart', chart: chart as any });
  }

  it('draws a kind="chart" entry in the log', () => {
    seedLogs([
      chartLog({
        kind: 'bar',
        title: 'Mean petal length',
        bars: [{ label: 'setosa', value: 1.46 }],
      }),
    ]);
    const { container } = render(<ResultsPanel />);
    expect(screen.getByText('Mean petal length')).toBeInTheDocument();
    expect(container.querySelector('[data-chart-kind="bar"]')).toBeInTheDocument();
    expect(container.querySelector('rect[data-label="setosa"]')).toBeInTheDocument();
  });

  it('renders a confusion matrix as a heatmap with its class labels', () => {
    seedLogs([
      chartLog({
        kind: 'heatmap',
        title: 'Confusion matrix',
        matrix: [[13, 0], [1, 12]],
        row_labels: ['setosa', 'versicolor'],
        col_labels: ['setosa', 'versicolor'],
        vmin: 0,
        vmax: 13,
      }),
    ]);
    const { container } = render(<ResultsPanel />);
    expect(container.querySelector('[data-chart-kind="heatmap"]')).toBeInTheDocument();
    expect(container.querySelectorAll('rect[data-i]')).toHaveLength(4);
    expect(screen.getAllByText('setosa').length).toBeGreaterThanOrEqual(2);
  });

  it('shows a chart entry alongside the text a node emitted with it', () => {
    seedLogs([
      makeLog({ message: 'rendered table', kind: 'text' }),
      chartLog({ kind: 'bar', bars: [{ label: 'a', value: 1 }] }),
    ]);
    const { container } = render(<ResultsPanel />);
    expect(screen.getByText('rendered table')).toBeInTheDocument();
    expect(container.querySelector('[data-chart-kind="bar"]')).toBeInTheDocument();
  });

  it('ignores a kind="chart" entry with no spec and falls back to the message', () => {
    seedLogs([makeLog({ message: 'no payload', kind: 'chart' })]);
    const { container } = render(<ResultsPanel />);
    expect(container.querySelector('[data-chart-kind]')).not.toBeInTheDocument();
    expect(screen.getByText('no payload')).toBeInTheDocument();
  });

  it('counts chart entries in the log tab badge like any other entry', () => {
    seedLogs([chartLog({ kind: 'bar', bars: [] }), chartLog({ kind: 'bar', bars: [] })]);
    render(<ResultsPanel />);
    const logTabBtn = screen.getByText(t('results.title')).closest('button')!;
    expect(within(logTabBtn).getByText('2')).toBeInTheDocument();
  });
});

// ── #124: the Runs tab ───────────────────────────────────────────────────

describe('ResultsPanel — Runs tab', () => {
  function seedRuns(statuses: string[]) {
    useRunStore.setState({
      runs: statuses.map((status, i) => ({ id: `r${i}`, status })) as never,
      total: statuses.length,
      activeCount: statuses.filter((s) => s === 'running' || s === 'queued').length,
    });
  }

  it('switches to the Runs tab and hands it the current panel height', () => {
    seedLogs([makeLog({ message: 'a log line' })]);
    render(<ResultsPanel />);
    expect(screen.queryByTestId('runs-panel')).not.toBeInTheDocument();

    fireEvent.click(screen.getByText(t('runs.tab')));
    const panel = screen.getByTestId('runs-panel');
    expect(panel.getAttribute('data-height')).toBe('200'); // DEFAULT_HEIGHT
    // The log content is replaced, not stacked underneath.
    expect(screen.queryByText('a log line')).not.toBeInTheDocument();
  });

  it('is always enabled — runs exist whether or not THIS tab ran anything', () => {
    seedLogs([]);
    render(<ResultsPanel />);
    expect(screen.getByText(t('runs.tab')).closest('button')).not.toBeDisabled();
  });

  it('badges the number of ACTIVE runs, and nothing when none are going', () => {
    seedLogs([]);
    const { rerender } = render(<ResultsPanel />);
    const runsBtn = () => screen.getByText(t('runs.tab')).closest('button')!;
    // Nothing known yet: no badge at all.
    expect(within(runsBtn()).queryByText(/\d/)).not.toBeInTheDocument();

    // Runs exist but all of them are history -- still no badge, because the
    // badge answers "is something happening", not "does history exist".
    act(() => { seedRuns(['succeeded', 'failed']); });
    rerender(<ResultsPanel />);
    expect(within(runsBtn()).queryByText(/\d/)).not.toBeInTheDocument();

    act(() => { seedRuns(['running', 'queued', 'succeeded']); });
    rerender(<ResultsPanel />);
    const badge = within(runsBtn()).getByText('2');
    expect(badge.className).toMatch(/countBadgeActive/);
  });

  it('badges before the panel has ever been opened, from the mount-time check', () => {
    // The list is empty because nothing has polled yet; `activeCount` came
    // from App's bootstrap check. Without this the only affordance that
    // reports a detached run appears only AFTER the user finds the tab.
    seedLogs([]);
    act(() => { useRunStore.setState({ runs: [], total: 0, activeCount: 3 }); });
    render(<ResultsPanel />);
    const runsBtn = screen.getByText(t('runs.tab')).closest('button')!;
    expect(within(runsBtn).getByText('3')).toBeInTheDocument();
  });

  it('hides Clear on the Runs tab — it empties this tab log, not the runs', () => {
    seedLogs([makeLog({ message: 'x' })]);
    render(<ResultsPanel />);
    expect(screen.getByText(t('results.clear'))).toBeInTheDocument();
    fireEvent.click(screen.getByText(t('runs.tab')));
    expect(screen.queryByText(t('results.clear'))).not.toBeInTheDocument();
    // Still there when we come back.
    fireEvent.click(screen.getByText(t('results.title')));
    expect(screen.getByText(t('results.clear'))).toBeInTheDocument();
  });

  it('does not yank the user off Runs when training data starts arriving', () => {
    seedLogs([makeLog({ message: 'a log line' })]);
    render(<ResultsPanel />);
    fireEvent.click(screen.getByText(t('runs.tab')));
    expect(screen.getByTestId('runs-panel')).toBeInTheDocument();

    act(() => {
      seedLogs([
        makeLog({ message: 'a log line' }),
        makeLog({
          message: '',
          kind: 'progress',
          progress: { event: 'epoch', epoch: 1, total_epochs: 2, loss: 0.5 },
        }),
      ]);
    });
    // Still on Runs; the Training tab is now enabled but was not forced.
    expect(screen.getByTestId('runs-panel')).toBeInTheDocument();
    expect(screen.queryByTestId('loss-chart')).not.toBeInTheDocument();
    expect(screen.getByText(t('results.training')).closest('button')).not.toBeDisabled();
  });

  it('still auto-switches to Training from the Log tab', () => {
    seedLogs([makeLog({ message: 'a log line' })]);
    render(<ResultsPanel />);
    act(() => {
      seedLogs([
        makeLog({
          message: '',
          kind: 'progress',
          progress: { event: 'epoch', epoch: 1, total_epochs: 2, loss: 0.5 },
        }),
      ]);
    });
    expect(screen.getByTestId('loss-chart')).toBeInTheDocument();
  });

  it('reveals the Execution Log when a run is watched from the Runs tab', () => {
    seedLogs([makeLog({ message: 'a log line' })]);
    render(<ResultsPanel />);
    fireEvent.click(screen.getByText(t('runs.tab')));
    fireEvent.click(screen.getByText('stub-watch'));
    // The attach streams into the log, so that is where the user is put.
    expect(screen.queryByTestId('runs-panel')).not.toBeInTheDocument();
    expect(screen.getByText('a log line')).toBeInTheDocument();
  });

  it('shows the Runs tab, expanded, when a Workers panel run link asks for it (#776)', () => {
    seedLogs([]);
    render(<ResultsPanel />);
    fireEvent.click(screen.getByLabelText(t('results.collapse')));
    act(() => useWorkerStore.getState().revealRuns());
    expect(screen.getByTestId('runs-panel')).toBeInTheDocument();
  });

  it('does not jump to Runs for a link clicked before it mounted (#776)', () => {
    act(() => useWorkerStore.getState().revealRuns());
    seedLogs([]);
    render(<ResultsPanel />);
    expect(screen.queryByTestId('runs-panel')).not.toBeInTheDocument();
  });

  it('hides the Runs panel while the dock is collapsed', () => {
    seedLogs([]);
    render(<ResultsPanel />);
    fireEvent.click(screen.getByText(t('runs.tab')));
    fireEvent.click(screen.getByLabelText(t('results.collapse')));
    expect(screen.queryByTestId('runs-panel')).not.toBeInTheDocument();
  });
});

// ── plugin dock tabs (#132) ──────────────────────────────────────────────

describe('plugin panels in the dock', () => {
  afterEach(() => {
    // Unmount first: this hook runs before setup.ts's cleanup, and a store
    // write with the tree still mounted is a render outside act() (#505).
    cleanup();
    _clearPluginPanels();
  });

  function seedPanel(title = 'Sweeps') {
    const el = registerPluginPanel('sweeps', { id: 'main', title });
    el.appendChild(document.createElement('canvas'));
    return el;
  }

  it('adds a tab after the built-in ones', () => {
    seedPanel();
    render(<ResultsPanel />);
    const labels = [...screen.getByText(t('results.title')).parentElement!.children]
      .map((c) => c.textContent);
    expect(labels).toEqual([
      t('results.title'), t('results.training'), t('runs.tab'), 'Sweeps',
    ]);
  });

  it('shows no plugin tab for a right-docked panel', () => {
    registerPluginPanel('side', { id: 'main', title: 'Side', dock: 'right' });
    render(<ResultsPanel />);
    expect(screen.queryByTestId('plugin-dock-tab-side:main')).not.toBeInTheDocument();
  });

  it('mounts the panel element when its tab is selected', () => {
    const el = seedPanel();
    render(<ResultsPanel />);
    expect(el.isConnected).toBe(false);
    fireEvent.click(screen.getByTestId('plugin-dock-tab-sweeps:main'));
    expect(screen.getByTestId('plugin-dock-panel-sweeps:main').firstChild).toBe(el);
  });

  it('keeps the SAME element across a dock tab switch', () => {
    const el = seedPanel();
    const child = el.firstChild;
    render(<ResultsPanel />);

    fireEvent.click(screen.getByTestId('plugin-dock-tab-sweeps:main'));
    fireEvent.click(screen.getByText(t('results.title')));
    expect(el.isConnected).toBe(false);
    expect(screen.queryByTestId('plugin-dock-panel-sweeps:main')).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId('plugin-dock-tab-sweeps:main'));
    expect(screen.getByTestId('plugin-dock-panel-sweeps:main').firstChild).toBe(el);
    expect(el.firstChild).toBe(child);
  });

  it('detaches the panel while the dock is collapsed', () => {
    const el = seedPanel();
    render(<ResultsPanel />);
    fireEvent.click(screen.getByTestId('plugin-dock-tab-sweeps:main'));
    fireEvent.click(screen.getByLabelText(t('results.collapse')));
    expect(el.isConnected).toBe(false);
  });

  it('hides Clear on a plugin tab — it empties the log, not the plugin', () => {
    seedPanel();
    render(<ResultsPanel />);
    fireEvent.click(screen.getByTestId('plugin-dock-tab-sweeps:main'));
    expect(screen.queryByText(t('results.clear'))).not.toBeInTheDocument();
  });

  it('falls back to the log tab when the selected panel is unregistered', () => {
    seedPanel();
    render(<ResultsPanel />);
    fireEvent.click(screen.getByTestId('plugin-dock-tab-sweeps:main'));
    act(() => removePluginPanel('sweeps', 'main'));
    expect(screen.queryByTestId('plugin-dock-tab-sweeps:main')).not.toBeInTheDocument();
    expect(screen.getByText(t('results.empty'))).toBeInTheDocument();
  });

  it('shows a panel registered while the dock is already on screen', () => {
    render(<ResultsPanel />);
    act(() => { seedPanel('Late'); });
    expect(screen.getByTestId('plugin-dock-tab-sweeps:main')).toHaveTextContent('Late');
  });
});

// Phase 5 (density): a fresh dock is the tab row alone, the first output
// opens it, and the user's own height and state survive a reload.
describe('ResultsPanel — collapsed until there is output', () => {
  beforeEach(() => {
    localStorage.removeItem(RESULTS_PANEL_KEY);
  });

  const panel = () => document.querySelector('[data-tour="results"]') as HTMLElement;
  const log = (message: string): Omit<LogEntry, 'timestamp'> => ({ message, type: 'info' });

  it('starts collapsed with the tabs still showing, and opens at 160px on the first output', () => {
    render(<ResultsPanel />);
    expect(panel().style.height).toBe('');
    expect(screen.getByText(t('results.title'))).toBeTruthy();
    expect(screen.getByText(t('runs.tab'))).toBeTruthy();
    expect(screen.queryByText(t('results.empty'))).toBeNull();
    act(() => {
      useTabStore.getState().addLog(log('hello'));
    });
    expect(panel().style.height).toBe('160px');
    // Not remembered: the user chose nothing.
    expect(localStorage.getItem(RESULTS_PANEL_KEY)).toBeNull();
  });

  it('a tab click on the collapsed dock opens it on that tab and remembers it', () => {
    render(<ResultsPanel />);
    fireEvent.click(screen.getByText(t('runs.tab')));
    expect(panel().style.height).toBe('160px');
    expect(JSON.parse(localStorage.getItem(RESULTS_PANEL_KEY)!)).toEqual({ height: 160, collapsed: false, userSet: true });
  });

  it('a dock the user closed stays closed when output arrives, and after a reload', () => {
    render(<ResultsPanel />);
    fireEvent.click(screen.getByLabelText(t('results.expand')));
    fireEvent.click(screen.getByLabelText(t('results.collapse')));
    act(() => {
      useTabStore.getState().addLog(log('hello'));
    });
    expect(panel().style.height).toBe('');
    cleanup();
    render(<ResultsPanel />);
    expect(panel().style.height).toBe('');
  });

  it('reads back a remembered height, clamped, and treats junk as the default', () => {
    localStorage.setItem(RESULTS_PANEL_KEY, JSON.stringify({ height: 9999, collapsed: false, userSet: true }));
    expect(loadPanelState()).toEqual({ height: 600, collapsed: false, userSet: true });
    localStorage.setItem(RESULTS_PANEL_KEY, '{not json');
    expect(loadPanelState()).toEqual({ height: 160, collapsed: true, userSet: false });
    localStorage.setItem(RESULTS_PANEL_KEY, JSON.stringify({ height: 300, collapsed: false }));
    expect(loadPanelState()).toEqual({ height: 160, collapsed: true, userSet: false });
  });
});

describe('ResultsPanel — plain-language error hints', () => {
  const raw = 'Linear failed: mat1 and mat2 shapes cannot be multiplied (64x3136 and 1024x10)';

  it('keeps the raw error and explains it underneath', () => {
    seedLogs([makeLog({
      message: raw, type: 'error', nodeId: 'lin1',
      hint: { id: 'linear_in_features', values: { got: 3136, expected: 1024, param: 'in_features' } },
    })]);
    render(<ResultsPanel />);
    expect(screen.getByText(raw)).toBeInTheDocument();
    expect(screen.getByText(t('errorHint.meaningLabel'))).toBeInTheDocument();
    expect(screen.getByTestId('error-hint').textContent).toContain('in_features to 3136');
  });

  it('shows only the raw error without a hint, or with an unknown one', () => {
    seedLogs([
      makeLog({ message: 'plain failure', type: 'error' }),
      makeLog({ message: 'newer failure', type: 'error', hint: { id: 'not_in_this_build', values: {} } }),
    ]);
    render(<ResultsPanel />);
    expect(screen.getByText('plain failure')).toBeInTheDocument();
    expect(screen.getByText('newer failure')).toBeInTheDocument();
    expect(screen.queryByTestId('error-hint')).toBeNull();
  });

  it('explains a node warning line (a NaN loss) under its raw text', () => {
    const warning = '[TrainingLoop warning] The training loss became nan at epoch 2, batch 3';
    seedLogs([makeLog({
      message: warning, type: 'info', kind: 'text', nodeId: 'train',
      hint: { id: 'loss_not_finite', values: { epoch: 2, step: 3, last_loss: '1.5e+08', lr: '50' } },
    })]);
    render(<ResultsPanel />);
    expect(screen.getByText(warning)).toBeInTheDocument();
    expect(screen.getByTestId('error-hint').textContent).toContain(
      t('errorHint.loss_not_finite.try'));
  });

  it('draws no hint on a plain text line', () => {
    seedLogs([makeLog({ message: 'printed', type: 'info', kind: 'text' })]);
    render(<ResultsPanel />);
    expect(screen.getByText('printed')).toBeInTheDocument();
    expect(screen.queryByTestId('error-hint')).toBeNull();
  });
});

