import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, waitFor, act } from '@testing-library/react';
import App from './App';
import { useTabStore } from './store/tabStore';
import { useUIStore } from './store/uiStore';
import { useProjectStore } from './store/projectStore';
import { useWorkerStore } from './store/workerStore';
import { useStudyStore } from './store/studyStore';
import { fetchHealth } from './api/rest';
import { startWorkspaceLock, _resetWorkspaceLockForTests } from './utils/workspaceLock';

// ── Mock heavy children so we test only App's composition logic ───────────────
// Each stub renders a stable testid so we can assert presence / counts.

vi.mock('./hooks/useKeyboardShortcuts', () => ({
  useKeyboardShortcuts: vi.fn(),
}));

vi.mock('./components/Toolbar/Toolbar', () => ({
  Toolbar: () => <div data-testid="toolbar" />,
}));
vi.mock('./components/Toolbar/WelcomeToolbar', () => ({
  WelcomeToolbar: () => <div data-testid="welcome-toolbar" />,
}));
vi.mock('./components/Welcome/WelcomeScreen', () => ({
  WelcomeScreen: () => <div data-testid="welcome-screen" />,
}));
vi.mock('./components/TabBar/TabBar', () => ({
  TabBar: () => <div data-testid="tabbar" />,
}));
vi.mock('./components/Sidebar/NodePalette', () => ({
  NodePalette: () => <div data-testid="node-palette" />,
}));
vi.mock('./components/Canvas/FlowCanvas', () => ({
  // Echoes the tabId prop so the single-mount tests can assert WHICH tab the
  // one mounted canvas is for.
  FlowCanvas: ({ tabId }: { tabId?: string }) => (
    <div data-testid="flow-canvas" data-tab-id={tabId} />
  ),
}));
vi.mock('./components/ConfigPanel/NodeConfigPanel', () => ({
  NodeConfigPanel: () => <div data-testid="config-panel" />,
}));
vi.mock('./components/InspectorPanel/InspectorPanel', () => ({
  InspectorPanel: () => <div data-testid="inspector-panel" />,
}));
vi.mock('./components/ResultsPanel/ResultsPanel', () => ({
  ResultsPanel: () => <div data-testid="results-panel" />,
}));
vi.mock('./components/PresetModal/PresetConfigModal', () => ({
  PresetConfigModal: () => <div data-testid="preset-modal" />,
}));
vi.mock('./components/LayersEditor/LayersEditorModal', () => ({
  LayersEditorModal: () => <div data-testid="layers-editor-modal" />,
}));
vi.mock('./components/NodeDetailModal/NodeDetailModal', () => ({
  NodeDetailModal: () => <div data-testid="node-detail-modal" />,
}));
vi.mock('./components/Nodes/VizViewerModal', () => ({
  VizViewerModal: () => <div data-testid="viz-viewer-modal" />,
}));
vi.mock('./components/SourceControl/GitDiffModal', () => ({
  GitDiffModal: () => <div data-testid="git-diff-modal" />,
}));
vi.mock('./components/CustomNodeManager/CustomNodeManager', () => ({
  CustomNodeManagerModal: () => <div data-testid="custom-node-manager-modal" />,
}));
vi.mock('./components/shared/Toast', () => ({
  ToastContainer: () => <div data-testid="toast-container" />,
}));
vi.mock('./components/Workers/WorkersPanel', () => ({
  WorkersPanel: () => <div data-testid="workers-panel" />,
}));
vi.mock('./components/Studies/StudiesPanel', () => ({
  StudiesPanel: () => <div data-testid="studies-panel" />,
}));
vi.mock('./components/shared/ShortcutsModal', () => ({
  ShortcutsModal: () => <div data-testid="shortcuts-modal" />,
}));
vi.mock('./components/shared/DialogContainer', () => ({
  DialogContainer: () => <div data-testid="dialog-container" />,
}));

// fetchHealth drives the bootstrap effect's project branch (App.tsx:87-101).
// Left unmocked, the real implementation's fetch() call rejects in jsdom (no
// server) and the effect's .catch swallows it silently, so that branch never
// ran under test. Mocking it here lets the non-project shape PIN the existing
// tests' behavior below (rather than it being accidental) and lets one
// dedicated test drive the project-mode rehydration path.
vi.mock('./api/rest', () => ({
  fetchHealth: vi.fn(),
}));
const mockedFetchHealth = vi.mocked(fetchHealth);

// #124: App's second bootstrap effect asks the run store whether anything is
// still training. Stubbed here for the same reason ResultsPanel is — this
// file tests composition, and the real store would pull the (mocked) REST
// module in for a list request nothing here is asserting.
const mockCheckInProgress = vi.fn(async () => 0);
vi.mock('./store/runStore', () => ({
  useRunStore: { getState: () => ({ checkInProgress: mockCheckInProgress }) },
}));

// ── Helpers ──────────────────────────────────────────────────────────────────

function resetToSingleTab() {
  useTabStore.setState({
    tabs: [],
    activeTabId: null as unknown as string,
    clipboard: null,
  });
  useTabStore.getState().addTab('Tab 1');
}

beforeEach(() => {
  useProjectStore.setState({ projectDir: null, projectName: null, loaded: false });
  resetToSingleTab();
  useUIStore.setState({
    fontSize: 'default', gitDiff: null, shortcutsModalOpen: false, customNodeManagerOpen: false,
  });
  document.documentElement.style.fontSize = '';
  localStorage.clear();
  // Default: non-project health shape, so the pre-existing tests below
  // exercise (and pin) the same bootstrap branch the real server takes
  // outside project mode, instead of silently skipping it.
  mockedFetchHealth.mockReset();
  mockedFetchHealth.mockResolvedValue({
    status: 'ok',
    // version / caches are read by the settings popover, not by App (#193
    // item 2); present here because HealthInfo now carries them.
    version: '2.2.0',
    nodes_loaded: 0,
    presets_loaded: 0,
    caches: {},
    project: null,
  });
});

afterEach(() => {
  vi.restoreAllMocks();
  document.documentElement.style.fontSize = '';
  localStorage.clear();
});

describe('App', () => {
  it('renders the top-level chrome (toolbar, tab bar, containers)', () => {
    render(<App />);
    expect(screen.getByTestId('toolbar')).toBeTruthy();
    expect(screen.getByTestId('tabbar')).toBeTruthy();
    expect(screen.getByTestId('toast-container')).toBeTruthy();
    expect(screen.getByTestId('dialog-container')).toBeTruthy();
  });

  // The dialogs are lazy chunks mounted only while their store flag is set
  // (the same flag each one returns null on), so a closed one is not in the
  // tree and an open one arrives once its chunk resolves. The diff window is
  // still mounted here rather than in the Source Control tab: the row that
  // opens it is inside a scrolling panel and this is a portal at the top of
  // the document, so it cannot live under the row.
  const openOnTab = (field: string) => () => useTabStore.setState((s) => ({
    tabs: s.tabs.map((t) => (t.id === s.activeTabId ? { ...t, [field]: 'n1' } : t)),
  }));
  it.each([
    ['preset-modal', openOnTab('presetModalNodeId')],
    ['node-detail-modal', openOnTab('nodeDetailNodeId')],
    ['viz-viewer-modal', openOnTab('vizModalNodeId')],
    ['git-diff-modal', () => useUIStore.setState({ gitDiff: {} as never })],
    ['shortcuts-modal', () => useUIStore.setState({ shortcutsModalOpen: true })],
    ['custom-node-manager-modal', () => useUIStore.setState({ customNodeManagerOpen: true })],
  ])('mounts %s lazily, only once it is opened', async (testId, open) => {
    render(<App />);
    expect(screen.queryByTestId(testId)).toBeNull();
    act(open);
    expect(await screen.findByTestId(testId)).toBeInTheDocument();
  });

  it('renders the canvas/palette/results for the single tab', () => {
    render(<App />);
    expect(screen.getByTestId('node-palette')).toBeTruthy();
    expect(screen.getByTestId('flow-canvas')).toBeTruthy();
    expect(screen.getByTestId('results-panel')).toBeTruthy();
  });

  // #125: only the ACTIVE tab's editor surface is mounted. It used to render
  // one TabContent per tab and hide the inactive ones with display:none,
  // which mounted every tab's canvas, palette and panels at once.
  it('mounts exactly one editor surface no matter how many tabs exist', () => {
    useTabStore.getState().addTab('Tab 2');
    useTabStore.getState().addTab('Tab 3'); // Tab 3 becomes active
    render(<App />);
    expect(screen.getAllByTestId('flow-canvas')).toHaveLength(1);
    expect(screen.getAllByTestId('node-palette')).toHaveLength(1);
    expect(screen.getAllByTestId('results-panel')).toHaveLength(1);
  });

  it('hands the active tab id to the mounted canvas and follows tab switches', () => {
    const first = useTabStore.getState().activeTabId;
    useTabStore.getState().addTab('Tab 2');
    const second = useTabStore.getState().activeTabId;

    render(<App />);
    expect(screen.getByTestId('flow-canvas').dataset.tabId).toBe(second);

    act(() => {
      useTabStore.getState().setActiveTab(first);
    });
    expect(screen.getByTestId('flow-canvas').dataset.tabId).toBe(first);
  });

  it('shows the welcome screen instead of the editor when no tab is active', () => {
    // Two ways to land here: the store is mid-rehydration and briefly names a
    // tab that is gone, or the user closed the last one. Both get the same
    // answer -- there is no graph, so there is no editor and no graph toolbar.
    useTabStore.setState({ activeTabId: 'missing' });
    render(<App />);
    expect(screen.queryByTestId('flow-canvas')).toBeNull();
    expect(screen.getByTestId('welcome-screen')).toBeTruthy();
  });

  it('swaps the graph toolbar for the welcome one when no tab is active', () => {
    // The editor toolbar reads the active tab from the top of its body, so it
    // must not be mounted at all here -- not merely rendered empty.
    render(<App />);
    expect(screen.getByTestId('toolbar')).toBeTruthy();
    expect(screen.queryByTestId('welcome-toolbar')).toBeNull();

    act(() => {
      useTabStore.getState().removeTab(useTabStore.getState().activeTabId);
    });
    expect(screen.queryByTestId('toolbar')).toBeNull();
    expect(screen.getByTestId('welcome-toolbar')).toBeTruthy();
    expect(screen.getByTestId('welcome-screen')).toBeTruthy();
    // The tab bar stays: its `+` is the other way back to an editor.
    expect(screen.getByTestId('tabbar')).toBeTruthy();
  });

  it('mounts the Custom Nodes manager once, at the root, not inside the toolbar that opens it', async () => {
    // Two buttons open it -- the graph toolbar's and the Custom tab's -- and
    // each used to draw a copy of its own, where the keyboard gate could not
    // see it (the Custom Nodes manager issue). The toolbar here is a stub that
    // draws nothing, so a manager on screen is the root's; and it stays
    // mounted when the graph toolbar itself goes (#472).
    useUIStore.setState({ customNodeManagerOpen: true });
    render(<App />);
    expect(await screen.findAllByTestId('custom-node-manager-modal')).toHaveLength(1);

    act(() => {
      useTabStore.getState().removeTab(useTabStore.getState().activeTabId);
    });
    expect(screen.queryByTestId('toolbar')).toBeNull();
    expect(screen.getAllByTestId('custom-node-manager-modal')).toHaveLength(1);
  });

  it('loads the layers editor only once a node opens it (a lazy chunk)', async () => {
    render(<App />);
    expect(screen.queryByTestId('layers-editor-modal')).toBeNull();
    const setOpen = (nodeId: string | null) => act(() => useTabStore.setState((s) => ({
      tabs: s.tabs.map((t) => (t.id === s.activeTabId ? { ...t, layersModalNodeId: nodeId } : t)),
    })));
    setOpen('n1');
    expect(await screen.findByTestId('layers-editor-modal')).toBeInTheDocument();
    setOpen(null);
    expect(screen.queryByTestId('layers-editor-modal')).toBeNull();
  });

  it('loads the Workers panel only once it opens (#776, a lazy chunk)', async () => {
    useWorkerStore.setState({ panelOpen: false });
    render(<App />);
    expect(screen.queryByTestId('workers-panel')).toBeNull();
    act(() => useWorkerStore.setState({ panelOpen: true }));
    expect(await screen.findByTestId('workers-panel')).toBeInTheDocument();
    act(() => useWorkerStore.setState({ panelOpen: false }));
    expect(screen.queryByTestId('workers-panel')).toBeNull();
  });

  it('loads the Studies panel only once it opens (#343, a lazy chunk)', async () => {
    useStudyStore.setState({ panelOpen: false });
    render(<App />);
    expect(screen.queryByTestId('studies-panel')).toBeNull();
    act(() => useStudyStore.setState({ panelOpen: true }));
    expect(await screen.findByTestId('studies-panel')).toBeInTheDocument();
    act(() => useStudyStore.setState({ panelOpen: false }));
    expect(screen.queryByTestId('studies-panel')).toBeNull();
  });

  // ── RightColumn conditional rendering ───────────────────────────────────────

  it('does not render the config panel or inspector when nothing is selected', () => {
    render(<App />);
    expect(screen.queryByTestId('config-panel')).toBeNull();
    expect(screen.queryByTestId('inspector-panel')).toBeNull();
  });

  it('renders both config panel and inspector when a node is selected', () => {
    const tabId = useTabStore.getState().activeTabId;
    useTabStore.setState({
      tabs: useTabStore.getState().tabs.map((t) =>
        t.id === tabId ? { ...t, selectedNodeId: 'node-1' } : t,
      ),
    });
    render(<App />);
    expect(screen.getByTestId('config-panel')).toBeTruthy();
    expect(screen.getByTestId('inspector-panel')).toBeTruthy();
  });

  it('renders only the inspector (not the config panel) when a segment is active but no node selected', () => {
    const tabId = useTabStore.getState().activeTabId;
    useTabStore.setState({
      tabs: useTabStore.getState().tabs.map((t) =>
        t.id === tabId
          ? {
              ...t,
              selectedNodeId: null,
              activeSegment: { id: 's1', headNodeId: 'a', tailNodeId: 'b' },
            }
          : t,
      ),
    });
    render(<App />);
    expect(screen.queryByTestId('config-panel')).toBeNull();
    expect(screen.getByTestId('inspector-panel')).toBeTruthy();
  });

  // ── Font-size effect ────────────────────────────────────────────────────────

  it('applies the small font scale to the document element', () => {
    // Small is a deliberate density trade for people who want more on screen,
    // not an accessibility setting. It is applied as a multiplier so it
    // composes with App.css's viewport clamp rather than replacing it.
    useUIStore.setState({ fontSize: 'small' });
    render(<App />);
    expect(
      document.documentElement.style.getPropertyValue('--font-scale'),
    ).toBe('0.92');
  });

  it('applies the large font scale to the document element', () => {
    useUIStore.setState({ fontSize: 'large' });
    render(<App />);
    expect(
      document.documentElement.style.getPropertyValue('--font-scale'),
    ).toBe('1.15');
  });

  it('applies a neutral scale for the default choice', () => {
    // The control used to write an absolute root px, where "default" cleared
    // the inline style and fell through to a `clamp(13.5px, ...)` in App.css
    // whose floor put the most-used size at 10.8px on a 1366px laptop. It is
    // now a multiplier over a clamp floored at 16px, so default means "no
    // adjustment" rather than "no value". Seed a different scale first to
    // prove the effect overwrites it rather than leaving the seeded value.
    document.documentElement.style.setProperty('--font-scale', '9');
    useUIStore.setState({ fontSize: 'default' });
    render(<App />);
    expect(
      document.documentElement.style.getPropertyValue('--font-scale'),
    ).toBe('1');
  });

  it('falls back to a neutral scale for an unknown font size value', () => {
    document.documentElement.style.setProperty('--font-scale', '9');
    // Drive an out-of-range value to hit the `?? '1'` fallback branch. It must
    // land on 1, not on an empty string: an empty custom property would make
    // the calc() in App.css invalid and collapse the root size.
    useUIStore.setState({ fontSize: 'weird' as never });
    render(<App />);
    expect(
      document.documentElement.style.getPropertyValue('--font-scale'),
    ).toBe('1');
  });

  it('reacts to font-size changes after mount', () => {
    const { rerender } = render(<App />);
    // beforeEach leaves fontSize at 'default', which applies a neutral scale.
    expect(
      document.documentElement.style.getPropertyValue('--font-scale'),
    ).toBe('1');
    act(() => {
      useUIStore.setState({ fontSize: 'large' });
    });
    rerender(<App />);
    expect(
      document.documentElement.style.getPropertyValue('--font-scale'),
    ).toBe('1.15');
  });

  it('invokes the keyboard shortcuts hook on mount', async () => {
    const { useKeyboardShortcuts } = await import('./hooks/useKeyboardShortcuts');
    render(<App />);
    expect(useKeyboardShortcuts).toHaveBeenCalled();
  });

  // #125 replaced the display:none toggle with mounting only the active tab,
  // so visibility is no longer an inline style to assert on. What survives of
  // the old contract is that switching tabs keeps exactly one surface up and
  // does NOT tear the ReactFlowProvider down (TabContent renders without a
  // `key`, so React reuses the instance across the switch).
  it('reuses the same TabContent instance across a tab switch', () => {
    const first = useTabStore.getState().activeTabId;
    useTabStore.getState().addTab('Tab 2');
    render(<App />);
    // TabContent renders without a `key`, so React reuses the instance --
    // and with it the ReactFlowProvider, node measurements and panel state --
    // rather than tearing the whole editor down on every switch. A remount
    // would have produced a different DOM node here.
    const canvasBefore = screen.getByTestId('flow-canvas');

    act(() => {
      useTabStore.getState().setActiveTab(first);
    });
    expect(screen.getAllByTestId('flow-canvas')).toHaveLength(1);
    expect(screen.getByTestId('flow-canvas')).toBe(canvasBefore);
    expect(canvasBefore.dataset.tabId).toBe(first);
  });

  // -- Health bootstrap -> per-project rehydration (Task 13 review gap, ID10) --
  // App's bootstrap effect calls setProject(h.project) then
  // rehydrateForProject(h.project) once fetchHealth resolves (App.tsx:90-94).
  // The tests above pin the non-project shape via the beforeEach default;
  // this one drives the project branch and asserts the tab store actually
  // rehydrated from the project-scoped localStorage key.
  it('rehydrates tabs for the resolved project once fetchHealth reports one', async () => {
    localStorage.setItem(
      'codefyui-tabs::/proj',
      JSON.stringify({
        activeTabId: 'p1',
        tabs: [{ id: 'p1', name: 'project-tab', nodes: [], edges: [] }],
      }),
    );
    mockedFetchHealth.mockResolvedValueOnce({
      status: 'ok',
      version: '2.2.0',
      nodes_loaded: 0,
      presets_loaded: 0,
      caches: {},
      project: '/proj',
    });
    render(<App />);
    await waitFor(() => {
      expect(useTabStore.getState().tabs.some((t) => t.name === 'project-tab')).toBe(true);
    });
    expect(useProjectStore.getState().projectDir).toBe('/proj');
  });

  // -- Runs still in progress (#124) --
  it('asks the run store for in-flight runs on mount', () => {
    mockCheckInProgress.mockClear();
    render(<App />);
    expect(mockCheckInProgress).toHaveBeenCalledTimes(1);
  });

  // -- One editing page per workspace (#554) --
  // jsdom has neither Web Locks nor an insecure origin, so the claim App
  // starts at import edits as before and the overlay stays out of the way in
  // every case above. This one swaps in a claim another page already holds.
  it('covers the app, empty workspace included, when another page edits', async () => {
    _resetWorkspaceLockForTests();
    try {
      await startWorkspaceLock({
        locks: { request: (_name, _options, callback) => Promise.resolve(callback(null)) },
        openChannel: null,
      }).decided();
      useTabStore.setState({ tabs: [], activeTabId: null as unknown as string });
      render(<App />);
      expect(screen.getByTestId('welcome-screen')).toBeTruthy();
      expect(screen.getByRole('alertdialog')).toBeTruthy();
      expect(screen.getByRole('button', { name: 'Edit here' })).toBeTruthy();
    } finally {
      _resetWorkspaceLockForTests();
    }
  });
});
