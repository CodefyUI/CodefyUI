import { Suspense, useEffect } from 'react';
import { ReactFlowProvider } from '@xyflow/react';
import { Toolbar } from './components/Toolbar/Toolbar';
import { WelcomeToolbar } from './components/Toolbar/WelcomeToolbar';
import { TabBar } from './components/TabBar/TabBar';
import { WelcomeScreen } from './components/Welcome/WelcomeScreen';
import { NodePalette } from './components/Sidebar/NodePalette';
import { FlowCanvas } from './components/Canvas/FlowCanvas';
import { NodeConfigPanel } from './components/ConfigPanel/NodeConfigPanel';
import { InspectorPanel } from './components/InspectorPanel/InspectorPanel';
import { ResultsPanel } from './components/ResultsPanel/ResultsPanel';
import { PresetConfigModal } from './components/PresetModal/PresetConfigModal';
import { NodeDetailModal } from './components/NodeDetailModal/NodeDetailModal';
import { VizViewerModal } from './components/Nodes/VizViewerModal';
import { TemplateGalleryModal } from './components/TemplateGallery/TemplateGalleryModal';
import { PackCenterModal } from './components/PackCenter/PackCenterModal';
import { PluginCenterModal } from './components/PluginCenter/PluginCenterModal';
import { CustomNodeManagerModal } from './components/CustomNodeManager/CustomNodeManager';
import { GitDiffModal } from './components/SourceControl/GitDiffModal';
import { RestartOverlay } from './components/PackCenter/RestartOverlay';
import { WorkspaceLockOverlay } from './components/WorkspaceLock/WorkspaceLockOverlay';
import { settleAutosave } from './components/WorkspaceLock/settleAutosave';
import { ToastContainer } from './components/shared/Toast';
import { ShortcutsModal } from './components/shared/ShortcutsModal';
import { useWorkerStore } from './store/workerStore';
import { useStudyStore } from './store/studyStore';
import { GuideTour } from './components/Guide/GuideTour';
import { DialogContainer } from './components/shared/DialogContainer';
import { ProjectNotices } from './components/Projects/ProjectNotices';
import { lazyRetry } from './components/shared/lazyRetry';
import { PluginHost } from './plugins/PluginHost';
import { PluginRightPanels, usePluginPanels } from './components/PluginPanels/PluginPanels';
import { PluginSideDock } from './components/PluginPanels/PluginSideDock';
import { useTabStore } from './store/tabStore';
import { useUIStore } from './store/uiStore';
import { useKeyboardShortcuts } from './hooks/useKeyboardShortcuts';
import { useSidebarYieldsToSidePanel } from './hooks/useSidebarYieldsToSidePanel';
import { fetchHealth } from './api/rest';
import { useProjectStore } from './store/projectStore';
import { useRunStore } from './store/runStore';
import { startWorkspaceLock } from './utils/workspaceLock';
import styles from './App.module.css';

// #554: one browser tab edits the workspace; this page asks whether it is the
// one before anything can save. At import rather than in an effect: the tab
// store above starts reading IndexedDB as soon as it loads, and its first
// autosave can fire before the first effect runs, so a page that turns out
// read-only would already have written. Saves made before the answer wait
// for it (see `tabPersistence`). `settleAutosave` is what this page waits on
// before it hands editing to another one.
startWorkspaceLock({ flush: settleAutosave });

// The user's font-size choice, as a multiplier on the root size. Every size
// token in `styles/tokens.css` is a rem, so this scales the whole app.
//
// These used to be absolute pixel roots — 12px / (unset) / 20px — where the
// unset "default" fell through to App.css's viewport clamp. Absolute values
// fight the viewport instead of composing with it: a flat root that suits a
// 1366px laptop makes a 2560px monitor render *smaller* than it did before,
// which is the opposite of the point. A multiplier keeps the window-size
// response and layers the preference on top.
//
// Small is a deliberate density trade for people who want more on screen, not
// an accessibility setting. It is the one setting where the 12px secondary-text
// floor in tokens.css does not hold — badge text lands near 10px on a small
// window — which is the cost of asking for more on screen.
const FONT_SCALE: Record<string, string> = {
  small: '0.92',
  default: '1',
  large: '1.15',
};

function RightColumn() {
  const selectedNodeId = useTabStore(
    (s) => s.tabs.find((t) => t.id === s.activeTabId)?.selectedNodeId ?? null,
  );
  const activeSegment = useTabStore(
    (s) => s.tabs.find((t) => t.id === s.activeTabId)?.activeSegment ?? null,
  );
  const hasSelection = selectedNodeId !== null;
  const hasSegment = activeSegment !== null;
  // A right-docked plugin panel (#132) is a standing section, not a reaction
  // to a selection, so it keeps the column alive on its own. Without this the
  // column would vanish the moment the user clicked empty canvas, taking a
  // plugin's panel with it.
  const hasPluginPanels = usePluginPanels('right').length > 0;

  if (!hasSelection && !hasSegment && !hasPluginPanels) return null;

  return (
    <div className={styles.rightColumn} data-tour="node-panel">
      {hasSelection && <NodeConfigPanel />}
      {(hasSelection || hasSegment) && <InspectorPanel />}
      <PluginRightPanels />
    </div>
  );
}

/**
 * The Workers panel (#776) in a chunk of its own, loaded the first time it
 * opens: it is reached from a button, and keeping it out of the entry chunk
 * leaves room under the 500 kB build limit. `workerStore` stays in the main
 * chunk, since the Runs panel, Settings and `isAnyModalOpen` read it.
 */
const WorkersPanel = lazyRetry(
  () => import('./components/Workers/WorkersPanel').then((module) => module.WorkersPanel),
  () => useWorkerStore.getState().closePanel(),
);

/** Mounts the lazy Workers panel only while it is open. */
function WorkersPanelSlot() {
  const open = useWorkerStore((s) => s.panelOpen);
  if (!open) return null;
  return (
    <Suspense fallback={null}>
      <WorkersPanel />
    </Suspense>
  );
}

/**
 * The layers editor (a model node's "Edit layers"), lazy like the Workers
 * panel: opened from a node, never on the first screen, and at ~30 kB the
 * largest modal the entry chunk carried. Phase 4A's project code pushed the
 * entry chunk past the 500 kB build limit; this brings it back under.
 */
const LayersEditorModal = lazyRetry(
  () => import('./components/LayersEditor/LayersEditorModal')
    .then((module) => module.LayersEditorModal),
  () => useTabStore.getState().closeLayersModal(),
);

/** Mounts the lazy layers editor only while the active tab has it open. */
function LayersEditorSlot() {
  const open = useTabStore((s) =>
    (s.tabs.find((t) => t.id === s.activeTabId)?.layersModalNodeId ?? null) !== null);
  if (!open) return null;
  return (
    <Suspense fallback={null}>
      <LayersEditorModal />
    </Suspense>
  );
}

/**
 * The Studies panel (#343), lazy like the Workers panel: reached from the
 * Runs panel's Studies button, and kept out of the entry chunk.
 */
const StudiesPanel = lazyRetry(
  () => import('./components/Studies/StudiesPanel').then((module) => module.StudiesPanel),
  () => useStudyStore.getState().closePanel(),
);

/** Mounts the lazy Studies panel only while it is open. */
function StudiesPanelSlot() {
  const open = useStudyStore((s) => s.panelOpen);
  if (!open) return null;
  return (
    <Suspense fallback={null}>
      <StudiesPanel />
    </Suspense>
  );
}

/**
 * The editor surface for whichever tab is active.
 *
 * Exactly ONE of these is ever mounted (#125). Before, App rendered a
 * TabContent per tab and hid the inactive ones with `display: none` — five
 * tabs of a 200-node graph meant a thousand mounted node components, five
 * React Flow stores each re-diffing on every store commit, and five copies
 * of the palette and panels re-rendering in lockstep. Worse, every one of
 * those hidden canvases rendered the ACTIVE tab's nodes anyway (each child
 * selects by `activeTabId`, not by its own tab), so the duplicates were not
 * even showing different graphs.
 *
 * It is rendered WITHOUT a `key` on purpose: React then reuses this instance
 * across tab switches, so the `<ReactFlowProvider>` (and the node
 * measurements, panel sizes and palette state inside it) survives the
 * switch instead of being torn down and rebuilt. The one thing that model
 * does not carry across for free is the viewport — a single provider has a
 * single pan/zoom — so FlowCanvas hands it over explicitly per tab.
 */
function TabContent({ tabId }: { tabId: string }) {
  return (
    <div className={styles.tabContent}>
      <div className={styles.tabInner}>
        <ReactFlowProvider>
          <NodePalette />
          <div className={styles.canvasHost} data-tour="canvas">
            <div className={styles.canvasFill}>
              <FlowCanvas tabId={tabId} />
            </div>
          </div>
          <RightColumn />
        </ReactFlowProvider>
      </div>
      <ResultsPanel />
    </div>
  );
}

function App() {
  useKeyboardShortcuts();
  useSidebarYieldsToSidePanel();
  const activeTabId = useTabStore((s) => s.activeTabId);
  const hasActiveTab = useTabStore((s) =>
    s.tabs.some((t) => t.id === s.activeTabId),
  );
  const fontSize = useUIStore((s) => s.fontSize);

  useEffect(() => {
    document.documentElement.style.setProperty(
      '--font-scale',
      FONT_SCALE[fontSize] ?? '1',
    );
    // For CSS that has to know the size in a media query, which cannot read
    // a custom property: the toolbar moves its secondary buttons into the
    // File menu at wider windows under Large (round 6 H7).
    document.documentElement.dataset.fontSize = fontSize;
  }, [fontSize]);

  useEffect(() => {
    let cancelled = false;
    fetchHealth()
      .then((h) => {
        if (cancelled) return;
        useProjectStore.getState().setProject(h.project);
        useTabStore.getState().rehydrateForProject(h.project);
        // The project id every write carries from now on (R3), the recent
        // projects and the .env status.
        void useProjectStore.getState().loadOverview();
      })
      .catch(() => {
        /* health unreachable -- stay in non-project defaults */
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // #124: a run outlives the page that started it, so a fresh load may open
  // onto training already in flight with nothing on screen saying so. One
  // non-blocking toast points at the Runs panel; `checkInProgress` is itself
  // idempotent per page load, which is what makes StrictMode's double mount
  // produce one toast rather than two.
  useEffect(() => {
    void useRunStore.getState().checkInProgress();
  }, []);

  return (
    <div className={styles.root}>
      {/* No tab open is a normal state since the last tab became closable, and
          both the header and the body answer it. `Toolbar` cannot be the one
          to: it reads the active tab's status, device and read-only flag from
          the top of its body, so mounting it with nothing active is a crash,
          and every control on it names a graph anyway. */}
      {hasActiveTab ? <Toolbar /> : <WelcomeToolbar />}
      <TabBar />
      {/* The side dock (apiVersion 6) is a column of its own beside
          everything under the tab bar, so it spans the Results panel; on a
          narrow window it floats over this row instead. */}
      <div className={styles.workArea}>
        {hasActiveTab ? <TabContent tabId={activeTabId} /> : <WelcomeScreen />}
        <PluginSideDock />
      </div>
      <PresetConfigModal />
      <LayersEditorSlot />
      <NodeDetailModal />
      <VizViewerModal />
      <TemplateGalleryModal />
      <PackCenterModal />
      <PluginCenterModal />
      <CustomNodeManagerModal />
      <GitDiffModal />
      <ToastContainer />
      <ShortcutsModal />
      <WorkersPanelSlot />
      <StudiesPanelSlot />
      <GuideTour />
      <DialogContainer />
      <ProjectNotices />
      <PluginHost />
      {/* Over everything but a server restart: a page that does not edit the
          workspace (#554) must not be edited, toasts and modals included. */}
      <WorkspaceLockOverlay />
      {/* Last, and above everything: while the server is being restarted under
          the page, nothing else on screen is still true. */}
      <RestartOverlay />
    </div>
  );
}

export default App;
