import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTabStore, type LogEntry } from '../../store/tabStore';
import { useRunStore } from '../../store/runStore';
import { useWorkerStore } from '../../store/workerStore';
import { useUIStore } from '../../store/uiStore';
import { useI18n } from '../../i18n';
import { friendlyError } from '../../utils/errorMessages';
import { ErrorHint } from '../ErrorHint/ErrorHint';
import { LossChart, type ChartSeries } from './LossChart';
import { RunsPanel } from './RunsPanel';
import { ChartView } from '../shared/ChartView';
import { innerNodeLabel } from '../InspectorPanel/portCaptures';
import { PluginDockPanel, usePluginPanels } from '../PluginPanels/PluginPanels';
import styles from './ResultsPanel.module.css';

const MIN_HEIGHT = 80;
const MAX_HEIGHT = 600;
/** 160, not 200 (phase 5): the panel opens at this height the first time. */
export const DEFAULT_HEIGHT = 160;

/**
 * Where the dock's geometry is remembered (phase 5). `userSet` says the user
 * opened, closed or resized it themselves: until then the dock starts
 * collapsed and opens by itself at the first output; from then on their
 * choice is what every load starts from.
 */
export const RESULTS_PANEL_KEY = 'codefyui-results-panel';

interface StoredPanel {
  height: number;
  collapsed: boolean;
  userSet: boolean;
}

/** The remembered geometry, or the fresh default: collapsed, 160px, not set.
 * Unreadable or malformed storage is the default, never an error. */
export function loadPanelState(): StoredPanel {
  const fresh: StoredPanel = { height: DEFAULT_HEIGHT, collapsed: true, userSet: false };
  try {
    const raw = localStorage.getItem(RESULTS_PANEL_KEY);
    if (raw === null) return fresh;
    const value = JSON.parse(raw) as Partial<StoredPanel>;
    if (value.userSet !== true) return fresh;
    const height = typeof value.height === 'number' && Number.isFinite(value.height)
      ? Math.min(MAX_HEIGHT, Math.max(MIN_HEIGHT, Math.round(value.height)))
      : DEFAULT_HEIGHT;
    return { height, collapsed: value.collapsed === true, userSet: true };
  } catch {
    return fresh;
  }
}

function savePanelState(state: StoredPanel): void {
  try {
    localStorage.setItem(RESULTS_PANEL_KEY, JSON.stringify(state));
  } catch {
    /* not remembered: the next load starts from the default */
  }
}

/**
 * A plugin panel's tab is its registry key behind a `plugin:` prefix (#132).
 * The prefix, rather than the bare key, is what keeps the union closed and
 * narrowable — a plugin id can never collide with a built-in tab name.
 */
type PanelTab = 'log' | 'training' | 'runs' | `plugin:${string}`;

const PLUGIN_TAB_PREFIX = 'plugin:';

function pluginTabKey(tab: PanelTab): string | null {
  return tab.startsWith(PLUGIN_TAB_PREFIX)
    ? tab.slice(PLUGIN_TAB_PREFIX.length)
    : null;
}

function formatTimestamp(ts: number): string {
  const d = new Date(ts);
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}.${String(d.getMilliseconds()).padStart(3, '0')}`;
}

const LOG_TYPE_COLORS = {
  info: 'var(--status-info)',
  error: 'var(--status-error)',
  success: 'var(--status-success)',
} as const;

const LOG_TYPE_BG = {
  info: 'var(--info-wash)',
  error: 'var(--danger-wash)',
  success: 'var(--success-wash)',
} as const;

// Stable row keys (perf-fe-logs): a log trimmed from the front shifts every
// index, so an index key would hand every row a new entry and re-render all
// of them. The entry object itself never changes once appended.
const rowKeys = new WeakMap<LogEntry, number>();
let nextRowKey = 0;
function logRowKey(entry: LogEntry): number {
  let key = rowKeys.get(entry);
  if (key === undefined) {
    key = nextRowKey++;
    rowKeys.set(entry, key);
  }
  return key;
}

interface LogRowProps {
  entry: LogEntry;
  isExpanded: boolean;
  onToggle: (entry: LogEntry) => void;
  onSelectNode: (nodeId: string) => void;
}

/**
 * One Execution Log line. Memoized: an append re-renders the new row only,
 * not every line already on screen (perf-fe-logs).
 */
const LogRow = memo(function LogRow({ entry, isExpanded, onToggle, onSelectNode }: LogRowProps) {
  const { t } = useI18n();
  const isError = entry.type === 'error';
  const toggleLabel = isError
    ? t(isExpanded ? 'results.hideErrorDetails' : 'results.clickToExpand')
    : undefined;
  return (
    <div data-log-row="">
      <div
        className={`${styles.logEntry} ${isError ? styles.logEntryClickable : ''}`}
        style={{
          background: LOG_TYPE_BG[entry.type],
          borderLeft: `2px solid ${LOG_TYPE_COLORS[entry.type]}`,
        }}
        onClick={isError ? () => onToggle(entry) : undefined}
        title={toggleLabel}
      >
        {isError && (
          // Native keyboard activation bubbles to the same handler as clicking the row.
          <button
            type="button"
            className={styles.expandIcon}
            aria-expanded={isExpanded}
            aria-label={`${toggleLabel}: ${entry.message.slice(0, 100)}`}
          >
            {isExpanded ? '\u25BE' : '\u25B8'}
          </button>
        )}
        <span className={styles.timestamp}>
          {formatTimestamp(entry.timestamp)}
        </span>
        {entry.nodeId && (
          <button
            type="button"
            className={styles.nodeIdBadge}
            style={{ cursor: 'pointer' }}
            title={t('results.clickToHighlight')}
            onClick={(e) => {
              e.stopPropagation();
              onSelectNode(entry.nodeId!);
            }}
          >
            {String(entry.nodeId).slice(0, 8)}
            {/* The node inside the card that drew it (#559). */}
            {entry.innerNodeId && ` › ${innerNodeLabel(entry.nodeId, entry.innerNodeId)}`}
          </button>
        )}
        {entry.kind === 'chart' && entry.chart?.kind ? (
          <ChartView chart={entry.chart} className={styles.logChart} />
        ) : entry.kind === 'video' && entry.video?.url ? (
          // #310: same-origin reference served by /api/media with
          // a real Content-Type. A gif is an animated image, not
          // a <video> source — browsers refuse it there.
          entry.video.format === 'gif' ? (
            <img
              src={entry.video.url}
              alt={t('results.videoAlt')}
              className={styles.logVideo}
            />
          ) : (
            <video
              src={entry.video.url}
              controls
              loop
              preload="metadata"
              className={styles.logVideo}
            />
          )
        ) : entry.kind === 'image' && entry.image?.data ? (
          <img
            src={`data:image/${entry.image.format};base64,${entry.image.data}`}
            alt={t('results.imageAlt')}
            className={styles.logImage}
          />
        ) : entry.dropped ? (
          <span className={styles.logMessage} style={{ color: LOG_TYPE_COLORS.info }}>
            {t('results.logDropped', { count: entry.dropped })}
          </span>
        ) : (
          <span
            className={styles.logMessage}
            style={{ color: LOG_TYPE_COLORS[entry.type] }}
          >
            {entry.message}
          </span>
        )}
      </div>
      {/* The plain-language reading of this error (or of a node warning
          such as a NaN loss), under the raw message, which stays as it
          came (core/error_hints). */}
      {(isError || entry.kind === 'text') && entry.hint && <ErrorHint hint={entry.hint} />}
      {isError && isExpanded && (
        <div className={styles.expandedDetail}>
          {friendlyError(entry.message)}
        </div>
      )}
    </div>
  );
});

export function ResultsPanel() {
  const activeTab = useTabStore((s) => s.tabs.find((t) => t.id === s.activeTabId)!);
  const logs = activeTab.logs;
  const clearLogs = useTabStore((s) => s.clearLogs);
  const bottomRef = useRef<HTMLDivElement>(null);
  const { t } = useI18n();

  // "Click to highlight" is a programmatic selection (this panel is not the
  // canvas, so React Flow's own click handling never runs for it) -- needs
  // the `.selected`-syncing action, not the plain-click one (#167 follow-up).
  const selectNodeExclusively = useTabStore((s) => s.selectNodeExclusively);

  // The badge counts RUNNING/QUEUED runs, app-wide — the one fact a user who
  // has never opened the tab needs from it. `activeCount` is seeded by the
  // mount-time check and maintained by the list poll, so the badge is right
  // before the first visit and decays after leaving.
  const activeRuns = useRunStore((s) => s.activeCount);

  // Since #125 only the ACTIVE tab's editor surface is mounted, and it is not
  // torn down and rebuilt on a tab switch — so one instance of this component
  // now serves every canvas tab. Everything below therefore became
  // workspace-global, which is deliberate for the geometry and the selected
  // dock tab (they are preferences, not graph state) but WRONG for anything
  // that points INTO the active tab's data. `expandedEntry` is the latter: it
  // names one entry of the active tab's log (an entry, not an index, so a
  // log trimmed from the front keeps the same row open). It is reset below.
  // Phase 5: collapsed (the tab row alone) until there is output, unless the
  // user's own choice is remembered.
  const [initialPanel] = useState(loadPanelState);
  const [collapsed, setCollapsed] = useState(initialPanel.collapsed);
  const [panelHeight, setPanelHeight] = useState(initialPanel.height);
  const [userSet, setUserSet] = useState(initialPanel.userSet);
  const [panelTab, setPanelTab] = useState<PanelTab>('log');
  const [infoColWidth, setInfoColWidth] = useState(300);
  const [configHeight, setConfigHeight] = useState<number | null>(null);
  const [expandedEntry, setExpandedEntry] = useState<LogEntry | null>(null);
  const toggleExpanded = useCallback(
    (entry: LogEntry) => setExpandedEntry((cur) => (cur === entry ? null : entry)),
    [],
  );
  const heightBeforeCollapse = useRef(initialPanel.height);
  const isDragging = useRef(false);
  const startY = useRef(0);
  const startHeight = useRef(0);
  const colDragging = useRef(false);
  const rowDragging = useRef(false);

  // Read the training series off the structured progress entries (#117).
  const trainingData = useMemo(() => {
    const epochs: {
      epoch: number;
      total: number;
      loss: number;
      valLoss: number | null;
      // RLTrainingLoop frames: the episode's return and the running mean.
      episodeReturn: number | null;
      meanReturn: number | null;
      ts: number;
    }[] = [];
    let config: Record<string, any> | null = null;

    for (const entry of logs) {
      const p = entry.kind === 'progress' ? entry.progress : null;
      if (!p) continue;
      if (p.event === 'config' && p.config) {
        config = p.config;
      } else if (p.event === 'epoch') {
        epochs.push({
          epoch: p.epoch,
          total: p.total_epochs,
          loss: p.loss,
          // Present only when a val_dataloader is wired (TrainingLoop sends
          // it in the same epoch payload as the training loss).
          valLoss: typeof p.val_loss === 'number' ? p.val_loss : null,
          episodeReturn: typeof p.episode_return === 'number' ? p.episode_return : null,
          meanReturn: typeof p.mean_return === 'number' ? p.mean_return : null,
          ts: entry.timestamp,
        });
      }
    }
    return { epochs, config };
  }, [logs]);

  // With a validation loader the chart draws both curves, named so the
  // legend tells them apart; without one it stays the single loss curve.
  const hasValLoss = trainingData.epochs.some((e) => e.valLoss !== null);
  const lossSeries = useMemo<ChartSeries[] | undefined>(() => {
    if (!hasValLoss) return undefined;
    return [
      {
        name: 'train_loss',
        points: trainingData.epochs.map((e) => ({ x: e.epoch, y: e.loss })),
      },
      {
        name: 'val_loss',
        points: trainingData.epochs.flatMap((e) =>
          e.valLoss === null ? [] : [{ x: e.epoch, y: e.valLoss }],
        ),
      },
    ];
  }, [hasValLoss, trainingData.epochs]);

  const hasTraining = trainingData.epochs.length > 0 || trainingData.config !== null;
  // RLTrainingLoop reports episodes through the same epoch frames; a frame
  // carrying mean_return relabels the counter and adds the returns.
  const lastEpoch = trainingData.epochs[trainingData.epochs.length - 1];
  const isEpisodic = lastEpoch !== undefined && lastEpoch.meanReturn !== null;
  const counterLabel = isEpisodic ? t('results.episode') : t('results.epoch');
  const epochRowClass = hasValLoss
    ? `${styles.epochRow} ${styles.epochRowWithVal}`
    : styles.epochRow;

  // Auto-switch to Training tab when first training data arrives — unless
  // the user is on Runs, which they had to navigate to deliberately and
  // which is where they watch OTHER runs from.
  //
  // And back to the Log when the training data goes away: the logs belong
  // to the active canvas tab, so switching to a graph that trains nothing,
  // starting a new run, or clearing the log leaves the Training tab disabled
  // -- and staying on it would hide the log of the run that just happened.
  useEffect(() => {
    // The effect runs only when `hasTraining` flips, so each branch fires
    // once per arrival or departure and a manual tab choice in between holds.
    if (hasTraining) {
      setPanelTab((current) => (current === 'runs' ? current : 'training'));
    } else {
      setPanelTab((current) => (current === 'training' ? 'log' : current));
    }
  }, [hasTraining]);

  // A run link in the Workers panel (#776) shows that run in the Runs tab.
  // Only a change seen while mounted counts: a panel mounted later (another
  // canvas tab) must not jump to Runs for a link clicked before it existed.
  const runsRevealSeq = useWorkerStore((s) => s.runsRevealSeq);
  const seenRevealSeq = useRef(runsRevealSeq);
  useEffect(() => {
    if (runsRevealSeq === seenRevealSeq.current) return;
    seenRevealSeq.current = runsRevealSeq;
    setPanelTab('runs');
    setCollapsed(false);
  }, [runsRevealSeq]);

  // Only non-progress logs for the Log tab
  const filteredLogs = useMemo(
    () => logs.filter((e) => e.kind !== 'progress'),
    [logs],
  );

  useEffect(() => {
    if (panelTab === 'log') {
      bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [filteredLogs, panelTab]);

  // Drop the expanded row when the canvas tab changes: the index means
  // nothing in the incoming tab's log (see the state block above).
  useEffect(() => {
    setExpandedEntry(null);
  }, [activeTab.id]);

  // Plugin dock tabs (#132). A plugin can unregister a panel — or be
  // unloaded — while its tab is the selected one, which would otherwise leave
  // the dock on a tab that no longer exists showing nothing at all.
  const pluginPanels = usePluginPanels('bottom');
  const activePluginPanelKey = pluginTabKey(panelTab);
  useEffect(() => {
    if (activePluginPanelKey === null) return;
    if (!pluginPanels.some((p) => p.key === activePluginPanelKey)) setPanelTab('log');
  }, [pluginPanels, activePluginPanelKey]);

  const handleResizeStart = useCallback((e: React.MouseEvent) => {
    e.preventDefault();
    isDragging.current = true;
    setUserSet(true);
    startY.current = e.clientY;
    startHeight.current = panelHeight;

    const onMouseMove = (ev: MouseEvent) => {
      // The move listener is attached/detached in lockstep with isDragging, so it is true here
      /* v8 ignore start */
      if (!isDragging.current) return;
      /* v8 ignore stop */
      const delta = startY.current - ev.clientY;
      const newHeight = Math.min(MAX_HEIGHT, Math.max(MIN_HEIGHT, startHeight.current + delta));
      setPanelHeight(newHeight);
      // The resize handle only renders when !collapsed, so a drag never starts collapsed
      /* v8 ignore start */
      if (collapsed) setCollapsed(false);
      /* v8 ignore stop */
    };

    const onMouseUp = () => {
      isDragging.current = false;
      document.removeEventListener('mousemove', onMouseMove);
      document.removeEventListener('mouseup', onMouseUp);
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
    };

    document.body.style.cursor = 'ns-resize';
    document.body.style.userSelect = 'none';
    document.addEventListener('mousemove', onMouseMove);
    document.addEventListener('mouseup', onMouseUp);
  }, [panelHeight, collapsed]);

  const toggleCollapse = useCallback(() => {
    setCollapsed((prev) => {
      if (!prev) {
        heightBeforeCollapse.current = panelHeight;
      } else {
        setPanelHeight(heightBeforeCollapse.current);
      }
      return !prev;
    });
  }, [panelHeight]);

  // The first output opens the dock by itself, once the user has not chosen
  // otherwise: a fresh install starts with it out of the way, and the first
  // run's log is still where it appears. Keyed on "this tab has output",
  // so a switch to a tab that already has some opens it too.
  const hasOutput = logs.length > 0;
  useEffect(() => {
    if (hasOutput && !userSet) setCollapsed(false);
  }, [hasOutput, userSet]);

  // Remembered only once the user has opened, closed or resized it.
  useEffect(() => {
    if (userSet) savePanelState({ height: panelHeight, collapsed, userSet });
  }, [userSet, panelHeight, collapsed]);

  /** The collapse button: a choice of the user's, remembered. */
  const userToggleCollapse = useCallback(() => {
    setUserSet(true);
    toggleCollapse();
  }, [toggleCollapse]);

  /** A tab click on a collapsed dock opens it (the tab row is all there is
   * to click), and that counts as the user's choice. */
  const showTab = useCallback((tab: PanelTab) => {
    setPanelTab(tab);
    if (collapsed) {
      setUserSet(true);
      toggleCollapse();
    }
  }, [collapsed, toggleCollapse]);

  // "Show the Runs tab" from elsewhere (#775: a run queued from the
  // toolbar), expanding the dock if it was collapsed. Mount-time 0 asks
  // nothing; a later mount must not replay an old request either.
  const runsTabRequest = useUIStore((s) => s.runsTabRequest);
  const seenRunsTabRequest = useRef(runsTabRequest);
  useEffect(() => {
    if (runsTabRequest === seenRunsTabRequest.current) return;
    seenRunsTabRequest.current = runsTabRequest;
    setPanelTab('runs');
    if (collapsed) toggleCollapse();
  }, [runsTabRequest, collapsed, toggleCollapse]);

  const handleColDividerDown = useCallback((e: React.MouseEvent) => {
    e.preventDefault();
    colDragging.current = true;
    const startX = e.clientX;
    const startW = infoColWidth;

    const onMouseMove = (ev: MouseEvent) => {
      // The move listener is attached/detached in lockstep with colDragging, so it is true here
      /* v8 ignore start */
      if (!colDragging.current) return;
      /* v8 ignore stop */
      const delta = startX - ev.clientX;
      setInfoColWidth(Math.max(180, Math.min(600, startW + delta)));
    };

    const onMouseUp = () => {
      colDragging.current = false;
      document.removeEventListener('mousemove', onMouseMove);
      document.removeEventListener('mouseup', onMouseUp);
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
    };

    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';
    document.addEventListener('mousemove', onMouseMove);
    document.addEventListener('mouseup', onMouseUp);
  }, [infoColWidth]);

  const handleRowDividerDown = useCallback((e: React.MouseEvent) => {
    e.preventDefault();
    rowDragging.current = true;
    const startYPos = e.clientY;
    const startH = configHeight ?? e.currentTarget.parentElement?.querySelector('[data-config]')?.clientHeight ?? 100;

    const onMouseMove = (ev: MouseEvent) => {
      // The move listener is attached/detached in lockstep with rowDragging, so it is true here
      /* v8 ignore start */
      if (!rowDragging.current) return;
      /* v8 ignore stop */
      const delta = ev.clientY - startYPos;
      setConfigHeight(Math.max(40, startH + delta));
    };

    const onMouseUp = () => {
      rowDragging.current = false;
      document.removeEventListener('mousemove', onMouseMove);
      document.removeEventListener('mouseup', onMouseUp);
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
    };

    document.body.style.cursor = 'ns-resize';
    document.body.style.userSelect = 'none';
    document.addEventListener('mousemove', onMouseMove);
    document.addEventListener('mouseup', onMouseUp);
  }, [configHeight]);

  return (
    <div
      className={styles.panel}
      data-tour="results"
      style={{ height: collapsed ? undefined : panelHeight }}
    >
      {/* Resize handle */}
      {!collapsed && (
        <div className={styles.resizeHandle} onMouseDown={handleResizeStart} />
      )}

      {/* Panel header */}
      <div className={styles.header}>
        <div className={styles.headerLeft}>
          {/* Inner tabs */}
          <button type="button"
            className={`${styles.panelTabBtn} ${panelTab === 'log' ? styles.panelTabActive : ''}`}
            onClick={() => showTab('log')}
          >
            {t('results.title')}
            {filteredLogs.length > 0 && (
              <span className={styles.countBadge}>{filteredLogs.length}</span>
            )}
          </button>
          <button type="button"
            className={`${styles.panelTabBtn} ${panelTab === 'training' ? styles.panelTabActive : ''} ${!hasTraining ? styles.panelTabDisabled : ''}`}
            onClick={() => hasTraining && showTab('training')}
            disabled={!hasTraining}
          >
            {t('results.training')}
            {trainingData.epochs.length > 0 && (
              <span className={`${styles.countBadge} ${styles.countBadgeTraining}`}>
                {trainingData.epochs.length}
              </span>
            )}
          </button>
          <button type="button"
            className={`${styles.panelTabBtn} ${panelTab === 'runs' ? styles.panelTabActive : ''}`}
            onClick={() => showTab('runs')}
          >
            {t('runs.tab')}
            {activeRuns > 0 && (
              <span className={`${styles.countBadge} ${styles.countBadgeActive}`}>
                {activeRuns}
              </span>
            )}
          </button>
          {/* Plugin tabs (#132) sit after the built-ins, in registration
              order. The host owns the chrome; the plugin owns the body. */}
          {pluginPanels.map((panel) => (
            <button type="button"
              key={panel.key}
              className={`${styles.panelTabBtn} ${panelTab === `${PLUGIN_TAB_PREFIX}${panel.key}` ? styles.panelTabActive : ''}`}
              onClick={() => showTab(`${PLUGIN_TAB_PREFIX}${panel.key}`)}
              title={panel.title}
              data-testid={`plugin-dock-tab-${panel.key}`}
            >
              {panel.icon && <span aria-hidden="true">{panel.icon} </span>}
              {panel.title}
            </button>
          ))}
        </div>
        <div className={styles.headerRight}>
          {/* Clear empties THIS tab's log, which neither the Runs tab nor a
              plugin tab shows — offering it there would look like a way to
              delete runs, or to clear the plugin's own panel. */}
          {panelTab !== 'runs' && activePluginPanelKey === null && (
            <button type="button"
              onClick={clearLogs}
              disabled={logs.length === 0}
              className={`${styles.clearBtn} ${logs.length === 0 ? styles.clearBtnDisabled : styles.clearBtnEnabled}`}
            >
              {t('results.clear')}
            </button>
          )}
          <button type="button"
            onClick={userToggleCollapse}
            className={styles.collapseBtn}
            title={collapsed ? t('results.expand') : t('results.collapse')}
            aria-label={collapsed ? t('results.expand') : t('results.collapse')}
          >
            {collapsed ? '▴' : '▾'}
          </button>
        </div>
      </div>

      {/* Tab content */}
      {!collapsed && panelTab === 'log' && (
        <div className={styles.logArea}>
          {filteredLogs.length === 0 ? (
            <div className={styles.emptyState}>{t('results.empty')}</div>
          ) : (
            filteredLogs.map((entry) => (
              <LogRow
                key={logRowKey(entry)}
                entry={entry}
                isExpanded={expandedEntry === entry}
                onToggle={toggleExpanded}
                onSelectNode={selectNodeExclusively}
              />
            ))
          )}
          <div ref={bottomRef} />
        </div>
      )}

      {!collapsed && panelTab === 'runs' && (
        <RunsPanel
          panelHeight={panelHeight}
          onWatchRun={() => setPanelTab('log')}
        />
      )}

      {/* Exactly like the built-in tabs, a plugin tab's body is mounted only
          while it is the active one — the plugin's ELEMENT survives the
          switch because the registry, not React, owns it (#132). */}
      {!collapsed && activePluginPanelKey !== null && (
        <PluginDockPanel panelKey={activePluginPanelKey} />
      )}

      {!collapsed && panelTab === 'training' && (
        <div className={styles.logArea}>
          {!hasTraining ? (
            <div className={styles.emptyState}>{t('results.trainingEmpty')}</div>
          ) : (
            <div className={styles.trainingContent}>
              {/* Training summary stats */}
              {trainingData.epochs.length > 0 && (
                <div className={styles.trainingSummary}>
                  <div className={styles.summaryItem}>
                    <span className={styles.summaryLabel}>{counterLabel}</span>
                    <span className={styles.summaryValue}>
                      {trainingData.epochs[trainingData.epochs.length - 1].epoch} / {trainingData.epochs[trainingData.epochs.length - 1].total}
                    </span>
                  </div>
                  {isEpisodic && (
                    <>
                      <div className={styles.summaryItem}>
                        <span className={styles.summaryLabel}>{t('results.episodeReturn')}</span>
                        <span className={styles.summaryValue}>
                          {lastEpoch.episodeReturn === null ? '-' : lastEpoch.episodeReturn.toFixed(2)}
                        </span>
                      </div>
                      <div className={styles.summaryItem}>
                        <span className={styles.summaryLabel}>{t('results.meanReturn')}</span>
                        <span className={styles.summaryValue}>
                          {lastEpoch.meanReturn?.toFixed(2)}
                        </span>
                      </div>
                    </>
                  )}
                  <div className={styles.summaryItem}>
                    <span className={styles.summaryLabel}>{t('results.currentLoss')}</span>
                    <span className={styles.summaryValue}>
                      {trainingData.epochs[trainingData.epochs.length - 1].loss.toFixed(4)}
                    </span>
                  </div>
                  <div className={styles.summaryItem}>
                    <span className={styles.summaryLabel}>{t('results.bestLoss')}</span>
                    <span className={styles.summaryValue} style={{ color: 'var(--status-success)' }}>
                      {Math.min(...trainingData.epochs.map((e) => e.loss)).toFixed(4)}
                    </span>
                  </div>
                  <div className={styles.summaryProgress}>
                    <div
                      className={styles.progressBar}
                      style={{
                        width: `${(trainingData.epochs[trainingData.epochs.length - 1].epoch / trainingData.epochs[trainingData.epochs.length - 1].total) * 100}%`,
                      }}
                    />
                  </div>
                </div>
              )}
              {/* Two-column layout: left = chart, right = config */}
              <div className={styles.trainingColumns}>
                {/* Loss chart */}
                <div className={styles.trainingChartCol}>
                  <div className={styles.sectionHeader}>{t('results.lossCurve')}</div>
                  {trainingData.epochs.length > 0 ? (
                    <LossChart
                      losses={trainingData.epochs.map((e) => e.loss)}
                      series={lossSeries}
                      height={Math.max(80, panelHeight - 90)}
                      xLabel={counterLabel}
                    />
                  ) : (
                    <div className={styles.emptyState}>{t('results.waitingEpoch')}</div>
                  )}
                </div>

                {/* Resizable column divider */}
                <div
                  className={styles.columnDivider}
                  onMouseDown={handleColDividerDown}
                />

                {/* Right column: config + epoch table */}
                <div className={styles.trainingInfoCol} style={{ width: infoColWidth }}>
                  {/* Training config */}
                  {trainingData.config && (
                    <div
                      className={styles.configSection}
                      data-config
                      style={configHeight != null ? { height: configHeight, flexShrink: 0 } : undefined}
                    >
                      <div className={styles.sectionHeader}>{t('results.trainingConfig')}</div>
                      <div className={styles.configGrid}>
                        {Object.entries(trainingData.config).map(([key, val]) => (
                          <div key={key} className={styles.configRow}>
                            <span className={styles.configKey}>{key}</span>
                            <span className={styles.configVal}>
                              {typeof val === 'number' && !Number.isInteger(val)
                                ? val.toFixed(6)
                                : String(val)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Resizable row divider between config and epochs */}
                  {trainingData.config && trainingData.epochs.length > 0 && (
                    <div
                      className={styles.rowDivider}
                      onMouseDown={handleRowDividerDown}
                    />
                  )}

                  {/* Epoch table */}
                  {trainingData.epochs.length > 0 && (
                    <div className={styles.epochSection}>
                      {(() => {
                        const last = trainingData.epochs[trainingData.epochs.length - 1];
                        return (
                          <div className={styles.sectionHeader}>
                            {t(isEpisodic ? 'results.episodesHeader' : 'results.epochsHeader', {
                              current: last.epoch,
                              total: last.total,
                            })}
                          </div>
                        );
                      })()}
                      <div className={styles.epochTable}>
                        <div className={`${epochRowClass} ${styles.epochRowHeader}`}>
                          <span>#</span>
                          <span>{t('results.col.loss')}</span>
                          {hasValLoss && <span>{t('results.col.valLoss')}</span>}
                          <span>{t('results.col.delta')}</span>
                          <span>{t('results.col.time')}</span>
                        </div>
                        {trainingData.epochs.map((ep, i) => {
                          const prev = i > 0 ? trainingData.epochs[i - 1].loss : null;
                          const delta = prev !== null ? ep.loss - prev : null;
                          const elapsed = i > 0
                            ? ((ep.ts - trainingData.epochs[i - 1].ts) / 1000).toFixed(1) + 's'
                            : '-';
                          return (
                            <div key={i} className={epochRowClass}>
                              <span>{ep.epoch}</span>
                              <span>{ep.loss.toFixed(4)}</span>
                              {hasValLoss && (
                                <span>{ep.valLoss === null ? '-' : ep.valLoss.toFixed(4)}</span>
                              )}
                              <span className={
                                delta === null ? '' : delta < 0 ? styles.deltaDown : styles.deltaUp
                              }>
                                {delta === null ? '-' : (delta < 0 ? '' : '+') + delta.toFixed(4)}
                              </span>
                              <span className={styles.epochTime}>{elapsed}</span>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
