import { memo, useState, type ReactNode } from 'react';
import { Handle, Position } from '@xyflow/react';
import type { NodeProps } from '@xyflow/react';
import type { AppNode, NodeProgress } from '../../types';
import {
  getPortColor,
  isParamVisible,
  isValidConnection,
  resolveDynamicInputs,
  resolveDynamicOutputs,
} from '../../utils';
import { findDetachableEdge, redirectMouseDownToReconnectAnchor } from '../../utils/reconnect';
import { useUIStore } from '../../store/uiStore';
import { outputSummaryOf, useTabStore } from '../../store/tabStore';
import { SWITCH_OUTPUT, isSwitchNode, switchOutputType } from '../../utils/switchNode';
import { useToastStore } from '../../store/toastStore';
import { downloadModelFile } from '../../api/rest';
import { useErrorHintTitle } from '../ErrorHint/useErrorHintTitle';
import { useI18n, type TranslationKey } from '../../i18n';
import {
  localizedPackTitle,
  missingRequirementForOption,
  nodeMissingPack,
  requirementSentence,
  usePackAvailability,
} from '../../utils/packAvailability';
import { CATEGORY_COLORS, STATUS_COLORS, NODE_HEADER_TINT, mixColor, SURFACE_RAISED } from '../../styles/theme';
import { MathText } from '../shared/MathText';
import { layerNodeCount } from '../LayersEditor/graphSerialization';
import { subgraphIdOf } from '../../utils/subgraph';
import { nodeCategoryLabel } from '../../utils/categoryLabels';
import { useIsTriggerTarget } from './triggerTarget';
import { useNodeDefStore } from '../../store/nodeDefStore';
import { isProjectNodeType, useProjectStore } from '../../store/projectStore';
import styles from './BaseNode.module.css';

type BaseNodeProps = NodeProps<AppNode> & {
  /**
   * Custom UI rendered inside the node card, between the ports area and the
   * params summary. Used by viz nodes (e.g. TokenizerVizNode) to inject
   * inline visualizations like animated token chips. The default `BaseNode`
   * passes nothing.
   */
  bodyExtra?: ReactNode;
};

/** Lines of a CODE param shown on the card before the "+N more" line. */
const CODE_PREVIEW_LINES = 4;

/**
 * Characters of streamed text the running footer keeps (#486). Three lines at
 * any realistic card width need far fewer. The server's text nodes send this
 * much and no more (`PROGRESS_TEXT_TAIL_CHARS` in
 * backend/app/core/loop_control.py, #523); the cap here keeps a custom node
 * that sends its whole text from being laid out in full on every frame.
 */
const LIVE_TEXT_TAIL_CHARS = 1000;

/** The char code of U+FFFD, what a byte-level decode makes of a half-received character. */
const REPLACEMENT_CHAR_CODE = 0xfffd;

/**
 * The end of the text a running node has written so far, or null when its
 * progress frame carries no text worth showing (#486).
 *
 * Each frame carries the end of the text so far (TextGenerate, HFTextGenerate
 * and LLMChat send its last `PROGRESS_TEXT_TAIL_CHARS` characters), so the
 * latest frame is all there is to show. A frame that ends inside a multi-byte
 * character ends in U+FFFD, which is common for CJK through gpt2 byte tokens;
 * the next frame completes the character, so it is dropped rather than flashed.
 */
function liveTextTail(text: unknown): string | null {
  if (typeof text !== 'string') return null;
  let end = text.length;
  while (end > 0 && text.charCodeAt(end - 1) === REPLACEMENT_CHAR_CODE) end -= 1;
  const tail = text.slice(Math.max(0, end - LIVE_TEXT_TAIL_CHARS), end);
  return tail.trim() === '' ? null : tail;
}

type Translate = (key: TranslationKey, vars?: Record<string, string | number>) => string;

/**
 * A running caption the server sends as a kind and two counts instead of
 * words (#525), worded in the UI language; null when the frame names no
 * caption this editor knows or its counts are not numbers. The frame's `text`
 * then shows as sent, as a custom node's always does.
 */
function runningCaption(progress: NodeProgress | undefined, t: Translate): string | null {
  if (progress?.caption !== 'embedding') return null;
  const { current, total } = progress;
  if (typeof current !== 'number' || typeof total !== 'number') return null;
  return t('node.running.embedding', { current, total });
}

/**
 * The opening lines of a CODE param, on the node card (core#131).
 *
 * Blank and comment-only leading lines are skipped so the preview starts at
 * something that says what the script does, which for the shipped template
 * is the `def run(...)` line.
 */
function CodePreview({ source }: { source: string }) {
  const { t } = useI18n();
  const lines = source.replace(/\t/g, '    ').split('\n');
  const start = lines.findIndex((line) => line.trim() !== '');
  const body = start < 0 ? [] : lines.slice(start);
  const shown = body.slice(0, CODE_PREVIEW_LINES);
  const hidden = Math.max(0, body.length - shown.length);

  if (shown.length === 0) {
    return <div className={styles.codePreviewEmpty}>{t('node.code.empty')}</div>;
  }
  return (
    <div className={styles.codePreview} title={source}>
      {shown.map((line, i) => (
        <div key={i} className={styles.codePreviewLine}>
          {line === '' ? ' ' : line}
        </div>
      ))}
      {hidden > 0 && (
        <div className={styles.codePreviewMore}>
          {t('node.code.moreLines', { count: hidden })}
        </div>
      )}
    </div>
  );
}

/**
 * Named export — the full node card with an injectable body slot. Use this
 * from custom xyflow node components that compose around BaseNode (e.g.
 * `<BaseNodeBody {...props} bodyExtra={<MyViz />} />`). The default export
 * below memoizes a slot-less version for the regular ``baseNode`` xyflow type.
 */
export function BaseNodeBody({ id, data, selected, bodyExtra }: BaseNodeProps) {
  const openLayersModal = useTabStore((s) => s.openLayersModal);
  const openNodeDetail = useTabStore((s) => s.openNodeDetail);
  const enterSubgraph = useTabStore((s) => s.enterSubgraph);
  const tooltipsEnabled = useUIStore((s) => s.tooltipsEnabled);
  const draggingSourceType = useUIStore((s) => s.draggingSourceType);
  const reconnectingHandle = useUIStore((s) => s.reconnectingHandle);
  const nodeOutputs = useTabStore((s) => {
    const tab = s.tabs.find((t) => t.id === s.activeTabId);
    return outputSummaryOf(tab, id);
  });
  const [hovered, setHovered] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const def = data.definition;
  // Live port sets: a param-driven node (Split's `chunks`, PythonScript's
  // `input_ports`, ComposeTransform's `steps`) has a different shape than
  // its palette template.
  const liveInputs = resolveDynamicInputs(def, data.params);
  const declaredOutputs = resolveDynamicOutputs(def, data.params);
  // A Switch's output is drawn in the type its wired inputs carry (#655).
  // Only a Switch subscribes to the edges: a primitive result, so a change
  // elsewhere on the canvas does not re-render the card.
  const isSwitch = isSwitchNode({ data });
  const switchType = useTabStore((s) => {
    if (!isSwitch) return null;
    const tab = s.tabs.find((t) => t.id === s.activeTabId);
    if (!tab) return null;
    return switchOutputType(id, tab.nodes, tab.edges, (n) =>
      resolveDynamicOutputs(n.data.definition, n.data.params),
    );
  });
  const liveOutputs =
    switchType && switchType !== 'ANY'
      ? declaredOutputs.map((o) => (o.name === SWITCH_OUTPUT ? { ...o, data_type: switchType } : o))
      : declaredOutputs;
  const nodeName = def?.node_name ?? '';
  const category = def?.category ?? 'Utility';
  // Fallback used to be the raw, unlifted '#607D8B' — a different (dimmer)
  // value than CATEGORY_COLORS.Utility ('#8097a2'), so an unrecognised
  // category rendered a colour that had not been contrast-adjusted for dark
  // surfaces. 'Utility' is the app's own fallback category one line above,
  // so its already-lifted colour is the correct fallback here too.
  const headerColor = CATEGORY_COLORS[category] ?? CATEGORY_COLORS.Utility;
  // Node headers used to be painted with this raw hue, which measured
  // 1.85:1-2.69:1 against the unconditional #eeeeee title on twelve of the
  // fourteen categories. Tinting it into the card surface instead keeps the
  // colour coding (the hue itself still renders at full strength as the
  // small category label) while putting the title at 9.2:1-11.7:1 — see
  // scripts/check-contrast.mjs.
  const headerFill = mixColor(SURFACE_RAISED, headerColor, NODE_HEADER_TINT);
  const { t, tn } = useI18n();
  // The raw error plus its plain-language hint, for the footer's tooltip.
  const errorTitle = useErrorHintTitle(id, data.error);
  // One subscription per card, to three slices that change only when a
  // catalog refresh lands — so a canvas full of nodes pays a selector compare
  // each and nothing per frame. (No ResizeObserver, no measuring: the badge
  // is text in the header's flex row.)
  const { byId, loaded, unsupported } = usePackAvailability();
  const missingPack = nodeMissingPack(def, byId, loaded, unsupported);
  // A `project:` node whose type this server has not registered: the
  // project's mods are not loaded (phase 4C). A boolean selector, false at
  // once for every other node, so a canvas of ordinary nodes pays nothing.
  const modsNotLoaded = useNodeDefStore((s) =>
    isProjectNodeType(data.type) && s.definitions.length > 0
      && !s.definitions.some((d) => d.node_name === data.type));

  const isSequentialModel = data.type === 'SequentialModel';
  // core#137: a subgraph instance opens its definition on double-click, the
  // same way SequentialModel opens its layer editor.
  const isSubgraph = subgraphIdOf(data.type) !== null;
  const isDraggingTrigger = draggingSourceType === 'TRIGGER';
  // core#128: muted in place. The card stays fully interactive (you have to
  // be able to select it to un-mute it) — only its look says "skipped".
  const isBypassed = data.bypassed === true;

  // True when this exact handle is the originally-connected endpoint of an
  // in-progress edge-reconnect drag; it shows a red "detaching" ring warning
  // that dropping on empty space deletes the edge.
  const isDetaching = (handleId: string, type: 'source' | 'target') =>
    reconnectingHandle !== null &&
    reconnectingHandle.nodeId === id &&
    reconnectingHandle.type === type &&
    reconnectingHandle.handleId === handleId;

  // A Start node's trigger goes into this card: the entry-point marker. It
  // follows the edges as they change (#619).
  const isTriggerTarget = useIsTriggerTarget(id);

  // ComfyUI-style detach: a plain left-button press on a CONNECTED input
  // grabs the existing edge off the port instead of starting a second
  // connection. The Handle DOM sits above React Flow's invisible reconnect
  // anchor (edge SVG layer renders below nodes), so we intercept the
  // connection-starting mousedown in the CAPTURE phase — the Handle starts
  // connections from its bubble-phase onMouseDown (verified in @xyflow/react
  // 12.10.1, see utils/reconnect.ts) — and re-dispatch it onto the edge's
  // anchor, which drives the full native reconnect lifecycle
  // (onReconnectStart red ring, live drag following the real mouse,
  // drop-on-pane delete / drop-on-handle rewire). A plain click without
  // moving stays a no-op: React Flow only starts the reconnect after its
  // drag threshold.
  const interceptConnectedInputMouseDown = (
    event: React.MouseEvent,
    handleId: string,
  ) => {
    // Escape hatch: modified drags (or non-left buttons) keep the old
    // start-a-new-connection behavior.
    if (
      event.button !== 0 ||
      event.shiftKey ||
      event.ctrlKey ||
      event.altKey ||
      event.metaKey
    ) {
      return;
    }
    // Read edges at event time straight from the store: needed only at the
    // press, so no subscription.
    const { tabs, activeTabId } = useTabStore.getState();
    const tab = tabs.find((t) => t.id === activeTabId);
    const edge = tab ? findDetachableEdge(tab.edges, id, handleId) : null;
    if (edge) redirectMouseDownToReconnectAnchor(event, edge.id);
  };

  const handleClick = (e: React.MouseEvent) => {
    if (e.detail === 2 && isSequentialModel) {
      openLayersModal(id);
    }
  };

  // Double-click opens the Node Detail Modal (#127) — except on
  // SequentialModel, whose double-click already belongs to the layers
  // editor (handled above by `handleClick`; opening two modals at once would
  // be worse than either).
  //
  // `stopPropagation` matters regardless of which modal wins: the canvas
  // listens for `dblclick` on `.react-flow__pane`, which CONTAINS the nodes,
  // and answers with QuickNodeSearch. FlowCanvas also filters on
  // `closest('.react-flow__node')`, so this is the second of two independent
  // guards — deliberately, because either one silently regressing would put
  // an "add node" palette on top of the modal.
  const handleDoubleClick = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (isSequentialModel) return;
    if (isSubgraph) {
      enterSubgraph(id);
      return;
    }
    openNodeDetail(id);
  };

  // Dynamic border: selected > execution status > default
  const statusBorderColor =
    data.executionStatus === 'running'
      ? STATUS_COLORS.running
      : data.executionStatus === 'completed'
        ? STATUS_COLORS.completed
        : data.executionStatus === 'error'
          ? STATUS_COLORS.error
          : data.executionStatus === 'cached'
            ? STATUS_COLORS.cached
            : // core#122: stopped with partial results. Without this branch an
              // interrupted node falls through to 'transparent' and renders
              // exactly like one that never ran.
              data.executionStatus === 'interrupted'
              ? STATUS_COLORS.interrupted
              : // core#260: passed over because something upstream failed —
                // it did not run, which is not the same as never having
                // been asked to. A preset can settle here too, so the two
                // cards must agree about what 'skipped' looks like.
                data.executionStatus === 'skipped' ||
                  // #656: a Switch's param did not pick this branch.
                  data.executionStatus === 'unselected'
                ? STATUS_COLORS.skipped
                : 'transparent';

  const borderColor = selected
    ? 'var(--text-primary)'
    : statusBorderColor !== 'transparent'
      ? statusBorderColor
      : 'var(--border-base)';

  const description = def ? tn(def.node_name, 'description', def.description) : '';

  // #486: a node that writes text shows its latest lines in the running
  // footer instead of "Running...". An epoch frame keeps its bar. #525: a
  // caption the server sends as counts is worded here instead.
  const liveText =
    data.executionStatus === 'running' && data.progress?.event !== 'epoch'
      ? runningCaption(data.progress, t) ?? liveTextTail(data.progress?.text)
      : null;

  // Any output that points to a downloadable file (set by the backend for
  // string values under MODELS_DIR). Currently ModelSaver/CheckpointSaver.
  const downloadablePath = nodeOutputs
    ? Object.values(nodeOutputs).find((s) => s?.download_path)?.download_path
    : undefined;

  const handleDownload = async (e: React.MouseEvent) => {
    e.stopPropagation();
    // The download button only renders when downloadablePath is truthy
    /* v8 ignore start */
    if (!downloadablePath) return;
    /* v8 ignore stop */
    setDownloading(true);
    try {
      await downloadModelFile(downloadablePath);
    } catch (err: any) {
      useToastStore.getState().addToast(err.message ?? t('download.failed'), 'error');
    } finally {
      setDownloading(false);
    }
  };

  return (
    <div
      onClick={handleClick}
      onDoubleClick={handleDoubleClick}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      className={`${styles.node}${isTriggerTarget ? ` ${styles.entryPoint}` : ''}${isDraggingTrigger ? ` ${styles.triggerDropTarget}` : ''}${
        // The card says it is losing its trigger, not only the diamond (#619).
        isDetaching('__trigger', 'target') ? ` ${styles.entryPointDetaching}` : ''
      }${isBypassed ? ` ${styles.bypassed}` : ''}`}
      data-bypassed={isBypassed || undefined}
      style={{
        '--border-color': borderColor,
        // Selected glow has no matching token (a translucent-white halo,
        // distinct from the cyan --accent-glow used for focus/selection
        // elsewhere) — kept literal, see migration report.
        boxShadow: selected
          ? '0 0 16px rgba(255,255,255,0.15)'
          : 'var(--shadow)',
        cursor: isSequentialModel ? 'pointer' : undefined,
      } as React.CSSProperties}
    >
      {/* Trigger target handle — hidden until user drags from Start */}
      <Handle
        type="target"
        position={Position.Left}
        id="__trigger"
        className={`${styles.triggerHandle}${isDraggingTrigger ? ` ${styles.triggerHandleActive}` : ''}${
          isDetaching('__trigger', 'target') ? ` ${styles.triggerHandleDetaching}` : ''
        }`}
      />

      {/* Tooltip */}
      {tooltipsEnabled && hovered && description && (
        <div className={styles.tooltip}>
          <div className={styles.tooltipTitle}>{data.label}</div>
          <MathText as="div" className={styles.tooltipDesc} text={description} />
        </div>
      )}

      {/* Header */}
      <div
        className={styles.header}
        style={{ background: headerFill }}
      >
        <span className={styles.headerLabel}>
          {data.label}
        </span>
        {isBypassed && (
          <span className={styles.bypassBadge} title={t('node.bypassed.title')}>
            {t('node.bypassed')}
          </span>
        )}
        {/* The one place on the canvas that says a node cannot run yet, and
            the shortest route to fixing it. A button, not a decorated span:
            it does something. `nodrag` keeps the press from starting a node
            drag, and stopPropagation keeps the click off the card underneath
            (which selects, and on a second click opens the detail modal). */}
        {modsNotLoaded && (
          <button
            type="button"
            className={`${styles.packBadge} nodrag`}
            title={t('node.modsNotLoaded.title')}
            data-testid="node-mods-not-loaded"
            onClick={(e) => {
              e.stopPropagation();
              useProjectStore.getState().openModsReview();
            }}
            onDoubleClick={(e) => e.stopPropagation()}
          >
            {t('node.modsNotLoaded')}
          </button>
        )}
        {missingPack !== null && (
          <button
            type="button"
            className={`${styles.packBadge} nodrag`}
            title={t('node.needsPack.title', {
              pack: localizedPackTitle(t, byId, missingPack.packId),
            })}
            onClick={(e) => {
              e.stopPropagation();
              // `getState()` rather than a subscription: every card on the
              // canvas holds this, and none of them need to re-render when
              // the Package Center opens.
              useUIStore.getState().openPackCenter(missingPack.packId);
            }}
            // `dblclick` is a SEPARATE event from the two `click`s that
            // precede it, so stopping the clicks does not stop it: an
            // impatient double-press on the badge opened the Package Center
            // AND the Node Detail Modal behind it.
            onDoubleClick={(e) => e.stopPropagation()}
          >
            {t('node.needsPack')}
          </button>
        )}
        {/* Full-strength hue on its tinted header — keeps the category
            identifiable at a glance without the low-contrast opacity dimming
            this used to carry (was 1.47-1.78:1). */}
        {/* Deliberately NOT the category hue: a hue drawn on an 18% tint of
            itself tops out near 4:1 no matter how the hue is tuned, so the
            label was unreadable by construction. The hue identifies the
            category through the accent bar, which is a graphic and only
            needs 3:1; the label itself is ordinary text and gets the text
            bar. Measured worst case across all 14 categories: 5.11:1. */}
        <span className={styles.headerCategory}>
          {nodeCategoryLabel(category, t)}
        </span>
      </div>

      {/* Ports area */}
      <div className={styles.portsArea}>
        {/* Input handles — param-driven nodes (PythonScript,
            ComposeTransform) expand here */}
        {liveInputs.map((input) => (
          <div
            key={`in-${input.name}`}
            className={styles.portRowInput}
            title={tn(nodeName, `input.${input.name}`, input.description)}
          >
            <Handle
              type="target"
              position={Position.Left}
              id={input.name}
              onMouseDownCapture={(e) => interceptConnectedInputMouseDown(e, input.name)}
              className={`${styles.portHandle} ${styles.portHandleInput}${
                isDetaching(input.name, 'target')
                  ? ` ${styles.portDetaching}`
                  : draggingSourceType
                    ? isDraggingTrigger
                      ? ` ${styles.portIncompatible}`
                      : isValidConnection(draggingSourceType, input.data_type)
                        ? ` ${styles.portCompatible}`
                        : ` ${styles.portIncompatible}`
                    : ''
              }`}
              style={{ background: getPortColor(input.data_type) }}
            />
            <span
              className={styles.portLabel}
              style={{ color: getPortColor(input.data_type) }}
            >
              {input.name}
            </span>
            {input.optional && (
              <span className={styles.portOptional}>{t('node.opt')}</span>
            )}
          </div>
        ))}

        {/* Output handles — param-driven nodes (e.g. Split) expand here */}
        {def && liveInputs.length > 0 && liveOutputs.length > 0 && (
          <div className={styles.divider} />
        )}
        {liveOutputs.map((output) => (
          <div
            key={`out-${output.name}`}
            className={styles.portRowOutput}
            title={tn(nodeName, `output.${output.name}`, output.description)}
          >
            <span
              className={styles.portLabel}
              style={{ color: getPortColor(output.data_type) }}
            >
              {output.name}
            </span>
            <Handle
              type="source"
              position={Position.Right}
              id={output.name}
              className={`${styles.portHandle} ${styles.portHandleOutput}${
                isDetaching(output.name, 'source') ? ` ${styles.portDetaching}` : ''
              }`}
              style={{ background: getPortColor(output.data_type) }}
            />
          </div>
        ))}
      </div>

      {/* Custom body slot — viz nodes inject animated chips, scatter plots, etc. */}
      {bodyExtra}

      {/* Params display — special view for SequentialModel */}
      {isSequentialModel && (
        <div className={styles.layersSection}>
          {(() => {
            const count = layerNodeCount(data.params.layers);
            return (
              <>
                <div className={styles.layersRow}>
                  <span className={styles.layersCount}>{count}</span>
                  <span>{t('layersEditor.layerCount', { count: '' }).replace(/\s*$/, '')}</span>
                </div>
                <button
                  type="button"
                  className={`${styles.layersHint} nodrag`}
                  onClick={(e) => {
                    e.stopPropagation();
                    openLayersModal(id);
                  }}
                >
                  {t('layersEditor.hint')}
                </button>
              </>
            );
          })()}
        </div>
      )}

      {/* Params display — normal nodes */}
      {!isSequentialModel && def && def.params.length > 0 && (
        <div className={styles.paramsSection}>
          {def.params
            .filter((p) => {
              if (!isParamVisible(p, data.params)) return false;
              if (!p.advanced) return true;
              // An advanced param earns a row on the CARD only once someone
              // has moved it off its default (core#134). The card is the
              // at-a-glance summary read across a projector: six untouched
              // PyTorch defaults would say less than the three values that
              // matter. A tuned one still shows, because that is exactly the
              // thing a reader of the graph needs to know.
              return String(data.params[p.name] ?? p.default) !== String(p.default);
            })
            .map((p) => {
              const val = data.params[p.name] ?? p.default;
              // CODE params are the node's whole point, not a value beside a
              // name: show the opening lines as code (core#131). One line of
              // `def run(inputs, params):` squeezed into the 120px value
              // column would say nothing about what the script does.
              if (p.param_type === 'code') {
                return (
                  <CodePreview key={p.name} source={String(val ?? '')} />
                );
              }
              // SECRET params never render their value on the node card —
              // the canvas is visible during screen shares; only the
              // masked ParamField may hold the session value.
              const display =
                p.param_type === 'secret' && String(val ?? '') !== ''
                  ? '••••••••'
                  : String(val);
              // Only a SELECT, and only about the value this node actually
              // holds: the card is the at-a-glance summary, and "one of the
              // options you did not pick needs a download" is the config
              // panel's business, not something to write on the graph.
              const paramMissing =
                p.param_type === 'select'
                  ? missingRequirementForOption(p, String(val), byId, loaded, unsupported)
                  : null;
              return (
                <div key={p.name} className={styles.paramRow}>
                  <span className={styles.paramName}>{p.name}</span>
                  <span className={styles.paramValueCell}>
                    <span
                      className={styles.paramValue}
                      title={display}
                    >
                      {display}
                    </span>
                    {/* Not on a card whose header badge names the SAME pack:
                        both chips read the same two words and mean different
                        things ("this node's pack" vs "this VALUE's model"),
                        and a node whose whole pack is missing has said it at
                        the top already. A badge about a different pack is a
                        different fact, and this chip is the only thing on the
                        card carrying this one. */}
                    {paramMissing !== null && missingPack?.packId !== paramMissing.packId && (
                      <span
                        className={styles.paramNeedsPack}
                        title={requirementSentence(t, byId, String(val), paramMissing)}
                      >
                        {t('node.paramNeedsPack')}
                      </span>
                    )}
                  </span>
                </div>
              );
            })}
        </div>
      )}

      {/* Status footer — error */}
      {data.executionStatus === 'error' && data.error && (
        <div
          className={`${styles.statusFooter} ${styles.statusError}`}
          title={errorTitle}
        >
          {t('node.error', { error: data.error })}
        </div>
      )}

      {/* Status footer — running: the epoch bar, the text the node has
          written so far (#486), or the plain indicator. The text replaces
          the indicator on screen only: "Running..." stays, off screen, for a
          screen reader. No title (the text can be huge) and no aria-live (it
          would read every frame aloud). */}
      {data.executionStatus === 'running' && (
        <div
          className={`${styles.statusFooter} ${
            liveText === null ? styles.statusRunning : styles.statusStreaming
          }`}
        >
          {data.progress?.event === 'epoch' ? (
            <div className={styles.progressContainer}>
              <div className={styles.progressInfo}>
                <span>
                  {t('node.running.epoch', {
                    epoch: data.progress.epoch ?? '',
                    total: data.progress.total_epochs ?? '',
                  })}
                </span>
                <span>
                  {t('node.running.loss', { loss: Number(data.progress.loss).toFixed(4) })}
                </span>
              </div>
              <div className={styles.progressBarTrack}>
                <div
                  className={styles.progressBarFill}
                  style={{ width: `${((data.progress.epoch ?? 0) / (data.progress.total_epochs ?? 1)) * 100}%` }}
                />
              </div>
            </div>
          ) : liveText !== null ? (
            <>
              <span className={styles.srOnly}>{t('node.running')}</span>
              <div className={styles.streamingText}>
                <span>{liveText}</span>
              </div>
            </>
          ) : (
            <>
              <span className={styles.statusRunningDot} />
              {t('node.running')}
            </>
          )}
        </div>
      )}

      {/* Status footer — completed */}
      {data.executionStatus === 'completed' && (
        <div className={`${styles.statusFooter} ${styles.statusCompleted}`}>
          <div>{t('node.completed')}</div>
          {downloadablePath && (
            <button
              type="button"
              className={styles.downloadBtn}
              onClick={handleDownload}
              disabled={downloading}
              title={downloadablePath}
            >
              {downloading ? '... ' : '↓ '}
              {downloadablePath.split('/').pop()}
            </button>
          )}
        </div>
      )}

      {/* Status footer — cached */}
      {data.executionStatus === 'cached' && (
        <div className={`${styles.statusFooter} ${styles.statusCached}`}>
          <span className={styles.statusCachedDot} />
          {t('node.cached')}
        </div>
      )}

      {/* Status footer — skipped */}
      {data.executionStatus === 'skipped' && (
        <div className={`${styles.statusFooter} ${styles.statusSkipped}`}>
          {t('node.skipped')}
        </div>
      )}

      {/* Status footer — not selected by a Switch (#656) */}
      {data.executionStatus === 'unselected' && (
        <div className={`${styles.statusFooter} ${styles.statusSkipped}`}>
          {t('node.unselected')}
        </div>
      )}
    </div>
  );
}

function BaseNode(props: NodeProps<AppNode>) {
  return <BaseNodeBody {...props} />;
}

export default memo(BaseNode);
