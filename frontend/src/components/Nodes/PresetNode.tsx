import { memo } from 'react';
import { Handle, Position } from '@xyflow/react';
import type { NodeProps } from '@xyflow/react';
import type { AppNode } from '../../types';
import { getPortColor, readablePresetNodes } from '../../utils';
import { findDetachableEdge, redirectMouseDownToReconnectAnchor } from '../../utils/reconnect';
import { useTabStore } from '../../store/tabStore';
import { useUIStore } from '../../store/uiStore';
import { useErrorHintTitle } from '../ErrorHint/useErrorHintTitle';
import { useI18n } from '../../i18n';
import { STATUS_COLORS } from '../../styles/theme';
import { useIsTriggerTarget } from './triggerTarget';
import styles from './PresetNode.module.css';
import baseStyles from './BaseNode.module.css';

function PresetNode({ id, data, selected }: NodeProps<AppNode>) {
  const openPresetModal = useTabStore((s) => s.openPresetModal);
  const draggingSourceType = useUIStore((s) => s.draggingSourceType);
  const reconnectingHandle = useUIStore((s) => s.reconnectingHandle);
  const def = data.definition;
  const preset = data.presetDefinition;
  const { t } = useI18n();
  const errorTitle = useErrorHintTitle(id, data.error);
  const isDraggingTrigger = draggingSourceType === 'TRIGGER';
  // The entry-point marker, following the edges as BaseNode's does (#619).
  const isTriggerTarget = useIsTriggerTarget(id);

  // True when this exact handle is the originally-connected endpoint of an
  // in-progress edge-reconnect drag; it shows the red "detaching" ring.
  // baseStyles.portDetaching is declared after baseStyles.portHandle, so its
  // !important border-color/box-shadow win the cascade over the base dot.
  const isDetaching = (handleId: string, type: 'source' | 'target') =>
    reconnectingHandle !== null &&
    reconnectingHandle.nodeId === id &&
    reconnectingHandle.type === type &&
    reconnectingHandle.handleId === handleId;

  // ComfyUI-style detach: a plain left-button press on a CONNECTED exposed
  // input grabs the existing edge off the port instead of starting a second
  // connection. Same capture-phase redirect as BaseNode — the Handle starts
  // connections from its bubble-phase onMouseDown (verified in @xyflow/react
  // 12.10.1, see utils/reconnect.ts), so intercepting the capture phase and
  // re-dispatching onto the edge's reconnect anchor drives the full native
  // reconnect lifecycle. Modified drags keep the old behavior.
  const interceptConnectedInputMouseDown = (
    event: React.MouseEvent,
    handleId: string,
  ) => {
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
    // press, so no per-node subscription.
    const { tabs, activeTabId } = useTabStore.getState();
    const tab = tabs.find((t) => t.id === activeTabId);
    const edge = tab ? findDetachableEdge(tab.edges, id, handleId) : null;
    if (edge) redirectMouseDownToReconnectAnchor(event, edge.id);
  };

  const statusBorderColor =
    data.executionStatus === 'running'
      ? STATUS_COLORS.running
      : data.executionStatus === 'completed'
        ? STATUS_COLORS.completed
        : data.executionStatus === 'error'
          ? STATUS_COLORS.error
          : // core#260: a preset settles 'cached' when EVERY internal node
            // was a cache hit. Reached far more often than it looks — the
            // engine used to roll that case up to 'completed', so a preset
            // that did nothing looked exactly like one that trained.
            data.executionStatus === 'cached'
            ? STATUS_COLORS.cached
            : // core#122: a preset settles 'interrupted' when any internal
              // node stopped early — it never rolls up to 'completed'.
              data.executionStatus === 'interrupted'
              ? STATUS_COLORS.interrupted
              : // core#260: and 'skipped' when every internal was passed
                // over because something upstream failed. Without this
                // branch that preset renders identically to one that was
                // never reached at all.
                data.executionStatus === 'skipped' ||
                  // #656: a Switch's param did not pick this branch.
                  data.executionStatus === 'unselected'
                ? STATUS_COLORS.skipped
                : 'transparent';

  const borderColor = selected
    ? 'var(--text-primary)'
    : statusBorderColor !== 'transparent'
      ? statusBorderColor
      : // Deliberately dimmer than --status-preset (an idle unselected
        // border, not the badge/text gold) — no "dim preset" token exists
        // yet, see migration report.
        '#6B5B00';

  const handleClick = (e: React.MouseEvent) => {
    if (e.detail === 2) {
      openPresetModal(id);
    }
  };

  return (
    <div
      onClick={handleClick}
      className={`${styles.node}${isTriggerTarget ? ` ${baseStyles.entryPoint}` : ''}${isDraggingTrigger ? ` ${baseStyles.triggerDropTarget}` : ''}${
        // As on BaseNode: the card shows it is losing its trigger (#619).
        isDetaching('__trigger', 'target') ? ` ${baseStyles.entryPointDetaching}` : ''
      }`}
      style={{
        border: `1px solid ${borderColor}`,
        // rgb(224,169,43) is --status-preset's own rgb() — no glow token is
        // paired with it, so this stays a hand-tuned literal at the hue.
        boxShadow: selected
          ? '0 0 16px rgba(224, 169, 43, 0.3)'
          : 'var(--shadow)',
      }}
    >
      {/* Trigger target handle — hidden until user drags from Start */}
      <Handle
        type="target"
        position={Position.Left}
        id="__trigger"
        className={`${baseStyles.triggerHandle}${isDraggingTrigger ? ` ${baseStyles.triggerHandleActive}` : ''}${
          isDetaching('__trigger', 'target') ? ` ${baseStyles.triggerHandleDetaching}` : ''
        }`}
      />

      {/* Header with gold gradient */}
      <div className={styles.header}>
        <span className={styles.headerLabel}>{data.label}</span>
        <span className={styles.headerBadge}>{t('preset.badge')}</span>
      </div>

      {/* Ports area */}
      <div className={styles.portsArea}>
        {/* Input handles */}
        {def?.inputs.map((input) => (
          <div
            key={`in-${input.name}`}
            className={styles.inputRow}
            title={input.description}
          >
            <Handle
              type="target"
              position={Position.Left}
              id={input.name}
              onMouseDownCapture={(e) => interceptConnectedInputMouseDown(e, input.name)}
              className={`${baseStyles.portHandle} ${baseStyles.portHandleInput}${
                isDetaching(input.name, 'target') ? ` ${baseStyles.portDetaching}` : ''
              }`}
              style={{ background: getPortColor(input.data_type) }}
            />
            <span
              className={styles.portLabel}
              style={{ color: getPortColor(input.data_type) }}
            >
              {input.name}
            </span>
          </div>
        ))}

        {/* Divider */}
        {def && def.inputs.length > 0 && def.outputs.length > 0 && (
          <div className={styles.portDivider} />
        )}

        {/* Output handles */}
        {def?.outputs.map((output) => (
          <div
            key={`out-${output.name}`}
            className={styles.outputRow}
            title={output.description}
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
              className={`${baseStyles.portHandle} ${baseStyles.portHandleOutput}${
                isDetaching(output.name, 'source') ? ` ${baseStyles.portDetaching}` : ''
              }`}
              style={{ background: getPortColor(output.data_type) }}
            />
          </div>
        ))}
      </div>

      {/* Footer: node count hint */}
      <div className={styles.footer}>
        <span className={styles.footerCount}>{readablePresetNodes(preset).length}</span>
        <span>{t('preset.nodesInside')}</span>
      </div>

      {/* Status footer — error */}
      {data.executionStatus === 'error' && data.error && (
        <div
          className={`${styles.statusBase} ${styles.statusError}`}
          title={errorTitle}
        >
          {t('node.error', { error: data.error })}
        </div>
      )}

      {/* Status footer — running */}
      {data.executionStatus === 'running' && (
        <div className={`${styles.statusBase} ${styles.statusRunning}`}>
          <span className={styles.statusRunningDot} />
          {t('node.running')}
        </div>
      )}

      {/* Status footer — completed */}
      {data.executionStatus === 'completed' && (
        <div className={`${styles.statusBase} ${styles.statusCompleted}`}>
          {t('node.completed')}
        </div>
      )}

      {/* Status footer — cached */}
      {data.executionStatus === 'cached' && (
        <div className={`${styles.statusBase} ${styles.statusCached}`}>
          {t('node.cached')}
        </div>
      )}

      {/* Status footer — skipped */}
      {data.executionStatus === 'skipped' && (
        <div className={`${styles.statusBase} ${styles.statusSkipped}`}>
          {t('node.skipped')}
        </div>
      )}

      {/* Status footer — not selected by a Switch (#656) */}
      {data.executionStatus === 'unselected' && (
        <div className={`${styles.statusBase} ${styles.statusSkipped}`}>
          {t('node.unselected')}
        </div>
      )}
    </div>
  );
}

export default memo(PresetNode);
