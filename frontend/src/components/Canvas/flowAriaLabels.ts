import { useMemo } from 'react';
import type { AriaLabelConfig } from '@xyflow/react';
import { useI18n, type TranslationKey } from '../../i18n';

const DIRECTIONS: Record<string, TranslationKey> = {
  up: 'canvas.aria.dir.up',
  down: 'canvas.aria.dir.down',
  left: 'canvas.aria.dir.left',
  right: 'canvas.aria.dir.right',
};

/**
 * React Flow ships English labels for its zoom controls, minimap, ports and
 * the screen-reader hints on nodes and connections. Every canvas passes this
 * to `ariaLabelConfig` so those read in the UI language too.
 */
export function useFlowAriaLabels(): Partial<AriaLabelConfig> {
  const { t } = useI18n();
  return useMemo(
    () => ({
      'node.a11yDescription.default': t('canvas.aria.nodeHelp'),
      'node.a11yDescription.keyboardDisabled': t('canvas.aria.nodeHelpKeyboard'),
      'node.a11yDescription.ariaLiveMessage': ({ direction, x, y }: { direction: string; x: number; y: number }) =>
        t('canvas.aria.nodeMoved', {
          direction: DIRECTIONS[direction] ? t(DIRECTIONS[direction]) : direction,
          x,
          y,
        }),
      'edge.a11yDescription.default': t('canvas.aria.edgeHelp'),
      'controls.ariaLabel': t('canvas.aria.controls'),
      'controls.zoomIn.ariaLabel': t('canvas.aria.zoomIn'),
      'controls.zoomOut.ariaLabel': t('canvas.aria.zoomOut'),
      'controls.fitView.ariaLabel': t('canvas.aria.fitView'),
      'controls.interactive.ariaLabel': t('canvas.aria.interactive'),
      'minimap.ariaLabel': t('canvas.aria.minimap'),
      'handle.ariaLabel': t('canvas.aria.handle'),
    }),
    [t],
  );
}
