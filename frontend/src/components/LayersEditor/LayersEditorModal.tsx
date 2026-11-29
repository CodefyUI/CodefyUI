import { useState, useCallback, useMemo, useRef, useEffect } from 'react';
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  Controls,
  BackgroundVariant,
  useReactFlow,
  applyNodeChanges,
  applyEdgeChanges,
  type Node,
  type Edge,
  type NodeChange,
  type EdgeChange,
  type NodeTypes,
  type EdgeTypes,
  type Connection,
  type IsValidConnection,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';

import { useTabStore } from '../../store/tabStore';
import { useToastStore } from '../../store/toastStore';
import { isAnyModalOpen, type ModalName } from '../../store/modalState';
import { useDeleteKey } from '../../hooks/useDeleteKey';
import { useI18n, type TranslationKey } from '../../i18n';
import { useFlowAriaLabels } from '../Canvas/flowAriaLabels';
import { generateId } from '../../utils';
import { CANVAS_MIN_ZOOM } from '../../styles/theme';
import { EdgeLaneProvider } from '../Canvas/EdgeLaneContext';
import { SmartDataEdge } from '../Canvas/SmartDataEdge';
import { NumberInput } from '../shared/NumberInput';
import { withNodeCardBoundaries } from '../Nodes/NodeCardBoundary';
import { LayerNode } from './LayerNode';
import { InputNode } from './InputNode';
import { OutputNode } from './OutputNode';
import { PortListEditor } from './PortListEditor';
import {
  graphToFlow,
  flowToGraphJson,
  emptyGraph,
  validateGraph,
  isMergeType,
  colorForType,
  autoLayoutLayers,
  detectImportFormat,
  convertWorkflowForImport,
  type LayerNodeData as GraphLayerNodeData,
  type PortDef,
  type SequentialModelEntry,
} from './graphSerialization';
import type { ParamDefinition } from '../../types';

// ── Layer definitions (matches backend _build_layer) ──

/**
 * A palette entry: what to call a layer type and what to ask the user for.
 *
 * Deliberately carries no colour. It used to, and `graphSerialization` carried
 * a second copy of the same table for the nodes on the canvas, hand-synced —
 * a comment there literally read "duplicated from LAYER_DEFS". Colour now
 * comes from `colorForType()`, which resolves through the `--layer-*` tokens
 * (core#228), so the palette dot and the node it drops onto cannot disagree.
 *
 * `category` is the group heading; `layerCategoryOf()` in graphSerialization
 * classifies the same types for colour, and `LayersEditorModal.test.tsx` holds
 * the two against each other.
 */
interface LayerDef {
  type: string;
  category: string;
  params: ParamDefinition[];
}

const p_int = (name: string, def: number, desc: string, min: number | null = 1): ParamDefinition => (
  { name, param_type: 'int', default: def, description: desc, options: [], min_value: min, max_value: null }
);
const p_float = (name: string, def: number, desc: string, min: number | null = 0, max: number | null = null): ParamDefinition => (
  { name, param_type: 'float', default: def, description: desc, options: [], min_value: min, max_value: max }
);
const p_bool = (name: string, def: boolean, desc: string): ParamDefinition => (
  { name, param_type: 'bool', default: def, description: desc, options: [], min_value: null, max_value: null }
);

/**
 * A one-line hint under a param whose meaning is not obvious from its name
 * (#703). Keyed `Type.param`, because `dim` means something different on
 * Softmax than on Concat.
 */
const PARAM_HINT_KEYS: Record<string, TranslationKey> = {
  'Conv2d.dilation': 'layersEditor.hint.dilation',
  'Conv2d.groups': 'layersEditor.hint.groups',
  'Conv2d.bias': 'layersEditor.hint.bias',
  'LeakyReLU.negative_slope': 'layersEditor.hint.negativeSlope',
  'Softmax.dim': 'layersEditor.hint.softmaxDim',
  'Dropout2d.p': 'layersEditor.hint.dropout2d',
  'MultiHeadAttention.causal': 'layersEditor.param.causalHint',
  'TransformerDecoder.causal': 'layersEditor.param.causalHint',
  'PositionalEncoding.learned': 'layersEditor.param.learnedHint',
};

const LAYER_DEFS: LayerDef[] = [
  // Convolution
  {
    type: 'Conv2d', category: 'Convolution',
    params: [
      p_int('in_channels', 1, 'Input channels'), p_int('out_channels', 32, 'Output channels'), p_int('kernel_size', 3, 'Kernel size'), p_int('stride', 1, 'Stride'), p_int('padding', 1, 'Padding', 0),
      p_int('dilation', 1, 'Kernel spacing'), p_int('groups', 1, 'Channel groups'), p_bool('bias', true, 'Learnable bias'),
    ],
  },
  {
    type: 'Conv1d', category: 'Convolution',
    params: [p_int('in_channels', 1, 'Input channels'), p_int('out_channels', 32, 'Output channels'), p_int('kernel_size', 3, 'Kernel size'), p_int('stride', 1, 'Stride'), p_int('padding', 1, 'Padding', 0)],
  },
  {
    type: 'Conv3d', category: 'Convolution',
    params: [p_int('in_channels', 1, 'Input channels'), p_int('out_channels', 32, 'Output channels'), p_int('kernel_size', 3, 'Kernel size'), p_int('stride', 1, 'Stride'), p_int('padding', 1, 'Padding', 0)],
  },
  {
    type: 'ConvTranspose1d', category: 'Convolution',
    params: [p_int('in_channels', 32, 'Input channels'), p_int('out_channels', 16, 'Output channels'), p_int('kernel_size', 2, 'Kernel size'), p_int('stride', 2, 'Stride'), p_int('padding', 0, 'Padding', 0), p_int('output_padding', 0, 'Output padding', 0)],
  },
  {
    type: 'ConvTranspose2d', category: 'Convolution',
    params: [p_int('in_channels', 32, 'Input channels'), p_int('out_channels', 16, 'Output channels'), p_int('kernel_size', 3, 'Kernel size'), p_int('stride', 1, 'Stride'), p_int('padding', 1, 'Padding', 0)],
  },
  // Normalization
  {
    type: 'BatchNorm2d', category: 'Normalization',
    params: [p_int('num_features', 32, 'Number of features')],
  },
  {
    type: 'BatchNorm1d', category: 'Normalization',
    params: [p_int('num_features', 32, 'Number of features')],
  },
  {
    type: 'LayerNorm', category: 'Normalization',
    params: [p_int('normalized_shape', 512, 'Normalized shape')],
  },
  {
    type: 'RMSNorm', category: 'Normalization',
    params: [p_int('normalized_shape', 512, 'Normalized shape')],
  },
  {
    type: 'GroupNorm', category: 'Normalization',
    params: [p_int('num_groups', 8, 'Number of groups'), p_int('num_channels', 32, 'Number of channels')],
  },
  {
    type: 'InstanceNorm2d', category: 'Normalization',
    params: [p_int('num_features', 32, 'Number of features')],
  },
  // Pooling
  {
    type: 'MaxPool2d', category: 'Pooling',
    params: [p_int('kernel_size', 2, 'Kernel size'), p_int('stride', 2, 'Stride')],
  },
  {
    type: 'AvgPool2d', category: 'Pooling',
    params: [p_int('kernel_size', 2, 'Kernel size'), p_int('stride', 2, 'Stride')],
  },
  {
    type: 'AdaptiveAvgPool2d', category: 'Pooling',
    params: [p_int('output_size', 1, 'Output size')],
  },
  {
    type: 'AdaptiveMaxPool2d', category: 'Pooling',
    params: [p_int('output_size', 1, 'Output size')],
  },
  {
    type: 'MaxPool1d', category: 'Pooling',
    params: [p_int('kernel_size', 2, 'Kernel size'), p_int('stride', 2, 'Stride'), p_int('padding', 0, 'Padding', 0)],
  },
  {
    type: 'AvgPool1d', category: 'Pooling',
    params: [p_int('kernel_size', 2, 'Kernel size'), p_int('stride', 2, 'Stride'), p_int('padding', 0, 'Padding', 0)],
  },
  {
    type: 'AdaptiveAvgPool1d', category: 'Pooling',
    params: [p_int('output_size', 1, 'Output size')],
  },
  {
    type: 'MaxPool3d', category: 'Pooling',
    params: [p_int('kernel_size', 2, 'Kernel size'), p_int('stride', 2, 'Stride'), p_int('padding', 0, 'Padding', 0)],
  },
  // Regularization
  {
    type: 'Dropout', category: 'Regularization',
    params: [p_float('p', 0.5, 'Dropout probability', 0, 1)],
  },
  {
    type: 'Dropout2d', category: 'Regularization',
    params: [p_float('p', 0.5, 'Channel drop probability', 0, 1)],
  },
  // Linear
  {
    type: 'Linear', category: 'Linear',
    params: [p_int('in_features', 512, 'Input features'), p_int('out_features', 10, 'Output features')],
  },
  {
    type: 'Embedding', category: 'Linear',
    params: [p_int('num_embeddings', 10000, 'Vocabulary size'), p_int('embedding_dim', 256, 'Embedding dimension')],
  },
  // Recurrent — the backend's LSTMBlock / GRUBlock / RNNBlock wrappers.
  // All three default to batch_first, because inside a layer-editor model the
  // input always arrives from a DataLoader, which is batch-first.
  {
    type: 'LSTM', category: 'Recurrent',
    params: [p_int('input_size', 128, 'Input feature size'), p_int('hidden_size', 256, 'Hidden state size'), p_int('num_layers', 1, 'Stacked recurrent layers')],
  },
  {
    type: 'GRU', category: 'Recurrent',
    params: [p_int('input_size', 128, 'Input feature size'), p_int('hidden_size', 256, 'Hidden state size'), p_int('num_layers', 1, 'Stacked recurrent layers')],
  },
  {
    type: 'RNN', category: 'Recurrent',
    params: [p_int('input_size', 128, 'Input feature size'), p_int('hidden_size', 256, 'Hidden state size'), p_int('num_layers', 1, 'Stacked recurrent layers')],
  },
  // Attention
  {
    type: 'MultiHeadAttention', category: 'Attention',
    params: [p_int('embed_dim', 512, 'Model dimension'), p_int('num_heads', 8, 'Number of heads'), p_bool('causal', false, 'Mask each position to itself and earlier positions')],
  },
  {
    type: 'TransformerEncoder', category: 'Attention',
    params: [p_int('d_model', 512, 'Model dimension'), p_int('nhead', 8, 'Number of heads'), p_int('num_layers', 1, 'Stacked blocks'), p_int('dim_feedforward', 2048, 'FFN hidden size')],
  },
  {
    type: 'TransformerDecoder', category: 'Attention',
    params: [p_int('d_model', 512, 'Model dimension'), p_int('nhead', 8, 'Number of heads'), p_int('num_layers', 1, 'Stacked blocks'), p_int('dim_feedforward', 2048, 'FFN hidden size'), p_bool('causal', true, 'Mask each position to itself and earlier positions')],
  },
  // The backend's PositionalEncodingBlock: adds a sinusoidal (or learned)
  // position code, the order information attention layers lack on their own.
  {
    type: 'PositionalEncoding', category: 'Attention',
    params: [p_int('d_model', 512, 'Model dimension'), p_int('max_len', 512, 'Longest sequence'), p_bool('learned', false, 'Trainable table instead of sinusoidal')],
  },
  // Utility
  {
    type: 'Flatten', category: 'Utility',
    params: [],
  },
  {
    type: 'Identity', category: 'Utility',
    params: [],
  },
  {
    type: 'PixelShuffle', category: 'Utility',
    params: [p_int('upscale_factor', 2, 'Height and width grow by this factor')],
  },
  {
    type: 'SelectIndex', category: 'Utility',
    params: [p_int('dim', 1, 'Dimension to select along', 0), p_int('index', -1, 'Index to keep (-1 = last)', null)],
  },
  // Activations
  { type: 'ReLU', category: 'Activation', params: [] },
  { type: 'LeakyReLU', category: 'Activation', params: [p_float('negative_slope', 0.01, 'Slope for negative inputs')] },
  { type: 'GELU', category: 'Activation', params: [] },
  { type: 'SiLU', category: 'Activation', params: [] },
  { type: 'Mish', category: 'Activation', params: [] },
  { type: 'ELU', category: 'Activation', params: [] },
  { type: 'SELU', category: 'Activation', params: [] },
  { type: 'PReLU', category: 'Activation', params: [] },
  { type: 'Sigmoid', category: 'Activation', params: [] },
  { type: 'Tanh', category: 'Activation', params: [] },
  { type: 'Hardswish', category: 'Activation', params: [] },
  { type: 'Softmax', category: 'Activation', params: [p_int('dim', -1, 'Dimension that sums to 1', null)] },
];

const MERGE_LAYER_DEFS: LayerDef[] = [
  { type: 'Add', category: 'Merge', params: [] },
  { type: 'Concat', category: 'Merge', params: [p_int('dim', 1, 'Concatenation dim')] },
  { type: 'Multiply', category: 'Merge', params: [] },
  { type: 'Subtract', category: 'Merge', params: [] },
  { type: 'Mean', category: 'Merge', params: [] },
  { type: 'Stack', category: 'Merge', params: [p_int('dim', 1, 'Stack dim')] },
];

/**
 * Exported so a test can hold `category` against `layerCategoryOf()` — the
 * group a type is filed under in the palette and the group it is coloured by
 * have to be the same group, and nothing but a test can say so now that the
 * colour no longer sits next to the category on the same line.
 */
export const ALL_LAYER_DEFS: LayerDef[] = [...LAYER_DEFS, ...MERGE_LAYER_DEFS];

/**
 * The text of whatever a `throw` produced. An import failure reaches the
 * student as "Import failed: <this>", and a throw that is not an Error — a
 * string out of a parser, a rejected DOM value — would otherwise land in that
 * sentence as "undefined".
 */
function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** Palette heading per `category`. The English value stays the internal key. */
const CATEGORY_KEYS: Record<string, TranslationKey> = {
  Convolution: 'layersEditor.category.convolution',
  Normalization: 'layersEditor.category.normalization',
  Pooling: 'layersEditor.category.pooling',
  Regularization: 'layersEditor.category.regularization',
  Linear: 'layersEditor.category.linear',
  Recurrent: 'layersEditor.category.recurrent',
  Attention: 'layersEditor.category.attention',
  Utility: 'layersEditor.category.utility',
  Activation: 'layersEditor.category.activation',
  Merge: 'layersEditor.category.merge',
};
const LAYER_DEF_MAP_FULL = new Map(ALL_LAYER_DEFS.map((d) => [d.type, d]));

// ── Layer Palette Item ──

function LayerPaletteItem({ def }: { def: LayerDef }) {
  const [hovered, setHovered] = useState(false);

  const handleDragStart = (event: React.DragEvent) => {
    event.dataTransfer.setData('application/codefyui-layer', def.type);
    event.dataTransfer.effectAllowed = 'move';
  };

  return (
    <div
      draggable
      onDragStart={handleDragStart}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      style={{
        padding: '6px 10px',
        margin: '2px 0',
        borderRadius: 5,
        cursor: 'grab',
        background: hovered ? '#2a2a2a' : 'transparent',
        border: '1px solid',
        borderColor: hovered ? '#444' : 'transparent',
        transition: 'all 0.15s',
        userSelect: 'none',
        display: 'flex',
        alignItems: 'center',
        gap: 8,
      }}
    >
      <span
        style={{
          width: 8,
          height: 8,
          borderRadius: '50%',
          background: colorForType(def.type),
          flexShrink: 0,
        }}
      />
      <span style={{ fontSize: '0.8125rem', color: '#ddd', fontWeight: 500 }}>
        {def.type}
      </span>
    </div>
  );
}

// ── Param Editor Panel ──

function ParamEditor({
  node,
  onParamChange,
  onDelete,
}: {
  node: Node<GraphLayerNodeData>;
  onParamChange: (nodeId: string, paramName: string, value: any) => void;
  onDelete: (nodeId: string) => void;
}) {
  const { t } = useI18n();
  const def = LAYER_DEF_MAP_FULL.get(node.data.layerType);

  return (
    <div style={{ padding: '12px 10px' }}>
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 6,
          marginBottom: 12,
          paddingBottom: 8,
          borderBottom: '1px solid #333',
        }}
      >
        <span
          style={{
            width: 10,
            height: 10,
            borderRadius: '50%',
            background: node.data.color,
            flexShrink: 0,
          }}
        />
        <span style={{ fontSize: '0.9375rem', fontWeight: 700, color: '#eee', flex: 1 }}>
          {node.data.layerType}
        </span>
        <button type="button"
          onClick={() => onDelete(node.id)}
          style={{
            padding: '3px 8px',
            background: '#3a1515',
            border: '1px solid #F44336',
            borderRadius: 4,
            fontSize: '0.6875rem',
            cursor: 'pointer',
          }}
        >
          {t('layersEditor.deleteLayer')}
        </button>
      </div>

      {(!def || def.params.length === 0) && (
        <div style={{ fontSize: '0.75rem', color: '#666', textAlign: 'center', padding: '8px 0' }}>
          {t('layersEditor.noParams')}
        </div>
      )}

      {def?.params.map((p) => {
        const val = node.data.params[p.name] ?? p.default;
        const hintKey = PARAM_HINT_KEYS[`${def.type}.${p.name}`];
        const hint = hintKey && (
          <div style={{ fontSize: '0.6875rem', color: '#888', marginTop: 3 }}>{t(hintKey)}</div>
        );
        if (p.param_type === 'bool') {
          return (
            <div key={p.name} style={{ marginBottom: 8 }}>
              <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.75rem', color: '#999', fontWeight: 500 }}>
                <input
                  type="checkbox"
                  checked={Boolean(val)}
                  onChange={(e) => onParamChange(node.id, p.name, e.target.checked)}
                />
                {p.name}
              </label>
              {hint}
            </div>
          );
        }
        return (
          <div key={p.name} style={{ marginBottom: 8 }}>
            <label style={{ display: 'block', fontSize: '0.75rem', color: '#999', marginBottom: 3, fontWeight: 500 }}>
              {p.name}
            </label>
            <NumberInput
              value={val}
              integer={p.param_type === 'int'}
              step={p.param_type === 'float' ? 'any' : 1}
              min={p.min_value ?? undefined}
              max={p.max_value ?? undefined}
              onCommit={(n) => onParamChange(node.id, p.name, n)}
              style={{
                width: '100%',
                padding: '5px 8px',
                background: '#222',
                border: '1px solid #444',
                borderRadius: 4,
                color: '#ddd',
                fontSize: '0.8125rem',
                outline: 'none',
                boxSizing: 'border-box',
              }}
            />
            {hint}
          </div>
        );
      })}
    </div>
  );
}

// ── SequentialModel Selector (for multi-model workflow import) ──

function SequentialModelSelector({
  models,
  onSelect,
  onCancel,
}: {
  models: SequentialModelEntry[];
  onSelect: (layersJson: string) => void;
  onCancel: () => void;
}) {
  const { t } = useI18n();
  const [selectedIdx, setSelectedIdx] = useState(0);

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 1100,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        background: 'rgba(0,0,0,0.5)',
      }}
      onClick={onCancel}
    >
      <div
        style={{
          background: '#1a1a1a',
          border: '1px solid #333',
          borderRadius: 10,
          width: 400,
          maxHeight: '60vh',
          display: 'flex',
          flexDirection: 'column',
          boxShadow: '0 12px 40px rgba(0,0,0,0.5)',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{
          padding: '12px 16px',
          borderBottom: '1px solid #333',
          fontWeight: 700,
          fontSize: '0.9375rem',
          color: '#eee',
        }}>
          {t('layersEditor.import.selectModel')}
        </div>
        <div style={{ flex: 1, overflowY: 'auto', padding: '8px 12px' }}>
          {models.map((m, i) => (
            <div
              key={m.nodeId}
              onClick={() => setSelectedIdx(i)}
              style={{
                padding: '10px 12px',
                margin: '4px 0',
                borderRadius: 6,
                cursor: 'pointer',
                border: selectedIdx === i ? '1px solid #F44336' : '1px solid #333',
                background: selectedIdx === i ? 'rgba(244,67,54,0.1)' : '#222',
                transition: 'all 0.15s',
              }}
            >
              <div style={{ fontWeight: 600, color: '#eee', fontSize: '0.8125rem' }}>
                {m.label}
              </div>
              <div style={{ fontSize: '0.6875rem', color: '#666', marginTop: 2 }}>
                ID: {m.nodeId}
              </div>
            </div>
          ))}
        </div>
        <div style={{
          padding: '10px 16px',
          borderTop: '1px solid #333',
          display: 'flex',
          justifyContent: 'flex-end',
          gap: 8,
        }}>
          <button type="button"
            onClick={onCancel}
            style={{
              padding: '6px 14px',
              background: '#2a2a2a',
              border: '1px solid #444',
              borderRadius: 5,
              color: '#aaa',
              fontSize: '0.8125rem',
              cursor: 'pointer',
            }}
          >
            {t('layersEditor.cancel')}
          </button>
          <button type="button"
            onClick={() => onSelect(models[selectedIdx].layersJson)}
            style={{
              padding: '6px 14px',
              background: '#F44336',
              border: 'none',
              borderRadius: 5,
              color: '#fff',
              fontSize: '0.8125rem',
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            {t('layersEditor.import')}
          </button>
        </div>
      </div>
    </div>
  );
}

// ── Inner Flow (needs ReactFlowProvider wrapping) ──

const edgeTypes: EdgeTypes = {
  default: SmartDataEdge,
};

// Every card draws inside its own NodeCardBoundary, as on the main canvas: one
// that throws becomes a small box naming the layer, not a stopped page.
const nodeTypes: NodeTypes = withNodeCardBoundaries({
  layerNode: LayerNode,
  inputNode: InputNode,
  outputNode: OutputNode,
});

/**
 * This editor IS a modal (`layersModalNodeId`), so its own open-ness must not
 * refuse its own Delete — only something stacked ON TOP of it does (#475).
 */
const IGNORE_OWN_MODAL: readonly ModalName[] = ['layersModal'];

/**
 * React Flow's `onBeforeDelete` for the editor's canvas: no deletion while
 * something is open on top of it. The key is `useDeleteKey`'s, as on the main
 * canvas (`FlowCanvas`), and it deletes through `deleteElements`, which asks
 * this (#501). The refusal moved here from unbinding the key while a modal
 * was on top, which made React Flow's own binding miss the release of the key
 * that opened that modal and swallow the first Delete after it closed (#491).
 */
async function allowDeleteWithNothingOnTop(): Promise<boolean> {
  return !isAnyModalOpen(IGNORE_OWN_MODAL);
}

function LayersFlowInner({
  initialLayersJson,
  onApply,
  onCancel,
}: {
  initialLayersJson: string;
  onApply: (layersJson: string) => void;
  onCancel: () => void;
}) {
  const { t } = useI18n();
  const flowAriaLabels = useFlowAriaLabels();
  const { screenToFlowPosition, fitView } = useReactFlow();
  // Delete, in place of React Flow's own binding (#501).
  useDeleteKey();
  const fileInputRef = useRef<HTMLInputElement>(null);

  const initial = useMemo(() => {
    const parsed = graphToFlow(initialLayersJson);
    if (parsed.nodes.length === 0) return emptyGraph();
    return parsed;
  }, [initialLayersJson]);

  const [nodes, setNodes] = useState<Node<GraphLayerNodeData>[]>(initial.nodes);
  const [edges, setEdges] = useState<Edge[]>(initial.edges);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [search, setSearch] = useState('');
  const [snapEnabled, setSnapEnabled] = useState(false);
  const [selectorModels, setSelectorModels] = useState<SequentialModelEntry[] | null>(null);

  // Snap all existing nodes to grid when snap is enabled
  useEffect(() => {
    if (!snapEnabled) return;
    const GRID = 20;
    setNodes((prev) => {
      const snapped = prev.map((node) => ({
        ...node,
        position: {
          x: Math.round(node.position.x / GRID) * GRID,
          y: Math.round(node.position.y / GRID) * GRID,
        },
      }));
      const changed = snapped.some(
        (n, i) =>
          n.position.x !== prev[i].position.x ||
          n.position.y !== prev[i].position.y
      );
      return changed ? snapped : prev;
    });
  }, [snapEnabled]);

  useEffect(() => {
    const timerId = setTimeout(() => fitView({ padding: 0.3 }), 50);
    return () => clearTimeout(timerId);
  }, [fitView]);

  const selectedNode = nodes.find((n) => n.id === selectedNodeId) ?? null;

  const handleNodesChange = useCallback(
    (changes: NodeChange[]) => {
      setNodes((prev) => applyNodeChanges(changes, prev) as Node<GraphLayerNodeData>[]);
    },
    []
  );

  const onEdgesChange = useCallback(
    (changes: EdgeChange[]) => {
      setEdges((eds) => applyEdgeChanges(changes, eds));
    },
    []
  );

  const isValidConnection = useCallback<IsValidConnection<Edge>>(
    (conn) => {
      // `IsValidConnection<Edge>` receives `Edge | Connection`; both expose
      // the same source / target / *Handle fields used below.
      const targetNode = nodes.find((n) => n.id === conn.target);
      if (!targetNode) return false;
      if (!targetNode.data.isMerge && !targetNode.data.isBoundary) {
        const existing = edges.filter((e) => e.target === conn.target);
        if (existing.length >= 1) return false;
      }
      // Output port: reject if already has incoming for that handle
      if (targetNode.data.layerType === 'Output' && conn.targetHandle) {
        const existing = edges.filter((e) => e.target === conn.target && e.targetHandle === conn.targetHandle);
        if (existing.length >= 1) return false;
      }
      return true;
    },
    [nodes, edges]
  );

  const onConnect = useCallback(
    (params: Connection) => {
      setEdges((eds) => [
        // A named target handle holds one branch: a new wire into a merge
        // operand (Subtract a/b, Concat/Stack in0, in1, ...) replaces the
        // old one. Output ports never get here twice (isValidConnection),
        // and plain layers have no handle id.
        ...(params.targetHandle
          ? eds.filter((e) => !(e.target === params.target && e.targetHandle === params.targetHandle))
          : eds),
        {
          id: generateId(),
          source: params.source,
          sourceHandle: params.sourceHandle ?? undefined,
          target: params.target,
          targetHandle: params.targetHandle ?? undefined,
          style: { stroke: '#555', strokeWidth: 2 },
        },
      ]);
    },
    []
  );

  const addLayer = useCallback(
    (layerType: string, position: { x: number; y: number }) => {
      const def = LAYER_DEF_MAP_FULL.get(layerType);
      if (!def) return;

      const defaultParams: Record<string, any> = {};
      for (const p of def.params) defaultParams[p.name] = p.default;

      const newNode: Node<GraphLayerNodeData> = {
        id: generateId(),
        type: 'layerNode',
        position,
        data: {
          layerType,
          params: defaultParams,
          color: colorForType(layerType),
          isMerge: isMergeType(layerType),
          isBoundary: false,
        },
      };
      setNodes((prev) => [...prev, newNode]);
    },
    []
  );

  const handleDragOver = useCallback((event: React.DragEvent) => {
    event.preventDefault();
    event.dataTransfer.dropEffect = 'move';
  }, []);

  const handleDrop = useCallback(
    (event: React.DragEvent) => {
      event.preventDefault();
      const layerType = event.dataTransfer.getData('application/codefyui-layer');
      if (!layerType) return;

      const position = screenToFlowPosition({
        x: event.clientX,
        y: event.clientY,
      });
      addLayer(layerType, position);
    },
    [screenToFlowPosition, addLayer]
  );

  const handleParamChange = useCallback((nodeId: string, paramName: string, value: any) => {
    setNodes((prev) =>
      prev.map((n) =>
        n.id === nodeId
          ? { ...n, data: { ...n.data, params: { ...n.data.params, [paramName]: value } } }
          : n
      )
    );
  }, []);

  const handleDeleteLayer = useCallback((nodeId: string) => {
    setNodes((prev) => prev.filter((n) => n.id !== nodeId));
    setEdges((prev) => prev.filter((e) => e.source !== nodeId && e.target !== nodeId));
    // Only ever invoked from the ParamEditor delete button on the selected node, so
    // `prev` always equals nodeId here (the `: prev` false arm is dead).
    /* v8 ignore start */
    setSelectedNodeId((prev) => (prev === nodeId ? null : prev));
    /* v8 ignore stop */
  }, []);

  const handleUpdatePorts = useCallback((nodeId: string, ports: PortDef[]) => {
    setNodes((prev) =>
      prev.map((n) => (n.id === nodeId ? { ...n, data: { ...n.data, ports } } : n))
    );
  }, []);

  const handleRemoveEdges = useCallback((edgeIds: string[]) => {
    const idSet = new Set(edgeIds);
    setEdges((prev) => prev.filter((e) => !idSet.has(e.id)));
  }, []);

  const handleApply = () => {
    const err = validateGraph(nodes, edges);
    if (err) {
      useToastStore.getState().addToast(t(err.key, err.params), 'error');
      return;
    }
    onApply(flowToGraphJson(nodes, edges));
  };

  const handleExport = () => {
    const json = flowToGraphJson(nodes, edges);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'model_architecture.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleAutoLayout = useCallback(() => {
    setNodes((prev) => autoLayoutLayers(prev, edges));
    setTimeout(() => fitView({ padding: 0.3 }), 50);
  }, [edges, fitView]);

  const handleImport = () => {
    fileInputRef.current?.click();
  };

  const loadGraphSpecIntoEditor = useCallback(
    (json: string) => {
      const { nodes: newNodes, edges: newEdges } = graphToFlow(json);
      if (newNodes.length === 0) throw new Error(t('layersEditor.import.emptyGraph'));
      setNodes(newNodes);
      setEdges(newEdges);
      setSelectedNodeId(null);
      setTimeout(() => fitView({ padding: 0.3 }), 50);
    },
    [fitView, t],
  );

  const handleSelectSequentialModel = useCallback(
    (layersJson: string) => {
      setSelectorModels(null);
      try {
        loadGraphSpecIntoEditor(layersJson);
      } catch (err) {
        useToastStore.getState().addToast(t('layersEditor.import.fail', { error: errorText(err) }), 'error');
      }
    },
    [loadGraphSpecIntoEditor, t],
  );

  const handleFileSelect = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      try {
        const text = e.target?.result as string;
        const detection = detectImportFormat(text);

        switch (detection.kind) {
          case 'graphspec':
            loadGraphSpecIntoEditor(detection.json);
            break;

          case 'workflow-layers': {
            const { spec, issues } = convertWorkflowForImport(detection.workflowData);
            const describe = (level: 'error' | 'warning') =>
              issues.filter((i) => i.level === level).map((i) => t(i.key, i.params)).join(' ');
            // A canvas node the layer editor cannot express stops the import:
            // loading the rest would build a model that computes something else.
            const refusals = describe('error');
            if (refusals) throw new Error(refusals);
            const json = JSON.stringify(spec);
            const { nodes: newNodes, edges: newEdges } = graphToFlow(json);
            // convertWorkflowToGraphSpec always wraps the result in Input + Output
            // nodes, so graphToFlow yields >= 2 nodes and this throw is unreachable.
            /* v8 ignore start */
            if (newNodes.length === 0) throw new Error('No convertible layers found');
            /* v8 ignore stop */
            setNodes(autoLayoutLayers(newNodes, newEdges));
            setEdges(newEdges);
            setSelectedNodeId(null);
            setTimeout(() => fitView({ padding: 0.3 }), 50);
            const warnings = describe('warning');
            if (warnings) {
              useToastStore.getState().addToast(t('layersEditor.import.warnings', { warnings }), 'warning');
            }
            break;
          }

          case 'workflow-sequential':
            if (detection.models.length === 1) {
              loadGraphSpecIntoEditor(detection.models[0].layersJson);
            } else {
              setSelectorModels(detection.models);
            }
            break;

          case 'unknown':
          default:
            throw new Error(t('layersEditor.import.noContent'));
        }
      } catch (err) {
        useToastStore.getState().addToast(t('layersEditor.import.fail', { error: errorText(err) }), 'error');
      }
    };
    reader.readAsText(file);
    event.target.value = '';
  };

  // Filter layer palette (ALL_LAYER_DEFS so Merge shows up)
  const filteredDefs = search.trim()
    ? ALL_LAYER_DEFS.filter((d) => d.type.toLowerCase().includes(search.toLowerCase()))
    : ALL_LAYER_DEFS;

  const groupedDefs = useMemo(() => {
    const groups: Record<string, LayerDef[]> = {};
    for (const d of filteredDefs) {
      if (!groups[d.category]) groups[d.category] = [];
      groups[d.category].push(d);
    }
    return groups;
  }, [filteredDefs]);

  // i18n category labels. `category` stays the English key everywhere else
  // (colours and layerCategoryOf() are pinned to it); only the display moves.
  const getCategoryLabel = (category: string) => {
    const key = CATEGORY_KEYS[category];
    // Every category in ALL_LAYER_DEFS has a key, so the English-name fallback
    // is unreachable until someone adds a category without one.
    /* v8 ignore next -- @preserve */
    if (!key) return category;
    return t(key);
  };

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 1000,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        background: 'rgba(0,0,0,0.7)',
        backdropFilter: 'blur(6px)',
      }}
      onClick={(e) => {
        // The inner panel calls stopPropagation, so this handler only ever fires for
        // direct backdrop clicks where target === currentTarget (else branch is dead).
        /* v8 ignore start */
        if (e.target === e.currentTarget) onCancel();
        /* v8 ignore stop */
      }}
    >
      <div
        style={{
          background: '#1a1a1a',
          border: '1px solid #333',
          borderRadius: 12,
          width: '95vw',
          maxWidth: 1700,
          height: '90vh',
          display: 'flex',
          flexDirection: 'column',
          boxShadow: '0 20px 60px rgba(0,0,0,0.6)',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div
          style={{
            padding: '12px 20px',
            borderBottom: '2px solid #F44336',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexShrink: 0,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span style={{ fontSize: '1.0625rem', fontWeight: 700, color: '#eee' }}>
              {t('layersEditor.title')}
            </span>
            <span
              style={{
                fontSize: '0.6875rem',
                background: 'rgba(244,67,54,0.15)',
                padding: '2px 8px',
                borderRadius: 3,
                fontWeight: 600,
              }}
            >
              {t('layersEditor.layerCount', { count: nodes.length })}
            </span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <button type="button"
              onClick={() => setSnapEnabled((v) => !v)}
              title={t('layersEditor.snapTitle')}
              style={{
                padding: '5px 12px',
                background: snapEnabled ? 'rgba(244,67,54,0.18)' : '#2a2a2a',
                border: snapEnabled ? '1px solid #F44336' : '1px solid #444',
                borderRadius: 5,
                color: snapEnabled ? '#F44336' : '#aaa',
                fontSize: '0.75rem',
                cursor: 'pointer',
                fontWeight: 600,
              }}
            >
              {snapEnabled ? t('layersEditor.snapOn') : t('layersEditor.snapOff')}
            </button>
            <button type="button"
              onClick={handleAutoLayout}
              title={t('layersEditor.autoLayoutTitle')}
              style={{
                padding: '5px 12px',
                background: '#2a2a2a',
                border: '1px solid #444',
                borderRadius: 5,
                color: '#aaa',
                fontSize: '0.75rem',
                cursor: 'pointer',
              }}
            >
              {t('layersEditor.autoLayout')}
            </button>
            <button type="button"
              onClick={handleImport}
              title={t('layersEditor.import.title')}
              style={{
                padding: '5px 12px',
                background: '#2a2a2a',
                border: '1px solid #444',
                borderRadius: 5,
                color: '#aaa',
                fontSize: '0.75rem',
                cursor: 'pointer',
              }}
            >
              {t('layersEditor.import')}
            </button>
            <button type="button"
              onClick={handleExport}
              title={t('layersEditor.export.title')}
              style={{
                padding: '5px 12px',
                background: '#2a2a2a',
                border: '1px solid #444',
                borderRadius: 5,
                color: '#aaa',
                fontSize: '0.75rem',
                cursor: 'pointer',
              }}
            >
              {t('layersEditor.export')}
            </button>
            <button type="button"
              onClick={onCancel}
              style={{
                background: 'transparent',
                border: 'none',
                color: '#666',
                fontSize: '1.125rem',
                cursor: 'pointer',
                padding: '0 4px',
                lineHeight: 1,
                marginLeft: 8,
              }}
            >
              ✕
            </button>
          </div>
        </div>

        {/* Body: palette | canvas | param editor */}
        <div style={{ flex: 1, display: 'flex', overflow: 'hidden' }}>
          {/* Layer Palette */}
          <div
            style={{
              width: 180,
              borderRight: '1px solid #2a2a2a',
              display: 'flex',
              flexDirection: 'column',
              flexShrink: 0,
            }}
          >
            <div style={{ padding: '8px 10px', borderBottom: '1px solid #2a2a2a', flexShrink: 0 }}>
              <div
                style={{
                  fontSize: '0.6875rem',
                  fontWeight: 700,
                  color: '#888',
                  letterSpacing: '0.08em',
                  textTransform: 'uppercase',
                  marginBottom: 6,
                }}
              >
                {t('layersEditor.palette')}
              </div>
              <input
                type="text"
                placeholder={t('layersEditor.searchLayers')}
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                style={{
                  width: '100%',
                  padding: '4px 8px',
                  background: '#222',
                  border: '1px solid #333',
                  borderRadius: 4,
                  color: '#ddd',
                  fontSize: '0.75rem',
                  outline: 'none',
                  boxSizing: 'border-box',
                }}
              />
            </div>
            <div style={{ flex: 1, overflowY: 'auto', padding: '4px 6px' }}>
              {Object.entries(groupedDefs).map(([category, defs]) => (
                <div key={category} style={{ marginBottom: 6 }}>
                  <div
                    style={{
                      fontSize: '0.625rem',
                      fontWeight: 700,
                      color: '#666',
                      letterSpacing: '0.06em',
                      textTransform: 'uppercase',
                      padding: '4px 4px 2px',
                    }}
                  >
                    {getCategoryLabel(category)}
                  </div>
                  {defs.map((d) => (
                    <LayerPaletteItem key={d.type} def={d} />
                  ))}
                </div>
              ))}
            </div>
          </div>

          {/* Canvas */}
          <div style={{ flex: 1, position: 'relative' }}>
            {nodes.length === 0 && (
              <div
                style={{
                  position: 'absolute',
                  inset: 0,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  zIndex: 10,
                  pointerEvents: 'none',
                }}
              >
                <div
                  style={{
                    color: '#555',
                    fontSize: '0.875rem',
                    textAlign: 'center',
                    padding: '20px',
                  }}
                >
                  {t('layersEditor.empty')}
                </div>
              </div>
            )}
            <EdgeLaneProvider edges={edges} nodes={nodes}>
              <ReactFlow
                nodes={nodes}
                ariaLabelConfig={flowAriaLabels}
                edges={edges}
                onNodesChange={handleNodesChange}
                onEdgesChange={onEdgesChange}
                onNodeClick={(_, node) => setSelectedNodeId(node.id)}
                onPaneClick={() => setSelectedNodeId(null)}
                onDragOver={handleDragOver}
                onDrop={handleDrop}
                onConnect={onConnect}
                isValidConnection={isValidConnection}
                nodeTypes={nodeTypes}
                edgeTypes={edgeTypes}
                fitView
                minZoom={CANVAS_MIN_ZOOM}
                snapToGrid={snapEnabled}
                snapGrid={[20, 20]}
                proOptions={{ hideAttribution: true }}
                // Off: `useDeleteKey` handles Delete (#501).
                deleteKeyCode={null}
                onBeforeDelete={allowDeleteWithNothingOnTop}
                onNodesDelete={(deleted) => {
                  const ids = new Set(deleted.map((n) => n.id));
                  setNodes((prev) => prev.filter((n) => !ids.has(n.id)));
                  setEdges((prev) => prev.filter((e) => !ids.has(e.source) && !ids.has(e.target)));
                  setSelectedNodeId((prev) => (prev && ids.has(prev) ? null : prev));
                }}
                style={{ background: 'var(--surface-canvas)' }}
                defaultEdgeOptions={{
                  animated: false,
                  style: { stroke: '#555', strokeWidth: 2 },
                }}
              >
                <Background
                  color="#2a2a2a"
                  variant={BackgroundVariant.Dots}
                  gap={20}
                  size={1}
                />
                <Controls />
              </ReactFlow>
            </EdgeLaneProvider>
          </div>

          {/* Param Editor */}
          <div
            style={{
              width: 220,
              borderLeft: '1px solid #2a2a2a',
              display: 'flex',
              flexDirection: 'column',
              flexShrink: 0,
            }}
          >
            <div
              style={{
                padding: '10px 10px',
                borderBottom: '1px solid #2a2a2a',
                fontSize: '0.6875rem',
                fontWeight: 700,
                color: '#888',
                letterSpacing: '0.08em',
                textTransform: 'uppercase',
                flexShrink: 0,
              }}
            >
              {t('layersEditor.params')}
            </div>
            <div style={{ flex: 1, overflowY: 'auto' }}>
              {selectedNode ? (
                selectedNode.data.isBoundary ? (
                  <PortListEditor
                    node={selectedNode}
                    edges={edges}
                    onUpdatePorts={handleUpdatePorts}
                    onRemoveEdges={handleRemoveEdges}
                  />
                ) : (
                  <ParamEditor
                    node={selectedNode}
                    onParamChange={handleParamChange}
                    onDelete={handleDeleteLayer}
                  />
                )
              ) : (
                <div
                  style={{
                    padding: '20px 10px',
                    textAlign: 'center',
                    color: '#555',
                    fontSize: '0.75rem',
                  }}
                >
                  {t('layersEditor.noParams')}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Footer */}
        <div
          style={{
            padding: '10px 20px',
            borderTop: '1px solid #2a2a2a',
            display: 'flex',
            justifyContent: 'flex-end',
            gap: 8,
            flexShrink: 0,
          }}
        >
          <button type="button"
            onClick={onCancel}
            style={{
              padding: '7px 16px',
              background: '#2a2a2a',
              border: '1px solid #444',
              borderRadius: 6,
              color: '#aaa',
              fontSize: '0.8125rem',
              cursor: 'pointer',
            }}
          >
            {t('layersEditor.cancel')}
          </button>
          <button type="button"
            onClick={handleApply}
            style={{
              padding: '7px 16px',
              background: '#F44336',
              border: 'none',
              borderRadius: 6,
              color: '#fff',
              fontSize: '0.8125rem',
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            {t('layersEditor.apply')}
          </button>
        </div>

        {/* SequentialModel selector for multi-model workflow import */}
        {selectorModels && (
          <SequentialModelSelector
            models={selectorModels}
            onSelect={handleSelectSequentialModel}
            onCancel={() => setSelectorModels(null)}
          />
        )}

        {/* Hidden file input for import */}
        <input
          ref={fileInputRef}
          type="file"
          accept=".json"
          style={{ display: 'none' }}
          onChange={handleFileSelect}
        />
      </div>
    </div>
  );
}

// ── Main Export ──

export function LayersEditorModal() {
  // Optional, like the three other root-mounted modals: this is mounted for
  // the whole session, including while no tab is open at all (the welcome
  // screen). There is no editor to show then, and the guard below already
  // says so -- what the non-null assertion did was crash on the way to it.
  const activeTab = useTabStore((s) => s.tabs.find((t) => t.id === s.activeTabId) ?? null);
  const closeLayersModal = useTabStore((s) => s.closeLayersModal);
  const updateNodeLayers = useTabStore((s) => s.updateNodeLayers);

  const nodeId = activeTab?.layersModalNodeId ?? null;
  const node = activeTab?.nodes.find((n) => n.id === nodeId);

  if (!nodeId || !node) return null;

  const layersJson = (node.data.params?.layers as string) ?? '{}';

  const handleApply = (newLayersJson: string) => {
    updateNodeLayers(nodeId, newLayersJson);
    closeLayersModal();
  };

  return (
    <ReactFlowProvider>
      <LayersFlowInner
        initialLayersJson={layersJson}
        onApply={handleApply}
        onCancel={closeLayersModal}
      />
    </ReactFlowProvider>
  );
}
