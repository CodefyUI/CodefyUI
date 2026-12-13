import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { describe, it, expect, beforeEach, vi, afterEach } from 'vitest';
import { act, render, screen, fireEvent, waitFor } from '@testing-library/react';
import { ReactFlow, ReactFlowProvider, type Edge, type Node, type NodeTypes } from '@xyflow/react';
import { renderWithFlow } from '../../test/utils';
import { useI18n } from '../../i18n';
import { useUIStore } from '../../store/uiStore';
import { useTabStore } from '../../store/tabStore';
import { useToastStore } from '../../store/toastStore';
import { _resetPackStoreForTesting, usePackStore } from '../../store/packStore';
import type { NodeDefinition, NodeData, NodeProgress } from '../../types';
import * as rest from '../../api/rest';
import type { PackItem, PackItemStatus, PackSummary } from '../../api/rest';
import { CATEGORY_COLORS, STATUS_COLORS, NODE_HEADER_TINT, mixColor } from '../../styles/theme';
import BaseNode, { BaseNodeBody } from './BaseNode';
import { getPortColor } from '../../utils';

// ── Helpers ──────────────────────────────────────────────────────────────

function makeDef(overrides: Partial<NodeDefinition> = {}): NodeDefinition {
  return {
    node_name: 'Linear',
    category: 'CNN',
    description: 'A linear layer',
    inputs: [
      {
        name: 'in',
        data_type: 'TENSOR',
        description: 'input tensor',
        optional: false,
      },
    ],
    outputs: [
      { name: 'out', data_type: 'TENSOR', description: 'output tensor', optional: false },
    ],
    params: [
      {
        name: 'units',
        param_type: 'int',
        default: 64,
        description: '',
        options: [],
        min_value: null,
        max_value: null,
      },
    ],
    ...overrides,
  };
}

function baseData(overrides: Partial<NodeData> = {}): NodeData {
  return {
    label: 'My Linear',
    type: 'Linear',
    params: {},
    definition: makeDef(),
    executionStatus: 'idle',
    ...overrides,
  };
}

const flowProps = {
  zIndex: 0,
  isConnectable: true,
  positionAbsoluteX: 0,
  positionAbsoluteY: 0,
  dragging: false,
  draggable: false,
  selectable: true,
  deletable: true,
} as const;

/**
 * jsdom/cssstyle normalizes ordinary color-valued CSS properties (but not
 * custom properties like `--border-color`) to `rgb(r, g, b)` on read. Mirror
 * that here so header-fill assertions can be computed from the real palette
 * constants instead of a hand-copied literal.
 */
function hexToRgb(hex: string): string {
  const h = hex.replace('#', '');
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return `rgb(${r}, ${g}, ${b})`;
}

function renderBody(data: NodeData, opts: { id?: string; selected?: boolean; bodyExtra?: React.ReactNode } = {}) {
  const { id = 'n1', selected = false, bodyExtra } = opts;
  return renderWithFlow(
    <BaseNodeBody
      id={id}
      type="baseNode"
      data={data}
      selected={selected}
      {...flowProps}
      bodyExtra={bodyExtra}
    />,
  );
}

/**
 * The entry-point marker reads React Flow's *own* store (not our tabStore), so
 * the edges go in through a real <ReactFlow> mounted with the node.
 */
const nodeTypes: NodeTypes = {
  baseNode: (p) => <BaseNodeBody {...(p as React.ComponentProps<typeof BaseNodeBody>)} />,
};

function renderBodyWithEdges(data: NodeData, edges: Edge[], opts: { id?: string } = {}) {
  const { id = 'n1' } = opts;
  const nodes: Node[] = [{ id, type: 'baseNode', position: { x: 0, y: 0 }, data: data as never }];
  return render(
    <div style={{ width: 800, height: 600 }}>
      <ReactFlowProvider>
        <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} />
      </ReactFlowProvider>
    </div>,
  );
}

function resetStores() {
  useI18n.setState({ locale: 'en' });
  useUIStore.setState({ tooltipsEnabled: true, draggingSourceType: null, reconnectingHandle: null });
  // Reset to a single, clean active tab so outputSummaries lookups are empty.
  const id = 'tab-test';
  useTabStore.setState((s) => ({
    activeTabId: id,
    tabs: [
      {
        ...s.tabs[0],
        id,
        name: 'Tab 1',
        nodes: [],
        edges: [],
        outputSummaries: {},
        layersModalNodeId: null,
      },
    ],
  }));
  useToastStore.setState({ toasts: [] });
}

beforeEach(() => {
  resetStores();
});

describe('BaseNode', () => {
  it('renders header label and category, input + output ports, and params', () => {
    renderBody(baseData());
    expect(screen.getByText('My Linear')).toBeTruthy();
    expect(screen.getByText('CNN')).toBeTruthy();
    // input port label, output port label, param name + value
    expect(screen.getByText('in')).toBeTruthy();
    expect(screen.getByText('out')).toBeTruthy();
    expect(screen.getByText('units')).toBeTruthy();
    expect(screen.getByText('64')).toBeTruthy(); // default since params empty
  });

  it('uses provided param value over the default', () => {
    renderBody(baseData({ params: { units: 128 } }));
    expect(screen.getByText('128')).toBeTruthy();
  });

  // ── advanced params on the card (core#134) ───────────────────────────

  function advancedDef() {
    return makeDef({
      params: [
        {
          name: 'lr', param_type: 'float', default: 0.001, description: '',
          options: [], min_value: null, max_value: null,
        },
        {
          name: 'betas', param_type: 'string', default: '0.9, 0.999',
          description: '', options: [], min_value: null, max_value: null,
          advanced: true,
        },
      ],
    });
  }

  it('keeps an untouched advanced param off the node card', () => {
    renderBody(baseData({ definition: advancedDef(), params: { lr: 0.001 } }));
    expect(screen.getByText('lr')).toBeTruthy();
    expect(screen.queryByText('betas')).toBeNull();
  });

  it('shows an advanced param on the card once it differs from its default', () => {
    renderBody(
      baseData({ definition: advancedDef(), params: { lr: 0.001, betas: '0.5, 0.9' } }),
    );
    expect(screen.getByText('betas')).toBeTruthy();
    expect(screen.getByText('0.5, 0.9')).toBeTruthy();
  });

  it('masks a non-empty SECRET param value on the node card', () => {
    const def = makeDef({
      params: [
        {
          name: 'openai_api_key',
          param_type: 'secret',
          default: '',
          description: '',
          options: [],
          min_value: null,
          max_value: null,
        },
      ],
    });
    renderBody(
      baseData({ definition: def, params: { openai_api_key: 'sk-visible-leak' } }),
    );
    expect(screen.queryByText('sk-visible-leak')).toBeNull();
    expect(screen.getByText('••••••••')).toBeTruthy();
    expect(screen.getByTitle('••••••••')).toBeTruthy();
  });

  it('renders an empty SECRET param without mask dots', () => {
    const def = makeDef({
      params: [
        {
          name: 'openai_api_key',
          param_type: 'secret',
          default: '',
          description: '',
          options: [],
          min_value: null,
          max_value: null,
        },
      ],
    });
    renderBody(baseData({ definition: def, params: {} }));
    expect(screen.queryByText('••••••••')).toBeNull();
  });

  it('falls back to Utility category color when definition has no category', () => {
    // def.category undefined → category 'Utility'; an unrecognised category
    // string exercises the same `?? CATEGORY_COLORS.Utility` fallback path.
    const def = makeDef({ category: 'TotallyUnknownCat' });
    const { container } = renderBody(baseData({ definition: def }));
    expect(screen.getByText('TotallyUnknownCat')).toBeTruthy();
    // The header is no longer painted with the raw category hue: it's that
    // hue tinted into --surface-raised by NODE_HEADER_TINT (mixColor), which
    // is what took every node title from 1.85:1-2.69:1 contrast up to
    // 9.2:1-11.7:1 (see BaseNode's headerFill comment). '#242b37' mirrors
    // --surface-raised; it's hardcoded here the same way BaseNode.tsx
    // hardcodes it, since theme.ts only mirrors the semantic data palettes,
    // not chrome/surface tokens (see theme.ts's file comment).
    const header = container.querySelector('[class*="header"]') as HTMLElement;
    const expectedFill = mixColor('#242b37', CATEGORY_COLORS.Utility, NODE_HEADER_TINT);
    expect(header.style.background).toBe(hexToRgb(expectedFill));
  });

  it('renders Utility category when no definition is present', () => {
    renderBody(baseData({ definition: undefined }));
    expect(screen.getByText('Utility')).toBeTruthy();
    // No ports / params rendered without a definition.
    expect(screen.queryByText('in')).toBeNull();
  });

  it('renders a divider only when both inputs and outputs exist', () => {
    const { container, rerender } = renderBody(baseData());
    expect(container.querySelector('[class*="divider"]')).toBeTruthy();
    // outputs only → no divider
    rerender(
      <BaseNodeBody
        id="n1"
        type="baseNode"
        data={baseData({ definition: makeDef({ inputs: [] }) })}
        selected={false}
        {...flowProps}
      />,
    );
    expect(container.querySelector('[class*="divider"]')).toBeNull();
  });

  it('marks optional inputs with the opt label', () => {
    const def = makeDef({
      inputs: [
        { name: 'maybe', data_type: 'TENSOR', description: '', optional: true },
      ],
    });
    renderBody(baseData({ definition: def }));
    expect(screen.getByText(useI18n.getState().t('node.opt'))).toBeTruthy();
  });

  it('shows tooltip on hover when tooltips enabled and there is a description', () => {
    const { container } = renderBody(baseData());
    const node = container.querySelector('[class*="node"]') as HTMLElement;
    fireEvent.mouseEnter(node);
    expect(screen.getByText('A linear layer')).toBeTruthy();
    fireEvent.mouseLeave(node);
    expect(screen.queryByText('A linear layer')).toBeNull();
  });

  it('does not show tooltip when tooltips disabled', () => {
    useUIStore.setState({ tooltipsEnabled: false });
    const { container } = renderBody(baseData());
    fireEvent.mouseEnter(container.querySelector('[class*="node"]') as HTMLElement);
    expect(screen.queryByText('A linear layer')).toBeNull();
  });

  it('does not show tooltip when description is empty', () => {
    const { container } = renderBody(baseData({ definition: makeDef({ description: '' }) }));
    fireEvent.mouseEnter(container.querySelector('[class*="node"]') as HTMLElement);
    // empty description → tooltip block not rendered (no tooltipTitle)
    expect(container.querySelector('[class*="tooltipTitle"]')).toBeNull();
  });

  // ── Border color branches ────────────────────────────────────────────────

  it('selected node gets the text-primary border + glow shadow', () => {
    // The selected border used to be a hardcoded '#ffffff'; it's now
    // var(--text-primary) (#f0f4f8, not literal white) — the same token the
    // node's own title text uses, rather than an unrelated hardcoded white.
    // jsdom does not resolve var() references on a custom property, so the
    // raw token string is what `.style` reports.
    const { container } = renderBody(baseData(), { selected: true });
    const node = container.querySelector('[class*="node"]') as HTMLElement;
    expect(node.style.getPropertyValue('--border-color')).toBe('var(--text-primary)');
    expect(node.style.boxShadow).toContain('rgba(255,255,255,0.15)');
  });

  it('unselected default node gets the default border + drop shadow', () => {
    // Both values are now CSS custom properties rather than hardcoded
    // literals ('#444444' / a literal rgba drop shadow) — jsdom does not
    // resolve var() references, so the raw token strings are what render.
    const { container } = renderBody(baseData());
    const node = container.querySelector('[class*="node"]') as HTMLElement;
    expect(node.style.getPropertyValue('--border-color')).toBe('var(--border-base)');
    expect(node.style.boxShadow).toBe('var(--shadow)');
  });

  it.each([
    // `--border-color` is a CSS custom property; jsdom does NOT normalize
    // custom-prop values, so the raw hex from STATUS_COLORS is preserved
    // verbatim (lowercase, as theme.ts defines it — theme.test.ts is the one
    // place that pins these against tokens.css, so referencing the constant
    // here keeps this test meaningful without duplicating that guarantee).
    ['running', STATUS_COLORS.running],
    ['completed', STATUS_COLORS.completed],
    ['error', STATUS_COLORS.error],
    ['cached', STATUS_COLORS.cached],
    // core#122: a node that stopped part-way with partial results. Without
    // its own branch it falls through to 'transparent' and looks exactly
    // like a node that never ran.
    ['interrupted', STATUS_COLORS.interrupted],
    // core#260: passed over because something upstream failed. A preset can
    // settle here too, so both node cards must agree on how it looks.
    ['skipped', STATUS_COLORS.skipped],
    // #656: a Switch's param did not pick this branch; it did not run either.
    ['unselected', STATUS_COLORS.skipped],
  ] as const)('uses the %s status border when unselected', (status, hex) => {
    const data = baseData({
      executionStatus: status,
      error: status === 'error' ? 'boom' : undefined,
    });
    const { container } = renderBody(data);
    const node = container.querySelector('[class*="node"]') as HTMLElement;
    expect(node.style.getPropertyValue('--border-color')).toBe(hex);
  });

  // ── Status footers ────────────────────────────────────────────────────────

  it('renders the error footer with the error message', () => {
    renderBody(baseData({ executionStatus: 'error', error: 'kaboom' }));
    expect(screen.getByText('Error: kaboom')).toBeTruthy();
  });

  it('does not render error footer when status is error but no error text', () => {
    renderBody(baseData({ executionStatus: 'error', error: undefined }));
    expect(screen.queryByText(/Error:/)).toBeNull();
  });

  it('renders the running footer (no progress)', () => {
    renderBody(baseData({ executionStatus: 'running' }));
    expect(screen.getByText('Running...')).toBeTruthy();
  });

  it('renders the running footer with epoch progress', () => {
    const { container } = renderBody(
      baseData({
        executionStatus: 'running',
        progress: { event: 'epoch', epoch: 2, total_epochs: 10, loss: 0.123456 },
      }),
    );
    expect(screen.getByText('Epoch 2/10')).toBeTruthy();
    expect(screen.getByText('Loss: 0.1235')).toBeTruthy();
    const fill = container.querySelector('[class*="progressBarFill"]') as HTMLElement;
    expect(fill.style.width).toBe('20%');
  });

  it('progress bar handles missing epoch/total_epochs (defaults to 0/1)', () => {
    const { container } = renderBody(
      baseData({
        executionStatus: 'running',
        // event epoch but epoch/total_epochs undefined → width branch uses ?? fallbacks
        progress: { event: 'epoch', loss: 0 },
      }),
    );
    const fill = container.querySelector('[class*="progressBarFill"]') as HTMLElement;
    expect(fill.style.width).toBe('0%');
  });

  // ── Streamed text in the running footer (#486) ───────────────────────────

  it('shows the streamed text instead of Running... while a node generates', () => {
    const { container } = renderBody(
      baseData({
        executionStatus: 'running',
        progress: {
          event: 'batch',
          text: 'Once upon a time there was',
          tokens: 5,
          total_tokens: 200,
        },
      }),
    );
    expect(screen.getByText('Once upon a time there was')).toBeInTheDocument();
    // The visible indicator gives way to the text, but a screen reader still
    // hears that the node is running: the same string, off screen.
    expect(container.querySelector('[class*="statusRunningDot"]')).toBeNull();
    expect(screen.getByText('Running...').className).toContain('srOnly');
    // A frame's text can be long (a custom node may send its whole text): no
    // tooltip repeats it, and no live region reads every frame aloud.
    const footer = container.querySelector('[class*="statusStreaming"]') as HTMLElement;
    expect(footer).not.toBeNull();
    expect(footer.hasAttribute('title')).toBe(false);
    expect(footer.hasAttribute('aria-live')).toBe(false);
    expect(footer.querySelector('[title], [aria-live]')).toBeNull();
  });

  it('shows the text of a frame that has no event key (the LLMChat shape)', () => {
    const { container } = renderBody(
      baseData({
        executionStatus: 'running',
        progress: { text: 'Hello' } as unknown as NodeProgress,
      }),
    );
    expect(screen.getByText('Hello')).toBeInTheDocument();
    expect(container.querySelector('[class*="statusRunningDot"]')).toBeNull();
  });

  it('tells a screen reader the node is running in the reader locale', () => {
    useI18n.setState({ locale: 'zh-TW' });
    renderBody(
      baseData({ executionStatus: 'running', progress: { event: 'batch', text: '從前從前' } }),
    );
    expect(screen.getByText('從前從前')).toBeInTheDocument();
    // `node.running` itself, not a new string.
    expect(screen.getByText('執行中...').className).toContain('srOnly');
  });

  it('keeps the line breaks of the streamed text', () => {
    renderBody(
      baseData({ executionStatus: 'running', progress: { event: 'batch', text: '第一段\n第二段' } }),
    );
    // Exact text: getByText collapses whitespace by default, which would hide
    // a footer that had lost the newline.
    expect(
      screen.getByText('第一段\n第二段', { normalizer: (text) => text }),
    ).toBeInTheDocument();
  });

  it('shows only the end of a long text', () => {
    const { container } = renderBody(
      baseData({
        executionStatus: 'running',
        progress: { event: 'batch', text: 'x'.repeat(5000) + 'THE-END' },
      }),
    );
    const box = container.querySelector('[class*="streamingText"]');
    expect(box).not.toBeNull();
    const shown = box!.textContent ?? '';
    expect(shown.length).toBeLessThanOrEqual(1000);
    expect(shown.endsWith('THE-END')).toBe(true);
  });

  it('drops the replacement character a half-received multi-byte character decodes to', () => {
    // U+FFFD, built from its code so the source holds no invisible character.
    const replacement = String.fromCharCode(0xfffd);
    renderBody(
      baseData({
        executionStatus: 'running',
        progress: { event: 'batch', text: 'abc' + replacement },
      }),
    );
    expect(screen.getByText('abc')).toBeInTheDocument();
    expect(screen.queryByText((content) => content.includes(replacement))).toBeNull();
  });

  it.each([
    ['blank', '   '],
    ['not a string', 42],
  ])('keeps Running... when the frame text is %s', (_label, text) => {
    const { container } = renderBody(
      baseData({ executionStatus: 'running', progress: { event: 'batch', text } }),
    );
    // The visible indicator, not the off-screen copy the text footer carries.
    expect(screen.getByText('Running...').className).not.toContain('srOnly');
    expect(container.querySelector('[class*="statusRunningDot"]')).not.toBeNull();
    expect(container.querySelector('[class*="streamingText"]')).toBeNull();
  });

  it.each([
    ['completed', 'Completed'],
    ['cached', 'Cached'],
    ['error', 'Error: boom'],
  ] as const)('shows the %s footer, not the text of the last frame', (status, footer) => {
    renderBody(
      baseData({
        executionStatus: status,
        error: status === 'error' ? 'boom' : undefined,
        progress: { event: 'batch', text: 'the finished answer' },
      }),
    );
    expect(screen.getByText(footer)).toBeInTheDocument();
    expect(screen.queryByText('the finished answer')).toBeNull();
  });

  it('an epoch frame keeps its bar even when it carries text', () => {
    const { container } = renderBody(
      baseData({
        executionStatus: 'running',
        progress: { event: 'epoch', epoch: 2, total_epochs: 10, loss: 0.5, text: 'not shown' },
      }),
    );
    expect(screen.getByText('Epoch 2/10')).toBeInTheDocument();
    expect(screen.queryByText('not shown')).toBeNull();
    // The bar keeps the footer it always had, not the text variant's.
    expect(container.querySelector('[class*="statusStreaming"]')).toBeNull();
  });

  it('lays out only the end of a text as long as the event cap lets through', () => {
    // #523: a custom node that still sends its whole text on every frame can
    // reach about 131,000 characters before the server drops the text.
    const text = 'a line of streamed text\n'.repeat(5400) + 'THE-END';
    const { container } = renderBody(
      baseData({ executionStatus: 'running', progress: { text } as unknown as NodeProgress }),
    );
    const shown = container.querySelector('[class*="streamingText"]')?.textContent ?? '';
    expect(shown.length).toBeLessThanOrEqual(1000);
    expect(shown.endsWith('THE-END')).toBe(true);
    expect(screen.getByText('Running...').className).toContain('srOnly');
  });

  // ── Running captions in the reader locale (#525) ─────────────────────────

  it('words the epoch and loss captions in zh-TW', () => {
    useI18n.setState({ locale: 'zh-TW' });
    renderBody(
      baseData({
        executionStatus: 'running',
        progress: { event: 'epoch', epoch: 2, total_epochs: 10, loss: 0.123456 },
      }),
    );
    // The Results panel's words for the same two numbers.
    expect(screen.getByText('輪次 2/10')).toBeInTheDocument();
    expect(screen.getByText('損失：0.1235')).toBeInTheDocument();
    expect(screen.queryByText(/Epoch|Loss/)).toBeNull();
  });

  it.each([
    ['en', 'Embedding 32/100'],
    ['zh-TW', '嵌入 32/100'],
  ] as const)('words the embedding caption from its counts in %s', (locale, caption) => {
    useI18n.setState({ locale });
    renderBody(
      baseData({
        executionStatus: 'running',
        progress: {
          event: 'batch',
          batch: 1,
          total_batches: 4,
          caption: 'embedding',
          current: 32,
          total: 100,
          // The server's English caption, made different here so the test
          // can tell which one the card shows.
          text: 'server caption',
        },
      }),
    );
    expect(screen.getByText(caption)).toBeInTheDocument();
    expect(screen.queryByText('server caption')).toBeNull();
    expect(screen.getByText(locale === 'en' ? 'Running...' : '執行中...').className).toContain(
      'srOnly',
    );
  });

  it.each([
    ['a caption this editor does not know', { caption: 'resizing', current: 1, total: 2 }],
    ['counts that are not numbers', { caption: 'embedding', current: '32', total: 100 }],
    ['no counts', { caption: 'embedding' }],
    ['a custom node that sends plain text', {}],
  ])('shows the frame text as sent for %s', (_label, fields) => {
    useI18n.setState({ locale: 'zh-TW' });
    renderBody(
      baseData({
        executionStatus: 'running',
        progress: { event: 'batch', text: 'Embedding 32/100', ...fields },
      }),
    );
    expect(screen.getByText('Embedding 32/100')).toBeInTheDocument();
  });

  it('renders the completed footer', () => {
    renderBody(baseData({ executionStatus: 'completed' }));
    expect(screen.getByText('Completed')).toBeTruthy();
  });

  it('renders the cached footer', () => {
    renderBody(baseData({ executionStatus: 'cached' }));
    expect(screen.getByText('Cached')).toBeTruthy();
  });

  it('renders the skipped footer', () => {
    renderBody(baseData({ executionStatus: 'skipped' }));
    expect(screen.getByText('Skipped')).toBeTruthy();
  });

  it('renders the not-selected footer (#656)', () => {
    renderBody(baseData({ executionStatus: 'unselected' }));
    expect(screen.getByText('Not selected')).toBeTruthy();
  });

  // ── SequentialModel branch ────────────────────────────────────────────────

  /** A version-2 `layers` value, the shape the Layers editor writes: Input -> Linear -> ReLU -> Output. */
  const FOUR_NODE_LAYERS = JSON.stringify({
    version: 2,
    nodes: [
      { id: 'in', type: 'Input', ports: [{ id: 'p_x', name: 'x' }] },
      { id: 'l1', type: 'Linear', params: { in_features: 4, out_features: 2 } },
      { id: 'r1', type: 'ReLU' },
      { id: 'out', type: 'Output', ports: [{ id: 'p_y', name: 'y' }] },
    ],
    edges: [
      { id: 'e1', source: 'in', sourceHandle: 'p_x', target: 'l1' },
      { id: 'e2', source: 'l1', target: 'r1' },
      { id: 'e3', source: 'r1', target: 'out', targetHandle: 'p_y' },
    ],
  });

  /**
   * The `layers` value a freshly dropped SequentialModel carries: the default
   * declared in backend/app/nodes/utility/sequential_node.py, Input + 10
   * layers + Output.
   */
  const DEFAULT_LAYERS = JSON.stringify({
    version: 2,
    nodes: [
      { id: 'in', type: 'Input', ports: [{ id: 'p_x', name: 'x' }] },
      { id: 'c1', type: 'Conv2d', params: { in_channels: 1, out_channels: 32, kernel_size: 3, padding: 1 } },
      { id: 'r1', type: 'ReLU' },
      { id: 'p1', type: 'MaxPool2d', params: { kernel_size: 2, stride: 2 } },
      { id: 'c2', type: 'Conv2d', params: { in_channels: 32, out_channels: 64, kernel_size: 3, padding: 1 } },
      { id: 'r2', type: 'ReLU' },
      { id: 'p2', type: 'MaxPool2d', params: { kernel_size: 2, stride: 2 } },
      { id: 'f', type: 'Flatten' },
      { id: 'l1', type: 'Linear', params: { in_features: 3136, out_features: 128 } },
      { id: 'r3', type: 'ReLU' },
      { id: 'l2', type: 'Linear', params: { in_features: 128, out_features: 10 } },
      { id: 'out', type: 'Output', ports: [{ id: 'p_y', name: 'y' }] },
    ],
    edges: [
      { id: 'e1', source: 'in', sourceHandle: 'p_x', target: 'c1' },
      { id: 'e2', source: 'c1', target: 'r1' },
      { id: 'e3', source: 'r1', target: 'p1' },
      { id: 'e4', source: 'p1', target: 'c2' },
      { id: 'e5', source: 'c2', target: 'r2' },
      { id: 'e6', source: 'r2', target: 'p2' },
      { id: 'e7', source: 'p2', target: 'f' },
      { id: 'e8', source: 'f', target: 'l1' },
      { id: 'e9', source: 'l1', target: 'r3' },
      { id: 'e10', source: 'r3', target: 'l2' },
      { id: 'e11', source: 'l2', target: 'out', targetHandle: 'p_y' },
    ],
  });

  it('renders SequentialModel layer count + hint and opens the layers editor on dbl-click', () => {
    const data = baseData({
      type: 'SequentialModel',
      params: { layers: FOUR_NODE_LAYERS },
    });
    const { container } = renderBody(data);
    expect(screen.getByText('4')).toBeTruthy();
    expect(screen.getByText(useI18n.getState().t('layersEditor.hint'))).toBeTruthy();
    // cursor: pointer for sequential models
    const node = container.querySelector('[class*="node"]') as HTMLElement;
    expect(node.style.cursor).toBe('pointer');
    // Double-click opens the layers editor
    fireEvent.click(node, { detail: 2 });
    expect(useTabStore.getState().getActiveTab().layersModalNodeId).toBe('n1');
  });

  it('can open the layers editor using the architecture button without a double-click', () => {
    renderBody(baseData({ type: 'SequentialModel', params: { layers: FOUR_NODE_LAYERS } }));
    const name = useI18n.getState().t('layersEditor.hint');
    fireEvent.click(screen.getByRole('button', { name }));
    expect(useTabStore.getState().getActiveTab().layersModalNodeId).toBe('n1');
  });

  it('SequentialModel with invalid layers JSON falls back to count 0', () => {
    const data = baseData({
      type: 'SequentialModel',
      params: { layers: 'not-json' },
    });
    renderBody(data);
    expect(screen.getByText('0')).toBeTruthy();
  });

  it('SequentialModel with missing layers param falls back to count 0', () => {
    const data = baseData({ type: 'SequentialModel', params: {} });
    renderBody(data);
    expect(screen.getByText('0')).toBeTruthy();
  });

  it.each(['en', 'zh-TW'] as const)(
    'a freshly dropped SequentialModel card reads what the Layers editor header reads (%s)',
    (locale) => {
      useI18n.setState({ locale });
      const { container } = renderBody(
        baseData({ type: 'SequentialModel', params: { layers: DEFAULT_LAYERS } }),
      );
      const row = container.querySelector('[class*="layersRow"]');
      // The editor's header: t('layersEditor.layerCount', { count: nodes.length }).
      expect(row?.textContent).toBe(useI18n.getState().t('layersEditor.layerCount', { count: 12 }));
    },
  );

  it('single-click (detail=1) on SequentialModel does not open the modal', () => {
    const data = baseData({ type: 'SequentialModel', params: { layers: '[]' } });
    const { container } = renderBody(data);
    fireEvent.click(container.querySelector('[class*="node"]') as HTMLElement, { detail: 1 });
    expect(useTabStore.getState().getActiveTab().layersModalNodeId).toBeNull();
  });

  it('double-click on a non-sequential node does not open the modal', () => {
    const { container } = renderBody(baseData());
    fireEvent.click(container.querySelector('[class*="node"]') as HTMLElement, { detail: 2 });
    expect(useTabStore.getState().getActiveTab().layersModalNodeId).toBeNull();
    // Non-sequential nodes have no explicit cursor.
    const node = container.querySelector('[class*="node"]') as HTMLElement;
    expect(node.style.cursor).toBe('');
  });

  it('does not render params section for SequentialModel', () => {
    const data = baseData({ type: 'SequentialModel', params: { layers: '[]' } });
    renderBody(data);
    // params section (units) should not appear for the sequential branch
    expect(screen.queryByText('units')).toBeNull();
  });

  it('renders no params section when definition has zero params', () => {
    renderBody(baseData({ definition: makeDef({ params: [] }) }));
    expect(screen.queryByText('units')).toBeNull();
  });

  // ── Trigger / dragging branches ───────────────────────────────────────────

  it('applies the triggerDropTarget class while dragging a TRIGGER source', () => {
    useUIStore.setState({ draggingSourceType: 'TRIGGER' });
    const { container } = renderBody(baseData());
    const node = container.querySelector('[class*="node"]') as HTMLElement;
    expect(node.className).toMatch(/triggerDropTarget/);
  });

  it('marks input ports compatible/incompatible while dragging a non-trigger source', () => {
    // TENSOR source dragged onto a TENSOR input → compatible; STRING input → incompatible.
    useUIStore.setState({ draggingSourceType: 'TENSOR' });
    const def = makeDef({
      inputs: [
        { name: 'a', data_type: 'TENSOR', description: '', optional: false },
        { name: 'b', data_type: 'STRING', description: '', optional: false },
      ],
    });
    const { container } = renderBody(baseData({ definition: def }));
    expect(container.querySelector('[class*="portCompatible"]')).toBeTruthy();
    expect(container.querySelector('[class*="portIncompatible"]')).toBeTruthy();
  });

  it('marks all input ports incompatible while dragging a TRIGGER source', () => {
    useUIStore.setState({ draggingSourceType: 'TRIGGER' });
    const { container } = renderBody(baseData());
    expect(container.querySelector('[class*="portIncompatible"]')).toBeTruthy();
    expect(container.querySelector('[class*="portCompatible"]')).toBeNull();
  });

  // ── Reconnect detach indicator ────────────────────────────────────────────

  it('adds portDetaching only to the input handle matching reconnectingHandle', () => {
    useUIStore.setState({
      reconnectingHandle: { nodeId: 'n1', handleId: 'a', type: 'target' },
    });
    const def = makeDef({
      inputs: [
        { name: 'a', data_type: 'TENSOR', description: '', optional: false },
        { name: 'b', data_type: 'TENSOR', description: '', optional: false },
      ],
    });
    const { container } = renderBody(baseData({ definition: def }), { id: 'n1' });
    const detaching = container.querySelectorAll('[class*="portDetaching"]');
    expect(detaching).toHaveLength(1);
    expect((detaching[0] as HTMLElement).getAttribute('data-handleid')).toBe('a');
  });

  it('adds portDetaching to the matching output handle when type is source', () => {
    useUIStore.setState({
      reconnectingHandle: { nodeId: 'n1', handleId: 'out', type: 'source' },
    });
    const { container } = renderBody(baseData(), { id: 'n1' });
    const detaching = container.querySelectorAll('[class*="portDetaching"]');
    expect(detaching).toHaveLength(1);
    expect((detaching[0] as HTMLElement).getAttribute('data-handleid')).toBe('out');
  });

  it('does not mark any handle when reconnectingHandle points at another node', () => {
    useUIStore.setState({
      reconnectingHandle: { nodeId: 'other-node', handleId: 'in', type: 'target' },
    });
    const { container } = renderBody(baseData(), { id: 'n1' });
    expect(container.querySelector('[class*="portDetaching"]')).toBeNull();
  });

  it('requires the handle type to match (same id, wrong type is not marked)', () => {
    // 'in' exists as a target handle; a source-typed match must not hit it.
    useUIStore.setState({
      reconnectingHandle: { nodeId: 'n1', handleId: 'in', type: 'source' },
    });
    const { container } = renderBody(baseData(), { id: 'n1' });
    expect(container.querySelector('[class*="portDetaching"]')).toBeNull();
  });

  it('portDetaching wins over portCompatible on the origin handle while others keep the compat glow', () => {
    // Reconnect drag in progress: the origin input would also qualify as a
    // compatible target for the dragged TENSOR source — red must win there,
    // green stays on the other compatible input.
    useUIStore.setState({
      draggingSourceType: 'TENSOR',
      reconnectingHandle: { nodeId: 'n1', handleId: 'a', type: 'target' },
    });
    const def = makeDef({
      inputs: [
        { name: 'a', data_type: 'TENSOR', description: '', optional: false },
        { name: 'b', data_type: 'TENSOR', description: '', optional: false },
      ],
    });
    const { container } = renderBody(baseData({ definition: def }), { id: 'n1' });
    const origin = container.querySelector('[data-handleid="a"]') as HTMLElement;
    const other = container.querySelector('[data-handleid="b"]') as HTMLElement;
    expect(origin.className).toMatch(/portDetaching/);
    expect(origin.className).not.toMatch(/portCompatible/);
    expect(origin.className).not.toMatch(/portIncompatible/);
    expect(other.className).toMatch(/portCompatible/);
    expect(other.className).not.toMatch(/portDetaching/);
  });

  it('shows the red trigger diamond while the trigger target end is being detached', () => {
    useUIStore.setState({
      // During a trigger reconnect the drag origin is Start's source handle,
      // so draggingSourceType is also TRIGGER (green diamonds everywhere).
      draggingSourceType: 'TRIGGER',
      reconnectingHandle: { nodeId: 'n1', handleId: '__trigger', type: 'target' },
    });
    const { container } = renderBody(baseData(), { id: 'n1' });
    const trigger = container.querySelector('[data-handleid="__trigger"]') as HTMLElement;
    expect(trigger.className).toMatch(/triggerHandleActive/);
    expect(trigger.className).toMatch(/triggerHandleDetaching/);
  });

  it('does not show the red trigger diamond on nodes that are not the origin', () => {
    useUIStore.setState({
      draggingSourceType: 'TRIGGER',
      reconnectingHandle: { nodeId: 'other-node', handleId: '__trigger', type: 'target' },
    });
    const { container } = renderBody(baseData(), { id: 'n1' });
    const trigger = container.querySelector('[data-handleid="__trigger"]') as HTMLElement;
    expect(trigger.className).toMatch(/triggerHandleActive/);
    expect(trigger.className).not.toMatch(/triggerHandleDetaching/);
  });

  // #619: at the zoom a fitted graph opens at, the red diamond is a few
  // pixels among the green ones every card shows, so the card turns red too.
  it.each<[string, string, boolean]>([
    ['marks the card a trigger wire is being pulled off', 'n1', true],
    ['leaves a card alone while another one loses its trigger', 'other-node', false],
  ])('%s', async (_, detachedFrom, marked) => {
    useUIStore.setState({
      draggingSourceType: 'TRIGGER',
      reconnectingHandle: { nodeId: detachedFrom, handleId: '__trigger', type: 'target' },
    });
    renderBodyWithEdges(
      baseData(),
      [{ id: 't1', source: 'start', target: 'n1', targetHandle: '__trigger', data: { type: 'trigger' } } as Edge],
      { id: 'n1' },
    );
    const card = await waitFor(() => {
      const n = [...document.querySelectorAll('div')].find((d) => /entryPoint/.test(d.className));
      if (!n) throw new Error('not rendered yet');
      return n;
    });
    expect(/entryPointDetaching/.test(card.className)).toBe(marked);
  });

  it('adds the entryPoint class when an incoming trigger edge targets this node', async () => {
    renderBodyWithEdges(
      baseData(),
      [{ id: 'e1', source: 'start', target: 'n1', data: { type: 'trigger' } } as Edge],
      { id: 'n1' },
    );
    const node = await waitFor(() => {
      const el = document.querySelector('[class*="BaseNode-module"], [class*="_node_"]');
      const n = [...document.querySelectorAll('div')].find((d) => /entryPoint/.test(d.className));
      if (!el && !n) throw new Error('not rendered yet');
      return n;
    });
    expect(node).toBeTruthy();
  });

  it('does NOT add entryPoint when the incoming edge is not a trigger edge', async () => {
    renderBodyWithEdges(
      baseData({ label: 'NonTrigger' }),
      [{ id: 'e1', source: 'start', target: 'n1', data: { type: 'data' } } as Edge],
      { id: 'n1' },
    );
    await waitFor(() => expect(screen.getByText('NonTrigger')).toBeTruthy());
    const hasEntry = [...document.querySelectorAll('div')].some((d) => /entryPoint/.test(d.className));
    expect(hasEntry).toBe(false);
  });

  it('moves the entryPoint marker with a trigger wire moved to another card', async () => {
    // Only the edges change, as when a trigger wire is moved: neither card's
    // own props do, so a marker read once at render stayed on the old card
    // and never reached the new one (#619).
    const nodes: Node[] = [
      { id: 'n1', type: 'baseNode', position: { x: 0, y: 0 }, data: baseData({ label: 'First' }) as never },
      { id: 'n2', type: 'baseNode', position: { x: 300, y: 0 }, data: baseData({ label: 'Second' }) as never },
    ];
    const triggering = (target: string) => (
      <div style={{ width: 800, height: 600 }}>
        <ReactFlowProvider>
          <ReactFlow
            nodes={nodes}
            edges={[{ id: 't1', source: 'start', target, targetHandle: '__trigger', data: { type: 'trigger' } }]}
            nodeTypes={nodeTypes}
          />
        </ReactFlowProvider>
      </div>
    );
    const marked = (id: string) =>
      /entryPoint(?!Detaching)/.test(
        document.querySelector(`.react-flow__node[data-id="${id}"] > div`)?.className ?? '',
      );
    const { rerender } = render(triggering('n1'));
    await waitFor(() => expect(marked('n1')).toBe(true));
    expect(marked('n2')).toBe(false);
    rerender(triggering('n2'));
    await waitFor(() => expect(marked('n2')).toBe(true));
    expect(marked('n1')).toBe(false);
  });

  // App.css takes the outline off a selected card (`.react-flow__node.selected
  // > div`, more specific than one class), and the card whose trigger wire is
  // grabbed is usually the one just clicked (#619). vitest applies no
  // CSS-module rules, so they are read as text; the browser is the other half
  // of this check.
  it.each(['.triggerDropTarget', '.entryPoint', '.entryPointDetaching'])(
    'keeps the %s outline on a selected card',
    (selector) => {
      const css = readFileSync(
        join(dirname(fileURLToPath(import.meta.url)), 'BaseNode.module.css'),
        'utf8',
      ).replace(/\/\*[\s\S]*?\*\//g, '');
      const bodies = css
        .split('}')
        .map((chunk) => chunk.split('{').slice(-2))
        .filter(([head = '']) => head.trim() === selector)
        .map(([, body = '']) => body);
      expect(bodies).toHaveLength(1);
      const outline = bodies[0]
        .split(';')
        .map((declaration) => declaration.split(':'))
        .find(([property = '']) => property.trim() === 'outline');
      expect(outline?.slice(1).join(':').trim()).toMatch(/!important$/);
    },
  );

  // ── Download button (completed + downloadable output) ──────────────────────

  function seedDownloadableOutput(nodeId = 'n1', path = 'runs/exp1/model.pt') {
    useTabStore.setState((s) => ({
      tabs: s.tabs.map((t) =>
        t.id === s.activeTabId
          ? {
              ...t,
              outputSummaries: {
                [nodeId]: {
                  model: { type: 'string', download_path: path } as never,
                },
              },
            }
          : t,
      ),
    }));
  }

  it('shows a download button when completed with a downloadable output', () => {
    seedDownloadableOutput();
    renderBody(baseData({ executionStatus: 'completed' }));
    // basename of the path
    expect(screen.getByRole('button', { name: /model\.pt/ })).toBeTruthy();
  });

  it('clicking download calls downloadModelFile and toggles the downloading state', async () => {
    seedDownloadableOutput();
    let resolveDl: () => void = () => {};
    const spy = vi
      .spyOn(rest, 'downloadModelFile')
      .mockImplementation(() => new Promise<void>((res) => { resolveDl = res; }));
    renderBody(baseData({ executionStatus: 'completed' }));
    const btn = screen.getByRole('button', { name: /model\.pt/ }) as HTMLButtonElement;
    fireEvent.click(btn);
    // While the promise is pending, the button is disabled and shows the spinner glyph.
    await waitFor(() => expect(btn.disabled).toBe(true));
    expect(spy).toHaveBeenCalledWith('runs/exp1/model.pt');
    resolveDl();
    await waitFor(() => expect(btn.disabled).toBe(false));
    spy.mockRestore();
  });

  it('download failure adds an error toast with the error message', async () => {
    seedDownloadableOutput();
    const spy = vi
      .spyOn(rest, 'downloadModelFile')
      .mockRejectedValue(new Error('disk full'));
    renderBody(baseData({ executionStatus: 'completed' }));
    fireEvent.click(screen.getByRole('button', { name: /model\.pt/ }));
    await waitFor(() => {
      const toasts = useToastStore.getState().toasts;
      expect(toasts.some((t) => t.message === 'disk full' && t.type === 'error')).toBe(true);
    });
    spy.mockRestore();
  });

  it('download failure with no error message falls back to the localized string', async () => {
    seedDownloadableOutput();
    const spy = vi
      .spyOn(rest, 'downloadModelFile')
      .mockRejectedValue({}); // err.message is undefined
    renderBody(baseData({ executionStatus: 'completed' }));
    fireEvent.click(screen.getByRole('button', { name: /model\.pt/ }));
    await waitFor(() => {
      const toasts = useToastStore.getState().toasts;
      expect(toasts.some((t) => t.message === useI18n.getState().t('download.failed'))).toBe(true);
    });
    spy.mockRestore();
  });

  it('handleDownload no-ops when there is no downloadable path (guard branch)', () => {
    // Completed but no downloadable output → no button, and the early return
    // in handleDownload is unreachable via UI but the guard exists. Assert the
    // button is simply absent.
    renderBody(baseData({ executionStatus: 'completed' }));
    expect(screen.queryByRole('button')).toBeNull();
  });

  it('completed footer without download output renders just the completed text', () => {
    renderBody(baseData({ executionStatus: 'completed' }));
    expect(screen.getByText('Completed')).toBeTruthy();
  });

  // ── bodyExtra slot + default export ────────────────────────────────────────

  it('renders the injected bodyExtra slot', () => {
    renderBody(baseData(), { bodyExtra: <div>injected-body</div> });
    expect(screen.getByText('injected-body')).toBeTruthy();
  });

  it('default export (memoized BaseNode) renders the same card', () => {
    renderWithFlow(
      <BaseNode
        id="n9"
        type="baseNode"
        data={baseData({ label: 'Default Export Node' })}
        selected={false}
        {...flowProps}
      />,
    );
    expect(screen.getByText('Default Export Node')).toBeTruthy();
  });

  // #693 and #684: a port's hover text and the header's category line follow
  // the UI language; a port with no translation keeps the backend's text.
  it('labels the ports and the category in the UI language', () => {
    useI18n.setState({ locale: 'zh-TW' });
    const def = makeDef({
      node_name: 'ScatterPlot2D',
      category: 'Utility',
      inputs: [
        { name: 'points', data_type: 'TENSOR', description: '2D points, shape [N, 2].', optional: false },
        { name: 'extra', data_type: 'TENSOR', description: 'not in the catalog', optional: true },
      ],
      outputs: [
        { name: 'image', data_type: 'IMAGE', description: 'The scatter plot as a base64-encoded PNG.', optional: false },
      ],
    });
    const { container } = renderBody(baseData({ definition: def }));
    const titles = Array.from(container.querySelectorAll('[title]')).map((el) => el.getAttribute('title'));
    expect(titles).toContain('2D 點，shape [N, 2]。');
    expect(titles).toContain('base64 編碼的 PNG 散點圖。');
    expect(titles).toContain('not in the catalog');
    expect(screen.getByText('工具')).toBeTruthy();
  });

  it('localizes the description via tn for non-English locale (falls back when untranslated)', () => {
    // zh-TW with NO node translation for this name → falls back to the English description.
    useI18n.setState({ locale: 'zh-TW' });
    const def = makeDef({ node_name: 'ZzzNoTranslationNode', description: 'A linear layer' });
    const { container } = renderBody(baseData({ definition: def }));
    fireEvent.mouseEnter(container.querySelector('[class*="node"]') as HTMLElement);
    const tooltip = container.querySelector('[class*="tooltipDesc"]') as HTMLElement;
    expect(tooltip).toBeTruthy();
    expect(tooltip.textContent).toContain('A linear layer');
  });
});

// ── Detach drag redirect (connected input pulls its edge off) ──────────────

describe('BaseNode detach drag redirect', () => {
  const SVG_NS = 'http://www.w3.org/2000/svg';

  /**
   * Real React Flow edge DOM shape (verified against @xyflow/react 12.10.1):
   * `<g class="react-flow__edge" data-id>` wrapping the invisible
   * `<circle class="react-flow__edgeupdater react-flow__edgeupdater-target">`
   * reconnect anchor. A spy listener records redirected mousedowns.
   *
   * Default parent is document.body: `renderBody` mounts the node WITHOUT a
   * `.react-flow` container, so those tests exercise the helper's
   * document-wide fallback; the cross-canvas test below mounts real
   * `.react-flow` containers to exercise the scoped path.
   */
  function mountAnchorFixture(edgeId: string, parent: Element = document.body) {
    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('data-fixture', 'anchor');
    const group = document.createElementNS(SVG_NS, 'g');
    group.setAttribute('class', 'react-flow__edge react-flow__edge-default');
    group.setAttribute('data-id', edgeId);
    const circle = document.createElementNS(SVG_NS, 'circle');
    circle.setAttribute('class', 'react-flow__edgeupdater react-flow__edgeupdater-target');
    circle.setAttribute('r', '10');
    group.appendChild(circle);
    svg.appendChild(group);
    parent.appendChild(svg);
    const received: MouseEvent[] = [];
    circle.addEventListener('mousedown', (e) => received.push(e as MouseEvent));
    return { received };
  }

  /**
   * A `.react-flow` canvas container div — the class the ReactFlow root
   * carries (verified in @xyflow/react 12.10.1: `<div
   * data-testid="rf__wrapper" ... className={cc(['react-flow', ...])}>`).
   * The app mounts one such (hidden) canvas per open tab.
   */
  function mountCanvas() {
    const canvas = document.createElement('div');
    canvas.className = 'react-flow';
    canvas.setAttribute('data-fixture', 'anchor');
    document.body.appendChild(canvas);
    return canvas;
  }

  function seedEdges(edges: Edge[]) {
    useTabStore.setState((s) => ({ tabs: [{ ...s.tabs[0], edges }] }));
  }

  const twoInputDef = () =>
    makeDef({
      inputs: [
        { name: 'a', data_type: 'TENSOR', description: '', optional: false },
        { name: 'b', data_type: 'TENSOR', description: '', optional: false },
      ],
    });

  afterEach(() => {
    document.querySelectorAll('[data-fixture="anchor"]').forEach((el) => el.remove());
  });

  it('mousedown on a CONNECTED input redirects to the edge anchor and suppresses the default connection start', () => {
    seedEdges([{ id: 'e1', source: 's1', sourceHandle: 'out', target: 'n1', targetHandle: 'a' }]);
    const { received } = mountAnchorFixture('e1');
    const { container } = renderBody(baseData({ definition: twoInputDef() }), { id: 'n1' });
    const handle = container.querySelector('[data-handleid="a"]') as HTMLElement;

    const notCancelled = fireEvent.mouseDown(handle, { button: 0, clientX: 120, clientY: 45 });

    expect(received).toHaveLength(1);
    expect(received[0].clientX).toBe(120);
    expect(received[0].clientY).toBe(45);
    // fireEvent returns false when preventDefault was called on the original.
    expect(notCancelled).toBe(false);
  });

  it('mousedown on an UNCONNECTED input keeps the normal new-connection behavior', () => {
    seedEdges([{ id: 'e1', source: 's1', sourceHandle: 'out', target: 'n1', targetHandle: 'a' }]);
    const { received } = mountAnchorFixture('e1');
    const { container } = renderBody(baseData({ definition: twoInputDef() }), { id: 'n1' });
    const handle = container.querySelector('[data-handleid="b"]') as HTMLElement;

    const notCancelled = fireEvent.mouseDown(handle, { button: 0, clientX: 5, clientY: 6 });

    expect(received).toHaveLength(0);
    expect(notCancelled).toBe(true);
  });

  it('ctrl-modified mousedown on a connected input is NOT redirected (escape hatch)', () => {
    seedEdges([{ id: 'e1', source: 's1', sourceHandle: 'out', target: 'n1', targetHandle: 'a' }]);
    const { received } = mountAnchorFixture('e1');
    const { container } = renderBody(baseData({ definition: twoInputDef() }), { id: 'n1' });
    const handle = container.querySelector('[data-handleid="a"]') as HTMLElement;

    const notCancelled = fireEvent.mouseDown(handle, {
      button: 0,
      ctrlKey: true,
      clientX: 120,
      clientY: 45,
    });

    expect(received).toHaveLength(0);
    expect(notCancelled).toBe(true);
  });

  it('output handles never intercept, even if an edge coincidentally targets that handle id', () => {
    // Bogus edge whose target handle shares the OUTPUT handle's name — proves
    // the capture handler simply is not attached on source handles.
    seedEdges([{ id: 'e9', source: 's1', sourceHandle: 'x', target: 'n1', targetHandle: 'out' }]);
    const { received } = mountAnchorFixture('e9');
    const { container } = renderBody(baseData(), { id: 'n1' });
    const handle = container.querySelector('[data-handleid="out"]') as HTMLElement;

    const notCancelled = fireEvent.mouseDown(handle, { button: 0, clientX: 1, clientY: 2 });

    expect(received).toHaveLength(0);
    expect(notCancelled).toBe(true);
  });

  it("with duplicate edge ids across canvases, redirects to the anchor in the handle's OWN canvas", () => {
    // Edge ids are only unique PER TAB (example graphs carry fixed ids) and
    // the app mounts one hidden FlowCanvas per open tab — so the same
    // data-id can exist in several `.react-flow` containers at once. The
    // decoy canvas comes FIRST in document order; an unscoped document
    // query would dispatch into that wrong (hidden) canvas.
    seedEdges([{ id: 'dup', source: 's1', sourceHandle: 'out', target: 'n1', targetHandle: 'a' }]);

    const decoyCanvas = mountCanvas();
    const decoy = mountAnchorFixture('dup', decoyCanvas);

    const ownCanvas = mountCanvas();
    renderWithFlow(
      <BaseNodeBody
        id="n1"
        type="baseNode"
        data={baseData({ definition: twoInputDef() })}
        selected={false}
        {...flowProps}
      />,
      { container: ownCanvas },
    );
    // React's createRoot clears the container on first render — mount the
    // anchor fixture AFTER rendering so it survives inside the canvas.
    const own = mountAnchorFixture('dup', ownCanvas);

    const handle = ownCanvas.querySelector('[data-handleid="a"]') as HTMLElement;
    const notCancelled = fireEvent.mouseDown(handle, { button: 0, clientX: 9, clientY: 9 });

    expect(own.received).toHaveLength(1);
    expect(decoy.received).toHaveLength(0);
    expect(notCancelled).toBe(false);
  });
});

afterEach(() => {
  vi.restoreAllMocks();
});


// ── Bypass visuals (core#128) ────────────────────────────────────────────

describe('BaseNode bypass', () => {
  beforeEach(resetStores);

  it('renders no bypass marker on an ordinary node', () => {
    const { container } = renderBody(baseData());
    expect(screen.queryByText('BYPASS')).toBeNull();
    expect(container.querySelector('[data-bypassed]')).toBeNull();
  });

  it('dims, strikes through and badges a bypassed node', () => {
    const { container } = renderBody(baseData({ bypassed: true }));

    const badge = screen.getByText('BYPASS');
    expect(badge).toBeInTheDocument();
    expect(badge.getAttribute('title')).toBe(
      'Skipped — input passes straight through',
    );

    // The card carries the dim/strike-through class, and says so in the DOM
    // so a test (or a screenshot diff) does not have to match on a hashed
    // CSS-module name.
    const card = container.querySelector('[data-bypassed="true"]');
    expect(card).not.toBeNull();
    expect(card!.className).toMatch(/bypassed/);
  });

  it('keeps the label and ports of a bypassed node on screen', () => {
    renderBody(baseData({ bypassed: true }));
    // Muting hides nothing: the node is still readable and still selectable,
    // which is how it gets un-muted.
    expect(screen.getByText('My Linear')).toBeInTheDocument();
    expect(screen.getByText('in')).toBeInTheDocument();
    expect(screen.getByText('out')).toBeInTheDocument();
  });
});

// ── PythonScript: dynamic ports + code preview (core#131) ────────────────

describe('BaseNodeBody — script nodes', () => {
  const scriptDef = () =>
    makeDef({
      node_name: 'PythonScript',
      category: 'Utility',
      inputs: [{ name: 'in1', data_type: 'TENSOR', description: '', optional: true }],
      outputs: [{ name: 'out1', data_type: 'ANY', description: '', optional: false }],
      params: [
        {
          name: 'code',
          param_type: 'code',
          default: '',
          description: '',
          options: [],
          min_value: null,
          max_value: null,
        },
        {
          name: 'input_ports',
          param_type: 'int',
          default: 1,
          description: '',
          options: [],
          min_value: 1,
          max_value: 8,
        },
        {
          name: 'output_ports',
          param_type: 'int',
          default: 1,
          description: '',
          options: [],
          min_value: 1,
          max_value: 8,
        },
      ],
    });

  const scriptData = (params: Record<string, unknown>) =>
    baseData({ type: 'PythonScript', definition: scriptDef(), params });

  it('renders one handle per configured port, both sides', () => {
    renderBody(scriptData({ code: '', input_ports: 3, output_ports: 2 }));
    for (const name of ['in1', 'in2', 'in3', 'out1', 'out2']) {
      expect(screen.getByText(name)).toBeInTheDocument();
    }
    expect(screen.queryByText('in4')).toBeNull();
    expect(screen.queryByText('out3')).toBeNull();
  });

  it('shows the opening lines of the script instead of an escaped one-liner', () => {
    renderBody(
      scriptData({
        code: '\n\ndef run(inputs, params):\n    x = inputs["in1"]\n    return {"out1": x}\n',
        input_ports: 1,
        output_ports: 1,
      }),
    );
    // Leading blank lines are skipped so the preview starts at real code.
    expect(screen.getByText('def run(inputs, params):')).toBeInTheDocument();
    // Exact text, indentation included: getByText normalizes whitespace by
    // default, which would hide a preview that had lost its indentation.
    expect(
      screen.getByText('    x = inputs["in1"]', { normalizer: (text) => text }),
    ).toBeInTheDocument();
    // The raw value is never rendered as one long line.
    expect(screen.queryByText(/\n/)).toBeNull();
  });

  it('counts the lines it did not show', () => {
    const code = Array.from({ length: 9 }, (_, i) => `line${i}`).join('\n');
    renderBody(scriptData({ code, input_ports: 1, output_ports: 1 }));
    expect(screen.getByText('+5 more lines')).toBeInTheDocument();
  });

  it('says the script is empty rather than showing a blank block', () => {
    renderBody(scriptData({ code: '   \n\n', input_ports: 1, output_ports: 1 }));
    expect(screen.getByText('(no code yet)')).toBeInTheDocument();
  });
});

// ── Optional packs on the card (PR 2, F8) ────────────────────────────────

function packItem(id: string, status: PackItemStatus): PackItem {
  return {
    id,
    kind: 'hf',
    repo_id: `org/${id}`,
    url: null,
    size_bytes: 1024,
    license: null,
    status,
  };
}

function packSummary(over: Partial<PackSummary> & { id: string }): PackSummary {
  return {
    title: over.id,
    description: '',
    install_mode: 'live',
    status: 'not_installed',
    pip_ready: false,
    usable: false,
    depends_on: [],
    blocked_by: [],
    pip: [],
    items: [],
    size_bytes_total: 0,
    install_command: null,
    ...over,
  };
}

/** Put a catalog in the store, the way a finished `refresh()` would. */
function seedPacks(...packs: PackSummary[]) {
  usePackStore.setState({
    loaded: true,
    unsupported: false,
    packs,
    byId: Object.fromEntries(packs.map((pack) => [pack.id, pack])),
  });
}

const wordVectors = (over: Partial<PackSummary> = {}) =>
  packSummary({ id: 'word-vectors', title: 'Word vectors', ...over });

/** A node whose SELECT names one downloaded model per option. */
const embeddingDef = () =>
  makeDef({
    node_name: 'SentenceEmbed',
    params: [
      {
        name: 'model',
        param_type: 'select',
        default: 'all-MiniLM-L6-v2',
        description: '',
        options: ['all-MiniLM-L6-v2', 'all-mpnet-base-v2'],
        option_packs: {
          'all-MiniLM-L6-v2': 'sentence-embeddings:all-MiniLM-L6-v2',
          'all-mpnet-base-v2': 'sentence-embeddings:all-mpnet-base-v2',
        },
        min_value: null,
        max_value: null,
      },
    ],
  });

const sentenceEmbeddings = () =>
  packSummary({
    id: 'sentence-embeddings',
    title: 'Sentence embeddings',
    pip_ready: true,
    // "partial": one model was downloaded, the other never was.
    usable: false,
    items: [packItem('all-MiniLM-L6-v2', 'present'), packItem('all-mpnet-base-v2', 'missing')],
  });

describe('BaseNode — optional packs', () => {
  beforeEach(() => {
    resetStores();
    _resetPackStoreForTesting();
    useUIStore.setState({ packCenterOpen: false, packCenterFocusPackId: null });
  });

  it('shows the PACK header badge and opens the Package Center on click without selecting/dragging', () => {
    seedPacks(wordVectors());
    renderBody(baseData({ definition: makeDef({ requires_pack: 'word-vectors' }) }));

    const badge = screen.getByRole('button', { name: 'PACK' });
    // This build's copy for the pack, not the server's English title: the
    // panel this badge opens is headed with the same name.
    expect(badge.getAttribute('title')).toBe(
      'Needs the Word vectors (GloVe) pack. Click to open the Package Center.',
    );
    // xyflow starts a node drag from a plain mousedown; `nodrag` is how every
    // other control inside a card (the code editor, the text-input box) opts
    // out of it.
    expect(badge.className).toContain('nodrag');

    // The card is a click target of its own — selection, and a double-click
    // that opens the detail modal — so the badge's click has to stop at the
    // badge. React's delegated listener sits on the render container, so a
    // listener on <body> fires only for clicks allowed to bubble past it.
    const escaped = vi.fn();
    document.body.addEventListener('click', escaped);
    try {
      fireEvent.click(badge);
      expect(escaped).not.toHaveBeenCalled();
      // Counterfactual, so the assertion above is about stopPropagation and
      // not about the harness: an ordinary click on the card does bubble.
      fireEvent.click(screen.getByText('My Linear'));
      expect(escaped).toHaveBeenCalledTimes(1);
    } finally {
      document.body.removeEventListener('click', escaped);
    }

    expect(useUIStore.getState().packCenterOpen).toBe(true);
    // Opened on the pack id — not on the click event, and not unfocused.
    expect(useUIStore.getState().packCenterFocusPackId).toBe('word-vectors');
  });

  it('does not also open the Node Detail Modal when the badge is double-clicked', () => {
    seedPacks(wordVectors());
    // A fresh vi.fn() installed through setState, never a spy taken off
    // getState(): a spy holds the action object it was made from, so its call
    // history follows the module into the next test.
    const realOpenNodeDetail = useTabStore.getState().openNodeDetail;
    const openNodeDetail = vi.fn();
    useTabStore.setState({ openNodeDetail });
    try {
      renderBody(baseData({ definition: makeDef({ requires_pack: 'word-vectors' }) }));

      // `dblclick` is a separate event from the two `click`s before it, so
      // the badge's stopPropagation on click does nothing for it: an
      // impatient double-press opened the Package Center AND the detail
      // modal behind it.
      fireEvent.doubleClick(screen.getByRole('button', { name: 'PACK' }));
      expect(openNodeDetail).not.toHaveBeenCalled();

      // Counterfactual, so the assertion above is about the badge and not
      // about the harness: the card itself still opens on a double-click.
      fireEvent.doubleClick(screen.getByText('My Linear'));
      expect(openNodeDetail).toHaveBeenCalledWith('n1');
    } finally {
      // Inside act(): the card subscribes to this action, so putting the real
      // one back re-renders a still-mounted component.
      act(() => {
        useTabStore.setState({ openNodeDetail: realOpenNodeDetail });
      });
    }
  });

  it('marks a select param whose value needs a missing model', () => {
    seedPacks(sentenceEmbeddings());
    renderBody(
      baseData({ definition: embeddingDef(), params: { model: 'all-mpnet-base-v2' } }),
    );

    // The value itself stays on the card: a graph saved where the model was
    // downloaded still has to be readable where it was not.
    expect(screen.getByText('all-mpnet-base-v2')).toBeInTheDocument();
    const marker = screen.getByText('needs pack');
    expect(marker.getAttribute('title')).toBe(
      '"all-mpnet-base-v2" needs the model all-mpnet-base-v2 from the Sentence embeddings pack.',
    );
    // The requirement is per-model, so the pack itself is not the problem and
    // the header carries no badge.
    expect(screen.queryByText('PACK')).toBeNull();
  });

  it('says it once: the header badge, not the header badge and a param chip', () => {
    // Both chips read the same two words and mean different things — "this
    // node's pack is missing" and "this VALUE's model is missing". A node
    // whose whole pack is absent has already said so at the top, and the
    // param chip under it is the same fact in the same words — but only when
    // the two name the SAME pack, which is what this node does.
    seedPacks(sentenceEmbeddings());
    renderBody(
      baseData({
        definition: makeDef({ ...embeddingDef(), requires_pack: 'sentence-embeddings' }),
        params: { model: 'all-mpnet-base-v2' },
      }),
    );

    expect(screen.getByRole('button', { name: 'PACK' })).toBeInTheDocument();
    // The value itself still shows; only the chip beside it goes.
    expect(screen.getByText('all-mpnet-base-v2')).toBeInTheDocument();
    expect(screen.queryByText('needs pack')).toBeNull();
  });

  it('keeps the chip when the badge above is about a DIFFERENT pack', () => {
    // The badge opens `word-vectors`; the value needs a model out of
    // `sentence-embeddings`. Two facts, not one said twice — and the chip is
    // the only thing on the card that carries the second.
    seedPacks(wordVectors(), sentenceEmbeddings());
    renderBody(
      baseData({
        definition: makeDef({ ...embeddingDef(), requires_pack: 'word-vectors' }),
        params: { model: 'all-mpnet-base-v2' },
      }),
    );

    expect(screen.getByRole('button', { name: 'PACK' })).toBeInTheDocument();
    expect(screen.getByText('needs pack').getAttribute('title')).toBe(
      '"all-mpnet-base-v2" needs the model all-mpnet-base-v2 from the Sentence embeddings pack.',
    );
  });

  it('leaves the sibling value that IS downloaded unmarked', () => {
    seedPacks(sentenceEmbeddings());
    renderBody(
      baseData({ definition: embeddingDef(), params: { model: 'all-MiniLM-L6-v2' } }),
    );
    expect(screen.getByText('all-MiniLM-L6-v2')).toBeInTheDocument();
    // Only the CURRENT value is asked about: the other option being missing
    // is the config panel's business, not the card's.
    expect(screen.queryByText('needs pack')).toBeNull();
  });

  it('never marks a non-select param, even one carrying option_packs', () => {
    seedPacks(sentenceEmbeddings());
    renderBody(
      baseData({
        definition: makeDef({
          params: [
            {
              name: 'model',
              // Not a select: the value is whatever was typed.
              param_type: 'string',
              default: 'all-mpnet-base-v2',
              description: '',
              options: [],
              option_packs: {
                'all-mpnet-base-v2': 'sentence-embeddings:all-mpnet-base-v2',
              },
              min_value: null,
              max_value: null,
            },
          ],
        }),
        params: { model: 'all-mpnet-base-v2' },
      }),
    );

    // `option_packs` is keyed by OPTION value, so it only means anything on a
    // select. Reading it on a free-text field would mark whatever the user
    // happened to type that collided with a key, and leave the same
    // requirement unmarked the moment they typed it differently.
    expect(screen.getByText('all-mpnet-base-v2')).toBeInTheDocument();
    expect(screen.queryByText('needs pack')).toBeNull();
  });

  it('says nothing when the pack is installed, or the catalog cannot answer', () => {
    seedPacks(
      wordVectors({ pip_ready: true, usable: true, status: 'installed' }),
      packSummary({
        id: 'sentence-embeddings',
        pip_ready: true,
        usable: true,
        items: [packItem('all-mpnet-base-v2', 'present')],
      }),
    );
    const { unmount } = renderBody(
      baseData({
        definition: makeDef({ ...embeddingDef(), requires_pack: 'word-vectors' }),
        params: { model: 'all-mpnet-base-v2' },
      }),
    );
    expect(screen.queryByText('PACK')).toBeNull();
    expect(screen.queryByText('needs pack')).toBeNull();
    unmount();

    // An unloaded catalog (boot) and a server with no Package Center are both
    // "cannot answer", and neither greys anything out.
    for (const state of [{ loaded: false }, { loaded: true, unsupported: true }]) {
      _resetPackStoreForTesting();
      usePackStore.setState({
        byId: { 'word-vectors': wordVectors(), 'sentence-embeddings': sentenceEmbeddings() },
        ...state,
      });
      const view = renderBody(
        baseData({
          definition: makeDef({ ...embeddingDef(), requires_pack: 'word-vectors' }),
          params: { model: 'all-mpnet-base-v2' },
        }),
      );
      expect(screen.queryByText('PACK')).toBeNull();
      expect(screen.queryByText('needs pack')).toBeNull();
      view.unmount();
    }
  });

  it('badges the header in the reader locale', () => {
    useI18n.setState({ locale: 'zh-TW' });
    seedPacks(wordVectors());
    renderBody(baseData({ definition: makeDef({ requires_pack: 'word-vectors' }) }));
    // Sized by its content, not by a fixed width: the zh-TW badge is three
    // characters where the English one is four letters.
    expect(screen.getByRole('button', { name: '需套件' })).toBeInTheDocument();
  });
});

// ── Switch output type (#655) ───────────────────────────────────────────

describe('a Switch card', () => {
  const switchDef = (): NodeDefinition =>
    makeDef({
      node_name: 'Switch',
      category: 'Data Flow',
      inputs: [],
      outputs: [{ name: 'output', data_type: 'ANY', description: '', optional: false }],
      params: [],
    });
  const tensorDef = (): NodeDefinition =>
    makeDef({
      node_name: 'TensorCreate',
      inputs: [],
      outputs: [{ name: 'tensor', data_type: 'TENSOR', description: '', optional: false }],
      params: [],
    });

  function withGraph(edges: Edge[]) {
    useTabStore.setState((s) => ({
      tabs: s.tabs.map((tab) => ({
        ...tab,
        nodes: [
          { id: 't', type: 'baseNode', position: { x: 0, y: 0 }, data: baseData({ type: 'TensorCreate', definition: tensorDef() }) },
          { id: 'sw', type: 'baseNode', position: { x: 0, y: 0 }, data: baseData({ type: 'Switch', definition: switchDef() }) },
        ],
        edges,
      })),
    }));
  }

  const outputLabel = () => screen.getByText('output') as HTMLElement;

  it('draws its output in the type its inputs carry, and leaves any other output as declared', () => {
    withGraph([{ id: 'e', source: 't', sourceHandle: 'tensor', target: 'sw', targetHandle: 'input_0' }]);
    const definition = switchDef();
    definition.outputs.push({ name: 'extra', data_type: 'STRING', description: '', optional: false });
    renderBody(baseData({ type: 'Switch', definition }), { id: 'sw' });
    expect(outputLabel().style.color).toBe(hexToRgb(getPortColor('TENSOR')));
    expect((screen.getByText('extra') as HTMLElement).style.color).toBe(hexToRgb(getPortColor('STRING')));
    // The options first, the selector last.
    expect(screen.getByText('input_3')).toBeTruthy();
    expect(screen.getByText('selector')).toBeTruthy();
  });

  it('draws an unwired output as ANY', () => {
    withGraph([]);
    renderBody(baseData({ type: 'Switch', definition: switchDef() }), { id: 'sw' });
    expect(outputLabel().style.color).toBe(hexToRgb(getPortColor('ANY')));
  });

  it('draws ANY when no tab is open', () => {
    useTabStore.setState({ activeTabId: 'no-such-tab' });
    renderBody(baseData({ type: 'Switch', definition: switchDef() }), { id: 'sw' });
    expect(outputLabel().style.color).toBe(hexToRgb(getPortColor('ANY')));
  });
});

describe('BaseNode: a project node whose mods are not loaded (phase 4C)', () => {
  afterEach(async () => {
    const { useNodeDefStore } = await import('../../store/nodeDefStore');
    const { useProjectStore } = await import('../../store/projectStore');
    useNodeDefStore.setState({ definitions: [] });
    useProjectStore.setState({ modsReviewOpen: false });
  });

  it('says NOT LOADED and opens the mods review; nothing for a registered one', async () => {
    const { useNodeDefStore } = await import('../../store/nodeDefStore');
    const { useProjectStore } = await import('../../store/projectStore');
    useNodeDefStore.setState({ definitions: [makeDef({ node_name: 'Conv2d' })] });
    const view = renderBody(baseData({
      type: 'project:FocalLoss', definition: makeDef({ node_name: 'project:FocalLoss' }),
    }));
    const badge = screen.getByTestId('node-mods-not-loaded');
    expect(badge.textContent).toBe('NOT LOADED');
    expect(badge.getAttribute('title')).toBe(
      'From this project’s mods, not loaded. Click to review mods/.');
    fireEvent.click(badge);
    expect(useProjectStore.getState().modsReviewOpen).toBe(true);
    view.unmount();

    act(() => useNodeDefStore.setState({ definitions: [makeDef({ node_name: 'project:FocalLoss' })] }));
    renderBody(baseData({
      type: 'project:FocalLoss', definition: makeDef({ node_name: 'project:FocalLoss' }),
    }));
    expect(screen.queryByTestId('node-mods-not-loaded')).toBeNull();
  });
});
