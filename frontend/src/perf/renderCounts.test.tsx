import { writeFileSync } from 'node:fs';
import { describe, it, expect, beforeAll, afterAll, beforeEach, afterEach, vi } from 'vitest';
import { Profiler, memo, type ComponentType, type ProfilerOnRenderCallback } from 'react';
import { render, cleanup, act } from '@testing-library/react';
import { ReactFlowProvider, useReactFlow, type NodeChange, type NodeProps } from '@xyflow/react';

import { FlowCanvas } from '../components/Canvas/FlowCanvas';
import { useTabStore } from '../store/tabStore';
import { flushTabNodeUpdates, queueTabNodeProgress, queueTabNodeStatus } from '../store/nodeUpdateQueue';
import { syntheticGraph } from './syntheticGraph';

/**
 * Render-count harness: how many node cards and edges re-render per action on
 * a large graph. The companion of `canvasPerf.test.tsx`, which times frames;
 * this one counts the work, which does not move with the machine's load, so
 * its ceilings are hard assertions on every `pnpm test` run.
 *
 * How a render is counted. Every card type is wrapped, once, at the point
 * FlowCanvas builds its `nodeTypes` map (`withNodeCardBoundaries`, mocked
 * below to add the wrapper and otherwise defer to the real one):
 *
 *   - `wrapper` counts every time React Flow's NodeWrapper renders the card
 *     slot at all;
 *   - `card` counts every time the card component itself does work, by a
 *     `memo` with React's default comparison (the same one `memo(BaseNode)`
 *     uses) around a `Profiler`. The Profiler also catches the card's own
 *     store subscriptions firing, which props alone would miss.
 *
 * Edges get the `card` half only, around SmartDataEdge.
 *
 * The goal each ceiling encodes: an action that touches one node re-renders
 * about one node, not all of them.
 */

const counts = {
  canvas: 0,
  nodeWrapper: 0,
  nodeCard: 0,
  nodeMount: 0,
  edge: 0,
  nodeIds: new Set<string>(),
  reset() {
    this.canvas = 0;
    this.nodeWrapper = 0;
    this.nodeCard = 0;
    this.nodeMount = 0;
    this.edge = 0;
    this.nodeIds.clear();
  },
};

const cardTypes = vi.hoisted(() => new Map<string, unknown>());
const REACT_MEMO = Symbol.for('react.memo');

const onNodeRender: ProfilerOnRenderCallback = (id, phase) => {
  // Mounts are counted apart: a scenario that remounts cards wholesale must
  // show up, not hide behind the update counter (review 4).
  if (phase === 'mount') {
    counts.nodeMount += 1;
    return;
  }
  counts.nodeCard += 1;
  counts.nodeIds.add(id);
};
const onEdgeRender: ProfilerOnRenderCallback = (_id, phase) => {
  if (phase === 'mount') return;
  counts.edge += 1;
};

vi.mock('../components/Nodes/NodeCardBoundary', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../components/Nodes/NodeCardBoundary')>();
  const profiled = (Card: ComponentType<NodeProps>) => {
    // A Profiler reports whenever its parent renders, even when the card
    // inside bails out on its memo, so the harness puts the same shallow memo
    // in front of it. That memo must not stand in for a production one the
    // cards lost: `cardTypes` records each card type, and the first test
    // checks that the ones this graph draws are memoized themselves (review 4).
    const Inner = memo(function ProfiledCard(props: NodeProps) {
      return (
        <Profiler id={props.id} onRender={onNodeRender}>
          <Card {...props} />
        </Profiler>
      );
    });
    return function CountedCard(props: NodeProps) {
      counts.nodeWrapper += 1;
      return <Inner {...props} />;
    };
  };
  return {
    ...actual,
    withNodeCardBoundaries: (types: Record<string, ComponentType<NodeProps>>) =>
      actual.withNodeCardBoundaries(
        Object.fromEntries(
          Object.entries(types).map(([k, Card]) => {
            cardTypes.set(k, Card);
            return [k, profiled(Card)];
          }),
        ) as never,
      ),
  };
});

// FlowCanvas calls `useDeleteKey` once per render, unconditionally, so a
// counting pass-through is a render counter for the canvas component itself.
vi.mock('../hooks/useDeleteKey', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../hooks/useDeleteKey')>();
  return {
    ...actual,
    useDeleteKey: () => {
      counts.canvas += 1;
      actual.useDeleteKey();
    },
  };
});

vi.mock('../components/Canvas/SmartDataEdge', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../components/Canvas/SmartDataEdge')>();
  const Real = actual.SmartDataEdge;
  return {
    ...actual,
    SmartDataEdge: (props: Parameters<typeof Real>[0]) => (
      <Profiler id={props.id} onRender={onEdgeRender}>
        <Real {...props} />
      </Profiler>
    ),
  };
});

const NODE_COUNT = 300;
/**
 * The same allowance `canvasPerf.test.tsx` gives each scenario: mounting 300
 * cards takes a few seconds on a loaded machine, and these tests assert
 * counts, which do not depend on how long the run took.
 */
const SCENARIO_TIMEOUT_MS = 180_000;
const EDGE_COUNT = 400;
const TAB_ID = 'render-count-tab';
const graph = syntheticGraph(NODE_COUNT, EDGE_COUNT);
let originalTabs: ReturnType<typeof useTabStore.getState>['tabs'];
let originalActive: string;

interface Row {
  scenario: string;
  actions: number;
  canvas: number;
  wrapper: number;
  card: number;
  distinct: number;
  edge: number;
  mounts: number;
  ms: number;
}
const rows: Row[] = [];

/** Run `body` and record what it re-rendered. */
function record(scenario: string, actions: number, body: () => void): Row {
  counts.reset();
  const started = performance.now();
  body();
  const row: Row = {
    scenario,
    actions,
    canvas: counts.canvas,
    wrapper: counts.nodeWrapper,
    card: counts.nodeCard,
    distinct: counts.nodeIds.size,
    edge: counts.edge,
    mounts: counts.nodeMount,
    ms: performance.now() - started,
  };
  rows.push(row);
  // No scenario here adds a node: a card mounting means cards were remounted.
  expect(row.mounts).toBe(0);
  return row;
}

let flow: ReturnType<typeof useReactFlow> | null = null;
function CaptureFlow() {
  flow = useReactFlow();
  return null;
}

function mount() {
  const view = render(
    <ReactFlowProvider>
      <FlowCanvas tabId={TAB_ID} />
      <CaptureFlow />
    </ReactFlowProvider>,
  );
  expect(view.container.querySelectorAll('.react-flow__node').length).toBe(NODE_COUNT);
  return view;
}

const target = graph.nodes[Math.floor(NODE_COUNT / 2)];

beforeAll(() => {
  originalTabs = useTabStore.getState().tabs;
  originalActive = useTabStore.getState().activeTabId;
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] });
});

afterAll(() => {
  vi.useRealTimers();
  useTabStore.setState({ tabs: originalTabs, activeTabId: originalActive });
  const head = 'scenario'.padEnd(44) + ' actions   canvas  wrapper     card distinct    edges       ms';
  const table = [
      '',
      `render-count harness -- ${NODE_COUNT} nodes / ${EDGE_COUNT} edges`,
      head,
      '-'.repeat(head.length),
      ...rows.map(
        (r) =>
          r.scenario.padEnd(44) +
          String(r.actions).padStart(8) +
          String(r.canvas).padStart(9) +
          String(r.wrapper).padStart(9) +
          String(r.card).padStart(9) +
          String(r.distinct).padStart(9) +
          String(r.edge).padStart(9) +
          r.ms.toFixed(1).padStart(9),
      ),
      '',
    ].join('\n');
  // eslint-disable-next-line no-console
  console.log(table);
  // The run's reporter drops a passing file's console output; point this at a
  // file to keep the table (`CDUI_PERF_OUT=/tmp/counts.txt pnpm vitest run ...`).
  if (process.env.CDUI_PERF_OUT) writeFileSync(process.env.CDUI_PERF_OUT, table);
});

beforeEach(() => {
  const template = originalTabs[0];
  useTabStore.setState({
    tabs: [
      {
        ...template,
        id: TAB_ID,
        name: 'Render counts',
        nodes: graph.nodes,
        edges: graph.edges,
        undoStack: [],
        redoStack: [],
        logs: [],
      },
    ],
    activeTabId: TAB_ID,
  });
});

afterEach(() => {
  cleanup();
  flow = null;
});

describe('render counts on a 300-node graph', () => {
  it('the card types this graph draws are memoized in production, not only by this harness', () => {
    mount();
    const used = new Set(graph.nodes.map((n) => n.type ?? 'default'));
    expect(used.size).toBeGreaterThan(0);
    for (const type of used) {
      expect(cardTypes.has(type), type).toBe(true);
      expect((cardTypes.get(type) as { $$typeof?: symbol }).$$typeof, type).toBe(REACT_MEMO);
    }
  }, SCENARIO_TIMEOUT_MS);

  it('(a) dragging one node re-renders only that node', () => {
    mount();
    const FRAMES = 30;
    const row = record('drag one node, per frame', FRAMES, () => {
      for (let i = 0; i < FRAMES; i += 1) {
        const change: NodeChange = {
          id: target.id,
          type: 'position',
          position: { x: target.position.x + i, y: target.position.y + 1 },
          dragging: true,
        };
        act(() => useTabStore.getState().onNodesChange([change]));
      }
    });
    // It happened: the node moved and its card drew it.
    const moved = useTabStore.getState().tabs.find((t) => t.id === TAB_ID)!.nodes.find((n) => n.id === target.id)!;
    expect(moved.position.x).toBe(target.position.x + FRAMES - 1);
    expect(row.distinct).toBe(1);
    expect(row.card).toBeGreaterThanOrEqual(FRAMES);
    expect(row.card).toBeLessThanOrEqual(FRAMES * 2);
    // The edges into and out of the dragged node follow it; no others.
    expect(row.edge).toBeLessThanOrEqual(FRAMES * 6);
  }, SCENARIO_TIMEOUT_MS);

  it('(b) selecting a node re-renders about one node', () => {
    mount();
    const row = record('select a node (click path)', 1, () => {
      act(() => {
        useTabStore.getState().onNodesChange([{ id: target.id, type: 'select', selected: true }]);
        useTabStore.getState().setSelectedNodeId(target.id);
      });
    });
    expect(row.distinct).toBeLessThanOrEqual(2);
    const again = record('select another node (exclusive)', 1, () => {
      act(() => useTabStore.getState().selectNodeExclusively(graph.nodes[10].id));
    });
    expect(again.distinct).toBeLessThanOrEqual(3);
  }, SCENARIO_TIMEOUT_MS);

  it('(c) editing one param re-renders that node', () => {
    mount();
    act(() => useTabStore.getState().setSelectedNodeId(target.id));
    const EDITS = 10;
    const row = record('edit one param, per keystroke', EDITS, () => {
      for (let i = 0; i < EDITS; i += 1) {
        act(() => useTabStore.getState().updateNodeParams(target.id, { units: 100 + i }));
      }
    });
    // It happened: the param holds the last value and the card re-rendered.
    const edited = useTabStore.getState().tabs.find((t) => t.id === TAB_ID)!.nodes.find((n) => n.id === target.id)!;
    expect(edited.data.params.units).toBe(100 + EDITS - 1);
    expect(row.distinct).toBe(1);
    expect(row.card).toBeGreaterThanOrEqual(1);
    expect(row.card).toBeLessThanOrEqual(EDITS * 2);
  }, SCENARIO_TIMEOUT_MS);

  it('(d) 200 status and progress events re-render only the nodes they name', () => {
    mount();
    const EVENTS = 200;
    const PER_FRAME = 10;
    const row = record('200 status/progress events, 10 per frame', EVENTS, () => {
      for (let i = 0; i < EVENTS; i += 1) {
        const node = graph.nodes[i % 100];
        if (i % 2 === 0) queueTabNodeStatus(TAB_ID, node.id, 'running');
        else queueTabNodeProgress(TAB_ID, node.id, { event: 'batch', value: i });
        if ((i + 1) % PER_FRAME === 0) act(() => flushTabNodeUpdates());
      }
    });
    // Events named 100 distinct nodes; nothing else may re-render.
    expect(row.distinct).toBeLessThanOrEqual(100);
    expect(row.card).toBeLessThanOrEqual(EVENTS);
    const tab = useTabStore.getState().tabs.find((t) => t.id === TAB_ID)!;
    // Even events carried the status, and `i % 100` keeps even ids even.
    expect(tab.nodes.filter((n) => n.data.executionStatus === 'running').length).toBe(50);
  }, SCENARIO_TIMEOUT_MS);

  it('(e) a stream of log lines re-renders no node', () => {
    mount();
    const LINES = 200;
    const row = record('200 log/metric lines', LINES, () => {
      for (let i = 0; i < LINES; i += 1) {
        act(() =>
          useTabStore.getState().addTabLog(TAB_ID, {
            nodeId: graph.nodes[i % NODE_COUNT].id,
            message: '',
            kind: 'progress',
            progress: { event: 'epoch', epoch: i, loss: 1 / (i + 1) },
            type: 'info',
          }),
        );
      }
    });
    // It happened: every line is in the tab's log.
    expect(useTabStore.getState().tabs.find((t) => t.id === TAB_ID)!.logs).toHaveLength(LINES);
    expect(row.card).toBe(0);
    expect(row.edge).toBe(0);
    // Nor the canvas itself: a log line is not something it draws. It used to
    // re-render once per line, through two tab-wide selectors.
    expect(row.canvas).toBe(0);
  }, SCENARIO_TIMEOUT_MS);

  it('(f) panning and zooming re-render no node', () => {
    mount();
    const STEPS = 30;
    const row = record('pan + zoom, per step', STEPS, () => {
      for (let i = 0; i < STEPS; i += 1) {
        act(() => {
          void flow!.setViewport({ x: -i * 3, y: -i * 2, zoom: 1 + (i % 5) * 0.01 });
        });
      }
    });
    expect(row.card).toBe(0);
  }, SCENARIO_TIMEOUT_MS);
});
