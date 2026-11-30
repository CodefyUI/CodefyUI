import { appendFileSync } from 'node:fs';
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { Profiler, type ProfilerOnRenderCallback } from 'react';
import { render, cleanup, act } from '@testing-library/react';

import { ResultsPanel, RESULTS_PANEL_KEY } from '../components/ResultsPanel/ResultsPanel';
import { useTabStore, LOG_RETAIN } from '../store/tabStore';
import { useI18n } from '../i18n';

/**
 * Log-append harness: what a long run's Execution Log costs.
 *
 * Two halves. The store half calls `addTabLog` N times with nothing mounted
 * and times the whole stream and the LAST append (the one that pays for the
 * longest array). The panel half mounts the Results panel on its Log tab and
 * streams lines through the same action inside `act`, `perAct` lines at a
 * time (one act is one React commit, like one frame's worth of socket
 * messages), counting commits, render time and the log rows in the DOM.
 *
 * Ceilings are counts and sizes, which do not move with the machine's load;
 * the ms numbers go to `CDUI_PERF_OUT` for the report.
 */

vi.mock('../components/ResultsPanel/LossChart', () => ({ LossChart: () => null }));
vi.mock('../components/ResultsPanel/RunsPanel', () => ({ RunsPanel: () => null }));
// Every Execution Log row with an inner node id calls `innerNodeLabel` once per
// render, so counting the calls counts row renders (the Profiler counts commits,
// and one commit can re-render every row).
const rowRenders = vi.hoisted(() => ({ n: 0 }));
vi.mock('../components/InspectorPanel/portCaptures', async (orig) => {
  const actual = await orig<typeof import('../components/InspectorPanel/portCaptures')>();
  return {
    ...actual,
    innerNodeLabel: (card: string, producer: string) => {
      rowRenders.n += 1;
      return actual.innerNodeLabel(card, producer);
    },
  };
});

// The 50,000-line cases take a minute or more in jsdom; they run when a
// report is being made (`CDUI_PERF_OUT` set), not on every `pnpm test`.
const FULL = Boolean(process.env.CDUI_PERF_OUT);
const SLOW = { timeout: 600_000 };

const out = (line: string) => {
  if (process.env.CDUI_PERF_OUT) appendFileSync(process.env.CDUI_PERF_OUT, line + '\n');
};

beforeEach(() => {
  useI18n.setState({ locale: 'en' });
  localStorage.setItem(RESULTS_PANEL_KEY, JSON.stringify({ height: 200, collapsed: false, userSet: true }));
  useTabStore.setState({ tabs: [], activeTabId: null as unknown as string, clipboard: null });
  useTabStore.getState().addTab('perf');
});

afterEach(() => {
  cleanup();
});

const tabId = () => useTabStore.getState().activeTabId;
const logsOf = () => useTabStore.getState().tabs.find((t) => t.id === tabId())!.logs;

function line(i: number) {
  return { message: `epoch ${i} step ${i * 7} loss=${(1 / (i + 1)).toFixed(5)}`, type: 'info' as const };
}

describe('log append: store only', () => {
  for (const n of [500, 5_000, 50_000]) {
    it.skipIf(n > 5_000 && !FULL)(`appends ${n} lines`, SLOW, () => {
      const id = tabId();
      const add = useTabStore.getState().addTabLog;
      const t0 = performance.now();
      for (let i = 0; i < n - 1; i++) add(id, line(i));
      const tLast = performance.now();
      add(id, line(n - 1));
      const t1 = performance.now();
      const logs = logsOf();
      out(`store n=${n} total_ms=${(t1 - t0).toFixed(1)} last_ms=${(t1 - tLast).toFixed(3)} retained=${logs.length}`);
      // The newest line is always there, synchronously.
      expect(logs[logs.length - 1].message).toBe(line(n - 1).message);
      // CEILING: retention is bounded (cap plus its marker and kept errors).
      expect(logs.length).toBeLessThanOrEqual(LOG_RETAIN + 1_001);
    });
  }
});

describe('log append: Results panel on the Log tab', () => {
  const cases: [number, number][] = [
    [500, 1],
    [5_000, 50],
    [50_000, 500],
  ];
  for (const [n, perAct] of cases) {
    it.skipIf(n > 5_000 && !FULL)(`streams ${n} lines, ${perAct} per commit`, SLOW, () => {
      let commits = 0;
      let renderMs = 0;
      const onRender: ProfilerOnRenderCallback = (_id, _phase, actual) => {
        commits += 1;
        renderMs += actual;
      };
      const { container } = render(
        <Profiler id="results" onRender={onRender}>
          <ResultsPanel />
        </Profiler>,
      );
      commits = 0;
      renderMs = 0;
      const id = tabId();
      const add = useTabStore.getState().addTabLog;
      const t0 = performance.now();
      let lastActMs = 0;
      for (let i = 0; i < n; i += perAct) {
        const a0 = performance.now();
        act(() => {
          for (let j = i; j < Math.min(n, i + perAct); j++) add(id, line(j));
        });
        lastActMs = performance.now() - a0;
      }
      const total = performance.now() - t0;
      const rows = container.querySelectorAll('[data-log-row]').length;
      out(
        `panel n=${n} perAct=${perAct} total_ms=${total.toFixed(0)} last_commit_ms=${lastActMs.toFixed(2)} ` +
          `commits=${commits} render_ms=${renderMs.toFixed(0)} dom_rows=${rows}`,
      );
      expect(container.textContent).toContain(line(n - 1).message);
      // CEILING: the DOM holds at most the retained lines.
      expect(rows).toBeLessThanOrEqual(LOG_RETAIN + 1_001);
      // CEILING: one commit per act, nothing re-rendering in a loop.
      expect(commits).toBeLessThanOrEqual(Math.ceil(n / perAct) + 2);
    });
  }
});

describe('log rows', () => {
  const tagged = (i: number) => ({ ...line(i), nodeId: 'card', innerNodeId: `card/inner${i}` });

  it('an append renders only the new row, not the rows already on screen', () => {
    const id = tabId();
    for (let i = 0; i < 50; i++) useTabStore.getState().addTabLog(id, tagged(i));
    render(<ResultsPanel />);
    expect(rowRenders.n).toBeGreaterThanOrEqual(50);
    rowRenders.n = 0;
    act(() => useTabStore.getState().addTabLog(id, tagged(50)));
    expect(rowRenders.n).toBe(1);
    rowRenders.n = 0;
    act(() => {
      for (let i = 51; i < 61; i++) useTabStore.getState().addTabLog(id, tagged(i));
    });
    expect(rowRenders.n).toBe(10);
  });

  it('a trim re-renders no surviving row', () => {
    const id = tabId();
    // One short of the trim, then the append that trims.
    for (let i = 0; i < LOG_RETAIN + 1_001; i++) useTabStore.getState().addTabLog(id, tagged(i));
    render(<ResultsPanel />);
    rowRenders.n = 0;
    act(() => useTabStore.getState().addTabLog(id, tagged(LOG_RETAIN + 1_001)));
    expect(logsOf()[0].dropped).toBeGreaterThan(0);
    expect(rowRenders.n).toBe(1);
  });
});

describe('log cap', () => {
  it('keeps the newest lines and an early error while ordinary lines remain to drop, behind one marker that counts the rest', SLOW, () => {
    const id = tabId();
    const add = useTabStore.getState().addTabLog;
    add(id, { message: 'early failure', type: 'error' });
    const total = LOG_RETAIN + 5_000;
    for (let i = 0; i < total; i++) add(id, line(i));
    const logs = logsOf();
    expect(logs.length).toBeLessThanOrEqual(LOG_RETAIN + 1_001);
    expect(logs[0].dropped).toBeGreaterThan(0);
    // One marker only, and the count adds up.
    expect(logs.filter((e) => e.dropped !== undefined)).toHaveLength(1);
    expect(logs[0].dropped! + logs.length - 1).toBe(total + 1);
    expect(logs.some((e) => e.message === 'early failure')).toBe(true);
    // Order is kept: the tail is the newest lines in sequence.
    expect(logs[logs.length - 1].message).toBe(line(total - 1).message);
    expect(logs[logs.length - 2].message).toBe(line(total - 2).message);
  });

  it('shows the marker in the Execution Log, translated', SLOW, () => {
    const id = tabId();
    for (let i = 0; i < LOG_RETAIN + 1_100; i++) useTabStore.getState().addTabLog(id, line(i));
    const dropped = logsOf()[0].dropped!;
    const { container } = render(<ResultsPanel />);
    const english = useI18n.getState().t('results.logDropped', { count: dropped });
    expect(container.textContent).toContain(english);
    // And it follows the UI language: the marker is drawn from `dropped`, not
    // from its stored English `message`.
    act(() => useI18n.setState({ locale: 'zh-TW' }));
    const chinese = useI18n.getState().t('results.logDropped', { count: dropped });
    expect(chinese).not.toBe(english);
    expect(container.textContent).toContain(chinese);
    expect(container.textContent).not.toContain(english);
  });
});
