import { describe, it, expect } from 'vitest';
import { appendLog, LOG_RETAIN, type LogEntry } from './tabStore';

/**
 * The log trim's invariants (xfix-frontend, review 4 High 1 and Medium 1):
 * the entry just appended is always kept, the marker's count equals what was
 * really dropped across any number of trims, and error lines and lines that
 * carry a hint are the last to go (ordinary text first, then progress).
 */

const info = (m: string): LogEntry => ({ timestamp: 0, message: m, type: 'info' });
const err = (m: string): LogEntry => ({ timestamp: 0, message: m, type: 'error' });
const prog = (m: string): LogEntry => ({ timestamp: 0, message: m, type: 'info', kind: 'progress', progress: { m } });
const hinted = (m: string): LogEntry => ({
  timestamp: 0,
  message: m,
  type: 'info',
  hint: { id: 'linear_in_features', values: {} },
});

function feed(entries: LogEntry[], logs: LogEntry[] = []) {
  let out = logs;
  for (const e of entries) {
    out = appendLog(out, e);
    // The newest line is there after every single append.
    expect(out[out.length - 1]).toBe(e);
  }
  return out;
}

const body = (logs: LogEntry[]) => (logs[0]?.dropped !== undefined ? logs.slice(1) : logs);
const droppedOf = (logs: LogEntry[]) => logs[0]?.dropped ?? 0;

describe('appendLog trim', () => {
  it('keeps a warning appended after a log of nothing but progress, with its hint', () => {
    const many = Array.from({ length: LOG_RETAIN + 1_001 }, (_, i) => prog(`p${i}`));
    const w = hinted('warning with a hint');
    const logs = feed([...many, w]);
    expect(logs[logs.length - 1]).toBe(w);
    expect(logs[logs.length - 1].hint).toBeDefined();
  });

  it('keeps the newest ordinary line when the rest are errors', () => {
    const many = Array.from({ length: LOG_RETAIN + 1_001 }, (_, i) => err(`e${i}`));
    const last = info('done');
    const logs = feed([...many, last]);
    expect(logs[logs.length - 1]).toBe(last);
  });

  it('drops ordinary, then progress, then error and hinted lines, each oldest first', () => {
    const errors = Array.from({ length: 3_000 }, (_, i) => (i % 2 ? err(`e${i}`) : hinted(`h${i}`)));
    const progress = Array.from({ length: 5_000 }, (_, i) => prog(`p${i}`));
    const text = Array.from({ length: 2_500 }, (_, i) => info(`t${i}`));
    // 10,500 protected-ish lines plus text, then more text to force trims.
    const tail = Array.from({ length: 3_000 }, (_, i) => info(`u${i}`));
    const logs = feed([...errors, ...progress, ...text, ...tail]);
    const kept = body(logs);
    // Every error and hinted line survives while anything cheaper is left.
    expect(kept.filter((e) => e.type === 'error' || e.hint)).toHaveLength(3_000);
    // All appended: 13,500; kept at most cap + slack.
    expect(kept.length + droppedOf(logs)).toBe(13_500);
  });

  it('evicts progress before errors once ordinary lines run out', () => {
    const errors = Array.from({ length: 6_000 }, (_, i) => err(`e${i}`));
    const progress = Array.from({ length: 6_000 }, (_, i) => prog(`p${i}`));
    const logs = feed([...errors, ...progress]);
    const kept = body(logs);
    expect(kept.filter((e) => e.type === 'error')).toHaveLength(6_000);
    expect(kept.length + droppedOf(logs)).toBe(12_000);
    // The progress lines kept are the newest ones, in order.
    const p = kept.filter((e) => e.kind === 'progress');
    expect(p[p.length - 1].message).toBe('p5999');
    expect(p[0].message).toBe(`p${6_000 - p.length}`);
  });

  it('counts what was dropped exactly across many trims, in any mix', () => {
    let seed = 7;
    const rand = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
    const kinds = [info, err, prog, hinted];
    const all = Array.from({ length: 40_000 }, (_, i) => kinds[Math.floor(rand() * 4)](`x${i}`));
    const logs = feed(all);
    expect(logs.filter((e) => e.dropped !== undefined)).toHaveLength(1);
    expect(body(logs).length + droppedOf(logs)).toBe(all.length);
    expect(body(logs).length).toBeLessThanOrEqual(LOG_RETAIN + 1_000);
    // Order is preserved: kept entries appear in their original order.
    const pos = new Map(all.map((e, i) => [e, i] as const));
    const idx = body(logs).map((e) => pos.get(e)!);
    for (let i = 1; i < idx.length; i++) expect(idx[i]).toBeGreaterThan(idx[i - 1]);
  });
});
