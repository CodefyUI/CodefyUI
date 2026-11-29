import { describe, it, expect } from 'vitest';
import {
  MatchTier,
  closestNames,
  editDistance,
  matchDetail,
  rankMatches,
} from './nodeSearch';
import catalog from '../test/fixtures/nodeSearchCatalog.json';

/**
 * Review 4 (xfix-frontend): the search findings, each reproduced against the
 * real module. Edit distance is checked against an independent reference on
 * random strings; the tier promises of the module header are checked on the
 * shipped catalog fixture.
 */

/** Full-matrix optimal-string-alignment distance, written independently. */
function osaReference(a: string, b: string): number {
  const d: number[][] = [];
  for (let i = 0; i <= a.length; i++) {
    d.push(new Array(b.length + 1).fill(0));
    d[i][0] = i;
  }
  for (let j = 0; j <= b.length; j++) d[0][j] = j;
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost);
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
        d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1);
      }
    }
  }
  return d[a.length][b.length];
}

function rng(seed: number) {
  let s = seed;
  return () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
}

describe('editDistance against a reference', () => {
  it('agrees on 20,000 random pairs over a three-letter alphabet, bounded and not', () => {
    const r = rng(42);
    const word = () => Array.from({ length: Math.floor(r() * 8) }, () => 'abc'[Math.floor(r() * 3)]).join('');
    for (let n = 0; n < 20_000; n++) {
      const a = word();
      const b = word();
      const want = osaReference(a, b);
      expect(editDistance(a, b)).toBe(want);
      for (const limit of [0, 1, 2]) {
        const got = editDistance(a, b, limit);
        // Over the limit it answers some number over the limit (limit + 1 when
        // it stops early, the true distance when the last row decides).
        if (want <= limit) expect(got).toBe(want);
        else expect(got).toBeGreaterThan(limit);
      }
    }
  });

  it('is OSA, not unrestricted Damerau-Levenshtein', () => {
    expect(editDistance('ca', 'abc')).toBe(3);
  });
});

describe('word subsequence cost', () => {
  it('a repetitive name and a query that cannot fit answer quickly (High 2)', () => {
    const name = Array.from({ length: 40 }, () => 'A').join('-');
    const query = 'a'.repeat(30) + 'z';
    const t0 = performance.now();
    expect(matchDetail(name, [], query)).toBeNull();
    // Exponential before (seconds at 23 words); a memo makes it microseconds.
    expect(performance.now() - t0).toBeLessThan(200);
  });

  it('still finds the subsequences it did', () => {
    expect(matchDetail('BatchNorm2d', [], 'bn2d')?.tier).toBe(MatchTier.Subsequence);
    expect(matchDetail('TrainTestSplit', [], 'ttsplit')?.tier).toBe(MatchTier.Subsequence);
    expect(matchDetail('RegressionMetrics', [], 'resnet')).toBeNull();
  });
});

describe('long queries', () => {
  it('a pasted query of 150,000 words answers null, not a RangeError (Medium)', () => {
    expect(() => matchDetail('A', [], 'a '.repeat(150_000))).not.toThrow();
    expect(matchDetail('A', [], 'a '.repeat(150_000) + 'zz')).toBeNull();
  });
});

describe('fuzzy matches', () => {
  it('a typo of an alias says which alias it came through (Low)', () => {
    expect(matchDetail('Operation', [], 'tensro', ['tensor'])).toEqual({
      tier: MatchTier.Fuzzy,
      alias: 'tensor',
    });
    // A typo of the name itself names no alias.
    expect(matchDetail('Dropout', [], 'dropot', ['tensor'])).toEqual({ tier: MatchTier.Fuzzy });
  });

  it('a multi-word query needs every word to match: the whole query is no typo pass (Low)', () => {
    expect(matchDetail('Linear', [], 'linear z')).toBeNull();
    // Spaced names still match whole.
    expect(matchDetail('BatchNorm2d', [], 'batch norm 2d')?.tier).toBe(MatchTier.Exact);
  });
});

describe('qualified aliases', () => {
  it('the alias the query names literally ranks above one in another namespace (Low)', () => {
    const literal = matchDetail('Operation', [], 'torch.add', ['torch.add'])!;
    const other = matchDetail('Operation', [], 'torch.add', ['numpy.add'])!;
    expect(literal.tier).toBe(MatchTier.AliasExact);
    expect(other).not.toBeNull();
    expect(other.tier).toBeGreaterThan(literal.tier);
    // Unqualified on either side is still exact.
    expect(matchDetail('Subtract', [], 'torch.sub', ['sub'])?.tier).toBe(MatchTier.AliasExact);
    expect(matchDetail('Subtract', [], 'sub', ['torch.sub'])?.tier).toBe(MatchTier.AliasExact);
  });
});

describe('closestNames threshold', () => {
  it('suggests nothing for a punctuation query, and nothing more than half the query away (Low)', () => {
    expect(closestNames(['A', 'BC', 'Conv2d'], '?')).toEqual([]);
    expect(closestNames(['A', 'BC', 'Conv2d'], 'x')).toEqual(['A']);
    // 'qz' is two edits from 'BC': more than half of two characters.
    expect(closestNames(['BC'], 'qz')).toEqual([]);
    expect(closestNames(['Conv2d'], 'conv3d')).toEqual(['Conv2d']);
  });
});

interface Row {
  node_name: string;
  description: string;
  keywords?: string[];
}
const rows = (catalog as { definitions?: Row[] } & Row[]).definitions ?? (catalog as unknown as Row[]);

describe('tier ordering on the catalog', () => {
  const rank = (q: string) =>
    rankMatches(rows, (n) => n.node_name, (n) => [n.description], q, (n) => n.keywords ?? []);

  it('every result list is sorted by tier, and an exact name comes first', () => {
    const r = rng(9);
    for (let n = 0; n < 60; n++) {
      const pick = rows[Math.floor(r() * rows.length)].node_name;
      const q = pick.slice(0, 1 + Math.floor(r() * pick.length)).toLowerCase();
      const got = rank(q);
      for (let i = 1; i < got.length; i++) expect(got[i].tier).toBeGreaterThanOrEqual(got[i - 1].tier);
    }
    for (const n of rows.slice(0, 40)) {
      const got = rank(n.node_name);
      expect(got[0].tier).toBe(MatchTier.Exact);
    }
  });

  it('a typo never outranks a description match', () => {
    for (const q of ['dropot', 'convolutin', 'normalizaton', 'embeding']) {
      const got = rank(q);
      const firstFuzzy = got.findIndex((m) => m.tier === MatchTier.Fuzzy);
      if (firstFuzzy >= 0) expect(got.slice(firstFuzzy).every((m) => m.tier === MatchTier.Fuzzy)).toBe(true);
    }
  });

  it('ranks 300 definitions within a frame on long and spaced queries', () => {
    const many = Array.from({ length: 300 }, (_, i) => ({ ...rows[i % rows.length], node_name: `${rows[i % rows.length].node_name}${i}` }));
    for (const q of ['convolutionl', 'batch norm 2d', 'torch.nn.functional.relu', 'a'.repeat(60)]) {
      const t0 = performance.now();
      for (let k = 0; k < 5; k++) {
        rankMatches(many, (n) => n.node_name, (n) => [n.description], q, (n) => n.keywords ?? []);
      }
      // Loose: shared CI machines; a few ms each locally.
      expect((performance.now() - t0) / 5).toBeLessThan(100);
    }
  });
});
