import { describe, it, expect, vi, beforeEach } from 'vitest';
import { useI18n } from '../i18n';
import {
  MatchTier,
  compareMatches,
  matchTier,
  nodeSearchTexts,
  presetSearchTexts,
  rankMatches,
  closestNames,
  editDistance,
  matchDetail,
  type TranslateNodeField,
} from './nodeSearch';
import catalog from '../test/fixtures/nodeSearchCatalog.json';
import type { PluginIndex } from './provider';
import type { NodeDefinition, PresetDefinition } from '../types';

function node(node_name: string, description = '', over: Partial<NodeDefinition> = {}): NodeDefinition {
  return { node_name, category: 'Utility', description, inputs: [], outputs: [], params: [], ...over };
}

// `pluginNameOf` reads nothing of a catalog row but its name.
const edu = { edu: { id: 'edu', name: 'EDU - hands-on teaching nodes' } } as unknown as PluginIndex;

/** What `tn` does in the English UI: every field answers its fallback. */
const english: TranslateNodeField = (_nodeName, _field, fallback) => fallback;

describe('matchTier', () => {
  it('ranks a name equal to the query as Exact, ignoring case and outer spaces', () => {
    expect(matchTier('Linear', [], 'linear')).toBe(MatchTier.Exact);
    expect(matchTier('Linear', [], 'LINEAR')).toBe(MatchTier.Exact);
    expect(matchTier('Linear', [], '  Linear ')).toBe(MatchTier.Exact);
  });

  it('ranks a name that starts with the query as Prefix', () => {
    expect(matchTier('LinearRegression', [], 'linear')).toBe(MatchTier.Prefix);
  });

  it('ranks a query that starts at a word inside the name as Word', () => {
    expect(matchTier('TrainTestSplit', [], 'split')).toBe(MatchTier.Word);
    expect(matchTier('TrainTestSplit', [], 'test')).toBe(MatchTier.Word);
    // The rest of the name counts from that word on, so a query may run on
    // across the next boundary.
    expect(matchTier('TrainTestSplit', [], 'testsplit')).toBe(MatchTier.Word);
    expect(matchTier('TrainTestSplit', [], 'tests')).toBe(MatchTier.Word);
  });

  it('finds words at separators, digit runs and the end of an acronym', () => {
    expect(matchTier('my_custom-node x', [], 'custom')).toBe(MatchTier.Word);
    expect(matchTier('my_custom-node x', [], 'node')).toBe(MatchTier.Word);
    expect(matchTier('my_custom-node x', [], 'x')).toBe(MatchTier.Word);
    expect(matchTier('Conv2dExplicit', [], 'explicit')).toBe(MatchTier.Word);
    expect(matchTier('Conv2dExplicit', [], '2d')).toBe(MatchTier.Word);
    expect(matchTier('LSTMCell', [], 'cell')).toBe(MatchTier.Word);
    expect(matchTier('HFTextGenerate', [], 'textgen')).toBe(MatchTier.Word);
  });

  it('ranks the query anywhere else in the name as Substring', () => {
    expect(matchTier('Bilinear', [], 'linear')).toBe(MatchTier.Substring);
    // Inside a word, not at its start.
    expect(matchTier('TrainTestSplit', [], 'plit')).toBe(MatchTier.Substring);
    expect(matchTier('LSTMCell', [], 'stm')).toBe(MatchTier.Substring);
  });

  it('ranks a query found only in the other texts as Text, ignoring case', () => {
    expect(matchTier('DQN', ['Q-network with a Linear head'], 'linear')).toBe(MatchTier.Text);
    // Absent and empty texts are skipped, not matched.
    expect(matchTier('DQN', [null, undefined, '', 'a linear head'], 'linear')).toBe(MatchTier.Text);
  });

  it('lets the name decide when the name and a text both match', () => {
    expect(matchTier('Linear', ['a linear layer'], 'linear')).toBe(MatchTier.Exact);
    expect(matchTier('Bilinear', ['a linear blend'], 'linear')).toBe(MatchTier.Substring);
  });

  it('answers null when nothing matches', () => {
    expect(matchTier('Conv2d', ['slides a kernel'], 'linear')).toBeNull();
    expect(matchTier('Conv2d', [null, undefined, ''], 'linear')).toBeNull();
  });

  it('answers null for an empty query, which is not a search', () => {
    // Callers list everything in their own order without asking; a caller that
    // forgot would show nothing rather than a silently re-sorted list.
    expect(matchTier('Conv2d', ['slides a kernel'], '')).toBeNull();
    expect(matchTier('Conv2d', ['slides a kernel'], '   ')).toBeNull();
  });

  describe('a qualified plugin name', () => {
    it('matches the part after the prefix as a name of its own', () => {
      expect(matchTier('edu:FilterRows', [], 'filterrows')).toBe(MatchTier.Exact);
      expect(matchTier('edu:FilterRows', [], 'filter')).toBe(MatchTier.Prefix);
      expect(matchTier('edu:FilterRows', [], 'rows')).toBe(MatchTier.Word);
    });

    it('still matches the full name', () => {
      expect(matchTier('edu:FilterRows', [], 'edu:filterrows')).toBe(MatchTier.Exact);
      expect(matchTier('edu:FilterRows', [], 'edu')).toBe(MatchTier.Prefix);
      expect(matchTier('edu:FilterRows', [], 'u:f')).toBe(MatchTier.Substring);
    });

    it('takes the part after the last colon', () => {
      expect(matchTier('pack:edu:FilterRows', [], 'filterrows')).toBe(MatchTier.Exact);
    });
  });
});

describe('compareMatches', () => {
  const key = (tier: MatchTier, name: string, index: number) => ({ tier, name, index });
  const keys = [
    key(MatchTier.Text, 'DQN', 0),
    key(MatchTier.Prefix, 'LinearRegression', 1),
    key(MatchTier.Prefix, 'LinearNet', 2),
    // Same tier and length as LinearNet: the earlier position goes first.
    key(MatchTier.Prefix, 'LinearMLP', 3),
    key(MatchTier.Exact, 'Linear', 4),
    key(MatchTier.Substring, 'Bilinear', 5),
    key(MatchTier.Word, 'SparseLinear', 6),
  ];
  const expected = [
    'Linear',
    'LinearNet',
    'LinearMLP',
    'LinearRegression',
    'SparseLinear',
    'Bilinear',
    'DQN',
  ];

  it('orders by tier, then the shorter name, then the original position', () => {
    expect([...keys].sort(compareMatches).map((k) => k.name)).toEqual(expected);
  });

  it('gives the same order whatever order the entries arrive in', () => {
    expect([...keys].reverse().sort(compareMatches).map((k) => k.name)).toEqual(expected);
  });
});

describe('rankMatches', () => {
  it('keeps the entries that match, best first, each with its tier and position', () => {
    // The UAT case: "linear" finds a dozen nodes through their descriptions,
    // and the node actually named Linear must not be the last of them.
    const names = ['DQN', 'Bilinear', 'TrainTestSplit', 'LinearRegression', 'Conv2d', 'Linear'];
    const descriptions: Record<string, string> = { DQN: 'a linear Q-value head' };
    const ranked = rankMatches(names, (name) => name, (name) => [descriptions[name]], 'linear');
    expect(ranked.map((m) => m.item)).toEqual(['Linear', 'LinearRegression', 'Bilinear', 'DQN']);
    expect(ranked.map((m) => m.tier)).toEqual([
      MatchTier.Exact,
      MatchTier.Prefix,
      MatchTier.Substring,
      MatchTier.Text,
    ]);
    expect(ranked.map((m) => m.index)).toEqual([5, 3, 1, 0]);
  });

  it('answers an empty list when nothing matches', () => {
    expect(rankMatches(['Conv2d'], (name) => name, () => [], 'linear')).toEqual([]);
  });
});

describe('nodeSearchTexts', () => {
  it('reads the summary, the details and the plugin display name', () => {
    const def = node('edu:FilterRows', 'drops rows a predicate rejects', {
      details: 'Wraps pandas.DataFrame.query.',
      provider: 'plugin:edu',
    });
    const texts = nodeSearchTexts(def, edu, english);
    expect(texts).toContain('drops rows a predicate rejects');
    expect(texts).toContain('Wraps pandas.DataFrame.query.');
    expect(texts).toContain('EDU - hands-on teaching nodes');
    expect(matchTier(def.node_name, texts, 'hands-on')).toBe(MatchTier.Text);
  });

  it('adds the translated summary and details, asking for an empty fallback', () => {
    const tn = vi.fn<TranslateNodeField>((nodeName, field, fallback) =>
      nodeName === 'Conv2d' ? `${field}: 在影像上滑動可學習的卷積核` : fallback,
    );
    const texts = nodeSearchTexts(node('Conv2d', 'slides a learned kernel'), {}, tn);
    expect(matchTier('Conv2d', texts, '卷積')).toBe(MatchTier.Text);
    // English still matches in the Chinese UI.
    expect(matchTier('Conv2d', texts, 'kernel')).toBe(MatchTier.Text);
    // An empty fallback, not the English text: an untranslated node would
    // otherwise carry its English summary twice.
    expect(tn).toHaveBeenCalledWith('Conv2d', 'description', '');
    expect(tn).toHaveBeenCalledWith('Conv2d', 'details', '');
  });

  it('finds nothing in a translation the English UI does not have', () => {
    const texts = nodeSearchTexts(node('Conv2d', 'slides a learned kernel'), {}, english);
    expect(matchTier('Conv2d', texts, '卷積')).toBeNull();
  });
});

describe('presetSearchTexts', () => {
  const tagged = (...tags: string[]) => ({
    preset_name: 'LeNet',
    category: 'CNN',
    description: 'a small convolutional classifier',
    tags,
  }) as PresetDefinition;

  beforeEach(() => {
    useI18n.setState({ locale: 'en' });
  });

  it('reads the description and every tag', () => {
    expect(presetSearchTexts(tagged('beginner', 'vision'))).toEqual([
      'a small convolutional classifier',
      'beginner',
      'vision',
    ]);
  });

  // #623: the badge shows a difficulty in the UI language, so a search for the
  // word on the badge has to find the preset.
  it('adds the word the badge shows for each difficulty tag, in the UI language', () => {
    useI18n.setState({ locale: 'zh-TW' });
    const texts = presetSearchTexts(tagged('rnn', 'intermediate'));
    expect(texts).toEqual(['a small convolutional classifier', 'rnn', 'intermediate', '中階']);
    expect(matchTier('LeNet', texts, '中階')).toBe(MatchTier.Text);
    // English still matches in the Chinese UI.
    expect(matchTier('LeNet', texts, 'intermediate')).toBe(MatchTier.Text);
    expect(matchTier('LeNet', presetSearchTexts(tagged('beginner')), '中階')).toBeNull();
  });

  // #684: the palette shows a shipped preset's description in the UI
  // language, so a search for words in it has to find the preset.
  it('reads the translated description of a shipped preset', () => {
    useI18n.setState({ locale: 'zh-TW' });
    const preset = {
      preset_name: 'Simple CNN Classifier',
      category: 'CNN',
      description: 'A basic CNN classifier',
      tags: [],
    } as unknown as PresetDefinition;
    const texts = presetSearchTexts(preset);
    expect(matchTier('Simple CNN Classifier', texts, '影像分類')).toBe(MatchTier.Text);
    expect(matchTier('Simple CNN Classifier', texts, 'basic cnn')).toBe(MatchTier.Text);
  });

  // Round 7: the palette heads a shipped preset with its Chinese name, so a
  // search for that name has to find it, and the English one still does.
  it('reads the Chinese display name of a shipped preset, and the English name still matches', () => {
    useI18n.setState({ locale: 'zh-TW' });
    const preset = {
      preset_name: 'Training Pipeline',
      category: 'Training',
      description: 'A full training flow',
      tags: [],
    } as unknown as PresetDefinition;
    const texts = presetSearchTexts(preset);
    expect(texts).toContain('訓練流程');
    expect(matchTier('Training Pipeline', texts, '訓練流程')).not.toBeNull();
    expect(matchTier('Training Pipeline', texts, 'training pipeline')).not.toBeNull();
  });

  it('adds no word for a tag that is not a difficulty, an inherited key included', () => {
    useI18n.setState({ locale: 'zh-TW' });
    expect(presetSearchTexts(tagged('vision', 'constructor'))).toEqual([
      'a small convolutional classifier',
      'vision',
      'constructor',
    ]);
  });
});

// The real built-in catalog (name, category, description, keywords), dumped
// from the backend's node definitions.
type CatalogRow = { node_name: string; description: string; keywords: string[] };
const rows = catalog as CatalogRow[];
const firstFor = (query: string) =>
  rankMatches(rows, (n) => n.node_name, (n) => [n.description], query, (n) => n.keywords)[0];

describe('ranking over the real catalog', () => {
  // query -> the node that must come first
  const table: [string, string][] = [
    // aliases: torch names, abbreviations, everyday names
    ['relu', 'Activation'],
    ['F.relu', 'Activation'],
    ['bn', 'BatchNorm1d'],
    ['xent', 'Loss'],
    ['adamw', 'Optimizer'],
    ['sgd', 'Optimizer'],
    ['cat', 'Concat'],
    ['torch.cat', 'Concat'],
    ['concatenate', 'Concat'],
    ['view', 'Reshape'],
    ['dense', 'Linear'],
    ['fc', 'Linear'],
    ['nn.Linear', 'Linear'],
    ['F.softmax', 'Softmax'],
    ['transpose', 'Permute'],
    ['lr', 'LRScheduler'],
    ['ce', 'Loss'],
    ['mse', 'Loss'],
    ['convolution', 'Conv1d'],
    // multi-word, separators and case ignored
    ['norm layer', 'GroupNorm'],
    ['fully connected', 'Linear'],
    ['conv 2d', 'Conv2d'],
    ['conv-2d', 'Conv2d'],
    ['Conv_2D', 'Conv2d'],
    ['batch norm 2d', 'BatchNorm2d'],
    // name subsequence
    ['bn2d', 'BatchNorm2d'],
    ['ttsplit', 'TrainTestSplit'],
    // typos
    ['convlution', 'Conv1d'],
    ['optimzer', 'Optimizer'],
    ['dropuot', 'Dropout'],
    // Chinese aliases
    ['卷積', 'Conv1d'],
    ['全連接層', 'Linear'],
    ['損失函數', 'Loss'],
    ['池化', 'MaxPool2d'],
    // the regressions the module header describes: the true name stays first
    ['linear', 'Linear'],
    ['split', 'Split'],
    ['lstm', 'LSTM'],
    ['embedding', 'Embedding'],
    ['attention', 'MultiHeadAttention'],
  ];
  it.each(table)('%s finds %s first', (query, expected) => {
    expect(firstFor(query)?.item.node_name).toBe(expected);
  });

  it('shows which alias a match came through, and none for a name match', () => {
    expect(firstFor('torch.cat')?.alias).toBe('torch.cat');
    expect(firstFor('xent')?.alias).toBe('xent');
    expect(firstFor('linear')?.alias).toBeUndefined();
  });

  it('does not find Adam from "adm": too short for a typo, and no word starts it', () => {
    expect(rankMatches(rows, (n) => n.node_name, (n) => [n.description], 'adm', (n) => n.keywords))
      .toEqual([]);
  });

  it('finds "resnet" nowhere inside RegressionMetrics: pieces must start words', () => {
    expect(matchTier('RegressionMetrics', [], 'resnet')).toBeNull();
  });
});

describe('alias tiers', () => {
  it('rank each alias tier just after the name tier of its kind', () => {
    expect(matchTier('Concat', [], 'cat', ['cat'])).toBe(MatchTier.AliasExact);
    expect(matchTier('Concat', [], 'conc', ['concatenate'])).toBe(MatchTier.Prefix);
    expect(matchTier('Concat', [], 'concate', ['concatenate'])).toBe(MatchTier.AliasPrefix);
    expect(MatchTier.Exact).toBeLessThan(MatchTier.AliasExact);
    expect(MatchTier.AliasExact).toBeLessThan(MatchTier.Prefix);
    expect(MatchTier.AliasSubstring).toBeLessThan(MatchTier.Text);
  });

  it('puts an exact alias before a name prefix and a description-only match', () => {
    const ranked = rankMatches(
      [node('Reshape', 'reshape a tensor'), node('ViewFinder', ''), node('Other', 'a view of data')],
      (n) => n.node_name,
      (n) => [n.description],
      'view',
      (n) => (n.node_name === 'Reshape' ? ['view'] : []),
    );
    expect(ranked.map((m) => m.item.node_name)).toEqual(['Reshape', 'ViewFinder', 'Other']);
    expect(ranked[0].alias).toBe('view');
  });

  it('matches a qualified alias with or without its prefix', () => {
    expect(matchDetail('Subtract', [], 'sub', ['torch.sub'])?.tier).toBe(MatchTier.AliasExact);
    expect(matchDetail('Subtract', [], 'torch.sub', ['sub'])?.tier).toBe(MatchTier.AliasExact);
    expect(matchDetail('Subtract', [], 'torch.sub', ['torch.sub'])?.tier).toBe(MatchTier.AliasExact);
  });
});

describe('multi-word queries', () => {
  it('needs every word to match, and ranks by the worst', () => {
    expect(matchTier('BatchNorm2d', [], 'batch 2d')).toBe(MatchTier.Word);
    expect(matchTier('BatchNorm2d', [], 'batch xyz')).toBeNull();
    expect(matchTier('BatchNorm2d', ['normalises each channel'], 'batch channel')).toBe(MatchTier.Text);
  });
});

describe('typo tier', () => {
  it('allows one edit at 4-7 characters and two from 8, on whole words only', () => {
    expect(matchTier('Dropout', [], 'dropot')).toBe(MatchTier.Fuzzy);
    expect(matchTier('Dropout', [], 'drpot')).toBeNull();
    expect(matchTier('Optimizer', [], 'optmzer')).toBeNull();
    expect(matchTier('Optimizer', [], 'optmizr')).toBeNull();
    expect(matchTier('Optimizer', [], 'optmizerr')).toBe(MatchTier.Fuzzy);
    expect(matchTier('Adam', [], 'adm')).toBeNull();
    // a transposition is one edit
    expect(editDistance('dropuot', 'dropout')).toBe(1);
  });

  it('never outranks a real match, a description one included', () => {
    const ranked = rankMatches(
      [node('Dropout', ''), node('Other', 'the dropot helper')],
      (n) => n.node_name,
      (n) => [n.description],
      'dropot',
    );
    expect(ranked.map((m) => m.item.node_name)).toEqual(['Other', 'Dropout']);
    expect(MatchTier.Fuzzy).toBeGreaterThan(MatchTier.Text);
  });

  it('stays fast: 500 definitions on a 12-character query', () => {
    const many = Array.from({ length: 500 }, (_, i) => ({
      ...rows[i % rows.length],
      node_name: `${rows[i % rows.length].node_name}${i}`,
    }));
    const runs = 20;
    const start = performance.now();
    for (let r = 0; r < runs; r++) {
      rankMatches(many, (n) => n.node_name, (n) => [n.description], 'convolutionl', (n) => n.keywords);
    }
    const perRun = (performance.now() - start) / runs;
    // Loose on purpose: CI machines are slow and shared; a few ms locally.
    expect(perRun).toBeLessThan(50);
  });
});

describe('Chinese queries', () => {
  beforeEach(() => useI18n.getState().setLocale?.('zh-TW'));

  it('match the translated category label', () => {
    const texts = nodeSearchTexts(node('Conv2d', '', { category: 'CNN' }), {}, english);
    const zh = nodeSearchTexts(node('Mean', '', { category: 'Tensor Operations' }), {}, english);
    // Only the non-English label is added: "CNN" may translate to itself.
    expect(texts.length + zh.length).toBeGreaterThanOrEqual(10);
    expect(zh.some((t) => !!t && /[\u4e00-\u9fff]/.test(t))).toBe(true);
  });
});

describe('closestNames', () => {
  const names = rows.map((n) => n.node_name);
  it('suggests the three closest names when nothing matches', () => {
    const query = 'maxpooool3d';
    expect(rankMatches(rows, (n) => n.node_name, (n) => [n.description], query, (n) => n.keywords))
      .toEqual([]);
    const got = closestNames(names, query);
    // At most three, closest first, and only names that are near.
    expect(got.length).toBeGreaterThan(0);
    expect(got.length).toBeLessThanOrEqual(3);
    expect(got[0]).toBe('MaxPool2d');
    expect(closestNames(['Aa', 'Ab', 'Ac', 'Ad'], 'ax')).toHaveLength(3);
  });
  it('suggests nothing for an empty query or a far one', () => {
    expect(closestNames(names, '  ')).toEqual([]);
    expect(closestNames(names, 'qqqqqqqqqqqqqqqq')).toEqual([]);
  });
});
