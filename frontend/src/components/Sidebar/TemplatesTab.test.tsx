import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import { TemplatesTab } from './TemplatesTab';
import { useNodeDefStore } from '../../store/nodeDefStore';
import { _resetPluginStoreForTesting, usePluginStore } from '../../store/pluginStore';
import { useTabStore } from '../../store/tabStore';
import { useToastStore } from '../../store/toastStore';
import { useI18n } from '../../i18n';
import * as rest from '../../api/rest';
import type { ExampleSummary } from '../../api/rest';
import zhTWExamples from '../../i18n/exampleLocales/zh-TW';

// Only the two network calls are stubbed; `insertExample` runs for real so
// the "an example joins the canvas the same way the gallery inserts one"
// contract is exercised end to end rather than mocked away.
vi.mock('../../api/rest', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../api/rest')>();
  return { ...actual, listExamples: vi.fn(), listExampleTags: vi.fn(), loadExample: vi.fn() };
});

const mockedRest = vi.mocked(rest);

const activeTab = () => useTabStore.getState().getActiveTab();

/** A serialized example node, in the shape `/api/examples/load` returns. */
function rawNode(id: string) {
  return { id, type: 'Dropout', position: { x: 0, y: 0 }, data: { params: {} } };
}

/** A single empty tab named "Tab 1", so insertion assertions start from zero. */
function freshTab() {
  useTabStore.setState({ tabs: [], activeTabId: null as unknown as string });
  useTabStore.getState().addTab('Tab 1');
}

function ex(overrides: Partial<ExampleSummary> = {}): ExampleSummary {
  return {
    name: 'Example',
    description: 'short desc',
    category: 'Usage_Example',
    path: 'Usage_Example/Foo',
    node_count: 3,
    edge_count: 2,
    source: 'builtin',
    ...overrides,
  };
}

beforeEach(() => {
  useI18n.setState({ locale: 'en' });
  useNodeDefStore.setState({ definitions: [], presets: [] });
  _resetPluginStoreForTesting();
  useToastStore.setState({ toasts: [] });
  mockedRest.listExamples.mockReset();
  mockedRest.listExampleTags.mockReset();
  mockedRest.listExampleTags.mockRejectedValue(new Error('404'));
  mockedRest.loadExample.mockReset();
  mockedRest.listExamples.mockResolvedValue([]);
});

afterEach(() => {
  vi.restoreAllMocks();
});

/** The accordion headers, in order. */
function sectionNames(): (string | null)[] {
  return [...document.querySelectorAll('[class*="categoryName"]')].map((el) => el.textContent);
}

describe('TemplatesTab', () => {
  it('shows the loading state, then the header, search box and browse button', async () => {
    render(<TemplatesTab />);
    expect(screen.getByText('Loading examples...')).toBeTruthy();
    await waitFor(() => expect(screen.queryByText('Loading examples...')).toBeNull());
    expect(screen.getByText('Templates')).toBeTruthy();
    expect(screen.getByPlaceholderText('Search examples...')).toBeTruthy();
    // The footer is the Browse button alone now: the drag instruction it used
    // to sit under is on the Nodes tab, once, for the whole sidebar. The noun
    // stays because `gallery.browse` is also the empty-canvas overlay's
    // button, and there nothing else says what is being browsed.
    expect(screen.getByRole('button', { name: 'Browse all templates' })).toBeTruthy();
  });

  it('lists examples under their gallery section, with the node count', async () => {
    mockedRest.listExamples.mockResolvedValue([
      ex({ name: 'ResNet', category: 'Model_Architecture', path: 'm/1', section: 'architectures' }),
      ex({
        name: 'Train CNN',
        category: 'Usage_Example',
        path: 'u/1',
        node_count: 7,
        section: 'quickstart',
      }),
    ]);
    render(<TemplatesTab />);
    await screen.findByText('Train CNN');
    // The same sections the overlay and the gallery modal render, in the same
    // order — the tab used to sort by category and disagree with both.
    expect(sectionNames()).toEqual(['Quick start', 'Architectures']);
    expect(screen.getByText('7 nodes')).toBeTruthy();
  });

  it('heads a family or a pack with its own name, under the section accent', async () => {
    // "Model Architectures - CNN" does not fit the row: the name column is
    // about 150px wide, and the pair ellipsises away the half that tells one
    // family from the next.
    usePluginStore.setState({ byId: { c2: { id: 'c2', name: 'Chapter 2' } } as never });
    mockedRest.listExamples.mockResolvedValue([
      ex({ name: 'ResNet', category: 'Model_Architecture', path: 'm/1', section: 'architectures', family: 'CNN' }),
      ex({ name: 'LSTM', category: 'Model_Architecture', path: 'm/2', section: 'architectures', family: 'RNN' }),
      ex({ name: 'Lesson', category: 'Classical', path: 'plugin:c2/1', source: 'plugin:c2' }),
    ]);
    render(<TemplatesTab />);
    await screen.findByText('ResNet');
    expect(sectionNames()).toEqual(['CNN', 'RNN', 'Chapter 2']);

    // Both families carry the architectures accent, so the run still reads as
    // one section without repeating its name three times.
    const accents = [...document.querySelectorAll('[class*="categoryButton"]')].map(
      (el) => (el as HTMLElement).style.borderBottom,
    );
    // #2397f3 — the architectures accent, normalized by jsdom.
    expect(accents[0]).toContain('rgb(35, 151, 243)');
    expect(accents[1]).toBe(accents[0]);
    expect(accents[2]).not.toBe(accents[0]);
  });

  it('shows the empty state when the backend has no examples', async () => {
    render(<TemplatesTab />);
    await screen.findByText('No examples available');
  });

  it('filters by name, description, and category', async () => {
    mockedRest.listExamples.mockResolvedValue([
      ex({ name: 'Train CNN', description: 'mnist digits', category: 'Usage_Example', path: 'u/1' }),
      ex({ name: 'Sampler', description: 'toy denoiser', category: 'Diffusion', path: 'd/1' }),
    ]);
    render(<TemplatesTab />);
    await screen.findByText('Train CNN');
    const input = screen.getByPlaceholderText('Search examples...');

    fireEvent.change(input, { target: { value: 'train' } });
    expect(screen.getByText('Train CNN')).toBeTruthy();
    expect(screen.queryByText('Sampler')).toBeNull();

    fireEvent.change(input, { target: { value: 'denoiser' } });
    expect(screen.getByText('Sampler')).toBeTruthy();

    fireEvent.change(input, { target: { value: 'diffusion' } });
    expect(screen.getByText('Sampler')).toBeTruthy();
    expect(screen.queryByText('Train CNN')).toBeNull();

    fireEvent.change(input, { target: { value: 'zzzz' } });
    expect(screen.getByText('No matching examples')).toBeTruthy();
  });

  it('shows the error state and retries on click', async () => {
    mockedRest.listExamples.mockRejectedValueOnce(new Error('server down'));
    render(<TemplatesTab />);
    await screen.findByText('Failed to load examples: server down');

    mockedRest.listExamples.mockResolvedValue([ex({ name: 'Back online' })]);
    fireEvent.click(screen.getByText('Retry'));
    await screen.findByText('Back online');
  });

  it('re-fetches from the refresh button', async () => {
    render(<TemplatesTab />);
    await screen.findByText('No examples available');
    mockedRest.listExamples.mockResolvedValue([ex({ name: 'Newly installed' })]);
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
    await screen.findByText('Newly installed');
  });

  // -- #348: an example JOINS the canvas; it never replaces it --

  it('clicking an example inserts it into the canvas instead of replacing it', async () => {
    freshTab();
    useTabStore.getState().setNodes([
      { id: 'mine', type: 'baseNode', position: { x: 0, y: 0 }, data: { label: 'MINE', type: 'K', params: {} } },
    ] as never);
    mockedRest.listExamples.mockResolvedValue([
      ex({ name: 'Loadable', path: 'Usage_Example/Loadable' }),
    ]);
    mockedRest.loadExample.mockResolvedValue({
      name: '  My Model  ',
      nodes: [rawNode('a'), rawNode('b')],
      edges: [],
    });

    render(<TemplatesTab />);
    fireEvent.click(await screen.findByText('Loadable'));

    await waitFor(() => expect(activeTab().nodes).toHaveLength(3));
    expect(mockedRest.loadExample).toHaveBeenCalledWith('Usage_Example/Loadable');
    // The user's own node is still there, still under its own id.
    expect(activeTab().nodes.find((n) => n.id === 'mine')!.data.label).toBe('MINE');
    // ...and the example's name did NOT take over the tab, because the tab
    // still holds the user's graph.
    expect(activeTab().name).toBe('Tab 1');
  });

  it('a click is one undo step away from the canvas that was there', async () => {
    freshTab();
    useTabStore.getState().setNodes([
      { id: 'mine', type: 'baseNode', position: { x: 0, y: 0 }, data: { label: 'MINE', type: 'K', params: {} } },
    ] as never);
    mockedRest.listExamples.mockResolvedValue([ex({ name: 'Loadable' })]);
    mockedRest.loadExample.mockResolvedValue({
      nodes: [rawNode('a'), rawNode('b')],
      edges: [{ id: 'e1', source: 'a', target: 'b', sourceHandle: 'tensor', targetHandle: 'tensor' }],
    });

    render(<TemplatesTab />);
    fireEvent.click(await screen.findByText('Loadable'));
    await waitFor(() => expect(activeTab().nodes).toHaveLength(3));

    useTabStore.getState().undo();
    expect(activeTab().nodes.map((n) => n.id)).toEqual(['mine']);
    expect(activeTab().edges).toHaveLength(0);
  });

  it('inserts from the keyboard, so the drag is an enhancement and not the way in', async () => {
    freshTab();
    mockedRest.listExamples.mockResolvedValue([ex({ name: 'Reachable' })]);
    mockedRest.loadExample.mockResolvedValue({ nodes: [rawNode('a')], edges: [] });

    render(<TemplatesTab />);
    const item = (await screen.findByRole('button', { name: /Reachable/ }));
    fireEvent.keyDown(item, { key: 'Enter' });

    await waitFor(() => expect(activeTab().nodes).toHaveLength(1));
  });

  it('makes every example draggable, carrying its path', async () => {
    mockedRest.listExamples.mockResolvedValue([
      ex({ name: 'Draggable', path: 'Usage_Example/Drag' }),
    ]);
    render(<TemplatesTab />);
    const item = (await screen.findByText('Draggable')).closest('[draggable]') as HTMLElement;
    expect(item).toBeTruthy();

    const setData = vi.fn();
    const dt: any = { setData, effectAllowed: '' };
    fireEvent.dragStart(item, { dataTransfer: dt });

    expect(setData).toHaveBeenCalledWith(
      'application/codefyui-example',
      'Usage_Example/Drag',
    );
    expect(dt.effectAllowed).toBe('move');
  });

  it('surfaces a load failure as a toast and leaves the graph alone', async () => {
    freshTab();
    useTabStore.getState().setNodes([
      { id: 'mine', type: 'baseNode', position: { x: 0, y: 0 }, data: { label: 'MINE', type: 'K', params: {} } },
    ] as never);
    mockedRest.listExamples.mockResolvedValue([ex({ name: 'Broken' })]);
    mockedRest.loadExample.mockRejectedValue(new Error('nope'));
    const addToast = vi.fn();
    useToastStore.setState({ addToast });

    render(<TemplatesTab />);
    fireEvent.click(await screen.findByText('Broken'));

    await waitFor(() =>
      expect(addToast).toHaveBeenCalledWith('Failed to load example', 'error'),
    );
    expect(activeTab().nodes.map((n) => n.id)).toEqual(['mine']);
  });

  it('offers a jump index across the sections', async () => {
    mockedRest.listExamples.mockResolvedValue([
      ex({ name: 'A', category: 'Usage_Example', path: 'u/1', section: 'quickstart' }),
      ex({ name: 'B', category: 'Diffusion', path: 'd/1', section: 'concepts' }),
    ]);
    render(<TemplatesTab />);
    await screen.findByText('A');
    const index = screen.getByRole('navigation', { name: 'Jump to category' });
    expect(within(index).getByRole('button', { name: 'Quick start' })).toBeTruthy();
    expect(within(index).getByRole('button', { name: 'Concepts' })).toBeTruthy();
  });

  it('lists papers and courses after the practical main tags, in the server order', async () => {
    mockedRest.listExamples.mockResolvedValue([
      ex({ name: 'Lesson', path: 'plugin:c3/1', source: 'plugin:c3', main_tag: 'courses' }),
      ex({ name: 'Dropout', path: 'p/1', main_tag: 'papers' }),
      ex({ name: 'Confusion', path: 'e/1', main_tag: 'evaluation' }),
      ex({ name: 'Train', path: 't/1', main_tag: 'training' }),
    ]);
    render(<TemplatesTab />);
    await screen.findByText('Dropout');
    // Courses is sub-grouped by pack; with no catalog the id names it.
    expect(sectionNames()).toEqual(['Training', 'Evaluation', 'Papers', 'c3']);
  });

  it('follows the main-tag order from the tags route when the server sends one', async () => {
    mockedRest.listExamples.mockResolvedValue([
      ex({ name: 'Dropout', path: 'p/1', main_tag: 'papers' }),
      ex({ name: 'Train', path: 't/1', main_tag: 'training' }),
    ]);
    mockedRest.listExampleTags.mockResolvedValue({
      main_tags: [
        { id: 'papers', order: 1, count: 1 },
        { id: 'training', order: 2, count: 1 },
      ],
      tags: [],
    });
    render(<TemplatesTab />);
    await screen.findByText('Dropout');
    await waitFor(() => expect(sectionNames()).toEqual(['Papers', 'Training']));
  });

  it('matches a search against the tags and their translations', async () => {
    useI18n.setState({ locale: 'zh-TW' });
    mockedRest.listExamples.mockResolvedValue([
      ex({ name: 'Iris', path: 'd/1', main_tag: 'data', tags: ['data', 'tabular'] }),
      ex({ name: 'CNN', path: 't/1', main_tag: 'training', tags: ['training', 'vision'] }),
    ]);
    render(<TemplatesTab />);
    await screen.findByText('Iris');
    const input = screen.getByRole('textbox');
    fireEvent.change(input, { target: { value: '表格' } });
    expect(screen.getByText('Iris')).toBeTruthy();
    expect(screen.queryByText('CNN')).toBeNull();
    fireEvent.change(input, { target: { value: 'vision' } });
    expect(screen.getByText('CNN')).toBeTruthy();
    expect(screen.queryByText('Iris')).toBeNull();
  });

  it('gives an example that declares no section the Other accent colour', async () => {
    mockedRest.listExamples.mockResolvedValue([
      ex({ name: 'Misc Demo', category: 'Something_Else', path: 'x/misc' }),
    ]);
    render(<TemplatesTab />);
    const header = (await screen.findByText('Other')).closest('button')!;
    // #FF9800 — EXAMPLE_CATEGORY_FALLBACK, normalized by jsdom.
    expect(header.style.borderBottom).toContain('rgb(255, 152, 0)');
  });

  it('renders an example with no description without an empty description line', async () => {
    mockedRest.listExamples.mockResolvedValue([ex({ name: 'Terse', description: '' })]);
    const { container } = render(<TemplatesTab />);
    await screen.findByText('Terse');
    expect(container.querySelectorAll('[class*="exampleDesc"]')).toHaveLength(0);
  });

  // Round 7: the Chinese UI headed every row with the English name.
  it('heads a row with the Chinese title in zh-TW, the English name beneath, and finds it by either', async () => {
    const path = 'Usage_Example/CNN-MNIST/TrainCNN-MNIST';
    mockedRest.listExamples.mockResolvedValue([
      ex({ name: 'Train CNN on MNIST', path }),
      ex({ name: 'Other', path: 'Usage_Example/Foo' }),
    ]);
    useI18n.setState({ locale: 'zh-TW' });
    const { unmount } = render(<TemplatesTab />);
    await screen.findByText(zhTWExamples[path].title!);
    expect(screen.getByText('Train CNN on MNIST')).toBeTruthy();

    const input = screen.getByPlaceholderText('搜尋範例...');
    fireEvent.change(input, { target: { value: zhTWExamples[path].title! } });
    await waitFor(() => expect(screen.queryByText('Other')).toBeNull());
    expect(screen.getByText(zhTWExamples[path].title!)).toBeTruthy();
    fireEvent.change(input, { target: { value: 'train cnn' } });
    await waitFor(() => expect(screen.queryByText('Other')).toBeNull());
    expect(screen.getByText(zhTWExamples[path].title!)).toBeTruthy();
    unmount();
    useI18n.setState({ locale: 'en' });
  });

  it('keeps the English name alone in the en locale', async () => {
    const path = 'Usage_Example/CNN-MNIST/TrainCNN-MNIST';
    mockedRest.listExamples.mockResolvedValue([ex({ name: 'Train CNN on MNIST', path })]);
    render(<TemplatesTab />);
    await screen.findByText('Train CNN on MNIST');
    expect(screen.queryByText(zhTWExamples[path].title!)).toBeNull();
  });
});
