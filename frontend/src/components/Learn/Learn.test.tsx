import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { StrictMode } from 'react';
import type { LearningPath } from '../../api/rest';
import { useI18n } from '../../i18n';
import { useTabStore } from '../../store/tabStore';
import { useUIStore } from '../../store/uiStore';
import { TemplateGalleryModal } from '../TemplateGallery/TemplateGalleryModal';
import { WelcomeScreen } from '../Welcome/WelcomeScreen';
import { LearnBrowser } from './LearnBrowser';
import { LessonCard } from './LessonCard';
import { LessonSidebar } from './LessonSidebar';
import { LEARN_STORAGE_KEY, readProgress, useLearnStore } from './learnStore';

const openExampleInNewTab = vi.fn<(path: string) => Promise<boolean>>();
vi.mock('../../utils/openExample', () => ({
  openExampleInNewTab: (path: string) => openExampleInNewTab(path),
  insertExample: vi.fn(),
}));

const tx = (en: string, zh = `${en} (zh)`) => ({ en, 'zh-TW': zh });

function lesson(id: string, example: string) {
  return {
    id,
    example,
    title: tx(`Lesson ${id}`, `課程 ${id}`),
    objectives: [tx(`${id} objective one`), tx(`${id} objective two`)],
    try: [tx(`${id} try one`), tx(`${id} try two`)],
    check: [{ q: tx(`${id} question`), a: tx(`${id} answer`) }],
    requires: [] as string[],
  };
}

const PATHS: LearningPath[] = [
  {
    id: 'first',
    level: 'beginner',
    title: tx('First steps', '第一步'),
    summary: tx('Start here'),
    lessons: [lesson('a', 'Others/A'), lesson('b', 'Others/B'), { ...lesson('c', 'Others/C'), requires: ['download'] }],
  },
  {
    id: 'second',
    level: 'advanced',
    title: tx('Second path', '第二條路徑'),
    summary: tx('Later'),
    lessons: [lesson('d', 'Others/D'), lesson('e', 'Others/E')],
  },
];

function seed(patch: Partial<ReturnType<typeof useLearnStore.getState>> = {}) {
  useLearnStore.setState({
    paths: PATHS,
    loaded: true,
    loading: false,
    error: null,
    done: [],
    tried: {},
    lessonByTab: {},
    storageAvailable: true,
    selectedPathId: null,
    selectedLessonId: null,
    galleryView: 'examples',
    ...patch,
  });
}

beforeEach(() => {
  localStorage.clear();
  useI18n.setState({ locale: 'en' });
  openExampleInNewTab.mockReset();
  seed();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe('LearnBrowser', () => {
  it('lists every path with its progress', () => {
    seed({ done: ['a', 'b'] });
    render(<LearnBrowser />);
    const nav = screen.getByRole('navigation', { name: 'Learning paths' });
    const items = within(nav).getAllByRole('button');
    expect(items).toHaveLength(2);
    expect(items[0]).toHaveTextContent('First steps');
    expect(items[0]).toHaveTextContent('2 of 3');
    expect(items[0]).toHaveTextContent('Beginner');
    expect(items[1]).toHaveTextContent('0 of 2');
  });

  it('opens a path onto its lessons in order and previews the first one not done', () => {
    seed({ done: ['a'] });
    render(<LearnBrowser />);
    const list = screen.getByRole('region', { name: 'Lessons' });
    const lessons = within(list).getAllByRole('button');
    expect(lessons.map((b) => b.textContent)).toEqual([
      expect.stringContaining('Lesson a'),
      expect.stringContaining('Lesson b'),
      expect.stringContaining('Lesson c'),
    ]);
    expect(lessons[0]).toHaveTextContent('Done');
    // The first lesson not yet done is where a returning student resumes.
    const card = screen.getByTestId('lesson-card-preview');
    expect(within(card).getByRole('heading', { level: 3 })).toHaveTextContent('Lesson b');
    expect(card).toHaveTextContent('Lesson 2 of 3');

    fireEvent.click(screen.getByRole('button', { name: /Second path/ }));
    expect(within(screen.getByTestId('lesson-card-preview')).getByRole('heading', { level: 3 }))
      .toHaveTextContent('Lesson d');
  });

  it('marks a lesson that needs a download', () => {
    render(<LearnBrowser />);
    fireEvent.click(screen.getByRole('button', { name: /Lesson c/ }));
    expect(screen.getByTestId('lesson-card-preview')).toHaveTextContent('Downloads data on first run');
  });

  it('reads in Traditional Chinese', () => {
    useI18n.setState({ locale: 'zh-TW' });
    render(<LearnBrowser />);
    expect(screen.getByRole('button', { name: /第一步/ })).toHaveTextContent('0 / 3');
    expect(screen.getByTestId('lesson-card-preview')).toHaveTextContent('第 1 課，共 3 課');
  });

  it('fetches the paths when it has none, and says so when there are none', async () => {
    seed({ paths: [], loaded: false });
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response('[]', { status: 200, headers: { 'Content-Type': 'application/json' } }),
    );
    render(<LearnBrowser />);
    await waitFor(() => expect(screen.getByText('No learning paths are available.')).toBeInTheDocument());
    expect(fetchSpy).toHaveBeenCalledWith('/api/examples/learning-paths');
  });

  it('opens a lesson in a new tab, binds the tab and shows the Templates sidebar', async () => {
    useUIStore.setState({ templateGalleryOpen: true, sidebarTab: 'nodes', sidebarCollapsed: true });
    openExampleInNewTab.mockImplementation(async () => {
      useTabStore.setState({ activeTabId: 'tab-lesson' });
      return true;
    });
    render(<LearnBrowser />);
    fireEvent.click(screen.getByRole('button', { name: 'Open lesson in new tab' }));
    await waitFor(() => expect(useLearnStore.getState().lessonByTab['tab-lesson']).toBe('a'));
    expect(openExampleInNewTab).toHaveBeenCalledWith('Others/A');
    const ui = useUIStore.getState();
    expect(ui.templateGalleryOpen).toBe(false);
    expect(ui.sidebarTab).toBe('templates');
    expect(ui.sidebarCollapsed).toBe(false);
  });

  it('binds nothing when the example fails to load', async () => {
    openExampleInNewTab.mockResolvedValue(false);
    render(<LearnBrowser />);
    fireEvent.click(screen.getByRole('button', { name: 'Open lesson in new tab' }));
    await waitFor(() => expect(openExampleInNewTab).toHaveBeenCalled());
    expect(useLearnStore.getState().lessonByTab).toEqual({});
  });
});

describe('LessonCard', () => {
  const renderCard = (index = 0) =>
    render(<LessonCard path={PATHS[0]} lesson={PATHS[0].lessons[index]} index={index} variant="sidebar" onClose={() => {}} />);

  it('ticks try-this items and keeps them in localStorage', () => {
    renderCard();
    const box = screen.getByRole('checkbox', { name: 'a try two' });
    fireEvent.click(box);
    expect(box).toBeChecked();
    expect(JSON.parse(localStorage.getItem(LEARN_STORAGE_KEY)!).tried).toEqual({ a: [1] });
    fireEvent.click(box);
    expect(box).not.toBeChecked();
  });

  it('reveals a self-check answer on click', () => {
    renderCard();
    const reveal = screen.getByRole('button', { name: 'Show answer' });
    expect(screen.getByText('a answer')).not.toBeVisible();
    expect(reveal).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(reveal);
    expect(screen.getByText('a answer')).toBeVisible();
    expect(screen.getByRole('button', { name: 'Hide answer' })).toHaveAttribute('aria-expanded', 'true');
  });

  it('marks the lesson done, which the path progress counts', () => {
    renderCard();
    const mark = screen.getByRole('button', { name: 'Mark as done' });
    fireEvent.click(mark);
    expect(screen.getByRole('button', { name: 'Done' })).toHaveAttribute('aria-pressed', 'true');
    expect(useLearnStore.getState().done).toEqual(['a']);
    expect(JSON.parse(localStorage.getItem(LEARN_STORAGE_KEY)!).done).toEqual(['a']);
  });

  it('opens the next lesson, and says the path is complete on the last one', async () => {
    openExampleInNewTab.mockImplementation(async () => {
      useTabStore.setState({ activeTabId: 'tab-next' });
      return true;
    });
    const { unmount } = renderCard();
    fireEvent.click(screen.getByRole('button', { name: 'Next lesson' }));
    await waitFor(() => expect(useLearnStore.getState().lessonByTab['tab-next']).toBe('b'));
    expect(openExampleInNewTab).toHaveBeenCalledWith('Others/B');
    unmount();

    // The last lesson done but not the ones before it: not complete (review 4).
    seed({ done: ['c'] });
    const last = renderCard(2);
    expect(screen.queryByRole('button', { name: 'Next lesson' })).toBeNull();
    expect(screen.queryByText('Path complete')).toBeNull();
    last.unmount();

    seed({ done: ['a', 'b', 'c'] });
    renderCard(2);
    expect(screen.getByText('Path complete')).toBeInTheDocument();
  });
});

describe('storage unavailable', () => {
  it('keeps working in memory and tells the student', () => {
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('blocked', 'SecurityError');
    });
    render(<LessonCard path={PATHS[0]} lesson={PATHS[0].lessons[0]} index={0} variant="sidebar" />);
    fireEvent.click(screen.getByRole('button', { name: 'Mark as done' }));
    expect(useLearnStore.getState().done).toEqual(['a']);
    expect(screen.getByRole('button', { name: 'Done' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('checkbox', { name: 'a try one' }));
    expect(screen.getByRole('checkbox', { name: 'a try one' })).toBeChecked();
    expect(screen.getByText(/not saving progress/)).toBeInTheDocument();
  });

  it('reads an empty state when storage throws or holds garbage', () => {
    const get = vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new DOMException('blocked', 'SecurityError');
    });
    expect(readProgress()).toEqual({ state: { done: [], tried: {}, lessonByTab: {} }, available: false });
    get.mockReturnValue('{not json');
    expect(readProgress().state.done).toEqual([]);
    get.mockReturnValue(JSON.stringify({ done: 'x', tried: { a: [0, 'x', 2] }, lessonByTab: { t: 1 } }));
    expect(readProgress().state).toEqual({ done: [], tried: { a: [0, 2] }, lessonByTab: {} });
  });
});

describe('LessonSidebar', () => {
  it('shows the card only for a tab opened from a lesson, and hides it on close', () => {
    useTabStore.setState({ activeTabId: 'tab-1' });
    seed({ lessonByTab: { 'tab-1': 'd' } });
    render(<LessonSidebar />);
    expect(within(screen.getByTestId('lesson-card-sidebar')).getByRole('heading', { level: 3 }))
      .toHaveTextContent('Lesson d');
    fireEvent.click(screen.getByRole('button', { name: 'Hide the lesson card for this tab' }));
    expect(screen.queryByTestId('lesson-card-sidebar')).toBeNull();

    act(() => {
      useLearnStore.setState({ lessonByTab: { 'tab-2': 'a' } });
    });
    expect(screen.queryByTestId('lesson-card-sidebar')).toBeNull();
  });
});

describe('entries', () => {
  it('the gallery header toggles between the examples and the Learn view', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () =>
      new Response('[]', { status: 200, headers: { 'Content-Type': 'application/json' } }),
    );
    useUIStore.setState({ templateGalleryOpen: true });
    render(<TemplateGalleryModal />);
    const toggle = screen.getByRole('button', { name: 'Learn' });
    expect(toggle).toHaveAttribute('aria-pressed', 'false');
    expect(screen.getByRole('searchbox')).toBeInTheDocument();
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-pressed', 'true');
    expect(screen.queryByRole('searchbox')).toBeNull();
    expect(screen.getByRole('navigation', { name: 'Learning paths' })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole('button', { name: 'Open lesson in new tab' })).toBeInTheDocument());
  });

  it('the Welcome screen opens the gallery on the Learn view', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () =>
      new Response('[]', { status: 200, headers: { 'Content-Type': 'application/json' } }),
    );
    useUIStore.setState({ templateGalleryOpen: false });
    render(<WelcomeScreen />);
    fireEvent.click(screen.getByRole('button', { name: 'Learn step by step' }));
    expect(useUIStore.getState().templateGalleryOpen).toBe(true);
    expect(useLearnStore.getState().galleryView).toBe('learn');
    // "Browse all templates" goes back to the examples.
    fireEvent.click(screen.getByRole('button', { name: 'Browse all templates' }));
    expect(useLearnStore.getState().galleryView).toBe('examples');
    await act(async () => {});
  });

  it('the gallery goes back to the examples view when it closes', () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () =>
      new Response('[]', { status: 200, headers: { 'Content-Type': 'application/json' } }),
    );
    seed({ galleryView: 'learn' });
    useUIStore.setState({ templateGalleryOpen: true });
    render(<TemplateGalleryModal />);
    expect(screen.getByRole('button', { name: 'Learn' })).toHaveAttribute('aria-pressed', 'true');
    act(() => useUIStore.getState().closeTemplateGallery());
    expect(useLearnStore.getState().galleryView).toBe('examples');
  });

  it('opens on Learn under StrictMode, whose effect replay is not a close (review 4)', () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () =>
      new Response('[]', { status: 200, headers: { 'Content-Type': 'application/json' } }),
    );
    seed({ galleryView: 'learn' });
    useUIStore.setState({ templateGalleryOpen: true });
    render(
      <StrictMode>
        <TemplateGalleryModal />
      </StrictMode>,
    );
    expect(useLearnStore.getState().galleryView).toBe('learn');
    expect(screen.getByRole('button', { name: 'Learn' })).toHaveAttribute('aria-pressed', 'true');
    act(() => useUIStore.getState().closeTemplateGallery());
    expect(useLearnStore.getState().galleryView).toBe('examples');
  });
});
