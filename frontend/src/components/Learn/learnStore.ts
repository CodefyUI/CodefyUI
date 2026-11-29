import { create } from 'zustand';
import {
  listLearningPaths,
  type LearnText,
  type LearningPath,
  type Lesson,
} from '../../api/rest';
import type { Locale } from '../../i18n';

/**
 * Learning Paths state: the curriculum fetched from the server, the student's
 * progress, and which open tab is showing which lesson.
 *
 * Progress lives in this browser's `localStorage` only. Every read and write
 * is wrapped: in a private window, with storage blocked or full, the paths
 * still work and progress simply lasts until the page reloads
 * (`storageAvailable` says which, so the UI can tell the student).
 */

export const LEARN_STORAGE_KEY = 'codefyui.learn.v1';

interface Persisted {
  /** Lesson ids marked as done. */
  done: string[];
  /** Per lesson id, the indices of the ticked "try this" items. */
  tried: Record<string, number[]>;
  /** Per tab id, the lesson id that tab was opened for. */
  lessonByTab: Record<string, string>;
}

const EMPTY: Persisted = { done: [], tried: {}, lessonByTab: {} };

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((v) => typeof v === 'string');
}

/** What storage holds, or the empty state; never throws. */
export function readProgress(): { state: Persisted; available: boolean } {
  try {
    const raw = window.localStorage.getItem(LEARN_STORAGE_KEY);
    if (!raw) return { state: { ...EMPTY }, available: true };
    const parsed = JSON.parse(raw) as Partial<Persisted> | null;
    const tried: Record<string, number[]> = {};
    if (parsed && typeof parsed.tried === 'object' && parsed.tried !== null) {
      for (const [id, list] of Object.entries(parsed.tried)) {
        if (Array.isArray(list)) tried[id] = list.filter((n) => Number.isInteger(n));
      }
    }
    const lessonByTab: Record<string, string> = {};
    if (parsed && typeof parsed.lessonByTab === 'object' && parsed.lessonByTab !== null) {
      for (const [tab, id] of Object.entries(parsed.lessonByTab)) {
        if (typeof id === 'string') lessonByTab[tab] = id;
      }
    }
    return {
      state: { done: isStringArray(parsed?.done) ? parsed.done : [], tried, lessonByTab },
      available: true,
    };
  } catch (err) {
    // A SecurityError (storage blocked) and a corrupt value both land here.
    // Corrupt JSON is still "available": the next write repairs it.
    return { state: { ...EMPTY }, available: !(err instanceof DOMException) };
  }
}

function writeProgress(state: Persisted): boolean {
  try {
    window.localStorage.setItem(LEARN_STORAGE_KEY, JSON.stringify(state));
    return true;
  } catch {
    return false;
  }
}

/** A curriculum string in *locale*, English when that language is missing. */
export function lt(text: LearnText | undefined, locale: Locale): string {
  if (!text) return '';
  return text[locale] || text.en;
}

export interface LessonRef {
  path: LearningPath;
  lesson: Lesson;
  index: number;
}

export function findLesson(paths: LearningPath[], lessonId: string | null | undefined): LessonRef | null {
  if (!lessonId) return null;
  for (const path of paths) {
    const index = path.lessons.findIndex((l) => l.id === lessonId);
    if (index >= 0) return { path, lesson: path.lessons[index], index };
  }
  return null;
}

export type GalleryView = 'examples' | 'learn';

interface LearnState extends Persisted {
  paths: LearningPath[];
  loading: boolean;
  loaded: boolean;
  error: string | null;
  storageAvailable: boolean;
  /** Which body the Template Gallery shows; the Welcome screen's Learn opens it on `learn`. */
  galleryView: GalleryView;
  /** The path selected in the Learn view. */
  selectedPathId: string | null;
  /** The lesson previewed in the Learn view. */
  selectedLessonId: string | null;

  load: (force?: boolean) => Promise<void>;
  setGalleryView: (view: GalleryView) => void;
  selectPath: (id: string | null) => void;
  selectLesson: (id: string | null) => void;
  setDone: (lessonId: string, done: boolean) => void;
  toggleTried: (lessonId: string, index: number) => void;
  bindTab: (tabId: string, lessonId: string) => void;
  unbindTab: (tabId: string) => void;
}

const initial = readProgress();

export const useLearnStore = create<LearnState>((set, get) => {
  const persist = (patch: Partial<Persisted>) => {
    const next: Persisted = {
      done: patch.done ?? get().done,
      tried: patch.tried ?? get().tried,
      lessonByTab: patch.lessonByTab ?? get().lessonByTab,
    };
    const ok = writeProgress(next);
    set({ ...next, storageAvailable: ok });
  };

  return {
    ...initial.state,
    paths: [],
    loading: false,
    loaded: false,
    error: null,
    storageAvailable: initial.available,
    galleryView: 'examples',
    selectedPathId: null,
    selectedLessonId: null,

    load: async (force = false) => {
      const { loading, loaded } = get();
      if (loading || (loaded && !force)) return;
      set({ loading: true, error: null });
      try {
        const paths = await listLearningPaths();
        set({ paths: Array.isArray(paths) ? paths : [], loading: false, loaded: true });
      } catch (err) {
        set({ loading: false, error: err instanceof Error ? err.message : String(err) });
      }
    },

    setGalleryView: (galleryView) => set({ galleryView }),
    selectPath: (selectedPathId) => set({ selectedPathId, selectedLessonId: null }),
    selectLesson: (selectedLessonId) => set({ selectedLessonId }),

    setDone: (lessonId, done) => {
      const current = get().done.filter((id) => id !== lessonId);
      persist({ done: done ? [...current, lessonId] : current });
    },

    toggleTried: (lessonId, index) => {
      const list = get().tried[lessonId] ?? [];
      const next = list.includes(index) ? list.filter((i) => i !== index) : [...list, index];
      persist({ tried: { ...get().tried, [lessonId]: next } });
    },

    bindTab: (tabId, lessonId) => persist({ lessonByTab: { ...get().lessonByTab, [tabId]: lessonId } }),
    unbindTab: (tabId) => {
      const { [tabId]: _gone, ...rest } = get().lessonByTab;
      void _gone;
      persist({ lessonByTab: rest });
    },
  };
});

/** How many of *path*'s lessons are in *done*. */
export function pathProgress(path: LearningPath, done: string[]): number {
  return path.lessons.filter((l) => done.includes(l.id)).length;
}
