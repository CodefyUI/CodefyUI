import { describe, it, expect } from 'vitest';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { HARDCODED_ENGLISH_ALLOWLIST } from './hardcodedEnglish.allowlist';

/**
 * A static guard for the Chinese UI: a component that writes English prose
 * straight into JSX text or into a `title`, `aria-label`, `placeholder` or
 * `alt` literal shows that English to a zh-TW user. Text goes through `t()`
 * with a key in both locale files. Only runs of two or more ASCII words are
 * flagged, so a lone node name, unit or symbol passes.
 */
const COMPONENTS = join(dirname(fileURLToPath(import.meta.url)), '..', 'components');

function walk(dir: string): string[] {
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    if (statSync(full).isDirectory()) out.push(...walk(full));
    else if (/\.tsx$/.test(name) && !/\.(test|stories)\.tsx$/.test(name)) out.push(full);
  }
  return out;
}

const ATTR = /\b(?:title|aria-label|placeholder|alt)=(?:"([^"]*)"|'([^']*)'|\{\s*['"`]([^'"`$]*)['"`]\s*\})/g;
const JSX_TEXT = />([^<>{}=;()&|]*)<\/?[A-Za-z]/g;
const WORDS = /[A-Za-z]{2,}\s+[A-Za-z]{2,}/;

function stripComments(src: string): string {
  return src
    .replace(/\{\/\*[\s\S]*?\*\/\}/g, '')
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/^\s*\/\/.*$/gm, '');
}

export function findHardcodedEnglish(file: string, src: string): string[] {
  const code = stripComments(src);
  const hits: string[] = [];
  for (const m of code.matchAll(ATTR)) {
    const v = (m[1] ?? m[2] ?? m[3] ?? '').trim();
    if (WORDS.test(v)) hits.push(`${file}::${v}`);
  }
  for (const m of code.matchAll(JSX_TEXT)) {
    const v = m[1].trim();
    if (WORDS.test(v)) hits.push(`${file}::${v}`);
  }
  return hits;
}

describe('components render no hard-coded English prose', () => {
  it('flags the patterns it is meant to catch', () => {
    expect(findHardcodedEnglish('X.tsx', '<span>view in inspector</span>')).toEqual(['X.tsx::view in inspector']);
    expect(findHardcodedEnglish('X.tsx', '<b title="Zoom in">')).toEqual(['X.tsx::Zoom in']);
    expect(findHardcodedEnglish('X.tsx', "<i aria-label={'Close panel'} />")).toEqual(['X.tsx::Close panel']);
    expect(findHardcodedEnglish('X.tsx', "<span>{t('a.b')}</span><b title={t('x')}>Linear</b>")).toEqual([]);
    expect(findHardcodedEnglish('X.tsx', '{/* <span>old copy here</span> */}')).toEqual([]);
  });

  it('every component string a user reads goes through t()', () => {
    const allowed = new Set(HARDCODED_ENGLISH_ALLOWLIST);
    const hits: string[] = [];
    for (const full of walk(COMPONENTS)) {
      const rel = relative(COMPONENTS, full).split(sep).join('/');
      hits.push(...findHardcodedEnglish(rel, readFileSync(full, 'utf8')));
    }
    expect(hits.filter((h) => !allowed.has(h))).toEqual([]);
    // A stale allow-list entry hides nothing; drop it when the code changes.
    expect([...allowed].filter((a) => !hits.includes(a))).toEqual([]);
  });
});
