import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { stripLegacyKatexFonts } from './katexFonts';

/** katexWoff2Only's transform (review 4, Low): quoted urls too, and the guard. */
describe('stripLegacyKatexFonts', () => {
  const woff2 = 'src:url(f.woff2) format("woff2")';

  it('drops unquoted woff and ttf sources', () => {
    expect(stripLegacyKatexFonts(`${woff2},url(f.woff) format("woff"),url(f.ttf) format("truetype")}`))
      .toBe(`${woff2}}`);
  });

  it('drops quoted ones, single or double, with spaces', () => {
    const css = `src:url("f.woff2") format("woff2"),\n    url("f.woff") format("woff"),\n    url('f.ttf') format('truetype')}`;
    expect(stripLegacyKatexFonts(css)).toBe('src:url("f.woff2") format("woff2")}');
  });

  it('throws when a legacy url survives in a form it does not know', () => {
    expect(() => stripLegacyKatexFonts(`${woff2},url("f.woff") format(woff)}`)).toThrow(/survived/);
    expect(() => stripLegacyKatexFonts(`src:url("f.ttf")}`)).toThrow(/survived/);
  });

  it('leaves the installed KaTeX stylesheets with woff2 only', () => {
    for (const file of ['katex.css', 'katex.min.css']) {
      const css = readFileSync(join(__dirname, '..', 'node_modules/katex/dist', file), 'utf8');
      const out = stripLegacyKatexFonts(css);
      expect(out).not.toMatch(/\.(?:woff|ttf)\b/);
      expect((out.match(/\.woff2/g) ?? []).length).toBe((css.match(/\.woff2/g) ?? []).length);
    }
  });
});
