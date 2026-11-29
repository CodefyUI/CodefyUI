/**
 * The KaTeX stylesheet transform behind vite.config.ts's katexWoff2Only, in
 * a module of its own so a test can run it without loading Vite.
 */

// Unquoted, 'single' or "double" quoted urls and format names (review 4: the
// first version knew only `url(x.woff) format("woff")`).
const LEGACY_FONT_SRC =
  /,\s*url\(\s*(['"]?)[^)'"]*\.(?:woff|ttf)\1\s*\)\s*format\(\s*(['"])(?:woff|truetype)\2\s*\)/g;
const LEGACY_FONT_URL = /\.(?:woff|ttf)['"]?\s*\)/;

/** The stylesheet without its woff and ttf sources; throws if one survives. */
export function stripLegacyKatexFonts(code: string): string {
  const out = code.replace(LEGACY_FONT_SRC, '');
  if (LEGACY_FONT_URL.test(out)) {
    throw new Error('katexWoff2Only: a woff/ttf url survived; KaTeX changed its CSS');
  }
  return out;
}
