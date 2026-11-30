/**
 * The KaTeX half of {@link MathText}.
 *
 * Deliberately a SEPARATE module: `MathText` reaches it through a dynamic
 * `import()`, and that import is the chunk boundary. Nothing here may be
 * imported statically from anywhere else, or KaTeX (about 260 kB) lands in
 * an eager chunk and the lazy loading is undone silently. vite.config.ts
 * fails the build if a static import ever reaches the katex package, and
 * lazyBoundaries.test.ts fails `pnpm test` if one names this module.
 *
 * The stylesheet travels with the chunk for the same reason. Vite appends it
 * to <head> AFTER index.css when the chunk loads, so the overrides are
 * imported after katex.min.css here: that is the order that lets them win
 * the cascade at equal specificity.
 */
import 'katex/dist/katex.min.css';
import './katexOverrides.css';
import { createElement, useMemo, type ReactNode } from 'react';
import katex from 'katex';

/**
 * KaTeX options for text nobody vetted: descriptions from plugins, project
 * mods and a run's step trace. `trust: false` keeps `\href`, `\url`,
 * `\includegraphics` and the `\html*` commands as inert error text, and is
 * spelled out so a change of default upstream cannot turn them on.
 * `maxExpand` bounds a macro bomb. `maxSize` (in em) is the default that was
 * open: `\rule{100000em}{100000em}` drew a solid box over the whole editor,
 * which a description could use to cover or imitate the UI.
 *
 * These are applied here, not through react-katex, because react-katex 3
 * accepts no settings at all: it calls `renderToString` with displayMode,
 * errorColor and throwOnError only, so a `settings` prop was silently lost.
 */
export const KATEX_SETTINGS = { trust: false, maxExpand: 1000, maxSize: 20 } as const;

interface MathProps {
  math: string;
  renderError: (error: Error) => ReactNode;
}

/**
 * Same markup as react-katex (`data-testid="react-katex"`, a span or a div),
 * with KATEX_SETTINGS. The HTML is KaTeX's own output, built with trust off;
 * a formula KaTeX refuses goes to `renderError` as a React node, never as
 * HTML (react-katex's fallback without `renderError` injected the message).
 */
function createMath(displayMode: boolean) {
  return function KatexMath({ math, renderError }: MathProps): ReactNode {
    const result = useMemo(() => {
      try {
        return {
          html: katex.renderToString(math, { ...KATEX_SETTINGS, displayMode, throwOnError: true }),
          error: null,
        };
      } catch (error) {
        // RangeError too: a formula nested a few thousand levels deep (from
        // a plugin's description, say) overflows KaTeX's recursive parser,
        // and that must not reach the app's crash screen (review 4).
        if (error instanceof katex.ParseError || error instanceof TypeError || error instanceof RangeError) {
          return { html: '', error: error as Error };
        }
        throw error;
      }
    }, [math]);
    if (result.error) return renderError(result.error);
    return createElement(displayMode ? 'div' : 'span', {
      'data-testid': 'react-katex',
      dangerouslySetInnerHTML: { __html: result.html },
    });
  };
}

export const InlineMath = createMath(false);
export const BlockMath = createMath(true);
