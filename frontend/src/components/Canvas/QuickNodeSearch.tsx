import { useState, useEffect, useRef, useCallback } from 'react';
import { useNodeDefStore } from '../../store/nodeDefStore';
import { selectPluginsById, usePluginStore } from '../../store/pluginStore';
import { useTabStore } from '../../store/tabStore';
import { useI18n } from '../../i18n';
import { CATEGORY_COLORS } from '../../styles/theme';
import { closestNames, nodeSearchTexts, presetSearchTexts, rankMatches } from '../../utils/nodeSearch';
import { isCompletePreset } from '../../utils/presetOwnership';
import { nodeCategoryLabel } from '../../utils/categoryLabels';
import type { NodeDefinition, PresetDefinition } from '../../types';
import { MathText } from '../shared/MathText';
import styles from './QuickNodeSearch.module.css';

interface QuickNodeSearchProps {
  screenPos: { x: number; y: number };
  flowPos: { x: number; y: number };
  onClose: () => void;
}

type SearchResult =
  /** `alias`: the search alias the node matched through, shown muted. */
  | { kind: 'node'; def: NodeDefinition; alias?: string }
  | { kind: 'preset'; preset: PresetDefinition };

export function QuickNodeSearch({ screenPos, flowPos, onClose }: QuickNodeSearchProps) {
  const [query, setQuery] = useState('');
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);

  const definitions = useNodeDefStore((s) => s.definitions);
  const presets = useNodeDefStore((s) => s.presets);
  const pluginsById = usePluginStore(selectPluginsById);
  const addNode = useTabStore((s) => s.addNode);
  const addPresetNode = useTabStore((s) => s.addPresetNode);
  const { t, tn, tp, tpName } = useI18n();

  // Filter and rank results
  const results: SearchResult[] = (() => {
    const q = query.toLowerCase().trim();
    const items: SearchResult[] = [];

    for (const def of definitions) items.push({ kind: 'node', def });
    for (const preset of presets) {
      // Only complete presets, as in the palette: their fields are read below.
      if (isCompletePreset(preset)) items.push({ kind: 'preset', preset });
    }

    if (q) {
      // The palette's fields and ranking (nodeSearch.ts), applied BEFORE the
      // cap: cutting first let a query that a few dozen descriptions answer
      // drop the node named exactly that. Nodes stand before presets in
      // `items`, so a node wins a tie, as it did when the list was unranked.
      return rankMatches(
        items,
        (r) => (r.kind === 'node' ? r.def.node_name : r.preset.preset_name),
        (r) =>
          r.kind === 'node'
            ? nodeSearchTexts(r.def, pluginsById, tn)
            : presetSearchTexts(r.preset),
        q,
        (r) => (r.kind === 'node' ? r.def.keywords : undefined),
      )
        .slice(0, 20)
        .map((match) =>
          match.alias && match.item.kind === 'node'
            ? { ...match.item, alias: match.alias }
            : match.item,
        );
    }

    // Empty box: Start first, then the catalog. A query is ranked instead,
    // where "start" and "st" reach Start as an exact and a prefix match.
    items.sort((a, b) => {
      const aIsStart = a.kind === 'node' && a.def.node_name === 'Start';
      const bIsStart = b.kind === 'node' && b.def.node_name === 'Start';
      if (aIsStart && !bIsStart) return -1;
      if (!aIsStart && bIsStart) return 1;
      return 0;
    });

    return items.slice(0, 20);
  })();

  // Nothing matched: the closest node names, to fill the query when clicked.
  const suggestions =
    query.trim() && results.length === 0
      ? closestNames(definitions.map((d) => d.node_name), query)
      : [];

  // Auto-focus input
  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  // Reset selected index when query changes
  useEffect(() => {
    setSelectedIndex(0);
  }, [query]);

  // Scroll selected item into view
  useEffect(() => {
    const list = listRef.current;
    // listRef is always attached to the results container, which renders unconditionally
    /* v8 ignore next -- @preserve */
    if (!list) return;
    const item = list.children[selectedIndex] as HTMLElement | undefined;
    item?.scrollIntoView({ block: 'nearest' });
  }, [selectedIndex]);

  const handleSelect = useCallback(
    (result: SearchResult) => {
      if (result.kind === 'node') {
        addNode(result.def, flowPos);
      } else {
        addPresetNode(result.preset, flowPos);
      }
      // Defer close so store update completes before component unmounts
      queueMicrotask(onClose);
    },
    [addNode, addPresetNode, flowPos, onClose],
  );

  // Navigation only. Escape is deliberately NOT here -- see the dismissal
  // effect below for why it has to survive the input losing focus.
  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        setSelectedIndex((i) => Math.min(i + 1, results.length - 1));
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        setSelectedIndex((i) => Math.max(i - 1, 0));
      } else if (e.key === 'Enter') {
        e.preventDefault();
        if (results[selectedIndex]) {
          handleSelect(results[selectedIndex]);
        }
      }
    },
    [results, selectedIndex, handleSelect],
  );

  // Dismissal: outside click or Escape, the same pair the toolbar's own menus
  // give. Both listeners sit on the document, and each is there for a reason
  // the obvious placement got wrong.
  //
  // The pointer listener runs in the CAPTURE phase because the surface this
  // palette floats over is React Flow's pane, and d3-zoom's mousedown handler
  // calls `nopropagation(event)` -- `stopImmediatePropagation` -- so it can
  // own panning (d3-zoom/src/zoom.js). A bubble-phase document listener
  // therefore never sees a click on the canvas: the palette closed for a click
  // on the toolbar or the sidebar, but not for a click on the canvas, which is
  // the first place someone dismissing it will click. Capture runs before the
  // pane's own handler, so stopping propagation there cannot hide the event.
  //
  // Escape is on the document because it used to be the input's own onKeyDown.
  // Clicking the canvas blurs the input, so after one such click the palette
  // had no dismissal left at all -- neither the click (swallowed above) nor
  // the key (no longer routed to the input) could close it.
  const panelRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const onPointerDown = (e: MouseEvent) => {
      if (panelRef.current && !panelRef.current.contains(e.target as Node)) {
        onClose();
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('mousedown', onPointerDown, true);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown, true);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [onClose]);

  // Position: try to keep on screen
  const left = Math.min(screenPos.x, window.innerWidth - 300);
  const top = Math.min(screenPos.y, window.innerHeight - 400);

  return (
    <div
      ref={panelRef}
      className={styles.panel}
      style={{ left, top }}
    >
      <input
        ref={inputRef}
        type="text"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        onKeyDown={handleKeyDown}
        className={styles.input}
        placeholder={t('palette.search')}
        autoComplete="off"
      />
      <div ref={listRef} className={styles.list}>
        {results.length === 0 && (
          <div className={styles.empty}>
            {t('palette.noMatch')}
            {suggestions.length > 0 && (
              <div className={styles.didYouMean} data-testid="quick-did-you-mean">
                {t('palette.didYouMean')}{' '}
                {suggestions.map((name, i) => (
                  <span key={name}>
                    {i > 0 && ', '}
                    <button
                      type="button"
                      className={styles.didYouMeanButton}
                      onClick={() => {
                        setQuery(name);
                        inputRef.current?.focus();
                      }}
                    >
                      {name}
                    </button>
                  </span>
                ))}
              </div>
            )}
          </div>
        )}
        {results.map((r, i) => {
          const name = r.kind === 'node' ? r.def.node_name : r.preset.preset_name;
          const category = r.kind === 'node' ? r.def.category : r.preset.category;
          const desc = r.kind === 'node'
            ? tn(r.def.node_name, 'description', r.def.description)
            : tp(r.preset.preset_name, r.preset.description);
          const color = CATEGORY_COLORS[category] ?? CATEGORY_COLORS.Utility;

          return (
            <button type="button"
              key={`${r.kind}-${name}-${i}`}
              className={`${styles.item} ${i === selectedIndex ? styles.itemSelected : ''}`}
              onClick={() => handleSelect(r)}
              onMouseEnter={() => setSelectedIndex(i)}
            >
              <span className={styles.dot} style={{ background: color }} />
              <div className={styles.itemContent}>
                <span className={styles.itemName}>
                  {r.kind === 'preset' ? tpName(name) ?? name : name}
                </span>
                {r.kind === 'preset' && tpName(name) && (
                  <span className={styles.itemAlias} lang="en">{name}</span>
                )}
                {r.kind === 'node' && r.alias && (
                  <span className={styles.itemAlias} data-testid="quick-match-alias">{r.alias}</span>
                )}
                {r.kind === 'preset' && <span className={styles.presetBadge}>{t('preset.badge')}</span>}
                {/* A node's description through MathText, as on the card: a few carry a
                    $...$ formula. A preset's is plain text, as on the palette's preset row. */}
                {desc && (r.kind === 'node'
                  ? <MathText className={styles.itemDesc} text={desc} />
                  : <span className={styles.itemDesc}>{desc}</span>)}
              </div>
              <span className={styles.itemCategory}>{nodeCategoryLabel(category, t)}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
