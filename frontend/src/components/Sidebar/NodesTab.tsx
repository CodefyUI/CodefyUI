import { useState, useRef, useCallback, useMemo } from 'react';
import { createPortal } from 'react-dom';
import { useNodeDefStore } from '../../store/nodeDefStore';
import { selectPluginsById, usePluginStore } from '../../store/pluginStore';
import { useUIStore } from '../../store/uiStore';
import { useI18n } from '../../i18n';
import {
  localizedPackTitle,
  nodeMissingPack,
  usePackAvailability,
} from '../../utils/packAvailability';
import { pluginNameOf } from '../../utils/provider';
import {
  compareMatches,
  nodeSearchTexts,
  presetSearchTexts,
  rankMatches,
  closestNames,
} from '../../utils/nodeSearch';
import { readablePresetNodes } from '../../utils';
import { isCompletePreset } from '../../utils/presetOwnership';
import { DIFFICULTY_LABEL_KEYS, isDifficulty } from '../../utils/presetDifficulty';
import type { NodeDefinition, PresetDefinition } from '../../types';
import { DIFFICULTY_COLORS } from '../../styles/theme';
import { MathText } from '../shared/MathText';
import { orderCategories } from './categories';
import { nodeCategoryLabel } from '../../utils/categoryLabels';
import { CategoryList, type CategoryGroup } from './CategoryList';
import { ListDetailsIcon } from '../shared/Icons';
import styles from './NodePalette.module.css';

// ── Operation Node Item ──

interface NodeItemProps {
  definition: NodeDefinition;
  /** The search alias this row matched through, shown muted after the name. */
  matchedAlias?: string;
}

export function NodeItem({ definition, matchedAlias }: NodeItemProps) {
  const [hovered, setHovered] = useState(false);
  const [tooltipPos, setTooltipPos] = useState<{ x: number; y: number } | null>(null);
  const itemRef = useRef<HTMLDivElement>(null);
  const tooltipsEnabled = useUIStore((s) => s.tooltipsEnabled);
  const { t, tn } = useI18n();
  // Three narrow slices that change only when a catalog refresh lands, so a
  // library of a hundred rows costs a selector compare each and nothing per
  // frame. The badge is deliberately NOT a gate: the item stays draggable,
  // and the pre-run check (plus the backend error) is the real safety net.
  const { byId, loaded, unsupported } = usePackAvailability();
  const missingPack = nodeMissingPack(definition, byId, loaded, unsupported);
  const packSentence =
    missingPack === null
      ? null
      : t('palette.needsPack.title', {
          pack: localizedPackTitle(t, byId, missingPack.packId),
        });

  // Who registered this node. Subscribed rather than read once, because the
  // catalog lands after boot: the line says `edu` until it arrives and the
  // plugin's own name from then on.
  const pluginsById = usePluginStore(selectPluginsById);
  const pluginName = pluginNameOf(pluginsById, definition.provider);
  // A project's mods node and a global custom node may share a NODE_NAME
  // (`project:Focal` and `Focal`): the line says which one this is.
  const provenance =
    definition.provider === 'project' ? t('palette.fromProjectMods')
      : definition.provider === 'custom' ? t('palette.fromCustom')
        : pluginName === null ? null : t('palette.fromPlugin', { plugin: pluginName });

  const desc = tn(definition.node_name, 'description', definition.description);
  const namesOnly = useUIStore((s) => s.paletteDensity === 'names');

  const handleMouseEnter = useCallback(() => {
    setHovered(true);
    // mouseEnter fires on the element whose ref is itemRef, so it is always set
    /* v8 ignore start */
    if (itemRef.current) {
      const rect = itemRef.current.getBoundingClientRect();
      setTooltipPos({ x: rect.right + 8, y: rect.top });
    }
    /* v8 ignore stop */
  }, []);

  const handleMouseLeave = useCallback(() => {
    setHovered(false);
    setTooltipPos(null);
  }, []);

  const handleDragStart = (event: React.DragEvent) => {
    event.dataTransfer.setData('application/codefyui-node', definition.node_name);
    event.dataTransfer.effectAllowed = 'move';
  };

  // A pack-backed node with no description still earns a tooltip: the pack
  // sentence is the thing worth reading before the drag. So does a plugin's
  // node, whose one line worth reading may be where it came from.
  const showTooltip =
    tooltipsEnabled && (desc || packSentence || provenance) && hovered && tooltipPos;

  return (
    <div
      ref={itemRef}
      draggable
      onDragStart={handleDragStart}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      className={namesOnly ? `${styles.nodeItem} ${styles.nodeItemCompact}` : styles.nodeItem}
      style={{
        background: hovered ? 'var(--surface-hover)' : 'transparent',
        borderColor: hovered ? 'var(--border-base)' : 'transparent',
      }}
    >
      <div className={styles.nodeItemName}>
        {definition.node_name}
        {matchedAlias && (
          <span className={styles.nodeItemAlias} data-testid="node-match-alias">
            {' '}{matchedAlias}
          </span>
        )}
      </div>
      {/* A sibling of the name rather than a child of it, so the name keeps
          its own ellipsis; the item's grid puts the two on one row. */}
      {packSentence !== null && (
        <span
          className={styles.nodeItemBadge}
          // The accessible name carries the whole sentence; the visible label
          // is the two-word chip. The native tooltip is dropped whenever the
          // portal tooltip below is going to render the SAME sentence on the
          // same hover — two copies of it, one of them a browser tooltip that
          // arrives a second late, read as two different messages.
          aria-label={packSentence}
          title={tooltipsEnabled ? undefined : packSentence}
        >
          {t('palette.needsPack')}
        </span>
      )}
      {/* MathText, as on the card: a few descriptions carry a $...$ formula.
          One line, cut with an ellipsis (phase 5); the whole text is in the
          hover tooltip, or in `title` when tooltips are off -- never both,
          the same rule as the pack chip above. Names-only density drops it. */}
      {desc && !namesOnly && (
        <div className={styles.nodeItemDesc} title={tooltipsEnabled ? undefined : desc}>
          <MathText text={desc} />
        </div>
      )}
      {showTooltip && createPortal(
        <div
          className={styles.nodeTooltip}
          style={{ left: tooltipPos.x, top: tooltipPos.y }}
        >
          <div className={styles.nodeTooltipTitle}>{definition.node_name}</div>
          {desc && <MathText as="div" className={styles.nodeTooltipDesc} text={desc} />}
          {packSentence !== null && (
            <div className={styles.nodeTooltipPack}>{packSentence}</div>
          )}
          {/* Last: what the node is and whether it can run come first. */}
          {provenance !== null && (
            <div className={styles.nodeTooltipProvenance}>{provenance}</div>
          )}
        </div>,
        document.body,
      )}
    </div>
  );
}

// ── Preset Item ──

interface PresetItemProps {
  preset: PresetDefinition;
}

/**
 * One composite preset, dragged onto the canvas as a whole block.
 *
 * It lived in `PresetsTab` until the Graphs panel took that rail slot; it
 * moved here rather than being rewritten, because `useDragAndDrop` reads the
 * `application/codefyui-preset` payload below and a preset dragged from the
 * node list has to behave exactly as it did from the tab.
 */
export function PresetItem({ preset }: PresetItemProps) {
  const [hovered, setHovered] = useState(false);
  // The first tag that names a difficulty. A preset with none gets no badge
  // (#623): Export as Subgraph writes no tags, and filling in "beginner"
  // stated a level nobody chose.
  const tags: unknown = preset.tags;
  const difficulty = (Array.isArray(tags) ? tags : []).find(isDifficulty);
  const { t, tp, tpName } = useI18n();
  const description = tp(preset.preset_name, preset.description);
  // The name the palette shows. `preset_name` stays the handle the drag
  // payload, a saved graph and the Presets tab key on.
  const shownName = tpName(preset.preset_name);
  const namesOnly = useUIStore((s) => s.paletteDensity === 'names');

  const handleDragStart = (event: React.DragEvent) => {
    event.dataTransfer.setData('application/codefyui-preset', preset.preset_name);
    event.dataTransfer.effectAllowed = 'move';
  };

  return (
    <div
      draggable
      onDragStart={handleDragStart}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      title={description}
      className={namesOnly ? `${styles.presetItem} ${styles.presetItemCompact}` : styles.presetItem}
      // Gold preset-hover tint: a semantic per-item accent (same family as
      // CATEGORY_COLORS/DIFFICULTY_COLORS below), not chrome, so it is left
      // outside the grey/accent token sweep. Close to --status-preset
      // (#e0a92b) but not identical, and there is no wash/alpha variant of
      // it to reach for; NodesTab.test.tsx also pins this exact rgba
      // string. See migration report for the token gap.
      style={{
        background: hovered ? 'rgba(212,160,23,0.08)' : 'transparent',
        borderColor: hovered ? 'rgba(212,160,23,0.3)' : 'transparent',
      }}
    >
      <div className={styles.presetHeader}>
        <div className={styles.presetName}>
          {shownName ?? preset.preset_name}
        </div>
        {/* The English name, beside the Chinese one: it is the handle a saved
            graph and the docs use. */}
        {shownName && (
          <span className={styles.presetNameEn} lang="en">{preset.preset_name}</span>
        )}
        {difficulty !== undefined && (
          <span
            className={styles.presetDifficultyBadge}
            style={{
              background: `${DIFFICULTY_COLORS[difficulty]}22`,
              color: DIFFICULTY_COLORS[difficulty],
            }}
          >
            {t(DIFFICULTY_LABEL_KEYS[difficulty])}
          </span>
        )}
      </div>
      {!namesOnly && (
        <>
          <div className={styles.presetDesc}>
            {description}
          </div>
          <div className={styles.presetNodeCount}>
            {t('empty.nodeCount', { count: readablePresetNodes(preset).length })}
          </div>
        </>
      )}
    </div>
  );
}

// ── Nodes tab ──

/**
 * What one row of this tab can be. `CategoryList` is generic over its item, so
 * both kinds go through the one list; `preset_name` is the discriminant,
 * because a `NodeDefinition` never carries one.
 */
type PaletteEntry = NodeDefinition | PresetDefinition;

const isPreset = (entry: PaletteEntry): entry is PresetDefinition => 'preset_name' in entry;

/**
 * Category key for the pinned preset group. The server's category vocabulary
 * is plain display names, so nothing it sends can collide with this; the
 * visible label comes from `labelFor`, not from the key.
 */
const PRESET_GROUP = '__presets__';

/**
 * The node library: search, category accordions, drag-to-canvas.
 *
 * Lifted out of the old single-column `NodePalette` in #126 with its behaviour
 * intact; what changed is that the Composite/Basic sub-headers that used to
 * split each category into nodes and presets are gone. Presets are back here
 * as one group pinned after every node category — the rail slot they had is
 * now the Graphs panel — so creating a preset and using one stay on the same
 * screen.
 *
 * A pure consumer of the catalog: this tab mounts only while it is the open
 * one, so it must not be what STARTS the catalog load — that belongs to the
 * always-mounted shell (see `useNodeDefinitionsBootstrap`).
 */
export function NodesTab() {
  const categorized = useNodeDefStore((s) => s.categorized);
  const presets = useNodeDefStore((s) => s.presets);
  const loading = useNodeDefStore((s) => s.loading);
  const error = useNodeDefStore((s) => s.error);
  const refetch = useNodeDefStore((s) => s.fetchDefinitions);
  const beginnerMode = useUIStore((s) => s.beginnerMode);
  const namesOnly = useUIStore((s) => s.paletteDensity === 'names');
  const togglePaletteDensity = useUIStore((s) => s.togglePaletteDensity);
  const hintSeen = useUIStore((s) => s.paletteHintSeen);
  const pluginsById = usePluginStore(selectPluginsById);
  const [searchQuery, setSearchQuery] = useState('');
  // `locale` is a dependency of the list below: `tn` and `presetSearchTexts`
  // read the language from the store and are the same functions in every
  // language, so without it a language switch would leave a search reading
  // the old language's texts.
  const { t, tn, locale } = useI18n();

  const { groups, aliasOf } = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const out: CategoryGroup<PaletteEntry>[] = [];
    // The alias each node matched through, for the row's muted hint.
    const aliasOf = new Map<string, string>();
    // orderCategories only ever returns keys it was given, so the lookups
    // below are always hits.
    const categories = orderCategories(Object.keys(categorized), beginnerMode);
    if (!q) {
      for (const category of categories) {
        const items = categorized[category];
        if (items.length > 0) out.push({ category, items });
      }
    } else {
      // A search keeps the category groups. It ranks the matches inside each
      // one (nodeSearch.ts lists the fields and the order) and puts the group
      // with the best match first: tier, then the shorter name, then the usual
      // order. So a node named exactly what was typed comes first.
      const ranked = categories.flatMap((category, position) => {
        const matches = rankMatches(
          categorized[category],
          (n) => n.node_name,
          (n) => nodeSearchTexts(n, pluginsById, tn),
          q,
          (n) => n.keywords,
        );
        return matches.length > 0 ? [{ category, position, matches }] : [];
      });
      ranked.sort((a, b) =>
        compareMatches(
          { ...a.matches[0], index: a.position },
          { ...b.matches[0], index: b.position },
        ),
      );
      for (const { category, matches } of ranked) {
        out.push({ category, items: matches.map((m) => m.item) });
        for (const m of matches) if (m.alias) aliasOf.set(m.item.node_name, m.alias);
      }
    }

    // Every preset in ONE group after the node categories, whatever category
    // the server filed each under: a preset is a different kind of thing from
    // a node, so the tab reads as the library with the presets under it rather
    // than as a dozen mixed sections. Beginner mode still hides a preset whose
    // category it hides in the list above — same helper, so the two cannot
    // disagree about what a beginner sees. A search reads the fields the
    // Presets tab's did (name, description, tags), so nothing findable there
    // stops being findable here, and ranks the matches as the nodes are; the
    // group stays last whatever its best match.
    // Only complete presets are rows: the readers keep a document's entry the
    // backend cannot read out of the list, and every field below is read.
    const whole = presets.filter(isCompletePreset);
    const shown = new Set(orderCategories(whole.map((p) => p.category), beginnerMode));
    let presetItems = whole.filter((p) => shown.has(p.category));
    if (q) {
      presetItems = rankMatches(presetItems, (p) => p.preset_name, presetSearchTexts, q).map(
        (m) => m.item,
      );
    }
    if (presetItems.length > 0) out.push({ category: PRESET_GROUP, items: presetItems });

    return { groups: out, aliasOf };
  }, [categorized, presets, beginnerMode, pluginsById, searchQuery, locale, tn]);

  // Nothing matched: the closest node names, to fill the query when clicked.
  const suggestions = useMemo(() => {
    if (!searchQuery.trim() || groups.length > 0) return [];
    const names = Object.values(categorized).flatMap((items) => items.map((n) => n.node_name));
    return closestNames(names, searchQuery);
  }, [searchQuery, groups, categorized]);

  return (
    <>
      <div className={styles.header}>
        <div className={styles.headerTitle}>
          {t('palette.title')}
        </div>
        <input
          type="text"
          placeholder={t('palette.search')}
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          className={styles.searchInput}
        />
      </div>

      <div className={styles.panelBody}>
        {loading && (
          <div className={styles.stateMessage}>
            {t('palette.loading')}
          </div>
        )}

        {error && (
          <div className={styles.errorWrapper}>
            <div className={styles.errorText}>
              {t('palette.loadFail', { error })}
            </div>
            <button type="button" onClick={refetch} className={styles.retryButton}>
              {t('palette.retry')}
            </button>
          </div>
        )}

        {!loading && !error && (
          groups.length === 0 ? (
            <div className={styles.stateMessageMuted}>
              {searchQuery ? t('palette.noMatch') : t('palette.empty')}
              {suggestions.length > 0 && (
                <div className={styles.didYouMean} data-testid="palette-did-you-mean">
                  {t('palette.didYouMean')}{' '}
                  {suggestions.map((name, i) => (
                    <span key={name}>
                      {i > 0 && ', '}
                      <button
                        type="button"
                        className={styles.didYouMeanButton}
                        onClick={() => setSearchQuery(name)}
                      >
                        {name}
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <CategoryList
              groups={groups}
              itemKey={(entry) => (isPreset(entry) ? entry.preset_name : entry.node_name)}
              renderItem={(entry) =>
                isPreset(entry)
                  ? <PresetItem preset={entry} />
                  : <NodeItem definition={entry} matchedAlias={aliasOf.get(entry.node_name)} />
              }
              // The group keys stay the server's categories; the heading is
              // the UI language's label for one (#684).
              labelFor={(category) =>
                category === PRESET_GROUP
                  ? t('palette.presets.category')
                  : nodeCategoryLabel(category, t)
              }
              toolbarStart={
                <button
                  type="button"
                  className={`${styles.toolbarButton} ${namesOnly ? styles.toolbarButtonOn : ''}`}
                  onClick={togglePaletteDensity}
                  aria-pressed={namesOnly}
                  aria-label={t('palette.namesOnly')}
                  title={t('palette.namesOnly.title')}
                  data-testid="palette-density-toggle"
                >
                  <ListDetailsIcon size={13} />
                </button>
              }
            />
          )
        )}
      </div>

      {/* Until the first drop, and again whenever a search finds nothing
          (phase 5): once a node has been dragged out, the line only took a
          row the list could use. */}
      {(!hintSeen || (searchQuery.trim() !== '' && groups.length === 0)) && (
        <div className={styles.footer} data-testid="palette-hint">
          {t('palette.hint')}
        </div>
      )}
    </>
  );
}
