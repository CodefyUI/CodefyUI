/**
 * The plain-language hint for each node's latest error, by tab and node id:
 * two tabs opened from the same example carry the same node ids, and one
 * tab's run must not explain the other's error (review 4).
 *
 * Kept OUT of the node data on purpose: node status goes through the
 * batched update queue, and the hint only matters while a card shows its
 * error, so a tiny store of its own keeps it off that hot path. Every error
 * frame sets or clears its node's entry, so a later error with no hint
 * never wears an earlier error's explanation.
 */
import { create } from 'zustand';
import type { ErrorHint } from '../utils/errorHints';

interface ErrorHintState {
  /** Keyed by {@link hintKey}. */
  byNode: Record<string, ErrorHint>;
  setNodeHint: (tabId: string, nodeId: string, hint: ErrorHint | undefined) => void;
}

/** The `byNode` key of a node in a tab. */
export function hintKey(tabId: string, nodeId: string): string {
  return `${tabId}\u0000${nodeId}`;
}

export const useErrorHintStore = create<ErrorHintState>((set) => ({
  byNode: {},
  setNodeHint: (tabId, nodeId, hint) =>
    set((s) => {
      const key = hintKey(tabId, nodeId);
      if (!hint && !Object.prototype.hasOwnProperty.call(s.byNode, key)) return s;
      const byNode = { ...s.byNode };
      if (hint) byNode[key] = hint;
      else delete byNode[key];
      return { byNode };
    }),
}));
