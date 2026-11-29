/**
 * The plain-language hint for each node's latest error, by node id.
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
  byNode: Record<string, ErrorHint>;
  setNodeHint: (nodeId: string, hint: ErrorHint | undefined) => void;
}

export const useErrorHintStore = create<ErrorHintState>((set) => ({
  byNode: {},
  setNodeHint: (nodeId, hint) =>
    set((s) => {
      if (!hint && !(nodeId in s.byNode)) return s;
      const byNode = { ...s.byNode };
      if (hint) byNode[nodeId] = hint;
      else delete byNode[nodeId];
      return { byNode };
    }),
}));
