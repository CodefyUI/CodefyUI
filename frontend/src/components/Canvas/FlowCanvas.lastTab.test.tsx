import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, act, cleanup, screen } from '@testing-library/react';
import { ReactFlowProvider } from '@xyflow/react';
import { FlowCanvas } from './FlowCanvas';
import { SegmentBubble } from './SegmentBubble';
import { useTabStore } from '../../store/tabStore';

/**
 * Review 4 suspicion: FlowCanvas's and SegmentBubble's selectors read the
 * active tab with a non-null assertion. App mounts the canvas only while an
 * active tab exists; this checks that closing the last tab under that guard
 * unmounts them cleanly rather than throwing from a selector.
 */
vi.mock('./EmptyCanvasOverlay', () => ({ EmptyCanvasOverlay: () => null }));

afterEach(() => cleanup());

function Guarded() {
  const has = useTabStore((s) => s.tabs.some((t) => t.id === s.activeTabId));
  const id = useTabStore((s) => s.activeTabId);
  if (!has) return <p>welcome</p>;
  return (
    <ReactFlowProvider>
      <FlowCanvas tabId={id} />
      <SegmentBubble />
    </ReactFlowProvider>
  );
}

describe('closing the last tab with the canvas mounted', () => {
  it('unmounts the canvas without a selector throwing', () => {
    useTabStore.setState({ tabs: [], activeTabId: null as unknown as string });
    useTabStore.getState().addTab('only');
    const errors = vi.spyOn(console, 'error').mockImplementation(() => {});
    render(<Guarded />);
    act(() => useTabStore.getState().removeTab(useTabStore.getState().activeTabId));
    expect(useTabStore.getState().tabs).toHaveLength(0);
    expect(screen.getByText('welcome')).toBeInTheDocument();
    expect(errors).not.toHaveBeenCalled();
    errors.mockRestore();
  });
});
