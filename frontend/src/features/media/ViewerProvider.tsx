import { type ReactNode, createContext, useCallback, useContext, useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router";
import type { SearchHit } from "@/api/types";

export interface ViewerItem {
  mediaId: number;
  /** Frame to start on, for videos. */
  frameId?: number;
  /** The search result this was opened from, to explain the match. */
  hit?: SearchHit;
}

interface ViewerValue {
  current: ViewerItem | null;
  position: { index: number; total: number } | null;
  open: (sequence: ViewerItem[], index: number) => void;
  step: (offset: 1 | -1) => void;
  close: () => void;
}

const ViewerContext = createContext<ViewerValue | null>(null);

export function useViewer(): ViewerValue {
  const value = useContext(ViewerContext);
  if (!value) throw new Error("useViewer must be used inside ViewerProvider");
  return value;
}

/**
 * The open item is kept in the URL (`?item=`), so Back closes the viewer and a
 * reload reopens it. The list it was opened from is only in memory.
 */
export function ViewerProvider({ children }: { children: ReactNode }) {
  const [sequence, setSequence] = useState<ViewerItem[]>([]);
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();

  const mediaId = Number(params.get("item")) || null;
  const index = sequence.findIndex((item) => item.mediaId === mediaId);
  const frameId = Number(params.get("frame")) || undefined;

  const show = useCallback(
    (item: ViewerItem, replace: boolean) => {
      setParams(
        (previous) => {
          const next = new URLSearchParams(previous);
          next.set("item", String(item.mediaId));
          if (item.frameId) next.set("frame", String(item.frameId));
          else next.delete("frame");
          return next;
        },
        { replace, state: { openedInApp: true }, preventScrollReset: true },
      );
    },
    [setParams],
  );

  const open = useCallback(
    (items: ViewerItem[], at: number) => {
      const item = items[at];
      if (!item) return;
      setSequence(items);
      // Moving from one item to another inside the viewer should not stack history.
      show(item, mediaId !== null);
    },
    [show, mediaId],
  );

  const step = useCallback(
    (offset: 1 | -1) => {
      const item = index >= 0 ? sequence[index + offset] : undefined;
      if (item) show(item, true);
    },
    [index, sequence, show],
  );

  const close = useCallback(() => {
    const state = window.history.state as { usr?: { openedInApp?: boolean } } | null;
    if (state?.usr?.openedInApp) {
      void navigate(-1);
      return;
    }
    setParams(
      (previous) => {
        const next = new URLSearchParams(previous);
        next.delete("item");
        next.delete("frame");
        return next;
      },
      { replace: true },
    );
  }, [navigate, setParams]);

  const value = useMemo<ViewerValue>(() => {
    const known = sequence[index];
    return {
      current: mediaId === null ? null : { ...known, mediaId, frameId },
      position: index >= 0 ? { index, total: sequence.length } : null,
      open,
      step,
      close,
    };
  }, [sequence, index, mediaId, frameId, open, step, close]);

  return <ViewerContext value={value}>{children}</ViewerContext>;
}
