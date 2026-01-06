import { useInfiniteQuery } from "@tanstack/react-query";
import { type ReactNode, useCallback, useMemo } from "react";
import { type MediaListParams, api } from "@/api/client";
import { MediaGrid } from "@/components/MediaGrid";
import { LoadError } from "@/components/Page";
import { useViewer } from "@/features/media/ViewerProvider";
import { useNearViewport, useSelection } from "@/lib/hooks";
import { SelectionBar } from "./SelectionBar";

const PAGE_SIZE = 100;

export type BrowseParams = Omit<MediaListParams, "offset" | "limit">;

export function useMediaPages(params: BrowseParams) {
  return useInfiniteQuery({
    queryKey: ["media", params],
    queryFn: ({ pageParam, signal }) =>
      api.media({ ...params, offset: pageParam, limit: PAGE_SIZE }, signal),
    initialPageParam: 0,
    getNextPageParam: (last, pages) => {
      const loaded = pages.reduce((sum, page) => sum + page.items.length, 0);
      return loaded < last.total ? loaded : undefined;
    },
    placeholderData: (previous) => previous,
  });
}

interface MediaBrowserProps {
  pages: ReturnType<typeof useMediaPages>;
  empty: ReactNode;
  collectionId?: number;
}

/** An endlessly scrolling grid with selection, used by the library and collections. */
export function MediaBrowser({ pages, empty, collectionId }: MediaBrowserProps) {
  const { data, error, refetch, hasNextPage, isFetchingNextPage, fetchNextPage } = pages;
  const { open } = useViewer();
  const { selected, toggle, clear } = useSelection();

  const items = useMemo(() => {
    // Items indexed between two page requests can shift, so drop repeats.
    const unique = new Map(data?.pages.flatMap((p) => p.items).map((media) => [media.id, media]));
    return [...unique.values()].map((media) => ({ media }));
  }, [data]);

  const loadMore = useCallback(() => {
    if (hasNextPage && !isFetchingNextPage) void fetchNextPage();
  }, [hasNextPage, isFetchingNextPage, fetchNextPage]);
  const sentinel = useNearViewport(loadMore);

  if (error && !data) return <LoadError error={error} retry={() => void refetch()} />;
  if (!data) return null;
  if (!items.length) return empty;
  return (
    <div className="px-6 py-5">
      <MediaGrid
        items={items}
        selected={selected}
        onToggle={toggle}
        onOpen={({ media }) =>
          open(
            items.map((item) => ({ mediaId: item.media.id })),
            items.findIndex((item) => item.media.id === media.id),
          )
        }
      />
      <div ref={sentinel} key={items.length} className="h-px" />
      <SelectionBar selected={selected} onClear={clear} collectionId={collectionId} />
    </div>
  );
}
