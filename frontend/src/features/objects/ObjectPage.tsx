import { useInfiniteQuery } from "@tanstack/react-query";
import { ArrowLeft } from "lucide-react";
import { useCallback, useState } from "react";
import { Link, useParams } from "react-router";
import { api } from "@/api/client";
import { EmptyState, LoadError, Page } from "@/components/Page";
import { useViewer } from "@/features/media/ViewerProvider";
import { labelName, percent, plural } from "@/lib/format";
import { useDebounced, useNearViewport } from "@/lib/hooks";
import { OccurrenceTile } from "./OccurrenceTile";

const PAGE_SIZE = 80;

export function ObjectPage() {
  const label = useParams().label ?? "";
  // Keyed by label so that following "often seen with" starts from a clean state.
  return <Occurrences key={label} label={label} />;
}

function Occurrences({ label }: { label: string }) {
  const [confidence, setConfidence] = useState(0);
  const settled = useDebounced(confidence, 150);
  const { open } = useViewer();
  const { data, error, refetch, hasNextPage, isFetchingNextPage, fetchNextPage } =
    useInfiniteQuery({
      queryKey: ["occurrences", label, settled],
      queryFn: ({ pageParam }) => api.occurrences(label, settled, pageParam, PAGE_SIZE),
      initialPageParam: 0,
      getNextPageParam: (last, pages) => {
        const loaded = pages.reduce((sum, page) => sum + page.items.length, 0);
        return loaded < last.total ? loaded : undefined;
      },
      placeholderData: (previous) => previous,
    });
  const loadMore = useCallback(() => {
    if (hasNextPage && !isFetchingNextPage) void fetchNextPage();
  }, [hasNextPage, isFetchingNextPage, fetchNextPage]);
  const sentinel = useNearViewport(loadMore);

  const items = data?.pages.flatMap((page) => page.items) ?? [];
  const first = data?.pages[0];
  // Several sightings can share one photo, but the viewer steps through photos.
  const sequence = [
    ...new Map(
      items.map((o) => [
        o.media_id,
        { mediaId: o.media_id, frameId: o.media_kind === "video" ? o.frame_id : undefined },
      ]),
    ).values(),
  ];

  return (
    <Page
      title={
        <span className="flex items-center gap-2">
          <Link to="/objects" aria-label="Back to Objects" className="text-ink-faint hover:text-ink">
            <ArrowLeft size={17} />
          </Link>
          {labelName(label)}
        </span>
      }
      detail={first && plural(first.total, "sighting")}
      actions={
        <Link
          to={`/media?objects=${encodeURIComponent(label)}`}
          className="inline-flex h-8 items-center rounded-md border border-line-strong bg-raised px-3 text-sm font-medium hover:bg-well"
        >
          Show whole photos
        </Link>
      }
      toolbar={
        <>
          <label className="flex items-center gap-2.5 text-sm text-ink-soft">
            Minimum confidence
            <input
              type="range"
              min={0}
              max={0.95}
              step={0.05}
              value={confidence}
              onChange={(event) => setConfidence(Number(event.target.value))}
              className="w-32 accent-ink"
            />
            <span className="w-9 text-ink tabular-nums">{percent(confidence)}</span>
          </label>
          {first && first.seen_with.length > 0 && (
            <p className="ml-4 flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-ink-soft">
              Often seen with
              {first.seen_with.slice(0, 5).map((other) => (
                <Link
                  key={other.label}
                  to={`/objects/${encodeURIComponent(other.label)}`}
                  title={`Together in ${plural(other.frames, "frame")}`}
                  className="text-ink underline decoration-line-strong underline-offset-3 hover:decoration-ink"
                >
                  {other.label}
                </Link>
              ))}
            </p>
          )}
        </>
      }
    >
      {error && !data && <LoadError error={error} retry={() => void refetch()} />}
      {first?.total === 0 && (
        <EmptyState title={`No ${label} at this confidence`}>
          Lower the minimum confidence to include less certain detections.
        </EmptyState>
      )}
      <ul className="grid grid-cols-[repeat(auto-fill,minmax(9.5rem,1fr))] gap-x-3 gap-y-5 px-6 py-5">
        {items.map((occurrence) => (
          <li key={occurrence.detection_id}>
            <OccurrenceTile
              occurrence={occurrence}
              onOpen={() =>
                open(
                  sequence,
                  sequence.findIndex((item) => item.mediaId === occurrence.media_id),
                )
              }
            />
          </li>
        ))}
      </ul>
      <div ref={sentinel} key={items.length} className="h-px" />
    </Page>
  );
}
