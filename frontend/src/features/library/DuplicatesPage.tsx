import { useQuery } from "@tanstack/react-query";
import { ArrowLeft } from "lucide-react";
import { Link } from "react-router";
import { api, thumbnailUrl } from "@/api/client";
import type { MediaSummary } from "@/api/types";
import { EmptyState, LoadError, Page, SectionHeading } from "@/components/Page";
import { useViewer } from "@/features/media/ViewerProvider";
import { formatBytes, plural } from "@/lib/format";
import { useSelection } from "@/lib/hooks";
import { SelectionBar } from "./SelectionBar";

export function DuplicatesPage() {
  const { data, error, refetch } = useQuery({
    queryKey: ["duplicates"],
    queryFn: api.duplicates,
  });
  const { selected, toggle, clear } = useSelection();
  const empty = data && !data.near.length && !data.exact.length;

  return (
    <Page
      title={
        <span className="flex items-center gap-2">
          <Link to="/media" aria-label="Back to All Media" className="text-ink-faint hover:text-ink">
            <ArrowLeft size={17} />
          </Link>
          Duplicates
        </span>
      }
    >
      {error && <LoadError error={error} retry={() => void refetch()} />}
      {empty && (
        <EmptyState title="No duplicates found">
          Identical files and near-identical photos would be grouped here.
        </EmptyState>
      )}
      {data && !empty && (
        <div className="flex flex-col gap-10 px-6 py-5">
          {data.near.length > 0 && (
            <section>
              <SectionHeading aside={plural(data.near.length, "group")}>
                Nearly identical photos
              </SectionHeading>
              <p className="mb-4 max-w-2xl text-ink-soft">
                Different files whose perceptual hashes differ by at most {data.max_distance} of 64
                bits: usually resized, recompressed or lightly edited versions of one picture.
              </p>
              <ul className="flex flex-col">
                {data.near.map((group) => (
                  <li key={group[0]?.id} className="flex flex-wrap gap-4 border-t border-line py-4">
                    {group.map((media) => (
                      <DuplicateTile
                        key={media.id}
                        media={media}
                        group={group}
                        selected={selected.has(media.id)}
                        onToggle={() => toggle(media.id)}
                      />
                    ))}
                  </li>
                ))}
              </ul>
            </section>
          )}
          {data.exact.length > 0 && (
            <section>
              <SectionHeading aside={plural(data.exact.length, "item")}>
                Identical files
              </SectionHeading>
              <p className="mb-4 max-w-2xl text-ink-soft">
                The same bytes saved in more than one place. Each is indexed once; open an item to
                see where its copies are.
              </p>
              <ul className="flex flex-wrap gap-4">
                {data.exact.map(({ media, copies }) => (
                  <li key={media.id}>
                    <DuplicateTile media={media} group={[media]} note={`${copies} copies`} />
                  </li>
                ))}
              </ul>
            </section>
          )}
          <SelectionBar selected={selected} onClear={clear} />
        </div>
      )}
    </Page>
  );
}

interface DuplicateTileProps {
  media: MediaSummary;
  group: MediaSummary[];
  selected?: boolean;
  onToggle?: () => void;
  note?: string;
}

function DuplicateTile({ media, group, selected = false, onToggle, note }: DuplicateTileProps) {
  const { open } = useViewer();
  return (
    <div className="w-44">
      <button
        type="button"
        aria-label={`Open ${media.filename}`}
        onClick={() =>
          open(
            group.map(({ id }) => ({ mediaId: id })),
            group.indexOf(media),
          )
        }
        className={`block w-full  ${selected ? "outline-3 outline-ink" : ""}`}
      >
        {media.cover_frame_id !== null && (
          <img
            src={thumbnailUrl(media.cover_frame_id)}
            alt=""
            loading="lazy"
            className="h-32 w-full  bg-well object-contain"
          />
        )}
      </button>
      <label className="mt-1.5 flex items-start gap-2 text-xs">
        {onToggle && (
          <input
            type="checkbox"
            checked={selected}
            onChange={onToggle}
            aria-label={`Select ${media.filename}`}
            className="mt-0.5 accent-ink"
          />
        )}
        <span className="min-w-0">
          <span className="block truncate" title={media.filename}>
            {media.filename}
          </span>
          <span className="text-ink-faint">
            {note ?? `${media.width} × ${media.height}, ${formatBytes(media.size_bytes)}`}
          </span>
        </span>
      </label>
    </div>
  );
}
