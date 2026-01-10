import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Trash2 } from "lucide-react";
import { type ReactNode, useState } from "react";
import { Link } from "react-router";
import { api, isWeb, thumbnailUrl, website } from "@/api/client";
import { refreshLibrary } from "@/api/queries";
import type { MediaSummary, Thing } from "@/api/types";
import { ConfirmDialog } from "@/components/Dialog";
import { EmptyState, LoadError, Page } from "@/components/Page";
import { SightingCrop } from "@/components/SightingCrop";
import { useErrorToast } from "@/components/Toast";
import { scanUrl, sightingUrl } from "@/features/scan/selection";
import { useColors } from "@/lib/colors";
import { formatSeconds, labelName, plural, titleOf } from "@/lib/format";

/** What is about to be deleted, in words, and how. */
interface Removal {
  title: string;
  body: string;
  run: () => Promise<unknown>;
}

/** The videos, and below them every object labelled in them. */
export function LibraryOverview() {
  const [removal, setRemoval] = useState<Removal | null>(null);
  const client = useQueryClient();
  const onError = useErrorToast();
  const media = useQuery({
    queryKey: ["media", "watch"],
    queryFn: () => api.media({ sort: "captured", descending: true, offset: 0, limit: 100 }),
  });
  const things = useQuery({ queryKey: ["things"], queryFn: api.things });
  const run = useMutation({
    mutationFn: (work: () => Promise<unknown>) => work(),
    onSuccess: () => {
      setRemoval(null);
      refreshLibrary(client);
    },
    onError,
  });
  const recordings = media.data?.items.filter((one) => one.remembered) ?? [];
  const objects = things.data ?? [];

  return (
    <Page
      title="Library"
      actions={
        isWeb ? (
          <button
            type="button"
            className={quietLink}
            onClick={() =>
              setRemoval({
                title: "Reset to the sample videos?",
                body: "This deletes everything you added from this browser.",
                run: website.startOver,
              })
            }
          >
            Reset to samples
          </button>
        ) : (
          <Link to="/media" className={quietLink}>
            All files and search
          </Link>
        )
      }
    >
      {media.error && <LoadError error={media.error} retry={() => void media.refetch()} />}
      {media.data && !recordings.length ? (
        <EmptyState title="Nothing here yet">
          <Link to="/" className="underline underline-offset-4">
            Add a video
          </Link>{" "}
          and it will show up here along with everything found in it.
        </EmptyState>
      ) : (
        <div className="px-6 pb-20 max-sm:px-4">
          <Heading count={recordings.length}>Videos and photos</Heading>
          <ul className="grid grid-cols-[repeat(auto-fill,minmax(min(17rem,100%),1fr))] gap-x-5 gap-y-8">
            {recordings.map((one) => (
              <Recording
                key={one.id}
                media={one}
                objects={objects.filter(({ sightings }) =>
                  sightings.some(({ media_id }) => media_id === one.id),
                )}
                onRemove={() =>
                  setRemoval({
                    title: `Delete ${titleOf(one.filename)}?`,
                    body: "This also removes any objects that only show up in this video.",
                    run: () => api.deleteMedia([one.id]),
                  })
                }
              />
            ))}
          </ul>
          <Heading count={objects.length}>Labeled objects</Heading>
          <ul className="grid grid-cols-[repeat(auto-fill,minmax(min(11.5rem,45%),1fr))] gap-x-5 gap-y-8">
            {objects.map((thing) => (
              <Labelled
                key={thing.id}
                thing={thing}
                onRemove={() =>
                  setRemoval({
                    title: `Delete ${thing.name}?`,
                    body: "This removes its label from every video. The videos themselves stay.",
                    run: () => api.forgetThing(thing.id),
                  })
                }
              />
            ))}
          </ul>
        </div>
      )}
      {removal && (
        <ConfirmDialog
          title={removal.title}
          body={removal.body}
          action={removal.title.startsWith("Delete") ? "Delete" : "Reset"}
          busy={run.isPending}
          onConfirm={() => run.mutate(removal.run)}
          onClose={() => setRemoval(null)}
        />
      )}
    </Page>
  );
}

const quietLink = "pb-1 text-sm text-ink-soft underline-offset-4 hover:text-ink hover:underline";

function Heading({ count, children }: { count: number; children: ReactNode }) {
  return (
    <h2 className="mt-10 mb-5 flex items-baseline gap-3 border-t border-line pt-5 text-lg font-medium first:mt-2 first:border-t-0 first:pt-0">
      {children}
      <span className="text-sm font-normal text-ink-faint tabular-nums">{count}</span>
    </h2>
  );
}

interface RecordingProps {
  media: MediaSummary;
  objects: Thing[];
  onRemove: () => void;
}

function Recording({ media, objects, onRemove }: RecordingProps) {
  const title = titleOf(media.filename);
  const facts = [
    media.kind === "video" ? formatSeconds(media.duration_ms ?? 0) : "Photo",
    `${media.width} × ${media.height}`,
    media.status === "indexed" ? plural(objects.length, "object") : "not processed yet",
  ];
  return (
    <li>
      <Link to={scanUrl(media.id)} className="block overflow-hidden rounded-md bg-well hover:opacity-90">
        {media.cover_frame_id !== null && (
          <img
            src={thumbnailUrl(media.cover_frame_id)}
            alt=""
            className="aspect-video w-full object-cover"
          />
        )}
      </Link>
      <div className="mt-3 flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="truncate font-medium">{title}</p>
          <p className="truncate text-sm text-ink-soft tabular-nums">{facts.join(", ")}</p>
        </div>
        <RemoveButton label={`Delete ${title}`} onClick={onRemove} />
      </div>
    </li>
  );
}

function Labelled({ thing, onRemove }: { thing: Thing; onRemove: () => void }) {
  const colorOf = useColors();
  const [last] = thing.sightings;
  if (!last) return null;
  const where = [...new Set(thing.sightings.map(({ filename }) => titleOf(filename)))];
  return (
    <li className="group">
      <Link to={sightingUrl(thing.id, last)} className="block hover:opacity-90">
        <SightingCrop sighting={last} />
      </Link>
      <div className="mt-2.5 flex items-start justify-between gap-1">
        <div className="min-w-0">
          <p className="flex items-baseline gap-2 leading-snug">
            <span
              className="size-2.5 shrink-0 rounded-[3px]"
              style={{ background: colorOf(thing.id).fill }}
            />
            <span className="font-medium">{labelName(thing.name)}</span>
          </p>
          <p className="truncate text-sm text-ink-soft">{where.join(" and ")}</p>
        </div>
        <RemoveButton label={`Delete ${thing.name}`} onClick={onRemove} />
      </div>
    </li>
  );
}

function RemoveButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button
      type="button"
      aria-label={label}
      title="Delete"
      onClick={onClick}
      className="-mt-0.5 flex size-7 shrink-0 items-center justify-center rounded-md text-ink-faint hover:bg-well hover:text-danger"
    >
      <Trash2 size={15} strokeWidth={1.75} />
    </button>
  );
}
