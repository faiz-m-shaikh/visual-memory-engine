import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useEffect, useRef } from "react";
import { Link } from "react-router";
import { api } from "@/api/client";
import { refreshLibrary } from "@/api/queries";
import type { MediaSummary, Thing, TrackedItem } from "@/api/types";
import { Button } from "@/components/Button";
import { ProgressBar } from "@/components/ProgressBar";
import { SightingCrop } from "@/components/SightingCrop";
import { useErrorToast } from "@/components/Toast";
import { useColors } from "@/lib/colors";
import { countRecordings, formatSeconds, labelName, percent, plural, titleOf } from "@/lib/format";
import { boxAt } from "@/lib/tracks";
import { sightingUrl } from "./selection";

interface ThingPanelProps {
  media: MediaSummary;
  items: TrackedItem[];
  now: number;
  chosen: number | null;
  onChoose: (thingId: number | null) => void;
  onPoint: (itemId: number | null) => void;
  onSeek: (ms: number) => void;
}

/** What is in the recording. Choosing a thing shows the measurements behind it. */
export function ThingPanel(props: ThingPanelProps) {
  const { media, items, now, chosen, onChoose, onPoint, onSeek } = props;
  const { data: things } = useQuery({ queryKey: ["things"], queryFn: api.things });
  if (media.status !== "indexed") return <Waiting media={media} />;
  return (
    <aside className="relative min-w-0 lg:absolute lg:inset-0 lg:overflow-y-auto lg:pr-3">
      <div className="sticky top-0 z-10 flex justify-between bg-canvas pb-2.5 text-sm text-ink-soft">
        <span>{plural(items.length, "object")}</span>
        <span>Confidence</span>
      </div>
      <ul>
        {items.map((item) => (
          <Row
            key={item.id}
            media={media}
            item={item}
            thing={things?.find((thing) => thing.id === item.thing_id)}
            now={now}
            open={item.thing_id !== null && item.thing_id === chosen}
            onChoose={() => {
              if (item.thing_id === chosen) return onChoose(null);
              onChoose(item.thing_id);
              onSeek(item.cover_ms);
            }}
            onPoint={onPoint}
          />
        ))}
      </ul>
    </aside>
  );
}

function Waiting({ media }: { media: MediaSummary }) {
  const client = useQueryClient();
  const onError = useErrorToast();
  const retry = useMutation({
    mutationFn: () => api.retry([media.id]),
    onSuccess: () => refreshLibrary(client),
    onError,
  });
  const share = media.frames_done / Math.max(media.frames_total, 1);
  if (media.status === "failed")
    return (
      <aside>
        <h2 className="font-medium">Something went wrong with this one</h2>
        <p className="mt-1 mb-4 text-sm text-ink-soft">{media.error}</p>
        <Button disabled={retry.isPending} onClick={() => retry.mutate()}>
          Try again
        </Button>
      </aside>
    );
  return (
    <aside>
      <h2 className="font-medium">
        {media.status === "analyzing" ? `Detecting objects, ${percent(share)}` : "Getting ready"}
      </h2>
      <p className="mt-1 mb-4 text-sm text-ink-soft">
        The objects show up here as soon as it has gone through the whole video.
      </p>
      <ProgressBar value={share} label="Detection progress" />
    </aside>
  );
}

interface RowProps {
  media: MediaSummary;
  item: TrackedItem;
  thing: Thing | undefined;
  now: number;
  open: boolean;
  onChoose: () => void;
  onPoint: (itemId: number | null) => void;
}

function Row({ media, item, thing, now, open, onChoose, onPoint }: RowProps) {
  const element = useRef<HTMLLIElement>(null);
  const { fill } = useColors()(item.thing_id);
  const inView = media.kind === "image" || boxAt(item.segments, now) !== null;
  useEffect(() => {
    // Only the list moves; the video should stay where it is.
    const list = element.current?.closest("aside");
    if (open && element.current) list?.scrollTo?.({ top: element.current.offsetTop - 36 });
  }, [open]);
  return (
    <li
      ref={element}
      onMouseEnter={() => onPoint(item.id)}
      onMouseLeave={() => onPoint(null)}
      className="border-t border-line"
    >
      <button
        type="button"
        aria-expanded={open}
        onClick={onChoose}
        className={`flex w-full items-center gap-3 py-2.5 text-left transition-opacity ${
          inView || open ? "" : "opacity-45"
        }`}
      >
        <span className="size-3 shrink-0 rounded-[3px]" style={{ background: fill }} />
        <span className="truncate font-medium">{labelName(item.name)}</span>
        {thing && item.seen_elsewhere > 0 && (
          <span className="shrink-0 text-sm text-ink-faint">
            in {countRecordings(thing.sightings)}
          </span>
        )}
        <span className="ml-auto text-sm text-ink-soft tabular-nums">
          {item.confidence.toFixed(2)}
        </span>
      </button>
      {open && thing && <Details media={media} item={item} thing={thing} now={now} />}
    </li>
  );
}

interface DetailsProps {
  media: MediaSummary;
  item: TrackedItem;
  thing: Thing;
  now: number;
}

/** The measurements behind one object, and where else it was recognized. */
function Details({ media, item, thing, now }: DetailsProps) {
  const { data } = useQuery({
    queryKey: ["evidence", item.id],
    queryFn: () => api.evidence(item.id),
  });
  const box = boxAt(item.segments, media.kind === "image" ? item.first_ms : now) ?? item.cover_box;
  const [width, height] = [(box.x2 - box.x1) * media.width, (box.y2 - box.y1) * media.height];
  const elsewhere = thing.sightings.filter((sighting) => sighting.id !== item.id);
  // The one being watched goes first, so that both sides of a match are on screen.
  const here = thing.sightings.filter((sighting) => sighting.id === item.id);
  return (
    <div className="pb-6 pl-6">
      <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-1.5 text-sm">
        <Metric name="Detector label">{`${item.label}, ${percent(item.certainty)}`}</Metric>
        <Metric name="Runner-up">{item.alternatives[0] ?? "none"}</Metric>
        <Metric name="Box">{`${Math.round(width)} × ${Math.round(height)} px at ${Math.round(box.x1 * media.width)}, ${Math.round(box.y1 * media.height)}`}</Metric>
        {media.kind === "video" && (
          <Metric name="In view">{`${formatSeconds(item.first_ms)} to ${formatSeconds(item.last_ms)}`}</Metric>
        )}
        <Metric name="Detected in">{data ? plural(data.looks, "analyzed frame") : "…"}</Metric>
        <Metric name="Embedding">512 dimensions</Metric>
      </dl>
      {elsewhere.length > 0 && (
        <>
          <h3 className="mt-5 mb-2.5 text-sm text-ink-soft">Recognized in</h3>
          <ul className="grid grid-cols-3 gap-3">
            {[...here, ...elsewhere].map((sighting) => (
              <li key={sighting.id} className="text-xs">
                <Link to={sightingUrl(thing.id, sighting)} className="block hover:opacity-80">
                  <SightingCrop sighting={sighting} />
                  <span className="mt-1.5 block truncate font-medium text-ink">
                    {titleOf(sighting.filename)}
                    {sighting.media_kind === "video" && (
                      <span className="font-normal text-ink-faint">
                        {" "}
                        {formatSeconds(sighting.cover_ms)}
                      </span>
                    )}
                  </span>
                  <span className="block text-ink-soft tabular-nums">
                    {sighting.id === item.id
                      ? "This one"
                      : `Similarity ${data?.likeness[sighting.id]?.toFixed(3) ?? "…"}`}
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

function Metric({ name, children }: { name: string; children: ReactNode }) {
  return (
    <>
      <dt className="text-ink-soft">{name}</dt>
      <dd className="tabular-nums">{children}</dd>
    </>
  );
}
