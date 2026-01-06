import { useQuery } from "@tanstack/react-query";
import { ScanSearch } from "lucide-react";
import type { ReactNode } from "react";
import { useNavigate } from "react-router";
import { api, thumbnailUrl } from "@/api/client";
import type { Frame, MediaDetail, SearchHit } from "@/api/types";
import { IconButton } from "@/components/Button";
import { MatchExplanation } from "@/features/search/MatchExplanation";
import {
  labelName,
  formatBytes,
  formatDateTime,
  formatTimestamp,
  percent,
} from "@/lib/format";
import { useViewer } from "./ViewerProvider";

interface InspectorProps {
  media: MediaDetail;
  frame: Frame | undefined;
  hit: SearchHit | undefined;
  /** Detections that contributed to the search result. */
  matched: ReadonlySet<number>;
  highlighted: number | null;
  onHighlight: (detectionId: number | null) => void;
  showBoxes: boolean;
  onShowBoxes: (show: boolean) => void;
}

export function Inspector(props: InspectorProps) {
  const { media, hit } = props;
  return (
    <aside className="w-80 shrink-0 overflow-y-auto border-l border-line text-sm max-md:w-full max-md:overflow-visible max-md:border-t max-md:border-l-0">
      {hit && hit.signals.length > 0 && (
        <Section title="Why this matched">
          <MatchExplanation hit={hit} />
        </Section>
      )}
      <Objects {...props} />
      <Section title="Details">
        <Details media={media} />
      </Section>
      {media.status === "indexed" && <Similar mediaId={media.id} />}
    </aside>
  );
}

function Section({
  title,
  aside,
  children,
}: {
  title: string;
  aside?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="border-b border-line px-5 py-4 last:border-b-0">
      <div className="mb-2.5 flex min-h-5 items-center justify-between">
        <h3 className="font-semibold">{title}</h3>
        {aside}
      </div>
      {children}
    </section>
  );
}

function Objects({
  media,
  frame,
  matched,
  highlighted,
  onHighlight,
  showBoxes,
  onShowBoxes,
}: InspectorProps) {
  const navigate = useNavigate();
  const detections = frame?.detections ?? [];
  return (
    <Section
      title={media.kind === "video" ? "Objects in this frame" : "Objects"}
      aside={
        detections.length > 0 && (
          <label className="flex items-center gap-1.5 text-xs text-ink-soft">
            <input
              type="checkbox"
              checked={showBoxes}
              onChange={(event) => onShowBoxes(event.target.checked)}
              className="accent-ink"
            />
            Show boxes
          </label>
        )
      }
    >
      {detections.length === 0 ? (
        <p className="text-ink-soft">
          {media.status === "indexed" ? "No known objects were detected." : "Not analyzed yet."}
        </p>
      ) : (
        <ul className="-mx-2">
          {detections.map((detection) => (
            <li
              key={detection.id}
              onMouseEnter={() => onHighlight(detection.id)}
              onMouseLeave={() => onHighlight(null)}
              onFocus={() => onHighlight(detection.id)}
              onBlur={() => onHighlight(null)}
              className={`flex h-8 items-center gap-2 rounded-md pr-0.5 pl-2 ${
                highlighted === detection.id ? "bg-hover" : ""
              }`}
            >
              <span className="flex flex-1 items-center gap-2 truncate">
                {labelName(detection.label)}
                {matched.has(detection.id) && (
                  <span className="rounded bg-mark px-1 text-2xs font-medium text-on-mark">
                    Match
                  </span>
                )}
              </span>
              <span className="text-xs text-ink-faint tabular-nums">
                {percent(detection.confidence)}
              </span>
              <IconButton
                label={
                  detection.searchable
                    ? `Find objects like this ${detection.label}`
                    : "Too small in the frame to search from"
                }
                disabled={!detection.searchable}
                onClick={() => void navigate(`/search?object=${detection.id}`)}
                className="size-7"
              >
                <ScanSearch size={15} />
              </IconButton>
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

function Details({ media }: { media: MediaDetail }) {
  const rows: [string, ReactNode][] = [
    [
      "Taken",
      <>
        {formatDateTime(media.captured_at)}
        {media.captured_at_source === "file" && (
          <span className="block text-xs text-ink-faint">From the file date</span>
        )}
      </>,
    ],
    ["Size", `${media.width} × ${media.height}, ${formatBytes(media.size_bytes)}`],
  ];
  if (media.duration_ms !== null) {
    rows.push(["Length", formatTimestamp(media.duration_ms)]);
    rows.push(["Sampled", `${media.frames.length} frames`]);
  }
  rows.push([media.locations.length > 1 ? "Files" : "File", <Location key="file" media={media} />]);
  return (
    <dl className="grid grid-cols-[4.5rem_1fr] gap-y-2">
      {rows.map(([name, value]) => (
        <div key={name} className="contents">
          <dt className="text-ink-faint">{name}</dt>
          <dd className="min-w-0 break-words">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function Location({ media }: { media: MediaDetail }) {
  if (!media.locations.length) return "Copy kept by the app";
  return media.locations.map((path) => (
    <span key={path} className="block break-all">
      {path}
    </span>
  ));
}

function Similar({ mediaId }: { mediaId: number }) {
  const { open } = useViewer();
  const { data } = useQuery({
    queryKey: ["search", "like", mediaId, 6],
    queryFn: () => api.similarMedia(mediaId, 6),
  });
  if (!data?.results.length) return null;
  const sequence = data.results.map((hit) => ({ mediaId: hit.media.id, frameId: hit.frame_id }));
  return (
    <Section title="Looks similar">
      <ul className="grid grid-cols-3 gap-1.5">
        {data.results.map((hit, index) => (
          <li key={hit.media.id}>
            <button
              type="button"
              title={`${hit.media.filename}, cosine similarity ${hit.score.toFixed(2)}`}
              onClick={() => open(sequence, index)}
              className="block w-full"
            >
              <img
                src={thumbnailUrl(hit.frame_id)}
                alt={hit.media.filename}
                loading="lazy"
                className="aspect-square w-full rounded-[3px] object-cover"
              />
              <span className="mt-0.5 block text-2xs text-ink-faint tabular-nums">
                {hit.score.toFixed(2)}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </Section>
  );
}
