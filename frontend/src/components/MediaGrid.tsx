import { AlertCircle, Check, Film } from "lucide-react";
import type { MouseEvent, ReactNode } from "react";
import { thumbnailUrl } from "@/api/client";
import type { MatchedRegion, MediaSummary } from "@/api/types";
import { DetectionBox } from "@/components/DetectionBox";
import { formatTimestamp } from "@/lib/format";
import { justifyRows } from "@/lib/geometry";
import { useWidth } from "@/lib/hooks";

export interface GridItem {
  media: MediaSummary;
  /** Frame to show in place of the cover, e.g. the moment that matched. */
  frameId?: number;
  timestampMs?: number;
  regions?: MatchedRegion[];
  caption?: ReactNode;
}

interface MediaGridProps {
  items: GridItem[];
  onOpen: (item: GridItem) => void;
  selected?: ReadonlySet<number>;
  onToggle?: (mediaId: number) => void;
  rowHeight?: number;
}

const GAP = 8;

export function MediaGrid({ items, onOpen, selected, onToggle, rowHeight = 190 }: MediaGridProps) {
  const [measure, width] = useWidth();
  const rows = justifyRows(
    items,
    ({ media }) => media.width / media.height,
    width,
    Math.min(rowHeight, width * 0.6),
    GAP,
  );
  return (
    <div ref={measure} className="flex flex-col gap-2">
      {rows.map((row) => (
        <div
          key={row.items[0]?.item.media.id}
          className="flex gap-2"
          // Offscreen rows are skipped by the browser, which keeps long grids smooth.
          style={{ contentVisibility: "auto", containIntrinsicHeight: row.height }}
        >
          {row.items.map(({ item, width: tileWidth }) => (
            <Tile
              key={item.media.id}
              item={item}
              width={tileWidth}
              height={row.height}
              onOpen={() => onOpen(item)}
              selected={selected?.has(item.media.id) ?? false}
              selecting={(selected?.size ?? 0) > 0}
              onToggle={onToggle && (() => onToggle(item.media.id))}
            />
          ))}
        </div>
      ))}
    </div>
  );
}

interface TileProps {
  item: GridItem;
  width: number;
  height: number;
  onOpen: () => void;
  selected: boolean;
  selecting: boolean;
  onToggle?: () => void;
}

function Tile({ item, width, height, onOpen, selected, selecting, onToggle }: TileProps) {
  const { media } = item;
  const frameId = item.frameId ?? media.cover_frame_id;

  const onClick = (event: MouseEvent) => {
    if (onToggle && (selecting || event.metaKey || event.ctrlKey)) onToggle();
    else onOpen();
  };

  return (
    <figure style={{ width }} className="group min-w-0">
      <div
        className={`relative overflow-hidden  bg-well ${
          selected ? "outline-3 -outline-offset-3 outline-ink" : ""
        }`}
        style={{ height }}
      >
        <button
          type="button"
          onClick={onClick}
          aria-label={`Open ${media.filename}`}
          className="block size-full focus-visible:-outline-offset-3"
        >
          {frameId !== null && (
            <CoveredImage item={item} frameId={frameId} tileAspect={width / height} />
          )}
        </button>
        {media.kind === "video" && (
          <span className="pointer-events-none absolute right-1.5 bottom-1.5 flex items-center gap-1 rounded bg-black/70 px-1.5 py-0.5 text-2xs font-medium text-white tabular-nums">
            <Film size={11} />
            {formatTimestamp(item.timestampMs ?? media.duration_ms ?? 0)}
          </span>
        )}
        <StatusBadge media={media} />
        {onToggle && (
          <button
            type="button"
            role="checkbox"
            aria-checked={selected}
            aria-label={`Select ${media.filename}`}
            onClick={onToggle}
            className={`absolute top-1.5 right-1.5 flex size-5 items-center justify-center rounded-full border transition-opacity ${
              selected
                ? "border-ink bg-ink text-on-ink"
                : `border-white bg-black/35 text-transparent focus-visible:opacity-100 ${
                    selecting ? "" : "opacity-0 group-hover:opacity-100"
                  }`
            }`}
          >
            <Check size={12} strokeWidth={3} />
          </button>
        )}
      </div>
      {item.caption && <figcaption className="pt-1.5 pb-2">{item.caption}</figcaption>}
    </figure>
  );
}

/**
 * Fills the tile like `object-fit: cover`, but on a wrapper, so that region boxes
 * share the image's coordinates even when the tile crops it.
 */
function CoveredImage({
  item,
  frameId,
  tileAspect,
}: {
  item: GridItem;
  frameId: number;
  tileAspect: number;
}) {
  const aspect = item.media.width / item.media.height;
  const width = aspect > tileAspect ? aspect / tileAspect : 1;
  const height = aspect > tileAspect ? 1 : tileAspect / aspect;
  return (
    <span
      className="absolute"
      style={{
        width: `${width * 100}%`,
        height: `${height * 100}%`,
        left: `${(1 - width) * 50}%`,
        top: `${(1 - height) * 50}%`,
      }}
    >
      <img
        src={thumbnailUrl(frameId)}
        alt=""
        loading="lazy"
        decoding="async"
        className="size-full"
      />
      {item.regions?.map((region) => <DetectionBox key={region.detection_id} box={region.box} />)}
    </span>
  );
}

function StatusBadge({ media }: { media: MediaSummary }) {
  if (media.status === "indexed") return null;
  const failed = media.status === "failed";
  const progress =
    media.status === "analyzing" && media.frames_total > 1
      ? ` ${media.frames_done}/${media.frames_total}`
      : "";
  return (
    <span
      title={media.error ?? undefined}
      className={`absolute bottom-1.5 left-1.5 flex items-center gap-1 rounded px-1.5 py-0.5 text-2xs font-medium ${
        failed ? "bg-danger text-canvas" : "bg-black/70 text-white"
      }`}
    >
      {failed && <AlertCircle size={11} />}
      {STATUS_LABELS[media.status]}
      {progress}
    </span>
  );
}

const STATUS_LABELS = {
  pending: "Queued",
  preparing: "Reading",
  prepared: "Waiting",
  analyzing: "Analyzing",
  failed: "Failed",
} as const;
