import type { Occurrence } from "@/api/types";
import { ObjectCrop } from "@/components/ObjectCrop";
import { formatTimestamp, percent } from "@/lib/format";

interface OccurrenceTileProps {
  occurrence: Occurrence;
  onOpen: () => void;
  title?: string;
}

/** A cropped object with where it was found. */
export function OccurrenceTile({ occurrence, onOpen, title }: OccurrenceTileProps) {
  const where =
    occurrence.media_kind === "video"
      ? `${occurrence.filename} at ${formatTimestamp(occurrence.timestamp_ms)}`
      : occurrence.filename;
  return (
    <button type="button" onClick={onOpen} title={where} className="block w-full text-left">
      <span className="block overflow-hidden ">
        <ObjectCrop
          frameId={occurrence.frame_id}
          box={occurrence.box}
          width={occurrence.width}
          height={occurrence.height}
          alt={`${occurrence.label} in ${where}`}
        />
      </span>
      <span className="mt-1.5 flex items-baseline justify-between gap-2 text-xs">
        <span className={`truncate ${title ? "text-sm font-medium" : "text-ink-soft"}`}>
          {title ?? where}
        </span>
        <span className="text-ink-faint tabular-nums">{percent(occurrence.confidence)}</span>
      </span>
    </button>
  );
}
