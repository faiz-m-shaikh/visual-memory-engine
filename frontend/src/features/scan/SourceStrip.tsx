import { Plus, Video } from "lucide-react";
import { type ReactNode, useEffect, useRef } from "react";
import { thumbnailUrl } from "@/api/client";
import type { MediaSummary } from "@/api/types";
import { useImport } from "@/features/import/ImportProvider";
import { titleOf } from "@/lib/format";

interface SourceStripProps {
  recordings: MediaSummary[];
  selected: number | "live" | null;
  onSelect: (source: number | "live") => void;
}

/** Everything there is to scan, one click away: the camera, a new file, each recording. */
export function SourceStrip({ recordings, selected, onSelect }: SourceStripProps) {
  const { choose } = useImport();
  return (
    <div role="group" aria-label="Choose a video" className="-mx-1 mt-3 mb-4 flex gap-3 overflow-x-auto p-1">
      <Source label="Live camera" selected={selected === "live"} onSelect={() => onSelect("live")}>
        <span className="flex size-full items-center justify-center bg-ink text-on-ink">
          <Video size={22} strokeWidth={1.5} />
        </span>
      </Source>
      <Source label="Add video" onSelect={choose}>
        <span className="flex size-full items-center justify-center rounded-md border border-dashed border-line-strong text-ink-soft group-hover:border-ink group-hover:text-ink">
          <Plus size={22} strokeWidth={1.5} />
        </span>
      </Source>
      {recordings.map((media) => (
        <Source
          key={media.id}
          label={titleOf(media.filename)}
          selected={selected === media.id}
          onSelect={() => onSelect(media.id)}
        >
          {media.cover_frame_id !== null && (
            <img src={thumbnailUrl(media.cover_frame_id)} alt="" className="size-full object-cover" />
          )}
          {media.status !== "indexed" && media.status !== "failed" && (
            <span className="absolute inset-x-0 bottom-0 h-1 bg-black/40">
              <span
                className="block h-full bg-white transition-[width]"
                style={{ width: `${(media.frames_done / Math.max(media.frames_total, 1)) * 100}%` }}
              />
            </span>
          )}
        </Source>
      ))}
    </div>
  );
}

interface SourceProps {
  label: string;
  selected?: boolean;
  onSelect: () => void;
  children: ReactNode;
}

function Source({ label, selected, onSelect, children }: SourceProps) {
  const element = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (selected) element.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [selected]);
  return (
    <div ref={element} className="group relative w-32 shrink-0">
      <button type="button" aria-pressed={selected} onClick={onSelect} className="block w-full text-left">
        <span
          className={`relative block aspect-video overflow-hidden rounded-md bg-well outline-offset-2 ${
            selected ? "outline-2 outline-ink" : "group-hover:opacity-85"
          }`}
        >
          {children}
        </span>
        <span
          className={`mt-2 block truncate text-sm ${selected ? "font-medium" : "text-ink-soft group-hover:text-ink"}`}
        >
          {label}
        </span>
      </button>
    </div>
  );
}
