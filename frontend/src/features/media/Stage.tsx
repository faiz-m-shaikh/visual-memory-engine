import { Play } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { frameImageUrl, originalUrl, thumbnailUrl } from "@/api/client";
import type { Frame, MediaDetail, Moment } from "@/api/types";
import { Button } from "@/components/Button";
import { DetectionBox } from "@/components/DetectionBox";
import { EmptyState } from "@/components/Page";
import { labelName, formatTimestamp, percent } from "@/lib/format";

interface StageProps {
  media: MediaDetail;
  frame: Frame | undefined;
  /** Detections to bring forward; the rest recede. Empty treats all alike. */
  emphasized: ReadonlySet<number>;
  showBoxes: boolean;
}

export function Stage({ media, frame, emphasized, showBoxes }: StageProps) {
  const [playing, setPlaying] = useState(false);
  if (!frame) {
    return (
      <EmptyState title={media.status === "failed" ? "This file couldn't be read" : "Not read yet"}>
        {media.error ?? "It will appear here once indexing reaches it."}
      </EmptyState>
    );
  }
  if (playing) {
    return (
      <div className="flex min-h-0 flex-1 items-center justify-center p-6">
        <video
          src={originalUrl(media.id)}
          controls
          autoPlay
          className="max-h-full max-w-full"
          onLoadedMetadata={(event) => {
            event.currentTarget.currentTime = frame.timestamp_ms / 1000;
          }}
        />
      </div>
    );
  }
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {/* A container query sizes the image box to the largest fit in both directions. */}
      <div
        className="m-6 flex min-h-0 flex-1 items-center justify-center"
        style={{ containerType: "size" }}
      >
        <div
          className="relative"
          style={{
            aspectRatio: `${media.width} / ${media.height}`,
            width: `min(100cqw, 100cqh * ${media.width / media.height}, ${media.width * 1.5}px)`,
          }}
        >
          <img
            src={frameImageUrl(frame.id)}
            alt={media.filename}
            className="size-full bg-well"
            style={{ backgroundImage: `url(${thumbnailUrl(frame.id)})`, backgroundSize: "cover" }}
          />
          {showBoxes &&
            frame.detections.map((detection) => {
              const strong = emphasized.has(detection.id);
              const labeled = emphasized.size ? strong : isProminent(detection.box);
              return (
                <DetectionBox
                  key={detection.id}
                  box={detection.box}
                  label={
                    labeled
                      ? `${labelName(detection.label)} ${percent(detection.confidence)}`
                      : undefined
                  }
                  emphasis={!emphasized.size ? "normal" : strong ? "strong" : "dim"}
                />
              );
            })}
        </div>
      </div>
      {media.kind === "video" && (
        <div className="flex items-center justify-center gap-3 pb-4 text-sm text-ink-soft">
          <span className="tabular-nums">Frame at {formatTimestamp(frame.timestamp_ms)}</span>
          {media.browser_native && media.original_available ? (
            <Button icon={<Play size={14} />} onClick={() => setPlaying(true)}>
              Play from here
            </Button>
          ) : (
            <span className="text-ink-faint">
              {media.original_available
                ? "Browsers can't play this format, so sampled frames are shown."
                : "The original file is missing."}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

/** Labels on every small box would bury the photo; those appear on hover instead. */
const isProminent = (box: { x1: number; x2: number; y1: number; y2: number }) =>
  (box.x2 - box.x1) * (box.y2 - box.y1) > 0.02;

interface FrameStripProps {
  frames: Frame[];
  current: number | undefined;
  moments: Moment[];
  onSelect: (frameId: number) => void;
}

export function FrameStrip({ frames, current, moments, onSelect }: FrameStripProps) {
  const active = useRef<HTMLButtonElement>(null);
  const matching = new Set(moments.map((moment) => moment.frame_id));

  useEffect(() => {
    active.current?.scrollIntoView({ block: "nearest", inline: "center" });
  }, [current]);

  return (
    <div className="flex shrink-0 gap-1.5 overflow-x-auto border-t border-line px-4 py-3">
      {frames.map((frame) => (
        <button
          key={frame.id}
          ref={frame.id === current ? active : undefined}
          type="button"
          aria-current={frame.id === current}
          aria-label={`Frame at ${formatTimestamp(frame.timestamp_ms)}`}
          onClick={() => onSelect(frame.id)}
          className="shrink-0 text-center"
        >
          <img
            src={thumbnailUrl(frame.id)}
            alt=""
            loading="lazy"
            className={`h-14  outline-offset-1 ${
              frame.id === current ? "outline-2 outline-ink" : "opacity-75 hover:opacity-100"
            }`}
          />
          <span
            className={`mt-1 inline-block rounded px-1 text-2xs tabular-nums ${
              matching.has(frame.id) ? "bg-mark font-medium text-on-mark" : "text-ink-faint"
            }`}
          >
            {formatTimestamp(frame.timestamp_ms)}
          </span>
        </button>
      ))}
    </div>
  );
}
