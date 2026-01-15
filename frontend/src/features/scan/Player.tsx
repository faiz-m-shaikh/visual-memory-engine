import { Pause, Play } from "lucide-react";
import { type CSSProperties, useCallback, useEffect, useRef, useState } from "react";
import { frameImageUrl, originalUrl } from "@/api/client";
import type { MediaSummary, TrackedItem } from "@/api/types";
import { IconButton } from "@/components/Button";
import { Outline } from "@/components/Outline";
import { useColors } from "@/lib/colors";
import { formatSeconds, labelName, titleOf } from "@/lib/format";
import { boxAt } from "@/lib/tracks";

interface PlayerProps {
  media: MediaSummary;
  items: TrackedItem[];
  /** The item to bring forward; the others recede. */
  focus: number | null;
  /** Where to go, with a count so that asking twice for the same moment works. */
  seek: { ms: number; count: number };
  now: number;
  onTime: (ms: number) => void;
  autoPlay: boolean;
  onChoose: (item: TrackedItem) => void;
}

/** As large as the window allows without scrolling, leaving room for the list. */
export const stageWidth = (ratio: number) =>
  ({ "--stage": `calc(${ratio} * (100vh - 20.5rem))` }) as CSSProperties;

/** The recording, with every object outlined in the frame that is actually showing. */
export function Player(props: PlayerProps) {
  const { media, items, focus, seek, now, onTime, autoPlay, onChoose } = props;
  const colorOf = useColors();
  const video = useRef<HTMLVideoElement>(null);
  const [playing, setPlaying] = useState(false);
  const [broken, setBroken] = useState(false);
  const [showBoxes, setShowBoxes] = useState(true);
  const still = media.kind === "image" || broken;
  const duration = Math.max(media.duration_ms ?? 0, 1);

  useEffect(() => {
    const element = video.current;
    if (!element) return;
    // A hair past the start of the frame, or rounding shows the one before.
    element.currentTime = seek.ms / 1000 + 0.002;
    if (seek.count) element.pause();
    onTime(seek.ms);
  }, [seek, onTime]);

  // `timeupdate` alone fires four times a second; this fires for every frame shown.
  useEffect(() => {
    const element = video.current;
    if (!element || !("requestVideoFrameCallback" in element)) return;
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (autoPlay && !calm) void element.play().catch(() => {});
    let handle = 0;
    const onFrame: VideoFrameRequestCallback = (_, { mediaTime }) => {
      onTime(mediaTime * 1000);
      handle = element.requestVideoFrameCallback(onFrame);
    };
    handle = element.requestVideoFrameCallback(onFrame);
    return () => element.cancelVideoFrameCallback(handle);
  }, [autoPlay, onTime]);

  const toggle = useCallback(() => {
    const element = video.current;
    if (!element) return;
    if (element.paused) void element.play().catch(() => setBroken(true));
    else element.pause();
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== " " || (event.target as HTMLElement).closest("input, button, a")) return;
      event.preventDefault();
      toggle();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [toggle]);

  const ratio = media.width / media.height;
  return (
    <div style={stageWidth(ratio)} className="w-full shrink-0 lg:w-[min(var(--stage),calc(100%-24rem))]">
      <div className="overflow-hidden rounded-lg bg-well">
        <div className="relative" style={{ aspectRatio: ratio }}>
          {still ? (
            media.cover_frame_id !== null && (
              <img
                src={frameImageUrl(media.cover_frame_id)}
                alt={titleOf(media.filename)}
                className="size-full"
              />
            )
          ) : (
            <video
              ref={video}
              src={originalUrl(media.id)}
              // The first frame stands in while the video loads, instead of an empty box.
              poster={media.cover_frame_id === null ? undefined : frameImageUrl(media.cover_frame_id)}
              muted
              loop
              playsInline
              preload="auto"
              className="size-full"
              onClick={toggle}
              onPlay={() => setPlaying(true)}
              onPause={() => setPlaying(false)}
              onError={() => setBroken(true)}
              onTimeUpdate={(event) => onTime(event.currentTarget.currentTime * 1000)}
            />
          )}
          {showBoxes &&
            items.map((item) => {
              const box = boxAt(item.segments, still ? item.first_ms : now);
              return (
                box && (
                  <Outline
                    key={item.id}
                    testId="item-box"
                    box={box}
                    label={labelName(item.name)}
                    confidence={item.confidence}
                    hue={colorOf(item.thing_id)}
                    strong={focus === item.id}
                    dim={focus !== null && focus !== item.id}
                    onClick={() => onChoose(item)}
                  />
                )
              );
            })}
        </div>
      </div>
      <div className="mt-3 flex items-center gap-4 text-sm text-ink-soft">
        {!still && (
          <>
            <IconButton label={playing ? "Pause (space)" : "Play (space)"} onClick={toggle}>
              {playing ? <Pause size={18} /> : <Play size={18} />}
            </IconButton>
            <input
              type="range"
              aria-label="Position in the video"
              min={0}
              max={duration}
              step={10}
              value={Math.min(now, duration)}
              onChange={(event) => {
                const ms = Number(event.target.value);
                onTime(ms);
                if (video.current) video.current.currentTime = ms / 1000;
              }}
              className="min-w-0 flex-1 accent-ink"
            />
            <span className="w-28 text-right tabular-nums">
              {formatSeconds(now)} / {formatSeconds(duration)}
            </span>
          </>
        )}
        <label className="ml-auto flex items-center gap-2">
          <input
            type="checkbox"
            checked={showBoxes}
            onChange={(event) => setShowBoxes(event.target.checked)}
            className="accent-ink"
          />
          Outlines
        </label>
      </div>
      {broken && media.kind === "video" && (
        <p className="mt-2 text-sm text-ink-faint">
          This browser can&rsquo;t play the file, so a still is shown.
        </p>
      )}
    </div>
  );
}
