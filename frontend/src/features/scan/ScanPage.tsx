import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useLocation } from "react-router";
import { api, isWeb, website } from "@/api/client";
import { refreshLibrary } from "@/api/queries";
import type { MediaSummary, TrackedItem } from "@/api/types";
import { Button } from "@/components/Button";
import { LoadError } from "@/components/Page";
import { useErrorToast } from "@/components/Toast";
import { useImport } from "@/features/import/ImportProvider";
import { boxAt } from "@/lib/tracks";
import { Finder } from "./Finder";
import { LiveStage } from "./LiveStage";
import { Player } from "./Player";
import { SourceStrip } from "./SourceStrip";
import { ThingPanel } from "./ThingPanel";
import { fetchSamples } from "./samples";
import { useSelection, scanUrl } from "./selection";

/** Pick a video or the camera, and see everything in it found, followed and recognized. */
export function ScanPage() {
  const [selection, go] = useSelection();
  const { key } = useLocation();
  const { data, error, refetch } = useQuery({
    queryKey: ["media", "watch"],
    queryFn: () => api.media({ sort: "captured", descending: true, offset: 0, limit: 100 }),
  });
  const recordings = data?.items.filter((one) => one.remembered) ?? [];
  const chosen =
    selection.source === "live"
      ? null
      : (recordings.find((one) => one.id === selection.source) ??
        recordings.find((one) => one.kind === "video") ??
        recordings[0]);

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-[96rem] px-6 pt-3 pb-16 max-sm:px-4">
        <header className="flex flex-wrap items-center justify-between gap-x-10 gap-y-5">
          <div>
            <h1 className="headline text-2xl sm:text-3xl">
              Upload a video and see what it recognizes.
            </h1>
            {isWeb && (
              <p className="mt-1.5 text-sm text-ink-soft">
                Your videos are processed in your browser and aren&rsquo;t sent anywhere.
              </p>
            )}
          </div>
          <Finder />
        </header>
        <SourceStrip
          recordings={recordings}
          selected={selection.source === "live" ? "live" : (chosen?.id ?? null)}
          onSelect={(source) => go(scanUrl(source))}
        />
        {error && <LoadError error={error} retry={() => void refetch()} />}
        {selection.source === "live" ? (
          <LiveStage />
        ) : chosen ? (
          <Recording
            // Asking for something again starts over, also within the same recording.
            key={`${chosen.id}:${key}`}
            media={chosen}
            startMs={selection.startMs}
            thingId={selection.thingId}
          />
        ) : (
          data && <Start />
        )}
      </div>
    </div>
  );
}

interface RecordingProps {
  media: MediaSummary;
  startMs: number;
  thingId: number | null;
}

function Recording({ media, startMs, thingId }: RecordingProps) {
  const [now, setNow] = useState(startMs);
  const [seek, setSeek] = useState({ ms: startMs, count: 0 });
  const [chosen, setChosen] = useState<number | null>(thingId);
  const [pointed, setPointed] = useState<number | null>(null);
  const { data } = useQuery({
    queryKey: ["items", media.id],
    queryFn: () => api.mediaItems(media.id),
    enabled: media.status === "indexed",
  });
  const items = data?.filter((item) => !item.dismissed) ?? [];
  const focus = pointed ?? items.find((item) => item.thing_id === chosen)?.id ?? null;
  return (
    <>
    <div className="flex gap-x-8 gap-y-6 max-lg:flex-col">
      <Player
        media={media}
        items={items}
        focus={focus}
        seek={seek}
        now={now}
        onTime={setNow}
        // Something asked for by name is worth a still look before anything moves.
        autoPlay={thingId === null}
        onChoose={(item) => setChosen(item.thing_id === chosen ? null : item.thing_id)}
      />
      <div className="relative min-w-0 flex-1">
      <ThingPanel
        media={media}
        items={items}
        now={now}
        chosen={chosen}
        onChoose={setChosen}
        onPoint={setPointed}
        onSeek={(ms) => setSeek(({ count }) => ({ ms, count: count + 1 }))}
      />
      </div>
    </div>
    <Readout media={media} items={items} now={now} />
    </>
  );
}

/** What the system did with this recording, in numbers. */
function Readout({ media, items, now }: { media: MediaSummary; items: TrackedItem[]; now: number }) {
  if (!items.length) return null;
  const inFrame =
    media.kind === "image" ? items.length : items.filter((item) => boxAt(item.segments, now)).length;
  const confidence = items.reduce((sum, item) => sum + item.confidence, 0) / items.length;
  const figures = [
    ["In this frame", String(inFrame)],
    ["Objects tracked", String(items.length)],
    ["Seen elsewhere", String(items.filter((item) => item.seen_elsewhere > 0).length)],
    ["Average confidence", confidence.toFixed(2)],
  ];
  return (
    <div className="mt-6 flex flex-wrap items-end justify-between gap-x-12 gap-y-5 border-t border-line pt-5">
      <dl className="flex flex-wrap gap-x-12 gap-y-4">
        {figures.map(([name, value]) => (
          <div key={name} className="flex flex-col-reverse">
            <dt className="text-sm text-ink-soft">{name}</dt>
            <dd className="headline text-2xl tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
      <p className="max-w-md text-sm text-ink-soft">
        Objects are detected with OWLv2, labeled with help from CLIP, tracked using optical flow, and
        matched between videos with embeddings.{" "}
        <Link to="/how" className="text-ink underline underline-offset-4">
          Here&rsquo;s how it works
        </Link>
      </p>
    </div>
  );
}

/** Nothing here yet: on the server's first run, or after everything was removed. */
function Start() {
  const { choose } = useImport();
  const client = useQueryClient();
  const onError = useErrorToast();
  const examples = useMutation({
    mutationFn: async () => {
      if (isWeb) return website.startOver();
      for (const file of await fetchSamples()) await api.upload(file);
    },
    onSuccess: () => refreshLibrary(client),
    onError,
  });
  return (
    <div className="flex min-h-96 flex-col items-center justify-center rounded-lg bg-panel px-6 text-center">
      <h2 className="headline text-2xl">Add your first video</h2>
      <p className="mt-3 max-w-md text-ink-soft">
        Something like a slow pan across your desk works great. You can also check out the samples first.
      </p>
      <div className="mt-6 flex flex-wrap justify-center gap-2">
        <Button variant="primary" onClick={choose}>
          Choose a video
        </Button>
        <Button disabled={examples.isPending} onClick={() => examples.mutate()}>
          {examples.isPending ? "Adding..." : "Show the samples"}
        </Button>
      </div>
    </div>
  );
}
