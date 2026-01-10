import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { Link } from "react-router";
import { api } from "@/api/client";
import { refreshLibrary } from "@/api/queries";
import type { LiveObject, Thing } from "@/api/types";
import { DownloadPrompt } from "@/components/ModelNotice";
import { Outline } from "@/components/Outline";
import { SightingCrop } from "@/components/SightingCrop";
import { selectClass } from "@/components/fields";
import { useErrorToast, useToast } from "@/components/Toast";
import { Shutter } from "@/features/camera/Shutter";
import {
  captureName,
  record,
  snapshot,
  useCamera,
  useLiveObjects,
} from "@/features/camera/useCamera";
import { useColors } from "@/lib/colors";
import { labelName, percent, plural, titleOf } from "@/lib/format";
import { stageWidth } from "./Player";
import { sightingUrl } from "./selection";

const FULL_SIZE = 4096;

/** The camera, with things named as it moves and recognized from earlier videos. */
export function LiveStage() {
  const colorOf = useColors();
  const [deviceId, setDeviceId] = useState("");
  const [flash, setFlash] = useState(0);
  const { video, size, onResize, problem, devices } = useCamera(deviceId);
  const { objects, error } = useLiveObjects(video, size !== null);
  const finishRecording = useRef<(() => Promise<File>) | null>(null);
  const client = useQueryClient();
  const notify = useToast();
  const onError = useErrorToast();

  const keep = async (making: Promise<File | null>) => {
    try {
      const file = await making;
      if (!file) return;
      await api.upload(file);
      notify(file.type.startsWith("video") ? "Added your recording" : "Added your photo");
      refreshLibrary(client);
    } catch (failure) {
      onError(failure as Error);
    }
  };
  const takePhoto = () => {
    setFlash((count) => count + 1);
    void keep(
      snapshot(video.current, document.createElement("canvas"), FULL_SIZE, 0.92).then(
        (picture) => picture && new File([picture], captureName("jpg"), { type: "image/jpeg" }),
      ),
    );
  };
  const startRecording = () => {
    try {
      if (video.current) finishRecording.current = record(video.current);
    } catch (failure) {
      onError(failure as Error);
    }
  };
  const stopRecording = () => {
    const finish = finishRecording.current;
    finishRecording.current = null;
    if (finish) void keep(finish());
  };

  const ratio = size ? size.width / size.height : 16 / 9;
  return (
    <div className="flex gap-x-8 gap-y-6 max-lg:flex-col">
      <div
        style={stageWidth(ratio)}
        className="w-full shrink-0 lg:w-[min(var(--stage),calc(100%-24rem))]"
      >
        <div className="overflow-hidden rounded-lg bg-[#111]">
          <div className="relative" style={{ aspectRatio: ratio }}>
            <video
              ref={video}
              muted
              playsInline
              aria-label="Camera"
              onResize={onResize}
              onLoadedMetadata={onResize}
              className="size-full"
            />
            {objects?.map(({ id, box, name, certainty, known }) => (
              <Outline
                key={id}
                testId="live-box"
                moving
                box={box}
                hue={colorOf(known?.id)}
                label={`${labelName(name)}${known ? "" : ` ${percent(certainty)}`}`}
              />
            ))}
            {flash > 0 && (
              <div
                key={flash}
                className="pointer-events-none absolute inset-0 animate-[flash_250ms_ease-out_forwards] bg-white"
              />
            )}
            {(problem ?? error) && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-5 px-6 text-center text-white">
                <p role="alert" className="max-w-md text-lg">
                  {problem ?? error}
                </p>
                {!problem && <DownloadPrompt />}
              </div>
            )}
            {size && !objects && !error && (
              <div className="absolute inset-x-0 top-4">
                <DownloadPrompt />
              </div>
            )}
            <div className="absolute inset-x-0 bottom-4 flex justify-center">
              <Shutter
                disabled={!size}
                onPhoto={takePhoto}
                onRecordStart={startRecording}
                onRecordStop={stopRecording}
              />
            </div>
          </div>
        </div>
        {devices.length > 1 && (
          <select
            aria-label="Camera"
            value={deviceId}
            onChange={(event) => setDeviceId(event.target.value)}
            className={`${selectClass} mt-3`}
          >
            <option value="">Default camera</option>
            {devices.map((device) => (
              <option key={device.deviceId} value={device.deviceId}>
                {device.label}
              </option>
            ))}
          </select>
        )}
      </div>
      <InView objects={objects ?? []} />
    </div>
  );
}

function InView({ objects }: { objects: LiveObject[] }) {
  const known = objects.flatMap(({ id, known: thing }) => (thing ? [{ id, thing }] : []));
  const fresh = objects.filter((object) => !object.known);
  return (
    <aside className="min-w-0 flex-1">
      <h2 className="font-medium">{plural(objects.length, "object")} in view</h2>
      <p className="mt-0.5 mb-4 text-sm text-ink-soft">
        Anything in color is something it recognizes from your library, and white means it&rsquo;s new.
        Nothing gets saved unless you take a photo or record.
      </p>
      <ul>
        {known.map(({ id, thing }) => (
          <Known key={id} thing={thing} />
        ))}
      </ul>
      {fresh.length > 0 && (
        <p className="border-t border-line pt-3 text-ink-soft">
          New: {fresh.map(({ name }) => labelName(name)).join(", ")}
        </p>
      )}
    </aside>
  );
}

function Known({ thing }: { thing: Thing }) {
  const colorOf = useColors();
  const [last] = thing.sightings;
  if (!last) return null;
  return (
    <li className="border-t border-line">
      <Link to={sightingUrl(thing.id, last)} className="flex items-center gap-3 py-3 hover:opacity-80">
        <span className="size-3 shrink-0 rounded-[3px]" style={{ background: colorOf(thing.id).fill }} />
        <span className="w-11 shrink-0">
          <SightingCrop sighting={last} />
        </span>
        <span className="min-w-0">
          <span className="block truncate font-medium">{labelName(thing.name)}</span>
          <span className="block truncate text-sm text-ink-soft">
            Seen in {titleOf(last.filename)}
          </span>
        </span>
      </Link>
    </li>
  );
}
