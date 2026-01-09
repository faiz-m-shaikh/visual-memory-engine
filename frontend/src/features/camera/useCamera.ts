import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/api/client";
import type { LiveObject } from "@/api/types";

/** Enough for the models, small enough to send many times a second. */
const PICTURE_SIDE = 960;
const MIN_INTERVAL_MS = 60;
const RETRY_MS = 1000;

const RECORDING_TYPES = [
  "video/mp4;codecs=avc1.640028",
  "video/mp4",
  "video/webm;codecs=vp9",
  "video/webm",
];

/** The camera's stream, attached to a <video> through the returned ref. */
export function useCamera(deviceId: string) {
  const video = useRef<HTMLVideoElement>(null);
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);

  useEffect(() => {
    let stream: MediaStream | undefined;
    let ended = false;
    const start = async () => {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("unsupported");
      const opened = await navigator.mediaDevices.getUserMedia({
        video: {
          deviceId: deviceId ? { exact: deviceId } : undefined,
          facingMode: deviceId ? undefined : "environment",
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
      });
      stream = opened;
      const element = video.current;
      if (ended || !element) {
        opened.getTracks().forEach((track) => track.stop());
        return;
      }
      element.srcObject = opened;
      await element.play();
      setProblem(null);
      // Names are only revealed once access has been granted.
      const all = await navigator.mediaDevices.enumerateDevices();
      setDevices(all.filter((device) => device.kind === "videoinput"));
    };
    start().catch((error: unknown) => {
      if (!ended) setProblem(explain(error));
    });
    return () => {
      ended = true;
      stream?.getTracks().forEach((track) => track.stop());
    };
  }, [deviceId]);

  const onResize = useCallback(() => {
    const element = video.current;
    if (element?.videoWidth) setSize({ width: element.videoWidth, height: element.videoHeight });
  }, []);

  return { video, size, onResize, problem, devices };
}

function explain(error: unknown): string {
  const name = error instanceof Error ? error.name : "";
  if (name === "NotAllowedError")
    return "The browser isn't allowed to use the camera. Allow it in the address bar, then reload.";
  if (name === "NotFoundError" || name === "OverconstrainedError")
    return "No camera was found. An iPhone nearby works too, through Continuity Camera.";
  if (name === "NotReadableError") return "Another app is using the camera.";
  return "This browser can't open the camera here.";
}

/** Sends pictures one after another and reports what is in view. */
export function useLiveObjects(
  video: React.RefObject<HTMLVideoElement | null>,
  active: boolean,
) {
  const [objects, setObjects] = useState<LiveObject[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!active) return;
    const session = crypto.randomUUID();
    const canceller = new AbortController();
    const canvas = document.createElement("canvas");
    let recognizedAnything = false;

    const run = async () => {
      while (!canceller.signal.aborted) {
        const started = performance.now();
        let wait = MIN_INTERVAL_MS;
        try {
          const picture = document.hidden ? null : await snapshot(video.current, canvas, PICTURE_SIDE, 0.7);
          if (picture) {
            const found = await api.livePicture(
              session,
              picture,
              canceller.signal,
            );
            recognizedAnything ||= found.length > 0;
            // Until the first answer the models may still be waking up.
            if (recognizedAnything) setObjects(found);
            setError(null);
          } else wait = 250;
        } catch (failure) {
          if (canceller.signal.aborted) return;
          setError(failure instanceof Error ? failure.message : "Something went wrong");
          wait = RETRY_MS;
        }
        const spent = performance.now() - started;
        await new Promise((resolve) => setTimeout(resolve, Math.max(wait - spent, 0)));
      }
    };
    void run();
    return () => {
      canceller.abort();
      void api.endLive(session).catch(() => {});
    };
  }, [active, video]);

  return { objects, error };
}

/** The current picture as a JPEG, at most `side` pixels long. */
export async function snapshot(
  video: HTMLVideoElement | null,
  canvas: HTMLCanvasElement,
  side: number,
  quality: number,
): Promise<Blob | null> {
  if (!video?.videoWidth) return null;
  const scale = Math.min(side / Math.max(video.videoWidth, video.videoHeight), 1);
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext("2d")?.drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
}

/** Records the stream until the returned function is called, which yields the file. */
export function record(video: HTMLVideoElement): () => Promise<File> {
  const type = RECORDING_TYPES.find((option) => MediaRecorder.isTypeSupported(option));
  const recorder = new MediaRecorder(video.srcObject as MediaStream, {
    mimeType: type,
    videoBitsPerSecond: 8_000_000,
  });
  const parts: Blob[] = [];
  recorder.ondataavailable = (event) => parts.push(event.data);
  recorder.start();
  return () =>
    new Promise((resolve) => {
      recorder.onstop = () => {
        const container = (type ?? recorder.mimeType).includes("mp4") ? "mp4" : "webm";
        resolve(new File(parts, captureName(container), { type: `video/${container}` }));
      };
      recorder.stop();
    });
}

export function captureName(extension: string, now = new Date()): string {
  const two = (value: number) => String(value).padStart(2, "0");
  const date = [now.getFullYear(), two(now.getMonth() + 1), two(now.getDate())].join("-");
  const time = [now.getHours(), now.getMinutes(), now.getSeconds()].map(two).join(".");
  return `Camera ${date} ${time}.${extension}`;
}
