import { onlyObjects } from "./boxes";
import { type Gray, shiftBetween, toGray } from "./motion";
import { forgetUnseen, remember } from "./memory";
import { change, getState, readFile, saveFile } from "./store";
import { type Sighting, type Track, Tracker, confidenceOf, coverOf } from "./tracking";
import type { Item, Recording } from "./types";
import * as vision from "./vision";

const INTERVAL_MS = 400;
const MAX_PICTURES = 90;
const PICTURE_SIDE = 1280;
const VIEWS = 8;

interface Picture {
  ms: number;
  canvas: OffscreenCanvas;
}

let working = false;

/** Works through the recordings that still have to be looked at, oldest first. */
export async function analyzeWaiting(): Promise<void> {
  if (working || !vision.isReady()) return;
  working = true;
  try {
    for (;;) {
      const next = (await getState()).recordings.find((one) => one.status === "waiting");
      if (!next) return;
      await update(next.id, { status: "analyzing", progress: 0 });
      try {
        await analyze(next);
      } catch (error) {
        console.error("Analysis failed", error);
        await update(next.id, { status: "failed", error: "Something went wrong while looking at this" });
      }
    }
  } finally {
    working = false;
  }
}

const update = (id: number, changes: Partial<Recording>) =>
  change((state) => ({
    ...state,
    recordings: state.recordings.map((one) => (one.id === id ? { ...one, ...changes } : one)),
  }));

async function analyze(recording: Recording): Promise<void> {
  const file = await readFile(`recording-${recording.id}`);
  if (!file) throw new Error("The file is no longer in the browser's storage");
  const tracker = new Tracker();
  const frames = new Map<number, { ms: number; picture: Blob }>();
  let frameId = (await change((state) => ({ ...state, nextId: state.nextId + MAX_PICTURES + 1 }))).nextId;
  frameId -= MAX_PICTURES + 1;
  let previous: Gray | null = null;
  for await (const { picture, share } of picturesOf(file, recording)) {
    const { canvas, ms } = picture;
    const gray = toGray(canvas, canvas.width, canvas.height);
    const shift = previous ? shiftBetween(previous, gray) : { dx: 0, dy: 0 };
    previous = gray;
    const found = onlyObjects(await vision.look(await createImageBitmap(canvas)));
    const id = frameId++;
    const sharpness = contrast(gray);
    tracker.observe(
      found.map((one): Sighting => ({ frameId: id, ms, sharpness, found: one })),
      shift,
    );
    frames.set(id, { ms, picture: await canvas.convertToBlob({ type: "image/jpeg", quality: 0.82 }) });
    await update(recording.id, { progress: share });
  }
  const tracks = tracker.finish();
  // Only the pictures that end up being shown are worth keeping.
  const covers = new Set(tracks.map((track) => coverOf(track).frameId));
  const kept = [...frames].filter(([id], index) => index === 0 || covers.has(id));
  for (const [id, { picture }] of kept) await saveFile(`frame-${id}`, picture);
  await change((state) => {
    let { nextId } = state;
    const items = tracks.map((track) => toItem(track, nextId++, recording.id));
    const others = state.items.filter((item) => item.recordingId !== recording.id);
    const recordings = state.recordings.map(
      (one): Recording =>
        one.id === recording.id
          ? { ...one, status: "ready", progress: 1, error: null, frames: kept.map(([id, { ms }]) => ({ id, ms })) }
          : one,
    );
    return forgetUnseen(
      remember({ ...state, nextId, recordings, items: [...others, ...items] }, recording.id),
    );
  });
}

function toItem(track: Track, id: number, recordingId: number): Item {
  const cover = coverOf(track);
  const [name, ...others] = track.names as [[string, number], ...[string, number][]];
  const step = Math.max(track.sightings.length / VIEWS, 1);
  const chosen = Array.from(
    { length: Math.min(track.sightings.length, VIEWS) },
    (_, index) => track.sightings[Math.floor(index * step)] as Sighting,
  );
  return {
    id,
    recordingId,
    thingId: null,
    label: name[0],
    certainty: name[1],
    confidence: confidenceOf(track),
    alternatives: others.map(([other]) => other),
    firstMs: track.segments[0]?.[0]?.[0] ?? 0,
    lastMs: track.segments.at(-1)?.at(-1)?.[0] ?? 0,
    segments: track.segments,
    coverFrameId: cover.frameId,
    coverBox: cover.found.box,
    dismissed: false,
    views: chosen.map(({ found }) => found.look),
    looks: track.sightings.length,
  };
}

async function* picturesOf(
  file: Blob,
  { kind, durationMs }: Recording,
): AsyncGenerator<{ picture: Picture; share: number }> {
  if (kind === "image") {
    const image = await createImageBitmap(file);
    yield { picture: { ms: 0, canvas: shrink(image, image.width, image.height) }, share: 1 };
    image.close();
    return;
  }
  const { video, close } = await openVideo(file);
  try {
    const length = durationMs ?? 0;
    const step = Math.max(INTERVAL_MS, length / MAX_PICTURES);
    for (let ms = 0; ms < Math.max(length - 40, 1); ms += step) {
      await seek(video, ms / 1000);
      yield {
        picture: { ms: Math.round(ms), canvas: shrink(video, video.videoWidth, video.videoHeight) },
        share: Math.min((ms + step) / length, 1),
      };
    }
  } finally {
    close();
  }
}

/** Size, length and a first picture, read before anything is stored. */
export async function inspect(
  file: File,
): Promise<Pick<Recording, "kind" | "width" | "height" | "durationMs"> & { first: Blob }> {
  const toPicture = (canvas: OffscreenCanvas) =>
    canvas.convertToBlob({ type: "image/jpeg", quality: 0.82 });
  if (!file.type.startsWith("video/") && !/\.(mp4|mov|webm|m4v)$/i.test(file.name)) {
    const image = await createImageBitmap(file).catch(() => {
      throw new Error(`This browser can't open ${file.name}`);
    });
    const { width, height } = image;
    return { kind: "image", width, height, durationMs: null, first: await toPicture(shrink(image, width, height)) };
  }
  const { video, close } = await openVideo(file);
  try {
    const { videoWidth: width, videoHeight: height } = video;
    await seek(video, 0);
    return {
      kind: "video",
      width,
      height,
      durationMs: Math.round(video.duration * 1000),
      first: await toPicture(shrink(video, width, height)),
    };
  } finally {
    close();
  }
}

async function openVideo(file: Blob): Promise<{ video: HTMLVideoElement; close: () => void }> {
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = url;
  const close = () => {
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(url);
  };
  try {
    await event(video, "loadeddata");
    if (!Number.isFinite(video.duration)) {
      // Browser recordings carry no length; seeking past the end makes it known.
      video.currentTime = 1e7;
      await event(video, "seeked");
    }
    if (!video.videoWidth) throw new Error();
  } catch {
    close();
    throw new Error("This browser can't open that video. An MP4 usually works.");
  }
  return { video, close };
}

async function seek(video: HTMLVideoElement, seconds: number): Promise<void> {
  if (Math.abs(video.currentTime - seconds) < 0.001 && video.readyState >= 2) return;
  const done = event(video, "seeked");
  video.currentTime = seconds;
  await done;
}

const event = (video: HTMLVideoElement, name: string) =>
  new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("The video did not respond")), 20_000);
    video.addEventListener(name, () => (clearTimeout(timer), resolve()), { once: true });
    video.addEventListener("error", () => (clearTimeout(timer), reject(new Error())), { once: true });
  });

function shrink(source: CanvasImageSource, width: number, height: number): OffscreenCanvas {
  const scale = Math.min(PICTURE_SIDE / Math.max(width, height), 1);
  const canvas = new OffscreenCanvas(Math.round(width * scale), Math.round(height * scale));
  const context = canvas.getContext("2d");
  if (context) context.imageSmoothingQuality = "high";
  context?.drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

/** How much neighboring pixels differ: high for a crisp picture, low for a blurred one. */
function contrast({ width, height, pixels }: Gray): number {
  let sum = 1;
  for (let y = 1; y < height; y++)
    for (let x = 1; x < width; x++) {
      const at = y * width + x;
      sum += ((pixels[at] as number) - (pixels[at - 1] as number)) ** 2;
      sum += ((pixels[at] as number) - (pixels[at - width] as number)) ** 2;
    }
  return sum / (width * height);
}
