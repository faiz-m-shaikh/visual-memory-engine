import type { Box, MediaKind, PathPoint } from "@/api/types";
import type { Item, State, Vector } from "./types";

const SAMPLES = `${import.meta.env.BASE_URL}assets/samples`;
const DATABASE = "visual-memory-4";
/** Ids from here on belong to the visitor, so the samples can grow without clashes. */
const FIRST_OWN_ID = 100_000;
const VIEW_LENGTH = 512;

interface SampleFile {
  recordings: {
    id: number;
    kind: MediaKind;
    name: string;
    minutesAgo: number;
    width: number;
    height: number;
    durationMs: number | null;
    frames: { id: number; ms: number }[];
  }[];
  items: {
    id: number;
    recordingId: number;
    thingId: number | null;
    name: string | null;
    label: string;
    confidence: number;
    certainty: number;
    alternatives: string[];
    firstMs: number;
    lastMs: number;
    segments: PathPoint[][];
    coverFrameId: number;
    coverBox: [number, number, number, number];
    views: string;
    looks: number;
  }[];
}

let state: State | null = null;
let loading: Promise<State> | null = null;
/** Addresses for the visitor's own pictures, which live in the browser's database. */
const urls = new Map<string, string>();

export function getState(): Promise<State> {
  if (state) return Promise.resolve(state);
  loading ??= load().then((loaded) => (state = loaded));
  return loading;
}

/** Changes happen one after another on the latest state and are saved right away. */
export async function change(update: (current: State) => State): Promise<State> {
  await getState();
  const next = update(state as State);
  state = next;
  await write("values", "state", next);
  return next;
}

export async function saveFile(name: string, file: Blob): Promise<void> {
  await write("files", name, file);
  urls.set(name, URL.createObjectURL(file));
}

export const readFile = (name: string) => read<Blob>("files", name);

export async function dropFiles(names: string[]): Promise<void> {
  for (const name of names) {
    const url = urls.get(name);
    if (url) URL.revokeObjectURL(url);
    urls.delete(name);
    await write("files", name, undefined);
  }
}

export const frameUrl = (id: number) =>
  id < FIRST_OWN_ID ? `${SAMPLES}/frames/${id}.jpg` : (urls.get(`frame-${id}`) ?? "");

export function recordingUrl(id: number): string {
  const sample = state?.recordings.find((one) => one.id === id && one.sample);
  return sample ? `${SAMPLES}/${sample.name}` : (urls.get(`recording-${id}`) ?? "");
}

/** Forget what was added and go back to the examples. */
export async function startOver(): Promise<void> {
  await dropFiles([...urls.keys()]);
  const fresh = await loadSamples();
  await change(() => fresh);
}

const EMPTY: State = { recordings: [], items: [], things: [], nextId: FIRST_OWN_ID };

async function load(): Promise<State> {
  const saved = await read<State>("values", "state").catch(() => undefined);
  if (!saved) return loadSamples();
  const names = saved.recordings
    .filter((recording) => !recording.sample)
    .flatMap(({ id, frames }) => [`recording-${id}`, ...frames.map((frame) => `frame-${frame.id}`)]);
  for (const name of names) {
    const file = await readFile(name);
    if (file) urls.set(name, URL.createObjectURL(file));
  }
  return {
    ...saved,
    // A closed tab leaves work half done; begin those again.
    recordings: saved.recordings.map((one) =>
      one.status === "analyzing" ? { ...one, status: "waiting", progress: 0 } : one,
    ),
  };
}

async function loadSamples(): Promise<State> {
  const response = await fetch(`${SAMPLES}/samples.json`);
  if (!response.ok) return EMPTY;
  const file = (await response.json()) as SampleFile;
  const now = Date.now();
  const names = new Map<number, string | null>();
  for (const { thingId, name } of file.items) if (thingId !== null) names.set(thingId, name);
  return {
    nextId: FIRST_OWN_ID,
    things: [...names].map(([id, name]) => ({ id, name })),
    recordings: file.recordings.map(({ minutesAgo, ...recording }) => {
      const at = new Date(now - minutesAgo * 60_000).toISOString();
      return { ...recording, capturedAt: at, addedAt: at, status: "ready", error: null, progress: 1, sample: true };
    }),
    items: file.items.map(
      ({ views, coverBox: [x1, y1, x2, y2], ...item }): Item => ({
        ...item,
        coverBox: { x1, y1, x2, y2 } satisfies Box,
        dismissed: false,
        views: unpack(views),
      }),
    ),
  };
}

/** Views are stored as signed bytes; restore them to unit length. */
function unpack(text: string): Vector[] {
  const bytes = new Int8Array(Uint8Array.from(atob(text), (char) => char.charCodeAt(0)).buffer);
  const views: Vector[] = [];
  for (let start = 0; start < bytes.length; start += VIEW_LENGTH) {
    const view = Float32Array.from(bytes.subarray(start, start + VIEW_LENGTH));
    const length = Math.hypot(...view);
    views.push(view.map((value) => value / length));
  }
  return views;
}

// --- IndexedDB --------------------------------------------------------------------

type Table = "values" | "files";
let database: Promise<IDBDatabase> | null = null;

function openDatabase(): Promise<IDBDatabase> {
  database ??= new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE, 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore("values");
      request.result.createObjectStore("files");
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error("Storage is not available"));
  });
  return database;
}

async function read<T>(table: Table, key: string): Promise<T | undefined> {
  const request = (await openDatabase()).transaction(table).objectStore(table).get(key);
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result as T | undefined);
    request.onerror = () => reject(request.error ?? new Error("Storage could not be read"));
  });
}

async function write(table: Table, key: string, value: unknown): Promise<void> {
  const transaction = (await openDatabase()).transaction(table, "readwrite");
  if (value === undefined) transaction.objectStore(table).delete(key);
  else transaction.objectStore(table).put(value, key);
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onabort = () =>
      reject(new Error("There is no room left for this in the browser's storage"));
  });
}
