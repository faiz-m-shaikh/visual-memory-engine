import type { Model } from "@/api/types";
import type { Reply, Request } from "./vision.worker";
import type { Found } from "./types";

const CACHE = "vision-models-v3";
const FILES = [
  { key: "detector", role: "detector", name: "OWLv2", license: "Apache-2.0", size: 90511158 },
  { key: "embedder", role: "embedder", name: "OpenCLIP", license: "MIT", size: 88676601 },
] as const;
type Key = (typeof FILES)[number]["key"];

const urlOf = (key: Key) => `${import.meta.env.BASE_URL}models/${key}.onnx`;

type Stage = "missing" | "downloading" | "ready" | "failed";
const progress: Record<Key, number> = { detector: 0, embedder: 0 };
let stage: Stage = "missing";
let problem: string | null = null;
let starting: Promise<void> | null = null;

/** Omit that keeps the members of a union apart. */
type Without<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;

let worker: Worker | null = null;
let lastId = 0;
const waiting = new Map<number, { resolve: (reply: Reply & { ok: true }) => void; reject: (error: Error) => void }>();

function send(request: Without<Request, "id">, transfer: Transferable[]) {
  if (!worker) {
    worker = new Worker(new URL("./vision.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = ({ data }: MessageEvent<Reply>) => {
      const caller = waiting.get(data.id);
      waiting.delete(data.id);
      if (data.ok) caller?.resolve(data);
      else caller?.reject(new Error(data.error));
    };
    worker.onerror = () => {
      for (const caller of waiting.values()) caller.reject(new Error("The vision worker stopped"));
      waiting.clear();
    };
  }
  const id = ++lastId;
  return new Promise<Reply & { ok: true }>((resolve, reject) => {
    waiting.set(id, { resolve, reject });
    worker?.postMessage({ ...request, id }, transfer);
  });
}

export const isReady = () => stage === "ready";

/** What the models see in a picture. The bitmap is used up. */
export async function look(picture: ImageBitmap): Promise<Found[]> {
  const { found } = await send({ type: "look", picture }, [picture]);
  return found ?? [];
}

/** Starts the models, downloading them the first time. */
export function start(): Promise<void> {
  starting ??= (async () => {
    stage = "downloading";
    problem = null;
    try {
      const [detector, embedder] = await Promise.all(FILES.map(({ key, size }) => fetchModel(key, size)));
      if (!detector || !embedder) throw new Error("The models could not be downloaded");
      await send({ type: "load", detector, embedder }, [detector, embedder]);
      stage = "ready";
    } catch (error) {
      stage = "failed";
      problem = error instanceof Error ? error.message : "The models could not be started";
      starting = null;
      throw error;
    }
  })();
  return starting;
}

async function fetchModel(key: Key, size: number): Promise<ArrayBuffer> {
  const url = urlOf(key);
  const cache = "caches" in self ? await caches.open(CACHE) : null;
  const known = await cache?.match(url);
  if (known) {
    progress[key] = size;
    return known.arrayBuffer();
  }
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error("The models could not be downloaded");
  const bytes = new Uint8Array(size);
  const reader = response.body.getReader();
  let at = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > size) throw new Error("The download was not what was expected");
    bytes.set(value, at);
    at += value.length;
    progress[key] = at;
  }
  if (at !== size) throw new Error("The download was cut short. Try again.");
  // Losing the copy only means downloading again; a full disk should not stop anything.
  await cache?.put(url, new Response(bytes)).catch(() => {});
  return bytes.buffer;
}

/** In the shape the download notice expects. */
export const models = (): Model[] =>
  FILES.map(({ key, role, name, license, size }) => ({
    key,
    role,
    name,
    license,
    description: "",
    size_bytes: size,
    active: true,
    state: stage,
    downloaded_bytes: progress[key],
    error: problem,
  }));
