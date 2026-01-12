/// <reference lib="webworker" />
import * as ort from "onnxruntime-web/webgpu";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url";
import type { Box } from "@/api/types";
import { iou } from "./boxes";
import type { Found } from "./types";

// GitHub Pages cannot send the headers that threads need.
ort.env.logLevel = "error";
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = { wasm: wasmUrl };

const DETECTOR_SIDE = 640;
const EMBEDDER_SIDE = 224;
const MEAN = [0.48145466, 0.4578275, 0.40821073] as const;
const STD = [0.26862954, 0.26130258, 0.27577711] as const;
const CONFIDENCE_EXPONENT = 0.65;
const MIN_CONFIDENCE = 0.35;
const MAX_OVERLAP = 0.5;
const MAX_OBJECTS = 16;
/** Some surroundings help CLIP, which was trained on photos rather than cutouts. */
const CONTEXT = 0.12;

export type Request =
  | { id: number; type: "load"; detector: ArrayBuffer; embedder: ArrayBuffer }
  | { id: number; type: "look"; picture: ImageBitmap };
export type Reply =
  | { id: number; ok: true; found?: Found[] }
  | { id: number; ok: false; error: string };

let detector: ort.InferenceSession;
let embedder: ort.InferenceSession;

interface MaybeGpu {
  gpu?: { requestAdapter(): Promise<{ features: Set<string> } | null> };
}

async function load(detectorFile: ArrayBuffer, embedderFile: ArrayBuffer): Promise<void> {
  const adapter = await (navigator as MaybeGpu).gpu?.requestAdapter().catch(() => null);
  // The models compute in half precision, which a few older graphics chips lack.
  const gpu = adapter?.features.has("shader-f16");
  const executionProviders = gpu ? ["webgpu", "wasm"] : ["wasm"];
  detector = await ort.InferenceSession.create(detectorFile, { executionProviders });
  embedder = await ort.InferenceSession.create(embedderFile, { executionProviders });
}

async function look(picture: ImageBitmap): Promise<Found[]> {
  const { width, height } = picture;
  const scale = DETECTOR_SIDE / Math.max(width, height);
  const canvas = new OffscreenCanvas(DETECTOR_SIDE, DETECTOR_SIDE);
  const context = drawing(canvas);
  context.fillStyle = "rgb(128 128 128)";
  context.fillRect(0, 0, DETECTOR_SIDE, DETECTOR_SIDE);
  context.drawImage(picture, 0, 0, width * scale, height * scale);
  const pixels = toTensor(context, DETECTOR_SIDE);
  const output = await detector.run({
    pixels: new ort.Tensor("float32", pixels, [1, 3, DETECTOR_SIDE, DETECTOR_SIDE]),
  });
  const kept = choose(output, (width * scale) / DETECTOR_SIDE, (height * scale) / DETECTOR_SIDE);
  if (!kept.length) return [];

  const crop = new OffscreenCanvas(EMBEDDER_SIDE, EMBEDDER_SIDE);
  const cropContext = drawing(crop);
  const batch = new Float32Array(kept.length * 3 * EMBEDDER_SIDE ** 2);
  kept.forEach(({ box }, index) => {
    const [x, y, side] = square(box, width, height);
    cropContext.drawImage(picture, x, y, side, side, 0, 0, EMBEDDER_SIDE, EMBEDDER_SIDE);
    batch.set(toTensor(cropContext, EMBEDDER_SIDE), index * 3 * EMBEDDER_SIDE ** 2);
  });
  const embedded = await embedder.run({
    pixels: new ort.Tensor("float32", batch, [kept.length, 3, EMBEDDER_SIDE, EMBEDDER_SIDE]),
  });
  return kept.map(({ box, confidence, names, look: seen }, index) => {
    const second = row(embedded["cosine"], index);
    return {
      box,
      confidence,
      look: seen,
      // The two models are wrong about different things, so their opinions are added.
      names: names.map((value, at) => value + (second[at] as number)),
    };
  });
}

interface Candidate {
  box: Box;
  confidence: number;
  names: Float32Array;
  look: Float32Array;
}

/** Real objects score well both on being a thing and on having a name. */
function choose(output: ort.InferenceSession.ReturnType, spanX: number, spanY: number): Candidate[] {
  const objectness = output["objectness"]?.data as Float32Array;
  const named = output["named"]?.data as Float32Array;
  const limit = (value: number) => Math.min(Math.max(value, 0), 1);
  const candidates = [...objectness]
    .map((score, index) => {
      const [cx, cy, w, h] = row(output["boxes"], index) as unknown as [number, number, number, number];
      const box = {
        x1: limit((cx - w / 2) / spanX),
        y1: limit((cy - h / 2) / spanY),
        x2: limit((cx + w / 2) / spanX),
        y2: limit((cy + h / 2) / spanY),
      };
      return { index, box, confidence: Math.sqrt(score * (named[index] as number)) ** CONFIDENCE_EXPONENT };
    })
    .filter(({ box, confidence }) => confidence >= MIN_CONFIDENCE && box.x2 > box.x1 && box.y2 > box.y1)
    .sort((a, b) => b.confidence - a.confidence);
  const kept: typeof candidates = [];
  for (const candidate of candidates)
    if (kept.every((other) => iou(candidate.box, other.box) < MAX_OVERLAP)) kept.push(candidate);
  return kept.slice(0, MAX_OBJECTS).map(({ index, box, confidence }) => ({
    box,
    confidence: Math.min(confidence, 1),
    names: row(output["cosine"], index),
    look: row(output["embedded"], index),
  }));
}

function row(tensor: ort.Tensor | undefined, index: number): Float32Array {
  if (!tensor) throw new Error("The model did not return what was expected");
  const length = tensor.dims[tensor.dims.length - 1] as number;
  return (tensor.data as Float32Array).slice(index * length, (index + 1) * length);
}

/** The square around a box, moved rather than shrunk to stay inside the picture. */
function square(box: Box, width: number, height: number): [number, number, number] {
  const longest = Math.max((box.x2 - box.x1) * width, (box.y2 - box.y1) * height);
  const side = Math.max(Math.min(longest * (1 + 2 * CONTEXT), width, height), 1);
  const place = (from: number, to: number, size: number) =>
    Math.min(Math.max(((from + to) / 2) * size - side / 2, 0), size - side);
  return [place(box.x1, box.x2, width), place(box.y1, box.y2, height), side];
}

function drawing(canvas: OffscreenCanvas): OffscreenCanvasRenderingContext2D {
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("Canvas is not available");
  context.imageSmoothingQuality = "high";
  return context;
}

function toTensor(context: OffscreenCanvasRenderingContext2D, side: number): Float32Array {
  const { data } = context.getImageData(0, 0, side, side);
  const count = side * side;
  const tensor = new Float32Array(count * 3);
  for (let channel = 0; channel < 3; channel++) {
    const mean = MEAN[channel] as number;
    const std = STD[channel] as number;
    for (let index = 0; index < count; index++)
      tensor[channel * count + index] = ((data[index * 4 + channel] as number) / 255 - mean) / std;
  }
  return tensor;
}

async function answer(data: Request): Promise<void> {
  let reply: Reply;
  try {
    if (data.type === "load") {
      await load(data.detector, data.embedder);
      reply = { id: data.id, ok: true };
    } else {
      reply = { id: data.id, ok: true, found: await look(data.picture) };
      data.picture.close();
    }
  } catch (error) {
    reply = { id: data.id, ok: false, error: error instanceof Error ? error.message : String(error) };
  }
  self.postMessage(reply);
}

// One at a time: a model cannot run twice at once, and the live camera and a recording
// being analyzed may both be asking.
let queue = Promise.resolve();
self.onmessage = ({ data }: MessageEvent<Request>) => {
  queue = queue.then(() => answer(data));
};
