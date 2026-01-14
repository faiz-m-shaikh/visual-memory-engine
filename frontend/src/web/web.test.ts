import { expect, test } from "vitest";
import { onlyObjects } from "./boxes";
import { allThings, find, nameOf, remember } from "./memory";
import { withoutEchoes } from "./live";
import { type Gray, Movement, shiftBetween } from "./motion";
import { LABELS, rankedNames } from "./names";
import { type Sighting, Tracker } from "./tracking";
import type { Found, Item, Recording, State } from "./types";

const DAY = 86_400_000;
const unit = (index: number, other = 0): Float32Array => {
  const vector = new Float32Array(8);
  vector[index] = Math.sqrt(1 - other ** 2);
  vector[(index + 1) % 8] = other;
  return vector;
};

const EMPTY: State = { recordings: [], items: [], things: [], nextId: 1 };

/** Adds a finished recording showing things with the given looks. */
function film(state: State, day: number, things: [string, Float32Array][]): State {
  const id = state.nextId;
  const recording: Recording = {
    id,
    kind: "video",
    name: `clip-${id}.mp4`,
    capturedAt: new Date(Date.UTC(2026, 2, 1) + day * DAY).toISOString(),
    addedAt: "",
    width: 100,
    height: 100,
    durationMs: 1000,
    frames: [],
    status: "ready",
    error: null,
    progress: 1,
    sample: false,
  };
  const items = things.map(
    ([label, view], index): Item => ({
      id: id + 1 + index,
      recordingId: id,
      thingId: null,
      label,
      confidence: 0.8,
      certainty: 0.8,
      alternatives: [],
      firstMs: 0,
      lastMs: 500,
      segments: [],
      coverFrameId: 0,
      coverBox: { x1: 0, y1: 0, x2: 1, y2: 1 },
      dismissed: false,
      views: [view],
      looks: 5,
    }),
  );
  const next = {
    ...state,
    nextId: id + 1 + things.length,
    recordings: [...state.recordings, recording],
    items: [...state.items, ...items],
  };
  return remember(next, id);
}

const names = (things: ReturnType<typeof allThings>) => things.map(nameOf);

test("the same thing is recognized in another recording, and two alike stay two", () => {
  let state = film(EMPTY, 0, [["camera", unit(0)], ["mug", unit(2)], ["mug", unit(2)]]);
  state = film(state, 1, [["camera", unit(0, 0.4)]]);
  const things = allThings(state);
  expect(things).toHaveLength(3);
  expect(things[0]?.sightings).toHaveLength(2);
  expect(things[0]?.sightings[0]?.recording.id).toBe(8);
});

test("people are never linked", () => {
  expect(allThings(film(EMPTY, 0, [["person", unit(0)]]))).toHaveLength(0);
});

test.each([
  ["Where did I leave my camera?", ["camera"]],
  ["where are the mugs", ["mug"]],
  ["shades", ["sunglasses"]],
  ["unicorn", []],
])("%s", (question, expected) => {
  let state = film(EMPTY, 0, [["camera", unit(0)], ["mug", unit(2)], ["sunglasses", unit(4)]]);
  state = film(state, 1, [["camera", unit(0)], ["sunglasses", unit(4)]]);
  expect(names(find(state, question))).toEqual(expected);
});

function found(label: string, box: [number, number, number, number], confidence = 0.6, look = 0): Found {
  const [x1, y1, x2, y2] = box;
  const scores = Float32Array.from(LABELS, (one) => (one === label ? 0.6 : 0.3));
  return { box: { x1, y1, x2, y2 }, confidence, names: scores, look: unit(look) };
}

test("parts and pictured people are left out, things on furniture are not", () => {
  const kept = (things: Found[]) =>
    onlyObjects(things).map(({ names: scores }) => rankedNames(scores, 1)[0]?.[0]);
  const whole: [number, number, number, number] = [0.1, 0.1, 0.9, 0.9];
  const part: [number, number, number, number] = [0.3, 0.3, 0.5, 0.5];
  expect(kept([found("radio", whole, 0.8), found("speaker", part)])).toEqual(["radio"]);
  expect(kept([found("desk", whole, 0.8), found("speaker", part)])).toEqual(["desk", "speaker"]);
  expect(kept([found("picture frame", whole), found("person", part, 0.9)])).toEqual(["picture frame"]);
  expect(kept([found("wall", whole)])).toEqual([]);
});

test("one object seen in many pictures becomes one track with an agreed name", () => {
  const tracker = new Tracker();
  const labels = ["mug", "vase", "mug", "mug", "mug"];
  labels.forEach((label, index) => {
    const x = 0.1 + index * 0.1;
    const sighting: Sighting = {
      frameId: index,
      ms: index * 400,
      sharpness: 1,
      found: found(label, [x, 0.4, x + 0.2, 0.6]),
    };
    tracker.observe([sighting], index ? { dx: 0.1, dy: 0 } : { dx: 0, dy: 0 });
  });
  const tracks = tracker.finish();
  expect(tracks).toHaveLength(1);
  expect(tracks[0]?.names[0]?.[0]).toBe("mug");
  expect(tracks[0]?.segments[0]).toHaveLength(5);
});

/** A smooth pattern, moved by a possibly fractional number of pixels. */
function pattern(shift: number, seed = 0): Gray {
  const [width, height] = [112, 63];
  const pixels = new Uint8ClampedArray(width * height);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const at = x - shift;
      pixels[y * width + x] =
        128 + 50 * Math.sin(at / 7 + seed) + 40 * Math.sin(y / 5 + at / 11) + 30 * Math.cos(at / 3 - y / 9 + seed);
    }
  return { width, height, pixels };
}

test("camera movement is measured, however slow, and a cut is noticed", () => {
  expect((shiftBetween(pattern(0), pattern(9))?.dx ?? 0) * 112).toBeCloseTo(9, 0);
  const movement = new Movement();
  let total = 0;
  for (let step = 0; step <= 60; step++) total += (movement.next(pattern(step * 0.3))?.dx ?? 0) * 112;
  expect(Math.abs(total - 18)).toBeLessThan(1);
  const bright = pattern(0);
  expect(shiftBetween(bright, { ...bright, pixels: bright.pixels.map((v) => (v > 128 ? 0 : 255)) })).toBeNull();
});

test("an object followed twice for a moment is shown once", () => {
  const box = { x1: 0.1, y1: 0.1, x2: 0.5, y2: 0.5 };
  const names: [string, number][] = [["mug", 0.9]];
  const seen = { box, names, misses: 0, thingId: 7 };
  const old = { ...seen, box: { x1: 0.2, y1: 0.1, x2: 0.6, y2: 0.5 }, misses: 1 };
  const twin = { ...seen, box: { x1: 0.7, y1: 0.1, x2: 0.9, y2: 0.5 }, thingId: null };
  expect(withoutEchoes([old, seen, twin])).toEqual([seen, twin]);
});
