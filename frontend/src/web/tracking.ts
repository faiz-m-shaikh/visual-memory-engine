import type { Box, PathPoint } from "@/api/types";
import { area, clip, dot, iou, isInside, isPart, move, visibleShare } from "./boxes";
import { averageScores, isAlive, rankedNames, showsPictures } from "./names";
import type { Found } from "./types";

const MAX_MISSES = 2;
const MIN_VISIBLE = 0.3;
const MIN_MATCH = 0.35;
/** Looks run from about 0.6 for unrelated objects to 1. */
const LOOK_FLOOR = 0.6;
const SAME_LOOK = 0.9;
const LONE_SIGHTING_CONFIDENCE = 0.5;
const LARGE_AREA = 0.3;
const IN_FRONT_CONFIDENCE = 0.55;
const EDGE = 0.01;
const ALTERNATIVES = 5;

export interface Sighting {
  frameId: number;
  ms: number;
  sharpness: number;
  found: Found;
}

export interface Track {
  sightings: Sighting[];
  segments: PathPoint[][];
  names: [string, number][];
}

interface Active {
  sightings: Sighting[];
  box: Box;
  misses: number;
}

/**
 * Joins what was found in the pictures of one recording into the objects it shows.
 * This is the same idea as `indexing/tracking.py`, with whole-picture motion instead of
 * optical flow per object.
 */
export class Tracker {
  private active: Active[] = [];
  private finished: Active[] = [];
  private pictures = 0;

  /** `shift` is how the picture moved since the last call; null when the scene changed. */
  observe(sightings: Sighting[], shift: { dx: number; dy: number } | null): void {
    this.pictures++;
    if (!shift) {
      this.finished.push(...this.active);
      this.active = [];
    } else for (const track of this.active) track.box = move(track.box, shift.dx, shift.dy);

    const matched = pair(this.active, sightings, (track, sighting) => {
      const overlap = iou(clip(track.box), sighting.found.box);
      if (overlap < 0.1) return 0;
      const look = dot(last(track).found.look, sighting.found.look);
      return 0.6 * overlap + (0.4 * Math.max(look - LOOK_FLOOR, 0)) / (1 - LOOK_FLOOR);
    });
    const fresh = sightings.filter((sighting) => ![...matched.values()].includes(sighting));
    this.active = this.active.filter((track) => {
      const sighting = matched.get(track);
      if (sighting) {
        track.sightings.push(sighting);
        track.box = sighting.found.box;
        track.misses = 0;
        return true;
      }
      track.misses++;
      const lost = track.misses > MAX_MISSES || visibleShare(track.box) < MIN_VISIBLE;
      if (lost) this.finished.push(track);
      return !lost;
    });
    for (const sighting of fresh)
      this.active.push({ sightings: [sighting], box: sighting.found.box, misses: 0 });
  }

  finish(): Track[] {
    const pieces = [...this.finished, ...this.active].sort(
      (a, b) => first(a).ms - first(b).ms,
    );
    const tracks: Track[] = [];
    for (const { sightings } of pieces) {
      const piece = toTrack(sightings);
      const earlier = tracks.findLast((track) => isSameObject(track, piece));
      if (!earlier) tracks.push(piece);
      else {
        earlier.sightings.push(...piece.sightings);
        earlier.segments.push(...piece.segments);
        earlier.names = agreeOnName(earlier.sightings);
      }
    }
    const needed = this.pictures >= 4 ? 2 : 1;
    const steady = tracks.filter(
      (track) =>
        track.names.length > 0 &&
        (track.sightings.length >= needed || confidenceOf(track) >= LONE_SIGHTING_CONFIDENCE),
    );
    return steady.filter((track) => !steady.some((other) => belongsTo(track, other)));
  }
}

/** Pairs up two lists greedily, best match first, each entry used at most once. */
export function pair<A, B>(
  left: readonly A[],
  right: readonly B[],
  score: (a: A, b: B) => number,
  atLeast = MIN_MATCH,
): Map<A, B> {
  const options = left
    .flatMap((a) => right.map((b) => ({ a, b, value: score(a, b) })))
    .filter(({ value }) => value >= atLeast)
    .sort((x, y) => y.value - x.value);
  const pairs = new Map<A, B>();
  const used = new Set<B>();
  for (const { a, b } of options) {
    if (pairs.has(a) || used.has(b)) continue;
    pairs.set(a, b);
    used.add(b);
  }
  return pairs;
}

/** The clearest view: sure, sharp and not cut off by the edge of the picture. */
export const coverOf = (track: Track) =>
  track.sightings.reduce((best, one) => (clarity(one) > clarity(best) ? one : best));

export function confidenceOf(track: Track): number {
  const best = track.sightings
    .map(({ found }) => found.confidence)
    .sort((a, b) => b - a)
    .slice(0, 3);
  return best.reduce((sum, value) => sum + value, 0) / best.length;
}

const first = (track: Active) => track.sightings[0] as Sighting;
const last = (track: Active) => track.sightings[track.sightings.length - 1] as Sighting;

function toTrack(sightings: Sighting[]): Track {
  const path = sightings.map(({ ms, found: { box } }): PathPoint => [ms, box.x1, box.y1, box.x2, box.y2]);
  return { sightings, segments: [path], names: agreeOnName(sightings) };
}

const agreeOnName = (sightings: Sighting[]) =>
  rankedNames(
    averageScores(sightings.map((one) => ({ names: one.found.names, weight: clarity(one) }))),
    ALTERNATIVES,
  );

function clarity({ found: { box, confidence }, sharpness }: Sighting): number {
  const cutOff = box.x1 < EDGE || box.y1 < EDGE || box.x2 > 1 - EDGE || box.y2 > 1 - EDGE;
  return confidence * (cutOff ? 0.6 : 1) * sharpness ** 0.25;
}

/** Whether an object that left the view is the one that came back. */
function isSameObject(earlier: Track, later: Track): boolean {
  const end = earlier.segments.at(-1)?.at(-1)?.[0] ?? 0;
  const start = later.segments[0]?.[0]?.[0] ?? 0;
  if (end >= start || earlier.names[0]?.[0] !== later.names[0]?.[0]) return false;
  const [before, after] = [coverOf(earlier).found, coverOf(later).found];
  // Furniture this large never fits in view, so its looks change along the way.
  const large = Math.min(area(before.box), area(after.box)) > LARGE_AREA;
  return large || dot(before.look, after.look) >= SAME_LOOK;
}

/** Whether something is only a part of another thing, or only shown in it. */
function belongsTo(track: Track, other: Track): boolean {
  if (track === other) return false;
  const cover = coverOf(track);
  const around = other.sightings.find(({ ms }) => ms === cover.ms)?.found.box;
  if (!around || area(around) <= area(cover.found.box)) return false;
  if (!isInside(cover.found.box, around)) return false;
  const label = track.names[0]?.[0] ?? "";
  const holder = other.names[0]?.[0] ?? "";
  if (label === holder) return true;
  const confidence = confidenceOf(track);
  const part = { box: cover.found.box, confidence };
  if (isPart(part, { box: around, confidence: confidenceOf(other) }, holder)) return true;
  const shows = other.names.slice(0, 3).some(([name]) => showsPictures(name));
  return shows && (isAlive(label) || confidence < IN_FRONT_CONFIDENCE);
}
