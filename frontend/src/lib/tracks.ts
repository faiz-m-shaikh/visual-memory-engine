import type { Box, PathPoint, TrackedItem } from "@/api/types";

/** A box stays up this long past either end of its path, so brief gaps don't flicker. */
const LINGER_MS = 120;

/** Where an object is at a moment of the video, or null while it is out of view. */
export function boxAt(segments: PathPoint[][], ms: number): Box | null {
  for (const segment of segments) {
    const first = segment[0];
    const last = segment[segment.length - 1];
    if (!first || !last || ms < first[0] - LINGER_MS || ms > last[0] + LINGER_MS) continue;
    if (ms <= first[0]) return toBox(first);
    if (ms >= last[0]) return toBox(last);
    let low = 0;
    let high = segment.length - 1;
    while (high - low > 1) {
      const middle = (low + high) >> 1;
      if ((segment[middle] as PathPoint)[0] <= ms) low = middle;
      else high = middle;
    }
    const from = segment[low] as PathPoint;
    const to = segment[high] as PathPoint;
    const share = (ms - from[0]) / Math.max(to[0] - from[0], 1);
    const mix = (index: 1 | 2 | 3 | 4) => from[index] + (to[index] - from[index]) * share;
    return { x1: mix(1), y1: mix(2), x2: mix(3), y2: mix(4) };
  }
  return null;
}

const toBox = ([, x1, y1, x2, y2]: PathPoint): Box => ({ x1, y1, x2, y2 });

/** The name alone when the detector is confident, else marked as a guess. */
export const isGuess = (item: Pick<TrackedItem, "certainty" | "renamed">) =>
  !item.renamed && item.certainty < 0.5;
