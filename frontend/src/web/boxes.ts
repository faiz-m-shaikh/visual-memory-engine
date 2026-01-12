import type { Box } from "@/api/types";
import type { Found, Vector } from "./types";
import { bestName, hasParts, isAlive, isItem, showsPictures } from "./names";

const INSIDE = 0.85;
const IN_FRONT_CONFIDENCE = 0.55;

export const area = (box: Box) => (box.x2 - box.x1) * (box.y2 - box.y1);

function overlap(a: Box, b: Box): number {
  const width = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
  const height = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  return Math.max(width, 0) * Math.max(height, 0);
}

export function iou(a: Box, b: Box): number {
  const shared = overlap(a, b);
  return shared / (area(a) + area(b) - shared || 1);
}

export const shareInside = (inner: Box, outer: Box) => overlap(inner, outer) / (area(inner) || 1);
export const isInside = (inner: Box, outer: Box) => shareInside(inner, outer) >= INSIDE;
export const visibleShare = (box: Box) => shareInside(box, { x1: 0, y1: 0, x2: 1, y2: 1 });

export const move = (box: Box, dx: number, dy: number): Box => ({
  x1: box.x1 + dx,
  y1: box.y1 + dy,
  x2: box.x2 + dx,
  y2: box.y2 + dy,
});

const limit = (value: number) => Math.min(Math.max(value, 0), 1);
export const clip = (box: Box): Box => ({
  x1: limit(box.x1),
  y1: limit(box.y1),
  x2: limit(box.x2),
  y2: limit(box.y2),
});

export function dot(a: Vector, b: Vector): number {
  let sum = 0;
  for (let index = 0; index < a.length; index++) sum += (a[index] as number) * (b[index] as number);
  return sum;
}

const PART_SHARE = 0.6;

/** A clock's bell or a radio's speaker, as opposed to a cup on a table. */
export const isPart = (
  part: { box: Box; confidence: number },
  whole: { box: Box; confidence: number },
  label: string,
) =>
  hasParts(label) &&
  area(part.box) < area(whole.box) * PART_SHARE &&
  part.confidence < whole.confidence;

/** Leave out walls and shadows, pieces of other things, and what is only in a picture. */
export function onlyObjects(found: Found[]): Found[] {
  const named = found.map((one) => ({ one, label: bestName(one.names) }));
  return named
    .filter(({ one, label }) => {
      if (!isItem(label)) return false;
      return !named.some((other) => {
        if (other.one === one || area(other.one.box) < area(one.box) * 1.3) return false;
        if (!isInside(one.box, other.one.box)) return false;
        if (other.label === label) return true;
        if (showsPictures(other.label))
          return isAlive(label) || one.confidence < IN_FRONT_CONFIDENCE;
        return isPart(one, other.one, other.label);
      });
    })
    .map(({ one }) => one);
}
