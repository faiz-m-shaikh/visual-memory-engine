import type { Box } from "@/api/types";

export interface Placed<T> {
  item: T;
  width: number;
}

export interface Row<T> {
  items: Placed<T>[];
  height: number;
}

/**
 * Lay items out in rows that fill `width` exactly while keeping every photo's own
 * proportions. Rows close greedily once their natural height drops to `target`.
 */
export function justifyRows<T>(
  items: readonly T[],
  aspectOf: (item: T) => number,
  width: number,
  target: number,
  gap: number,
): Row<T>[] {
  if (width <= 0) return [];
  const rows: Row<T>[] = [];
  let pending: T[] = [];
  let aspects = 0;

  const close = (height: number) => {
    rows.push({
      height,
      items: pending.map((item) => ({ item, width: height * clampAspect(aspectOf(item)) })),
    });
    pending = [];
    aspects = 0;
  };

  for (const item of items) {
    pending.push(item);
    aspects += clampAspect(aspectOf(item));
    const height = (width - gap * (pending.length - 1)) / aspects;
    if (height <= target) close(height);
  }
  // Stretching a short last row would make its photos larger than all the others.
  if (pending.length) close(target);
  return rows;
}

/** Panoramas and tall screenshots are cropped in the grid rather than dominating a row. */
const clampAspect = (aspect: number) => Math.min(Math.max(aspect, 0.5), 2.6);

export interface CropWindow {
  left: number;
  top: number;
  width: number;
  height: number;
}

/**
 * The part of an image to show for an object: a square around its box with some
 * context, as fractions of the image, shifted to stay inside it.
 */
export function cropWindow(box: Box, width: number, height: number, context = 0.15): CropWindow {
  const boxWidth = (box.x2 - box.x1) * width;
  const boxHeight = (box.y2 - box.y1) * height;
  const side = Math.min(Math.max(boxWidth, boxHeight) * (1 + 2 * context), Math.min(width, height));
  const place = (from: number, to: number, size: number) =>
    Math.min(Math.max(((from + to) / 2) * size - side / 2, 0), size - side) / size;
  return {
    left: place(box.x1, box.x2, width),
    top: place(box.y1, box.y2, height),
    width: side / width,
    height: side / height,
  };
}
