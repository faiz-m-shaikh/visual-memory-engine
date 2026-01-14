/** A tiny grayscale copy of a picture, for working out how the camera moved. */
export interface Gray {
  width: number;
  height: number;
  pixels: Uint8ClampedArray;
}

const WIDTH = 112;
const MAX_SHIFT_SHARE = 0.3;
const REANCHOR_AT = 0.12;
/** Above this average difference, even the best alignment is a different scene. */
const CUT_DIFFERENCE = 34;

export function toGray(source: CanvasImageSource, width: number, height: number): Gray {
  const small = { width: WIDTH, height: Math.max(Math.round((WIDTH * height) / width), 1) };
  const canvas = new OffscreenCanvas(small.width, small.height);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("Canvas is not available");
  context.drawImage(source, 0, 0, small.width, small.height);
  const { data } = context.getImageData(0, 0, small.width, small.height);
  const pixels = new Uint8ClampedArray(small.width * small.height);
  for (let index = 0; index < pixels.length; index++) {
    const at = index * 4;
    pixels[index] =
      (data[at] as number) * 0.299 + (data[at + 1] as number) * 0.587 + (data[at + 2] as number) * 0.114;
  }
  return { ...small, pixels };
}

/**
 * How far the picture moved between two moments, as shares of its size. Tries shifts
 * around the best guess so far, first coarsely and then exactly. Null for a new scene.
 */
export function shiftBetween(before: Gray, after: Gray): { dx: number; dy: number } | null {
  if (before.width !== after.width || before.height !== after.height) return null;
  const reachX = Math.round(before.width * MAX_SHIFT_SHARE);
  const reachY = Math.round(before.height * MAX_SHIFT_SHARE);
  let best = { x: 0, y: 0, cost: difference(before, after, 0, 0) };
  const consider = (x: number, y: number) => {
    if (Math.abs(x) > reachX || Math.abs(y) > reachY) return;
    // A slight preference for small movements settles ties on blank walls.
    const cost = difference(before, after, x, y) + 0.04 * (Math.abs(x) + Math.abs(y));
    if (cost < best.cost) best = { x, y, cost };
  };
  for (let y = -reachY; y <= reachY; y += 3) for (let x = -reachX; x <= reachX; x += 3) consider(x, y);
  const { x: aroundX, y: aroundY } = best;
  for (let y = -2; y <= 2; y++) for (let x = -2; x <= 2; x++) consider(aroundX + x, aroundY + y);
  if (best.cost > CUT_DIFFERENCE) return null;
  // Slow movements are less than a pixel here, so estimate where between pixels it lies.
  const at = (x: number, y: number) => difference(before, after, x, y);
  const middle = at(best.x, best.y);
  const x = best.x + lowest(at(best.x - 1, best.y), middle, at(best.x + 1, best.y));
  const y = best.y + lowest(at(best.x, best.y - 1), middle, at(best.x, best.y + 1));
  return { dx: x / before.width, dy: y / before.height };
}

/** Where a V-shaped valley through three neighboring values has its bottom. */
function lowest(left: number, middle: number, right: number): number {
  const steepest = Math.max(left, right) - middle;
  if (!Number.isFinite(steepest) || steepest <= 0) return 0;
  return Math.max(Math.min((left - right) / (2 * steepest), 0.5), -0.5);
}

/** Adds up movement over many pictures without adding up the rounding of each. */
export class Movement {
  private anchor: Gray | null = null;
  private since = { dx: 0, dy: 0 };

  /** Movement since the last call, or null when the scene changed. */
  next(gray: Gray): { dx: number; dy: number } | null {
    if (!this.anchor) {
      this.anchor = gray;
      return { dx: 0, dy: 0 };
    }
    const total = shiftBetween(this.anchor, gray);
    if (!total) {
      this.anchor = gray;
      this.since = { dx: 0, dy: 0 };
      return null;
    }
    const step = { dx: total.dx - this.since.dx, dy: total.dy - this.since.dy };
    this.since = total;
    if (Math.max(Math.abs(total.dx), Math.abs(total.dy)) > REANCHOR_AT) {
      this.anchor = gray;
      this.since = { dx: 0, dy: 0 };
    }
    return step;
  }
}

function difference(before: Gray, after: Gray, dx: number, dy: number): number {
  const { width, height } = before;
  let sum = 0;
  let count = 0;
  for (let y = Math.max(0, -dy); y < Math.min(height, height - dy); y += 2) {
    for (let x = Math.max(0, -dx); x < Math.min(width, width - dx); x += 2) {
      sum += Math.abs(
        (before.pixels[y * width + x] as number) - (after.pixels[(y + dy) * width + x + dx] as number),
      );
      count++;
    }
  }
  return count ? sum / count : Infinity;
}
