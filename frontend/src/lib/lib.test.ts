import { describe, expect, it } from "vitest";
import { hasFilters, readFilters, writeFilters } from "./filters";
import { formatBytes, formatTimestamp, plural, timeAgo } from "./format";
import { cropWindow, justifyRows } from "./geometry";

describe("justifyRows", () => {
  const aspect = (value: number) => value;

  it("fills every row but the last exactly", () => {
    const rows = justifyRows([1.5, 1, 0.7, 1.5, 1.3, 1, 1.5, 0.75], aspect, 800, 200, 8);
    expect(rows.length).toBeGreaterThan(1);
    for (const row of rows.slice(0, -1)) {
      const total = row.items.reduce((sum, item) => sum + item.width, 0);
      expect(total + 8 * (row.items.length - 1)).toBeCloseTo(800);
      expect(row.height).toBeLessThanOrEqual(200);
    }
  });

  it("does not stretch a short last row", () => {
    const [row] = justifyRows([1], aspect, 800, 200, 8);
    expect(row).toEqual({ height: 200, items: [{ item: 1, width: 200 }] });
  });

  it("keeps order, loses nothing, and copes with extremes", () => {
    const items = [9, 0.1, 1, 1, 9];
    const rows = justifyRows(items, aspect, 500, 180, 8);
    expect(rows.flatMap((row) => row.items.map((placed) => placed.item))).toEqual(items);
    expect(justifyRows(items, aspect, 0, 180, 8)).toEqual([]);
  });
});

describe("cropWindow", () => {
  it("is square in pixels and centered on the box", () => {
    const view = cropWindow({ x1: 0.4, y1: 0.4, x2: 0.6, y2: 0.5 }, 1000, 500, 0);
    expect(view.width * 1000).toBeCloseTo(view.height * 500);
    expect(view.left + view.width / 2).toBeCloseTo(0.5);
    expect(view.top + view.height / 2).toBeCloseTo(0.45);
  });

  it("stays inside the image", () => {
    for (const box of [
      { x1: 0, y1: 0, x2: 0.05, y2: 0.05 },
      { x1: 0.9, y1: 0.9, x2: 1, y2: 1 },
      { x1: 0, y1: 0, x2: 1, y2: 1 },
    ]) {
      const { left, top, width, height } = cropWindow(box, 640, 480);
      expect(left).toBeGreaterThanOrEqual(0);
      expect(top).toBeGreaterThanOrEqual(0);
      expect(left + width).toBeLessThanOrEqual(1 + 1e-9);
      expect(top + height).toBeLessThanOrEqual(1 + 1e-9);
    }
  });
});

describe("filters in the URL", () => {
  it("round-trips and keeps unrelated parameters", () => {
    const filters = {
      kind: "video",
      objects: ["cup", "cell phone"],
      object_match: "any",
      min_confidence: 0.5,
      captured_from: "2024-01-01",
    } as const;
    const params = writeFilters(new URLSearchParams("q=red&kind=image"), {
      ...filters,
      objects: [...filters.objects],
    });
    expect(params.get("q")).toBe("red");
    expect(readFilters(params)).toEqual(filters);
  });

  it("ignores values it does not understand", () => {
    const params = new URLSearchParams("kind=audio&captured_from=soon&min_confidence=0.5");
    expect(readFilters(params)).toEqual({});
    expect(hasFilters(readFilters(params))).toBe(false);
  });
});

describe("formatting", () => {
  it("formats sizes, times and counts", () => {
    expect(formatBytes(999)).toBe("999 B");
    expect(formatBytes(1_500_000)).toBe("1.5 MB");
    expect(formatTimestamp(75_400)).toBe("1:15");
    expect(formatTimestamp(3_675_000)).toBe("1:01:15");
    expect(plural(1, "item")).toBe("1 item");
    expect(plural(2, "match", "matches")).toBe("2 matches");
  });

  it("describes recent times relative to now", () => {
    const now = Date.parse("2024-05-01T12:00:00Z");
    expect(timeAgo("2024-05-01T11:59:50Z", now)).toBe("just now");
    expect(timeAgo("2024-05-01T11:30:00Z", now)).toBe("30 min ago");
    expect(timeAgo("2024-05-01T09:00:00Z", now)).toBe("3 h ago");
  });
});
