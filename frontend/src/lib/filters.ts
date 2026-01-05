import type { Filters } from "@/api/types";

const KEYS = [
  "kind",
  "objects",
  "object_match",
  "min_confidence",
  "captured_from",
  "captured_to",
  "orientation",
] as const;

const oneOf = <T extends string>(value: string | null, allowed: readonly T[]): T | undefined =>
  allowed.find((option) => option === value);

const isoDay = (value: string | null) =>
  value && /^\d{4}-\d{2}-\d{2}$/.test(value) ? value : undefined;

/** Filters live in the URL so that a view can be bookmarked and survives going back. */
export function readFilters(params: URLSearchParams): Filters {
  const filters: Filters = {
    kind: oneOf(params.get("kind"), ["image", "video"]),
    captured_from: isoDay(params.get("captured_from")),
    captured_to: isoDay(params.get("captured_to")),
    orientation: oneOf(params.get("orientation"), ["landscape", "portrait", "square"]),
  };
  const objects = params.getAll("objects");
  if (objects.length) {
    filters.objects = objects;
    filters.object_match = oneOf(params.get("object_match"), ["all", "any"]);
    const confidence = Number(params.get("min_confidence"));
    if (confidence > 0 && confidence <= 1) filters.min_confidence = confidence;
  }
  return withoutEmpty(filters);
}

/** Returns a copy of `params` with its filters replaced and everything else kept. */
export function writeFilters(params: URLSearchParams, filters: Filters): URLSearchParams {
  const next = new URLSearchParams(params);
  for (const key of KEYS) {
    next.delete(key);
    const value = filters[key];
    if (Array.isArray(value)) value.forEach((item) => next.append(key, item));
    else if (value !== undefined) next.set(key, String(value));
  }
  return next;
}

export const hasFilters = (filters: Filters) => Object.keys(withoutEmpty(filters)).length > 0;

function withoutEmpty(filters: Filters): Filters {
  return Object.fromEntries(
    Object.entries(filters).filter(([, value]) => value !== undefined),
  ) as Filters;
}
