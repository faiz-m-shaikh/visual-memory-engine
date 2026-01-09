import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { api } from "@/api/client";
import type { Thing } from "@/api/types";

export interface Hue {
  fill: string;
  text: string;
}

/** Ordered so that neighbors stay apart for colorblind viewers too. */
const HUES: Hue[] = [
  { fill: "#257de0", text: "#fff" },
  { fill: "#f47230", text: "#141414" },
  { fill: "#00b894", text: "#141414" },
  { fill: "#f2a600", text: "#141414" },
  { fill: "#ee7fac", text: "#141414" },
  { fill: "#008a17", text: "#fff" },
  { fill: "#6a4ce2", text: "#fff" },
  { fill: "#ec4647", text: "#141414" },
];
/** For what the memory has not seen before. */
export const NEW: Hue = { fill: "#ffffff", text: "#141414" };

/**
 * One color per thing, the same in every recording, which is how the eye finds it again.
 * Each gets the hue least used among the things it appears together with. Outlines carry
 * names as well, so nothing depends on telling two colors apart.
 */
export function assignColors(things: readonly Thing[]): Map<number, Hue> {
  const colors = new Map<number, Hue>();
  const usedIn = new Map<number, Hue[]>();
  // Things seen in many recordings are the hardest to place, so they go first.
  const order = [...things].sort((a, b) => b.sightings.length - a.sightings.length || a.id - b.id);
  for (const thing of order) {
    const recordings = thing.sightings.map((sighting) => sighting.media_id);
    const around = recordings.flatMap((id) => usedIn.get(id) ?? []);
    const uses = (hue: Hue) => around.filter((other) => other === hue).length;
    const hue = HUES.reduce((best, one) => (uses(one) < uses(best) ? one : best));
    colors.set(thing.id, hue);
    for (const id of recordings) usedIn.set(id, [...(usedIn.get(id) ?? []), hue]);
  }
  return colors;
}

export function useColors(): (thingId: number | null | undefined) => Hue {
  const { data } = useQuery({ queryKey: ["things"], queryFn: api.things });
  const colors = useMemo(() => assignColors(data ?? []), [data]);
  return (thingId) => (thingId ? (colors.get(thingId) ?? NEW) : NEW);
}
