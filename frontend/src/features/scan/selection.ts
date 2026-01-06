import { useCallback, useMemo } from "react";
import { useNavigate, useSearchParams } from "react-router";
import type { Sighting } from "@/api/types";

/** What is on screen, kept in the address so that Back and links work. */
export interface Selection {
  /** A recording, the camera, or whatever comes first. */
  source: number | "live" | null;
  thingId: number | null;
  startMs: number;
}

export const scanUrl = (source: number | "live", thingId?: number | null, ms?: number) => {
  const params = new URLSearchParams({ v: String(source) });
  if (thingId) params.set("thing", String(thingId));
  if (ms !== undefined) params.set("t", String(ms));
  return `/?${params.toString()}`;
};

export const sightingUrl = (thingId: number, sighting: Sighting) =>
  scanUrl(sighting.media_id, thingId, sighting.cover_ms);

export function useSelection(): [Selection, (url: string) => void] {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const selection = useMemo<Selection>(() => {
    const source = params.get("v");
    return {
      source: source === "live" ? "live" : Number(source) || null,
      thingId: Number(params.get("thing")) || null,
      startMs: Number(params.get("t")) || 0,
    };
  }, [params]);
  const go = useCallback((url: string) => void navigate(url), [navigate]);
  return [selection, go];
}
