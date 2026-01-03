import { type QueryClient, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { api, isWeb } from "./client";
import type { Activity } from "./types";

export const keys = {
  activity: ["activity"] as const,
  collections: ["collections"] as const,
  objects: ["objects"] as const,
  models: ["models"] as const,
  preferences: ["preferences"] as const,
  system: ["system"] as const,
};

/** Everything derived from the library's contents. */
const LIBRARY_KEYS = [
  "overview",
  "media",
  "media-detail",
  "items",
  "things",
  "find",
  "evidence",
  "objects",
  "occurrences",
  "search",
  "collections",
  "duplicates",
  "jobs",
];

export function refreshLibrary(client: QueryClient) {
  for (const key of LIBRARY_KEYS) void client.invalidateQueries({ queryKey: [key] });
}

export const queuedCount = ({ counts }: Activity) =>
  counts.pending + counts.preparing + counts.prepared + counts.analyzing;

/** Polls quickly while the pipeline is busy and slowly when it is idle. */
export function useActivity() {
  return useQuery({
    queryKey: keys.activity,
    queryFn: api.activity,
    refetchInterval: ({ state }) =>
      state.data && !state.data.paused && queuedCount(state.data) > 0 ? 1_000 : 4_000,
  });
}

/** Refreshes open views as items finish, at most once every few seconds. */
export function useLibrarySync() {
  const client = useQueryClient();
  const { data } = useActivity();
  const signature = data && Object.values(data.counts).join();
  const seen = useRef<string | undefined>(undefined);

  useEffect(() => {
    if (!signature || signature === seen.current) return;
    if (seen.current === undefined) {
      seen.current = signature;
      return;
    }
    const timer = setTimeout(() => {
      seen.current = signature;
      refreshLibrary(client);
    }, isWeb ? 0 : 2_000);
    return () => clearTimeout(timer);
  }, [client, signature]);

  // On the website, looking up the progress costs nothing, so it can be shown live.
  const busy = isWeb && !!data && data.counts.analyzing > 0;
  useEffect(() => {
    if (!busy) return;
    const timer = setInterval(() => void client.invalidateQueries({ queryKey: ["media"] }), 700);
    return () => clearInterval(timer);
  }, [client, busy]);
}

export const useCollections = () =>
  useQuery({ queryKey: keys.collections, queryFn: api.collections });

export const useObjects = () => useQuery({ queryKey: keys.objects, queryFn: api.objects });

/** Polls only while a download is running. */
export function useModels() {
  return useQuery({
    queryKey: keys.models,
    queryFn: api.models,
    refetchInterval: ({ state }) =>
      state.data?.some((m) => m.state === "downloading" || m.state === "queued") ||
      (isWeb && state.data?.some((m) => m.state === "missing"))
        ? 500
        : false,
  });
}
