import { ApiError } from "./errors";
import type {
  Activity,
  Answer,
  Collection,
  Duplicates,
  Evidence,
  Filters,
  ImageScope,
  ImportResult,
  Job,
  JobGroup,
  LiveObject,
  MediaDetail,
  MediaSummary,
  Model,
  ObjectCategory,
  OccurrencePage,
  Overview,
  Page,
  Preferences,
  Scan,
  SearchResponse,
  SortKey,
  SystemInfo,
  Thing,
  TrackedItem,
} from "./types";

type QueryValue = string | number | boolean | string[] | undefined;

function withQuery(path: string, query: Record<string, QueryValue>): string {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (Array.isArray(value)) value.forEach((item) => params.append(key, item));
    else if (value !== undefined && value !== "") params.set(key, String(value));
  }
  const text = params.toString();
  return text ? `${path}?${text}` : path;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError(0, "Can't reach the local server. Check that it is still running.");
  }
  if (!response.ok) throw new ApiError(response.status, await errorMessage(response));
  const text = await response.text();
  return (text ? JSON.parse(text) : undefined) as T;
}

async function errorMessage(response: Response): Promise<string> {
  const body: unknown = await response.json().catch(() => null);
  if (body && typeof body === "object" && "detail" in body) {
    const { detail } = body;
    if (typeof detail === "string") return detail;
    // FastAPI reports validation problems as a list.
    if (Array.isArray(detail) && typeof detail[0]?.msg === "string") return detail[0].msg;
  }
  return response.status >= 500
    ? "The local server isn't responding properly. Check that it is still running."
    : `Request failed (${response.status})`;
}

const send = <T>(method: string, path: string, body?: unknown) =>
  request<T>(path, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });

export interface MediaListParams extends Filters {
  name?: string;
  sort: SortKey;
  descending: boolean;
  offset: number;
  limit: number;
}

export const api = {
  overview: () => request<Overview>("/overview"),

  media: (params: MediaListParams, signal?: AbortSignal) =>
    request<Page<MediaSummary>>(withQuery("/media", { ...params }), { signal }),
  mediaDetail: (id: number) => request<MediaDetail>(`/media/${id}`),
  deleteMedia: (ids: number[]) =>
    send<{ count: number }>("POST", "/media/delete", { media_ids: ids }),
  duplicates: () => request<Duplicates>("/media/duplicates"),
  upload: (file: File) =>
    request<ImportResult>(
      withQuery("/media", { filename: file.name, last_modified_ms: file.lastModified }),
      { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file },
    ),

  searchText: (query: string, filters: Filters, limit: number, signal?: AbortSignal) =>
    request<SearchResponse>("/search/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, filters, limit }),
      signal,
    }),
  searchImage: (
    image: Blob,
    scope: ImageScope,
    filters: Filters,
    limit: number,
    signal?: AbortSignal,
  ) =>
    request<SearchResponse>(
      withQuery("/search/image", { scope, filters: JSON.stringify(filters), limit }),
      {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: image,
        signal,
      },
    ),
  similarMedia: (id: number, limit: number) =>
    request<SearchResponse>(`/media/${id}/similar?limit=${limit}`),
  similarObjects: (detectionId: number, limit: number) =>
    request<SearchResponse>(`/detections/${detectionId}/similar?limit=${limit}`),

  objects: () => request<ObjectCategory[]>("/objects"),
  occurrences: (label: string, minConfidence: number, offset: number, limit: number) =>
    request<OccurrencePage>(
      withQuery(`/objects/${encodeURIComponent(label)}`, {
        min_confidence: minConfidence,
        offset,
        limit,
      }),
    ),

  find: (q: string, signal?: AbortSignal) => request<Answer>(withQuery("/find", { q }), { signal }),
  things: () => request<Thing[]>("/things"),
  /** Removes a thing with all its sightings; the recordings stay. */
  forgetThing: (id: number) => send("DELETE", `/things/${id}`),
  evidence: (sightingId: number) => request<Evidence>(`/sightings/${sightingId}/evidence`),
  mediaItems: (mediaId: number) => request<TrackedItem[]>(`/media/${mediaId}/items`),
  livePicture: (session: string, picture: Blob, signal: AbortSignal) =>
    request<LiveObject[]>(`/live/${session}`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: picture,
      signal,
    }),
  endLive: (session: string) => request(`/live/${session}`, { method: "DELETE", keepalive: true }),

  collections: () => request<Collection[]>("/collections"),
  createCollection: (name: string) => send<Collection>("POST", "/collections", { name }),
  renameCollection: (id: number, name: string) => send("PATCH", `/collections/${id}`, { name }),
  deleteCollection: (id: number) => send("DELETE", `/collections/${id}`),
  addToCollection: (id: number, mediaIds: number[]) =>
    send("POST", `/collections/${id}/items`, { media_ids: mediaIds }),
  removeFromCollection: (id: number, mediaIds: number[]) =>
    send("POST", `/collections/${id}/items/remove`, { media_ids: mediaIds }),

  activity: () => request<Activity>("/indexing"),
  jobs: (group: JobGroup, offset: number, limit: number) =>
    request<Page<Job>>(withQuery("/indexing/jobs", { group, offset, limit })),
  retry: (mediaIds?: number[]) =>
    send<{ count: number }>("POST", "/indexing/retry", mediaIds && { media_ids: mediaIds }),
  pause: () => send("POST", "/indexing/pause"),
  resume: () => send("POST", "/indexing/resume"),
  reprocess: (resampleVideos: boolean) =>
    send("POST", "/indexing/reprocess", { resample_videos: resampleVideos }),
  scans: () => request<Scan[]>("/indexing/scans"),
  startScan: (path: string) => send<{ count: number }>("POST", "/indexing/scans", { path }),

  preferences: () => request<Preferences>("/preferences"),
  savePreferences: (preferences: Preferences) =>
    send<Preferences>("PUT", "/preferences", preferences),
  models: () => request<Model[]>("/models"),
  downloadModels: () => send("POST", "/models/download"),
  system: () => request<SystemInfo>("/system"),
  rebuildIndex: () => send("POST", "/system/rebuild-index"),
  repairIndex: () => send<SystemInfo["indexes"]>("POST", "/system/repair-index"),
};

export const thumbnailUrl = (frameId: number) => `/api/frames/${frameId}/thumbnail`;
export const frameImageUrl = (frameId: number) => `/api/frames/${frameId}/image`;
export const originalUrl = (mediaId: number) => `/api/media/${mediaId}/file`;

/** Only the website has these; see `web/api.ts`. */
export const website: {
  startOver: () => Promise<void>;
} = {
  startOver: () => Promise.reject(new Error("Not available")),
};
