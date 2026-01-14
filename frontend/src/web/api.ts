import { ApiError } from "@/api/errors";
import type { api as serverApi, website as serverWebsite } from "@/api/server";
import type {
  Activity,
  MediaDetail,
  MediaSummary,
  Sighting,
  Thing,
  TrackedItem,
} from "@/api/types";
import { analyzeWaiting, inspect } from "./analyze";
import { LiveView } from "./live";
import {
  type Remembered,
  allThings,
  find,
  categoryOfThing,
  forgetUnseen,
  likenessOf,
  nameOf,
  seenAt,
  surest,
} from "./memory";
import { change, dropFiles, frameUrl, getState, recordingUrl, saveFile, startOver } from "./store";
import type { Item, Recording } from "./types";
import * as vision from "./vision";

// The website's stand-in for the server: the same calls, answered in the browser.

const live = new Map<string, LiveView>();
/** The models are only mentioned once someone does something that needs them. */
let modelsWanted = false;

function toSighting({ item, recording }: Remembered["sightings"][number]): Sighting {
  return {
    id: item.id,
    media_id: recording.id,
    media_kind: recording.kind,
    filename: recording.name,
    seen_at: seenAt({ item, recording }).toISOString(),
    width: recording.width,
    height: recording.height,
    cover_ms: momentOf(recording, item),
    cover_frame_id: item.coverFrameId,
    cover_box: item.coverBox,
  };
}

const momentOf = (recording: Recording | undefined, item: Item) =>
  recording?.frames.find(({ id }) => id === item.coverFrameId)?.ms ?? item.firstMs;

function toThing(thing: Remembered): Thing {
  const best = surest(thing);
  return {
    ...thing.details,
    name: nameOf(thing),
    renamed: thing.details.name !== null,
    label: best.label,
    category: categoryOfThing(thing),
    certainty: best.certainty,
    alternatives: best.alternatives,
    sightings: thing.sightings.map(toSighting),
  };
}

const STATUS = { waiting: "prepared", analyzing: "analyzing", ready: "indexed", failed: "failed" } as const;

const toMedia = (one: Recording): MediaSummary => ({
  id: one.id,
  kind: one.kind,
  filename: one.name,
  width: one.width,
  height: one.height,
  duration_ms: one.durationMs,
  size_bytes: 0,
  captured_at: one.capturedAt,
  imported_at: one.addedAt,
  status: STATUS[one.status],
  error: one.error,
  frames_total: 100,
  frames_done: Math.round(one.progress * 100),
  cover_frame_id: one.frames[0]?.id ?? null,
  remembered: true,
});

const web = {
  media: async () => {
    const { recordings } = await getState();
    const items = recordings.map(toMedia).sort((a, b) => b.captured_at.localeCompare(a.captured_at));
    return { items, total: items.length };
  },

  mediaDetail: async (id: number): Promise<MediaDetail> => {
    const recording = (await getState()).recordings.find((one) => one.id === id);
    if (!recording) throw new ApiError(404, "That recording is gone");
    return {
      ...toMedia(recording),
      mime_type: "",
      browser_native: true,
      fps: null,
      captured_at_source: "metadata",
      locations: [],
      original_available: true,
      timings_ms: {},
      frames: recording.frames.map((frame) => ({ id: frame.id, timestamp_ms: frame.ms, detections: [] })),
    };
  },

  deleteMedia: async (ids: number[]) => {
    const files: string[] = [];
    await change((state) => {
      for (const { id, frames, sample } of state.recordings)
        if (ids.includes(id) && !sample)
          files.push(`recording-${id}`, ...frames.map((frame) => `frame-${frame.id}`));
      return forgetUnseen({
        ...state,
        recordings: state.recordings.filter(({ id }) => !ids.includes(id)),
        items: state.items.filter(({ recordingId }) => !ids.includes(recordingId)),
      });
    });
    await dropFiles(files);
    return { count: ids.length };
  },

  upload: async (file: File) => {
    const { first, ...facts } = await inspect(file);
    const { nextId } = await change((state) => ({ ...state, nextId: state.nextId + 2 }));
    const [id, frame] = [nextId - 2, nextId - 1];
    await saveFile(`recording-${id}`, file);
    await saveFile(`frame-${frame}`, first);
    const recording: Recording = {
      ...facts,
      id,
      name: file.name,
      capturedAt: new Date(file.lastModified).toISOString(),
      addedAt: new Date().toISOString(),
      frames: [{ id: frame, ms: 0 }],
      status: "waiting",
      error: null,
      progress: 0,
      sample: false,
    };
    await change((state) => ({ ...state, recordings: [...state.recordings, recording] }));
    modelsWanted = true;
    void (async () => {
      if (!vision.isReady()) await vision.start();
      await analyzeWaiting();
    })().catch(console.error);
    return { media_id: id, outcome: "imported" as const };
  },

  retry: async (ids?: number[]) => {
    await change((state) => ({
      ...state,
      recordings: state.recordings.map((one) =>
        one.status === "failed" && (!ids || ids.includes(one.id))
          ? { ...one, status: "waiting", error: null }
          : one,
      ),
    }));
    modelsWanted = true;
    void analyzeWaiting();
    return { count: ids?.length ?? 0 };
  },

  find: async (question: string) => ({
    certain: true,
    things: find(await getState(), question).map(toThing),
  }),

  things: async () => allThings(await getState()).map(toThing),

  forgetThing: async (id: number) => {
    await change((current) =>
      forgetUnseen({
        ...current,
        items: current.items.map((item) =>
          item.thingId === id ? { ...item, thingId: null, dismissed: true } : item,
        ),
      }),
    );
  },

  evidence: async (sightingId: number) => {
    const { items } = await getState();
    const own = items.find(({ id }) => id === sightingId);
    if (!own) throw new ApiError(404, "That sighting is gone");
    const others = items.filter(({ id, thingId }) => id !== own.id && thingId && thingId === own.thingId);
    return {
      looks: own.looks,
      likeness: Object.fromEntries(others.map(({ id, views }) => [id, likenessOf(views, own.views)])),
    };
  },

  mediaItems: async (mediaId: number): Promise<TrackedItem[]> => {
    const state = await getState();
    const things = new Map(allThings(state).map((thing) => [thing.details.id, thing]));
    const recording = state.recordings.find(({ id }) => id === mediaId);
    return state.items
      .filter((item) => item.recordingId === mediaId)
      .sort((a, b) => a.firstMs - b.firstMs || a.id - b.id)
      .map((item) => {
        const thing = item.thingId === null ? undefined : things.get(item.thingId);
        const recordings = new Set(thing?.sightings.map(({ recording }) => recording.id));
        return {
          id: item.id,
          thing_id: item.thingId,
          name: thing?.details.name ?? item.label,
          renamed: !!thing?.details.name,
          label: item.label,
          confidence: item.confidence,
          certainty: item.certainty,
          alternatives: item.alternatives,
          dismissed: item.dismissed,
          seen_elsewhere: Math.max(recordings.size - 1, 0),
          first_ms: item.firstMs,
          last_ms: item.lastMs,
          cover_ms: momentOf(recording, item),
          cover_frame_id: item.coverFrameId,
          cover_box: item.coverBox,
          segments: item.segments,
        };
      });
  },

  livePicture: async (session: string, picture: Blob) => {
    // The first time this fetches the models, while the page shows how far along it is.
    if (!vision.isReady()) {
      modelsWanted = true;
      await vision.start();
    }
    const view = live.get(session) ?? new LiveView();
    live.set(session, view);
    return view.show(picture, (state, id) => {
      const thing = allThings(state).find(({ details }) => details.id === id);
      return thing ? toThing(thing) : null;
    });
  },

  endLive: (session: string) => Promise.resolve(void live.delete(session)),

  activity: async (): Promise<Activity> => {
    const { recordings } = await getState();
    const count = (status: Recording["status"]) =>
      recordings.filter((one) => one.status === status).length;
    const waiting = count("waiting");
    return {
      counts: {
        pending: 0,
        preparing: 0,
        prepared: waiting,
        analyzing: count("analyzing"),
        indexed: count("ready"),
        failed: count("failed"),
      },
      paused: false,
      models_ready: vision.isReady() || !(modelsWanted || waiting > 0),
      blocked_reason: null,
      maintenance: null,
      stage_timings_ms: {},
    };
  },

  models: () => Promise.resolve(vision.models()),
  downloadModels: () => {
    void vision
      .start()
      .then(analyzeWaiting)
      .catch(() => {});
    return Promise.resolve();
  },
};

type Shared = typeof web;
/** What only the server can do is not offered anywhere on the website. */
export const api = web as unknown as Shared & Omit<typeof serverApi, keyof Shared>;

export const thumbnailUrl = frameUrl;
export const frameImageUrl = frameUrl;
export const originalUrl = recordingUrl;

export const website: typeof serverWebsite = {
  startOver,
};
