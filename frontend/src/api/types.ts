/** Mirrors `backend/src/vme/api/schemas.py`. */

export type MediaKind = "image" | "video";
export type JobStatus =
  | "pending"
  | "preparing"
  | "prepared"
  | "analyzing"
  | "indexed"
  | "failed";

export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface MediaSummary {
  id: number;
  kind: MediaKind;
  filename: string;
  width: number;
  height: number;
  duration_ms: number | null;
  size_bytes: number;
  captured_at: string;
  imported_at: string;
  status: JobStatus;
  error: string | null;
  frames_total: number;
  frames_done: number;
  cover_frame_id: number | null;
  remembered: boolean;
}

export interface Page<T> {
  items: T[];
  total: number;
}

export interface Detection {
  id: number;
  label: string;
  confidence: number;
  box: Box;
  /** Whether this object has its own embedding to search from. */
  searchable: boolean;
}

export interface Frame {
  id: number;
  timestamp_ms: number;
  detections: Detection[];
}

export interface MediaDetail extends MediaSummary {
  mime_type: string;
  browser_native: boolean;
  fps: number | null;
  captured_at_source: "metadata" | "file";
  locations: string[];
  original_available: boolean;
  timings_ms: Record<string, number>;
  frames: Frame[];
}

export interface ImportResult {
  media_id: number;
  outcome: "imported" | "duplicate" | "unchanged";
}

export interface Duplicates {
  exact: { media: MediaSummary; copies: number }[];
  near: MediaSummary[][];
  max_distance: number;
}

export interface Filters {
  kind?: MediaKind;
  objects?: string[];
  object_match?: "all" | "any";
  min_confidence?: number;
  captured_from?: string;
  captured_to?: string;
  collection_id?: number;
  orientation?: "landscape" | "portrait" | "square";
}

export type SortKey = "captured" | "imported" | "name" | "size";
export type SignalName = "semantic" | "region" | "objects";
export type Relevance = "strong" | "possible" | "weak";
export type ImageScope = "scene" | "object";

export interface Signal {
  name: SignalName;
  raw: number;
  value: number;
  weight: number;
  contribution: number;
}

export interface MatchedRegion {
  detection_id: number;
  label: string;
  confidence: number;
  box: Box;
  similarity: number | null;
}

export interface Moment {
  frame_id: number;
  timestamp_ms: number;
  similarity: number;
}

export interface SearchHit {
  media: MediaSummary;
  frame_id: number;
  score: number;
  relevance: Relevance | null;
  signals: Signal[];
  regions: MatchedRegion[];
  moments: Moment[];
}

export interface SearchResponse {
  results: SearchHit[];
  total: number;
  subject: string | null;
  recognized_objects: string[];
  exact: boolean;
  cached: boolean;
  elapsed_ms: number;
}

export interface Occurrence {
  detection_id: number;
  label: string;
  confidence: number;
  box: Box;
  frame_id: number;
  timestamp_ms: number;
  media_id: number;
  media_kind: MediaKind;
  filename: string;
  width: number;
  height: number;
}

export interface ObjectCategory {
  label: string;
  media_count: number;
  occurrences: number;
  best: Occurrence;
}

export interface OccurrencePage extends Page<Occurrence> {
  seen_with: { label: string; frames: number }[];
}

/** One thing in one recording. */
export interface Sighting {
  id: number;
  media_id: number;
  media_kind: MediaKind;
  filename: string;
  seen_at: string;
  width: number;
  height: number;
  /** The moment that shows it best. */
  cover_ms: number;
  cover_frame_id: number | null;
  cover_box: Box;
}

/** A physical object the memory knows. */
export interface Thing {
  id: number;
  name: string;
  renamed: boolean;
  label: string;
  category: string;
  /** How sure the detector is of the name, as opposed to of the object being there. */
  certainty: number;
  alternatives: string[];
  /** Latest first. */
  sightings: Sighting[];
}

/** What a sighting rests on. */
export interface Evidence {
  /** In how many analyzed pictures it was detected. */
  looks: number;
  /** Similarity to the other sightings of the same thing, by their ids. */
  likeness: Record<number, number>;
}

export interface Answer {
  certain: boolean;
  things: Thing[];
}

/** [timestamp_ms, x1, y1, x2, y2] */
export type PathPoint = [number, number, number, number, number];

export interface TrackedItem {
  id: number;
  thing_id: number | null;
  name: string;
  renamed: boolean;
  label: string;
  /** Of the detection, and of the name. */
  confidence: number;
  certainty: number;
  alternatives: string[];
  dismissed: boolean;
  seen_elsewhere: number;
  first_ms: number;
  last_ms: number;
  cover_ms: number;
  cover_frame_id: number | null;
  cover_box: Box;
  /** Unbroken stretches of the object's path; it is out of view between them. */
  segments: PathPoint[][];
}

export interface LiveObject {
  id: number;
  name: string;
  certainty: number;
  box: Box;
  known: Thing | null;
}

export interface Collection {
  id: number;
  name: string;
  item_count: number;
  cover_frame_ids: number[];
}

export interface Scan {
  id: number;
  path: string;
  status: "running" | "completed" | "failed" | "interrupted";
  found: number;
  imported: number;
  duplicates: number;
  unchanged: number;
  failed: number;
  errors: { file: string; reason: string }[];
  started_at: string;
  finished_at: string | null;
}

export type JobGroup = "active" | "completed" | "failed";

export interface Job {
  media: MediaSummary;
  attempts: number;
  queued_at: string;
  started_at: string | null;
  finished_at: string | null;
  timings_ms: Record<string, number>;
}

export interface Activity {
  counts: Record<JobStatus, number>;
  paused: boolean;
  models_ready: boolean;
  blocked_reason: string | null;
  maintenance: string | null;
  stage_timings_ms: Record<string, number>;
}

export interface Overview {
  totals: {
    images: number;
    videos: number;
    indexed_images: number;
    video_frames: number;
    detections: number;
    categories: number;
  };
  recent: MediaSummary[];
  discoveries: Occurrence[];
}

export interface Preferences {
  models: { embedder: string; detector: string };
  video: { sample_interval_s: number; max_frames: number; skip_static_frames: boolean };
  detection: { min_confidence: number; embed_regions: boolean; max_regions_per_frame: number };
  index: {
    mode: "auto" | "exact" | "hnsw";
    hnsw_min_vectors: number;
    hnsw_m: number;
    hnsw_ef_construction: number;
    hnsw_ef_search: number;
  };
  ranking: { semantic: number; region: number; objects: number };
  duplicates: { max_distance: number };
}

export interface Model {
  key: string;
  role: "embedder" | "detector";
  name: string;
  description: string;
  license: string;
  size_bytes: number;
  active: boolean;
  state: "missing" | "queued" | "downloading" | "ready" | "failed";
  downloaded_bytes: number;
  error: string | null;
}

export interface SystemInfo {
  version: string;
  data_dir: string;
  runtime: Record<string, string>;
  storage_bytes: Record<string, number>;
  indexes: {
    space: "frame" | "region";
    kind: "exact" | "hnsw";
    vectors: number;
    tombstones: number;
    stored_vectors: number;
    missing: number;
    orphaned: number;
    consistent: boolean;
  }[];
  search_cache: { size: number; capacity: number; hits: number; misses: number };
  maintenance: string | null;
  maintenance_error: string | null;
}
