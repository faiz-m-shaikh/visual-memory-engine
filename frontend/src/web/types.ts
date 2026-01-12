import type { Box, MediaKind, PathPoint } from "@/api/types";

/** An embedding of unit length. */
export type Vector = Float32Array;

/** An object found in one picture. */
export interface Found {
  box: Box;
  confidence: number;
  /** Similarity to every word in the vocabulary. */
  names: Float32Array;
  /** How it looks, for following it and for recognizing it another day. */
  look: Vector;
}

export interface Item {
  id: number;
  recordingId: number;
  thingId: number | null;
  label: string;
  confidence: number;
  certainty: number;
  alternatives: string[];
  firstMs: number;
  lastMs: number;
  segments: PathPoint[][];
  coverFrameId: number;
  coverBox: Box;
  dismissed: boolean;
  views: Vector[];
  /** In how many analyzed pictures it was detected. */
  looks: number;
}

export interface Recording {
  id: number;
  kind: MediaKind;
  name: string;
  capturedAt: string;
  addedAt: string;
  width: number;
  height: number;
  durationMs: number | null;
  frames: { id: number; ms: number }[];
  status: "waiting" | "analyzing" | "ready" | "failed";
  error: string | null;
  progress: number;
  sample: boolean;
}

export interface Details {
  id: number;
  name: string | null;
}

/** Everything the website remembers, as one value. */
export interface State {
  recordings: Recording[];
  items: Item[];
  things: Details[];
  nextId: number;
}
