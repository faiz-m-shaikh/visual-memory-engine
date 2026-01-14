import type { Box } from "@/api/types";

/** What `scripts/samples/evaluate.py` measured and saved as examples. */
export type Corners = [number, number, number, number];
export type Guess = [label: string, probability: number];
export type Mode = "hold" | "line" | "flow";

export interface Named {
  box: Corners;
  accepted: string[];
  opinions: { detector: Guess[]; clip: Guess[]; both: Guess[] };
}

export interface Inside {
  frame: { width: number; height: number };
  truths: { name: string; box: Corners }[];
  candidates: { box: Corners; confidence: number; right: boolean }[];
  naming: Named[];
  following: ({ ms: number } & Record<Mode, number>)[];
  recognizing: {
    threshold: number;
    rows: string[];
    columns: { name: string; video: string }[];
    cells: { likeness: number; same: boolean }[][];
  };
  results: {
    pictures: number;
    detection: Record<
      string,
      { recall: number; precision: number; named: number; overlap: number; objects: number }
    >;
    naming: Record<string, { first: number; top3: number }>;
    recognition: {
      objects: number;
      pairs: { same: number; different: number };
      signals: Record<string, { auc: number; same_linked: number; links_right: number }>;
      threshold: number;
    };
    tracking: {
      overlap: Record<string, number>;
      good: Record<string, number>;
      things_followed: number;
      things: number;
      listed_twice: number;
    };
  };
}

const FOLDER = `${import.meta.env.BASE_URL}assets/samples`;
export const pictureUrl = `${FOLDER}/inside.jpg`;

export async function fetchInside(): Promise<Inside> {
  const response = await fetch(`${FOLDER}/inside.json`);
  if (!response.ok) throw new Error("The examples could not be loaded");
  return (await response.json()) as Inside;
}

export const toBox = ([x1, y1, x2, y2]: Corners): Box => ({ x1, y1, x2, y2 });
