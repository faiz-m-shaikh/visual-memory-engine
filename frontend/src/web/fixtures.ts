import type { Box } from "@/lib/geometry";

/** Hand-written boxes for trying the overlay before the detector was wired up. */
export const MOCK_DETECTIONS: { label: string; confidence: number; box: Box }[] = [
  { label: "cup", confidence: 0.91, box: { x1: 0.12, y1: 0.4, x2: 0.27, y2: 0.66 } },
  { label: "laptop", confidence: 0.87, box: { x1: 0.35, y1: 0.3, x2: 0.78, y2: 0.74 } },
  { label: "book", confidence: 0.64, box: { x1: 0.8, y1: 0.55, x2: 0.97, y2: 0.72 } },
];
