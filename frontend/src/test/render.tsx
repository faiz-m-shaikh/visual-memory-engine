import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import { RouterProvider, createMemoryRouter } from "react-router";
import { vi } from "vitest";
import type { Activity, MediaSummary, SearchHit, SearchResponse } from "@/api/types";
import { routes } from "@/routes";

type Handler = (request: { url: URL; body: unknown }) => unknown;

/** A stand-in backend: "METHOD /path" to a handler. Records what was requested. */
export function mockApi(handlers: Record<string, Handler>) {
  const requests: { key: string; url: URL; body: unknown }[] = [];
  const all: Record<string, Handler> = {
    "GET /api/indexing": () => activity(),
    "GET /api/models": () => [],
    "GET /api/objects": () => [],
    "GET /api/collections": () => [],
    "GET /api/things": () => [],
    ...handlers,
  };
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string, init: RequestInit = {}) => {
      const url = new URL(input, "http://localhost");
      const key = `${init.method ?? "GET"} ${url.pathname}`;
      const body = typeof init.body === "string" ? JSON.parse(init.body) : init.body;
      requests.push({ key, url, body });
      const handler = all[key];
      if (!handler) return Response.json({ detail: `No mock for ${key}` }, { status: 404 });
      const result = handler({ url, body });
      return result instanceof Response ? result : Response.json(result ?? null);
    }),
  );
  return requests;
}

export function renderApp(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(
    <QueryClientProvider client={client}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );
  return router;
}

export function media(id: number, overrides: Partial<MediaSummary> = {}): MediaSummary {
  return {
    id,
    kind: "image",
    filename: `photo-${id}.jpg`,
    width: 400,
    height: 300,
    duration_ms: null,
    size_bytes: 1000,
    captured_at: "2024-05-01T10:00:00Z",
    imported_at: "2024-05-02T10:00:00Z",
    status: "indexed",
    error: null,
    frames_total: 1,
    frames_done: 1,
    cover_frame_id: id * 10,
    remembered: false,
    ...overrides,
  };
}

export function hit(id: number, overrides: Partial<SearchHit> = {}): SearchHit {
  return {
    media: media(id),
    frame_id: id * 10,
    score: 0.6,
    relevance: "strong",
    signals: [],
    regions: [],
    moments: [],
    ...overrides,
  };
}

export function searchResponse(
  results: SearchHit[],
  overrides: Partial<SearchResponse> = {},
): SearchResponse {
  return {
    results,
    total: results.length,
    subject: null,
    recognized_objects: [],
    exact: true,
    cached: false,
    elapsed_ms: 12,
    ...overrides,
  };
}

export function activity(overrides: Partial<Activity> = {}): Activity {
  return {
    counts: { pending: 0, preparing: 0, prepared: 0, analyzing: 0, indexed: 0, failed: 0 },
    paused: false,
    models_ready: true,
    blocked_reason: null,
    maintenance: null,
    stage_timings_ms: {},
    ...overrides,
  };
}
