import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { activity, media, mockApi, renderApp } from "@/test/render";

it("shows why a file failed and retries just that one", async () => {
  const failed = media(5, { status: "failed", error: "The original file has been moved" });
  const requests = mockApi({
    "GET /api/indexing": () =>
      activity({ counts: { ...activity().counts, indexed: 3, failed: 1 } }),
    "GET /api/indexing/scans": () => [],
    "GET /api/indexing/jobs": () => ({
      items: [
        {
          media: failed,
          attempts: 1,
          queued_at: "2024-05-01T10:00:00Z",
          started_at: null,
          finished_at: "2024-05-01T10:01:00Z",
          timings_ms: {},
        },
      ],
      total: 1,
    }),
    "POST /api/indexing/retry": () => ({ count: 1 }),
  });
  renderApp("/activity?tab=failed");
  expect(await screen.findByText("The original file has been moved")).toBeInTheDocument();
  await userEvent.click(screen.getByRole("button", { name: "Retry" }));
  await waitFor(() =>
    expect(requests.find((r) => r.key === "POST /api/indexing/retry")?.body).toEqual({
      media_ids: [5],
    }),
  );
});

it("reports a runtime problem that stops all analysis", async () => {
  mockApi({
    "GET /api/indexing": () => activity({ blocked_reason: "The models could not be loaded" }),
    "GET /api/indexing/scans": () => [],
    "GET /api/indexing/jobs": () => ({ items: [], total: 0 }),
  });
  renderApp("/activity");
  expect(await screen.findByText(/analysis has stopped/i)).toBeInTheDocument();
});
