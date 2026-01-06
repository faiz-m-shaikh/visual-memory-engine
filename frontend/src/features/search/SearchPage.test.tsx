import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { hit, mockApi, renderApp, searchResponse } from "@/test/render";

const box = { x1: 0.1, y1: 0.1, x2: 0.5, y2: 0.5 };

it("searches by description and puts the query in the URL", async () => {
  const requests = mockApi({
    "POST /api/search/text": () => searchResponse([hit(1), hit(2)]),
  });
  const router = renderApp("/search");
  await userEvent.type(screen.getByLabelText(/describe what/i), "a red mug{Enter}");

  expect(await screen.findByRole("button", { name: "Open photo-1.jpg" })).toBeInTheDocument();
  expect(router.state.location.search).toBe("?q=a+red+mug");
  expect(requests.find((r) => r.key === "POST /api/search/text")?.body).toMatchObject({
    query: "a red mug",
    filters: {},
  });
});

it("separates weak matches from the rest", async () => {
  mockApi({
    "POST /api/search/text": () => searchResponse([hit(1), hit(2, { relevance: "weak" })]),
  });
  renderApp("/search?q=mug");
  expect(await screen.findByText(/weaker matches/i)).toBeInTheDocument();
});

it("says so when nothing clearly matches", async () => {
  mockApi({
    "POST /api/search/text": () => searchResponse([hit(1, { relevance: "weak" })]),
  });
  renderApp("/search?q=spaceship");
  expect(await screen.findByText(/nothing clearly matches/i)).toBeInTheDocument();
});

it("turns a recognized object into a filter", async () => {
  const requests = mockApi({
    "POST /api/search/text": () => searchResponse([hit(1)], { recognized_objects: ["cup"] }),
  });
  const router = renderApp("/search?q=mug");
  await userEvent.click(await screen.findByRole("button", { name: /only where a cup/i }));
  await waitFor(() => expect(requests.at(-1)?.body).toMatchObject({ filters: { objects: ["cup"] } }));
  expect(router.state.location.search).toContain("objects=cup");
});

it("shows the server's explanation when a search fails", async () => {
  mockApi({
    "POST /api/search/text": () =>
      Response.json({ detail: "Model weights have not been downloaded yet" }, { status: 503 }),
  });
  renderApp("/search?q=mug");
  expect(await screen.findByText(/have not been downloaded/i)).toBeInTheDocument();
});

it("explains a match in the viewer, and Back returns to the results", async () => {
  const signals = [
    { name: "semantic" as const, raw: 0.24, value: 0.47, weight: 0.5, contribution: 0.235 },
    { name: "region" as const, raw: 0.33, value: 0.77, weight: 0.5, contribution: 0.385 },
  ];
  const region = { detection_id: 7, label: "cup", confidence: 0.9, box, similarity: 0.33 };
  const result = hit(1, { signals, regions: [region] });
  mockApi({
    "POST /api/search/text": () => searchResponse([result]),
    "GET /api/media/1/similar": () => searchResponse([]),
    "GET /api/media/1": () => ({
      ...result.media,
      mime_type: "image/jpeg",
      browser_native: true,
      fps: null,
      captured_at_source: "metadata",
      locations: ["~/Pictures/photo-1.jpg"],
      original_available: true,
      timings_ms: {},
      frames: [
        {
          id: 10,
          timestamp_ms: 0,
          detections: [
            { id: 7, label: "cup", confidence: 0.9, box, searchable: true },
            { id: 8, label: "person", confidence: 0.8, box, searchable: true },
          ],
        },
      ],
    }),
  });
  const router = renderApp("/search?q=mug");
  await userEvent.click(await screen.findByRole("button", { name: "Open photo-1.jpg" }));

  const viewer = await screen.findByRole("dialog", { name: "photo-1.jpg" });
  expect(within(viewer).getByText("Why this matched")).toBeInTheDocument();
  expect(within(viewer).getByText("cosine 0.33")).toBeInTheDocument();
  const matched = within(viewer).getByText("Match").closest("li");
  expect(matched).toHaveTextContent("Cup");

  await router.navigate(-1);
  await waitFor(() => expect(screen.queryByText("Why this matched")).not.toBeInTheDocument());
  expect(router.state.location.search).toBe("?q=mug");
});
