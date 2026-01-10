import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test, vi } from "vitest";
import type { Sighting, Thing, TrackedItem } from "@/api/types";
import { Shutter } from "@/features/camera/Shutter";
import { assignColors } from "@/lib/colors";
import { boxAt } from "@/lib/tracks";
import { media, mockApi, renderApp } from "@/test/render";

const sighting = (id: number, mediaId: number, filename: string): Sighting => ({
  id,
  media_id: mediaId,
  media_kind: "video",
  filename,
  seen_at: "2024-05-01T10:00:00Z",
  width: 1280,
  height: 720,
  cover_ms: 3000,
  cover_frame_id: 10,
  cover_box: { x1: 0.1, y1: 0.1, x2: 0.4, y2: 0.4 },
});

const camera: Thing = {
  id: 7,
  name: "camera",
  renamed: false,
  label: "camera",
  category: "Electronics",
  certainty: 0.9,
  alternatives: ["binoculars"],
  sightings: [sighting(70, 1, "Desk, later.mp4"), sighting(71, 2, "Hallway.mp4")],
};

const item = (id: number, overrides: Partial<TrackedItem> = {}): TrackedItem => ({
  id,
  thing_id: 7,
  name: "camera",
  renamed: false,
  label: "camera",
  confidence: 0.71,
  certainty: 0.9,
  alternatives: [],
  dismissed: false,
  seen_elsewhere: 1,
  first_ms: 0,
  last_ms: 1000,
  cover_ms: 500,
  cover_frame_id: null,
  cover_box: { x1: 0, y1: 0, x2: 1, y2: 1 },
  segments: [
    [
      [0, 0, 0, 0.2, 0.2],
      [1000, 0.4, 0, 0.6, 0.2],
    ],
  ],
  ...overrides,
});

const recording = (id: number, filename: string) =>
  media(id, { kind: "video", filename, duration_ms: 4000, remembered: true });

function setUp(extra: Parameters<typeof mockApi>[0] = {}) {
  return mockApi({
    "GET /api/media": () => ({
      items: [recording(1, "Desk, later.mp4"), recording(2, "Hallway.mp4")],
      total: 2,
    }),
    "GET /api/media/1/items": () => [
      item(70),
      item(80, { thing_id: 8, name: "vase", seen_elsewhere: 0, segments: [[[3000, 0, 0, 1, 1]]] }),
      item(90, { thing_id: null, name: "shadow", dismissed: true }),
    ],
    "GET /api/media/2/items": () => [item(71)],
    "GET /api/things": () => [camera],
    "GET /api/sightings/70/evidence": () => ({ looks: 17, likeness: { 71: 0.948 } }),
    ...extra,
  });
}

test("a video shows its objects, and choosing one tells where else it was", async () => {
  setUp();
  const router = renderApp("/");
  expect(await screen.findByText("2 objects")).toBeInTheDocument();
  expect(screen.getAllByTestId("item-box")).toHaveLength(1);
  await userEvent.click(screen.getByRole("button", { name: /^camera/i, expanded: false }));
  expect(await screen.findByText("Similarity 0.948")).toBeInTheDocument();
  expect(screen.getByText("17 analyzed frames")).toBeInTheDocument();
  await userEvent.click(await screen.findByRole("link", { name: /hallway/i }));
  expect(router.state.location.search).toBe("?v=2&thing=7&t=3000");
});

test("any video or the camera is one click away", async () => {
  setUp();
  const router = renderApp("/");
  const sources = await screen.findByRole("group", { name: "Choose a video" });
  await userEvent.click(await within(sources).findByRole("button", { name: "Hallway" }));
  expect(router.state.location.search).toBe("?v=2");
  await userEvent.click(within(sources).getByRole("button", { name: "Live camera" }));
  expect(await screen.findByRole("alert")).toHaveTextContent(/can.t open the camera/i);
});

test("searching jumps to where a thing was last seen", async () => {
  setUp({ "GET /api/find": () => ({ certain: true, things: [camera] }) });
  const router = renderApp("/");
  await userEvent.type(screen.getByRole("combobox"), "where is my camera");
  expect(await screen.findByText("Desk, later at 3.00 s, 1 more video")).toBeInTheDocument();
  await userEvent.keyboard("{Enter}");
  expect(router.state.location.search).toBe("?v=1&thing=7&t=3000");
});

test("the library lists videos and objects, and asks before deleting", async () => {
  const requests = setUp({
    "POST /api/media/delete": () => ({ count: 1 }),
    "DELETE /api/things/7": () => null,
  });
  renderApp("/library");
  await userEvent.click(await screen.findByRole("button", { name: "Delete Hallway" }));
  expect(requests.some((r) => r.key === "POST /api/media/delete")).toBe(false);
  await userEvent.click(screen.getByRole("button", { name: "Delete" }));
  await waitFor(() =>
    expect(requests.find((r) => r.key === "POST /api/media/delete")?.body).toEqual({
      media_ids: [2],
    }),
  );
  await userEvent.click(await screen.findByRole("button", { name: "Delete camera" }));
  await userEvent.click(await screen.findByRole("button", { name: "Delete" }));
  await waitFor(() => expect(requests.some((r) => r.key === "DELETE /api/things/7")).toBe(true));
});

test("an empty library offers a way to start", async () => {
  mockApi({ "GET /api/media": () => ({ items: [], total: 0 }) });
  renderApp("/");
  expect(await screen.findByRole("button", { name: "Show the samples" })).toBeInTheDocument();
});

test("the shutter takes a photo on a click and records while held", () => {
  vi.useFakeTimers();
  const calls: string[] = [];
  render(
    <Shutter
      disabled={false}
      onPhoto={() => calls.push("photo")}
      onRecordStart={() => calls.push("start")}
      onRecordStop={() => calls.push("stop")}
    />,
  );
  const button = screen.getByRole("button");
  fireEvent.pointerDown(button, { button: 0 });
  fireEvent.pointerUp(button);
  fireEvent.pointerDown(button, { button: 0 });
  act(() => void vi.advanceTimersByTime(500));
  fireEvent.pointerUp(button);
  expect(calls).toEqual(["photo", "start", "stop"]);
  vi.useRealTimers();
});

test("boxes move smoothly between known positions and leave with the object", () => {
  const { segments } = item(1);
  expect(boxAt(segments, 500)?.x1).toBeCloseTo(0.2);
  expect(boxAt(segments, 2000)).toBeNull();
});

test("things seen together get different colors, as far as there are colors", () => {
  const things = Array.from({ length: 8 }, (_, index) => ({ ...camera, id: index + 1 }));
  const fills = [...assignColors(things).values()].map(({ fill }) => fill);
  expect(new Set(fills).size).toBe(8);
});
