import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { activity, media, mockApi, renderApp } from "@/test/render";

it("invites an import when the library is empty", async () => {
  mockApi({ "GET /api/media": () => ({ items: [], total: 0 }) });
  renderApp("/media");
  expect(await screen.findByText("Your library is empty")).toBeInTheDocument();
});

it("distinguishes an empty library from filters that match nothing", async () => {
  mockApi({ "GET /api/media": () => ({ items: [], total: 0 }) });
  renderApp("/media?kind=video");
  expect(await screen.findByText(/nothing matches these filters/i)).toBeInTheDocument();
});

it("sends filters and sorting to the server", async () => {
  const requests = mockApi({ "GET /api/media": () => ({ items: [media(1)], total: 1 }) });
  renderApp("/media?objects=cup&objects=dog&object_match=any");
  await screen.findByRole("button", { name: "Open photo-1.jpg" });
  await userEvent.click(screen.getByRole("radio", { name: "Photos" }));
  await userEvent.selectOptions(screen.getByLabelText("Sort by"), "size");

  await waitFor(() => {
    const query = requests.filter((r) => r.key === "GET /api/media").at(-1)?.url.searchParams;
    expect(query?.getAll("objects")).toEqual(["cup", "dog"]);
    expect(query?.get("kind")).toBe("image");
    expect(query?.get("sort")).toBe("size");
  });
});

it("removes selected items after confirmation", async () => {
  const requests = mockApi({
    "GET /api/media": () => ({ items: [media(1), media(2), media(3)], total: 3 }),
    "POST /api/media/delete": () => ({ count: 2 }),
  });
  renderApp("/media");
  await userEvent.click(await screen.findByRole("checkbox", { name: "Select photo-1.jpg" }));
  // Once selecting, clicking anywhere on an item selects it instead of opening it.
  await userEvent.click(screen.getByRole("button", { name: "Open photo-3.jpg" }));
  expect(screen.getByText("2 selected")).toBeInTheDocument();

  await userEvent.click(screen.getByRole("button", { name: "Remove from library" }));
  expect(requests.some((r) => r.key === "POST /api/media/delete")).toBe(false);
  await userEvent.click(screen.getByRole("button", { name: "Remove" }));
  await waitFor(() =>
    expect(requests.find((r) => r.key === "POST /api/media/delete")?.body).toEqual({
      media_ids: [1, 3],
    }),
  );
});

it("marks items that failed or are still being processed", async () => {
  mockApi({
    "GET /api/media": () => ({
      items: [
        media(1, { status: "failed", error: "Image could not be decoded" }),
        media(2, { kind: "video", status: "analyzing", frames_total: 40, frames_done: 16 }),
      ],
      total: 2,
    }),
  });
  renderApp("/media");
  expect(await screen.findByText("Failed")).toHaveAttribute("title", "Image could not be decoded");
  expect(screen.getByText("Analyzing 16/40")).toBeInTheDocument();
});

it("asks for the model download when the weights are missing", async () => {
  const model = {
    key: "yolox-s",
    role: "detector",
    name: "YOLOX-S",
    description: "",
    license: "Apache-2.0",
    size_bytes: 36_000_000,
    active: true,
    state: "missing",
    downloaded_bytes: 0,
    error: null,
  };
  const requests = mockApi({
    "GET /api/indexing": () => activity({ models_ready: false }),
    "GET /api/models": () => [model],
    "GET /api/media": () => ({ items: [], total: 0 }),
    "POST /api/models/download": () => null,
  });
  renderApp("/media");
  expect(await screen.findByText(/36\.0 MB/)).toBeInTheDocument();
  await userEvent.click(screen.getByRole("button", { name: "Download models" }));
  expect(requests.some((r) => r.key === "POST /api/models/download")).toBe(true);
});
