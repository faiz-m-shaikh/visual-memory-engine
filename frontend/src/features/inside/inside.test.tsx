import { fireEvent, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test } from "vitest";
import { mockApi, renderApp } from "@/test/render";
import type { Inside } from "./data";

const box: [number, number, number, number] = [0.1, 0.1, 0.4, 0.4];
const inside: Inside = {
  frame: { width: 1280, height: 720 },
  truths: [{ name: "camera", box }],
  candidates: [
    { box, confidence: 0.7, right: true },
    { box: [0.6, 0.6, 0.7, 0.7], confidence: 0.4, right: false },
  ],
  naming: [
    {
      box,
      accepted: ["camera"],
      opinions: { detector: [["radio", 0.6]], clip: [["camera", 0.7]], both: [["camera", 0.9]] },
    },
  ],
  following: [
    { ms: 0, hold: 0.9, line: 0.9, flow: 0.9 },
    { ms: 1000, hold: 0.6, line: 0.8, flow: 0.9 },
  ],
  recognizing: {
    threshold: 0.82,
    rows: ["camera"],
    columns: [
      { name: "camera", video: "Hallway" },
      { name: "vase", video: "Desk, later" },
    ],
    cells: [
      [
        { likeness: 0.9, same: true },
        { likeness: 0.7, same: false },
      ],
    ],
  },
  results: {
    pictures: 40,
    detection: { OWLv2: { recall: 0.9, precision: 0.8, named: 0.7, overlap: 0.9, objects: 300 } },
    naming: { Both: { first: 0.8, top3: 0.9 } },
    recognition: {
      pairs: { same: 10, different: 90 },
      objects: 15,
      threshold: 0.82,
      signals: { Detector: { auc: 0.99, same_linked: 0.86, links_right: 0.96 } },
    },
    tracking: {
      overlap: { "Optical flow": 0.9 },
      good: { "Optical flow": 0.95 },
      things_followed: 1,
      things: 20,
      listed_twice: 0,
    },
  },
};

test("each step can be played with, and says what it gets wrong", async () => {
  mockApi({ "GET /assets/samples/inside.json": () => inside });
  renderApp("/how");
  expect(await screen.findByText(/1 of 1 object found/)).toBeInTheDocument();
  expect(screen.getAllByTestId("proposal")).toHaveLength(2);
  const [confidence, likeness] = screen.getAllByRole("slider");
  fireEvent.change(confidence as HTMLElement, { target: { value: "0.5" } });
  expect(screen.getAllByTestId("proposal")).toHaveLength(1);

  expect(screen.getByText("1 of 1 matched")).toBeInTheDocument();
  fireEvent.change(likeness as HTMLElement, { target: { value: "0.65" } });
  expect(screen.getByText("1 false match")).toBeInTheDocument();

  await userEvent.click(screen.getByRole("button", { name: "Camera" }));
  expect(screen.getAllByLabelText("right")).toHaveLength(2);
  expect(screen.getByText(/40 scenes,/)).toBeInTheDocument();
  expect(screen.getByRole("link", { name: /Scaling Open-Vocabulary/ })).toHaveAttribute(
    "href",
    "https://arxiv.org/abs/2306.09683",
  );
});
