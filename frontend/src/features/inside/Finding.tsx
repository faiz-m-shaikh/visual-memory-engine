import { useState } from "react";
import { Outline } from "@/components/Outline";
import { labelName, plural } from "@/lib/format";
import { type Inside, pictureUrl, toBox } from "./data";

const WRONG = { fill: "var(--mark)", text: "var(--on-mark)" };

/** The detector's raw proposals, with the confidence bar in the visitor's hands. */
export function Finding({ data }: { data: Inside }) {
  const [least, setLeast] = useState(0.35);
  const kept = data.candidates.filter(({ confidence }) => confidence >= least);
  const right = kept.filter((one) => one.right).length;
  return (
    <div>
      <div
        className="relative overflow-hidden rounded-md bg-well"
        style={{ aspectRatio: data.frame.width / data.frame.height }}
      >
        <img src={pictureUrl} alt="A desk with everyday objects" className="size-full" />
        {kept.map(({ box, right: real }, index) => (
          <Outline key={index} box={toBox(box)} hue={real ? undefined : WRONG} testId="proposal" />
        ))}
      </div>
      <div className="mt-5 grid items-center gap-x-10 gap-y-4 sm:grid-cols-[1fr_auto]">
        <label className="flex items-center gap-4 text-sm">
          <span className="whitespace-nowrap text-ink-soft">Confidence at least</span>
          <input
            type="range"
            min={0.12}
            max={0.85}
            step={0.01}
            value={least}
            onChange={(event) => setLeast(Number(event.target.value))}
            className="min-w-0 flex-1 accent-ink"
          />
          <span className="w-9 text-right tabular-nums">{least.toFixed(2)}</span>
        </label>
        <p className="text-sm tabular-nums">
          {right} of {plural(data.truths.length, "object")} found
          <span className="ml-5 inline-flex items-center gap-2 text-ink-soft">
            <span className="size-2 bg-mark" /> {kept.length - right} extra {kept.length - right === 1 ? "box" : "boxes"}
          </span>
        </p>
      </div>
      <p className="mt-3 text-sm text-ink-faint">
        In the scene: {data.truths.map(({ name }) => labelName(name)).join(", ")}. Boxes around
        just part of an object count as extra, and get filtered out in a later step.
      </p>
    </div>
  );
}
