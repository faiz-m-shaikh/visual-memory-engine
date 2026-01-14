import { Check } from "lucide-react";
import { useState } from "react";
import { cropWindow } from "@/lib/geometry";
import { labelName, percent } from "@/lib/format";
import { type Guess, type Inside, pictureUrl, toBox } from "./data";

/** Three opinions on one object: the detector's, CLIP's, and both together. */
export function Naming({ data }: { data: Inside }) {
  // Open on an object the two disagree about, where combining them matters.
  const [index, setIndex] = useState(() => {
    const telling = data.naming.findIndex(
      ({ opinions, accepted }) =>
        accepted.includes(opinions.both[0]?.[0] ?? "") &&
        opinions.detector[0]?.[0] !== opinions.clip[0]?.[0],
    );
    return Math.max(telling, 0);
  });
  const chosen = data.naming[index];
  if (!chosen) return null;
  const { width, height } = data.frame;
  return (
    <div>
      <ul className="flex flex-wrap gap-2">
        {data.naming.map(({ box, accepted }, at) => {
          const view = cropWindow(toBox(box), width, height);
          return (
            <li key={at}>
              <button
                type="button"
                aria-label={labelName(accepted[0] ?? "object")}
                aria-pressed={at === index}
                onClick={() => setIndex(at)}
                className={`relative block size-16 overflow-hidden rounded-sm bg-well outline-offset-2 sm:size-20 ${
                  at === index ? "outline-2 outline-ink" : "opacity-60 hover:opacity-100"
                }`}
              >
                <img
                  src={pictureUrl}
                  alt=""
                  className="absolute max-w-none"
                  style={{
                    width: `${100 / view.width}%`,
                    height: `${100 / view.height}%`,
                    left: `${(-view.left / view.width) * 100}%`,
                    top: `${(-view.top / view.height) * 100}%`,
                  }}
                />
              </button>
            </li>
          );
        })}
      </ul>
      <div className="mt-8 grid gap-x-10 gap-y-8 sm:grid-cols-3">
        <Opinion title="Detector" guesses={chosen.opinions.detector} accepted={chosen.accepted} />
        <Opinion title="CLIP" guesses={chosen.opinions.clip} accepted={chosen.accepted} />
        <Opinion title="Together" guesses={chosen.opinions.both} accepted={chosen.accepted} />
      </div>
    </div>
  );
}

interface OpinionProps {
  title: string;
  guesses: Guess[];
  accepted: string[];
}

function Opinion({ title, guesses, accepted }: OpinionProps) {
  return (
    <div>
      <h3 className="font-medium">{title}</h3>
      <ol className="mt-3 flex flex-col gap-3 text-sm">
        {guesses.map(([label, probability]) => {
          const right = accepted.includes(label);
          return (
            <li key={label}>
              <span className="flex items-baseline justify-between gap-3">
                <span className={`flex items-center gap-1.5 ${right ? "" : "text-ink-soft"}`}>
                  {labelName(label)}
                  {right && <Check size={14} aria-label="right" />}
                </span>
                <span className="text-ink-soft tabular-nums">{percent(probability)}</span>
              </span>
              <span className="mt-1.5 block h-1.5">
                <span
                  className={`block h-full rounded-r-sm ${right ? "bg-ink" : "bg-line-strong"}`}
                  style={{ width: `${Math.max(probability * 100, 0.5)}%` }}
                />
              </span>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
