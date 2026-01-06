import type { SearchHit, Signal } from "@/api/types";
import { percent } from "@/lib/format";

const NAMES: Record<Signal["name"], string> = {
  semantic: "Whole picture",
  region: "Best matching object",
  objects: "Named objects detected",
};

/** Breaks a score into the signals that produced it. */
export function MatchExplanation({ hit }: { hit: SearchHit }) {
  return (
    <div>
      <div className="mb-3 flex items-baseline gap-2">
        <span className="text-xl font-semibold tabular-nums">{hit.score.toFixed(2)}</span>
        <span className="text-ink-faint">of 1.00</span>
      </div>
      <table className="w-full">
        <thead className="sr-only">
          <tr>
            <th>Signal</th>
            <th>Strength</th>
            <th>Weight</th>
          </tr>
        </thead>
        <tbody>
          {hit.signals.map((signal) => (
            <tr key={signal.name}>
              <td className="pb-2.5">
                <div className="flex justify-between gap-2">
                  <span>{NAMES[signal.name]}</span>
                  <span className="text-xs text-ink-faint tabular-nums">{describe(signal)}</span>
                </div>
                <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-well">
                  <div
                    className="h-full rounded-full bg-mark"
                    style={{ width: percent(signal.value) }}
                  />
                </div>
              </td>
              <td className="sr-only">{percent(signal.value)}</td>
              <td className="w-14 pb-2.5 text-right align-top text-xs text-ink-faint tabular-nums">
                × {signal.weight.toFixed(2)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="text-xs text-ink-faint">
        Bars show each signal&rsquo;s strength, multiplied by its weight and added up. Weights are
        in Settings.
      </p>
    </div>
  );
}

const describe = (signal: Signal) =>
  signal.name === "objects" ? percent(signal.raw) : `cosine ${signal.raw.toFixed(2)}`;
