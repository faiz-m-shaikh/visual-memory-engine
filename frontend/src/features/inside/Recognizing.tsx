import { useState } from "react";
import { labelName } from "@/lib/format";
import type { Inside } from "./data";

/** Every earlier thing against every later one, with the threshold to play with. */
export function Recognizing({ data }: { data: Inside["recognizing"] }) {
  const [threshold, setThreshold] = useState(data.threshold);
  const all = data.cells.flat();
  const linked = all.filter(({ likeness }) => likeness >= threshold);
  const right = linked.filter(({ same }) => same).length;
  const possible = all.filter(({ same }) => same).length;
  return (
    <div>
      <div className="overflow-x-auto">
        <table className="w-full border-separate border-spacing-0.5 text-xs">
          <thead>
            <tr>
              <td />
              {data.columns.map(({ name, video }, index) => (
                <th key={index} scope="col" className="h-28 align-bottom font-normal">
                  <span className="mx-auto block w-4 rotate-180 whitespace-nowrap [writing-mode:vertical-rl]">
                    {labelName(name)}
                    <span className="text-ink-faint">, {video}</span>
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.rows.map((name, row) => (
              <tr key={row}>
                <th scope="row" className="pr-3 text-right font-normal whitespace-nowrap">
                  {labelName(name)}
                </th>
                {data.cells[row]?.map(({ likeness, same }, column) => {
                  const passes = likeness >= threshold;
                  const later = data.columns[column];
                  return (
                    <td
                      key={column}
                      title={`${labelName(name)} and the ${later?.name} in ${later?.video}: ${
                        same ? "the same thing" : "different things"
                      }`}
                      className={`h-9 min-w-9 text-center tabular-nums ${
                        passes
                          ? same
                            ? "bg-ink text-on-ink"
                            : "bg-mark text-on-mark"
                          : same
                            ? "text-ink outline -outline-offset-1 outline-ink"
                            : "bg-panel text-ink-faint"
                      }`}
                    >
                      {likeness > 0.994 ? "1" : likeness.toFixed(2).slice(1)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <label className="mt-6 flex items-center gap-4 text-sm">
        <span className="whitespace-nowrap text-ink-soft">Match threshold</span>
        <input
          type="range"
          min={0.5}
          max={0.98}
          step={0.01}
          value={threshold}
          onChange={(event) => setThreshold(Number(event.target.value))}
          className="min-w-0 flex-1 accent-ink"
        />
        <span className="w-9 text-right tabular-nums">{threshold.toFixed(2)}</span>
      </label>
      <ul className="mt-4 flex flex-wrap gap-x-7 gap-y-2 text-sm tabular-nums">
        <li className="flex items-center gap-2">
          <span className="size-3 bg-ink" /> {right} of {possible} matched
        </li>
        <li className="flex items-center gap-2">
          <span className="size-3 border border-ink" /> {possible - right} missed
        </li>
        <li className="flex items-center gap-2">
          <span className="size-3 bg-mark" /> {linked.length - right} false {linked.length - right === 1 ? "match" : "matches"}
        </li>
      </ul>
      <p className="mt-3 text-sm text-ink-faint">
        This grid only uses the embeddings. The full system also checks that the labels make sense
        together.
      </p>
    </div>
  );
}
