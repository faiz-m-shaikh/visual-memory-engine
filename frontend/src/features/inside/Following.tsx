import { type PointerEvent, useState } from "react";
import { useWidth } from "@/lib/hooks";
import { percent } from "@/lib/format";
import type { Inside, Mode } from "./data";

const MODES: { mode: Mode; name: string; stroke: string; width: number }[] = [
  { mode: "hold", name: "Keep the last box", stroke: "var(--line-strong)", width: 2 },
  { mode: "line", name: "Straight line", stroke: "var(--ink-faint)", width: 2 },
  { mode: "flow", name: "Optical flow", stroke: "var(--ink)", width: 2.5 },
];
const HEIGHT = 260;
const PAD = { top: 12, right: 8, bottom: 26, left: 40 };

/** How well boxes fit the true objects over time, for three ways of filling the gaps. */
export function Following({ points }: { points: Inside["following"] }) {
  const [attach, width] = useWidth();
  const [hover, setHover] = useState<number | null>(null);
  const last = points[points.length - 1]?.ms ?? 1;
  const values = points.flatMap((point) => MODES.map(({ mode }) => point[mode]));
  // An overlap axis need not start at zero, but its ticks have to say so.
  const low = Math.floor(Math.min(...values) * 10) / 10;
  const x = (ms: number) => PAD.left + (ms / last) * (width - PAD.left - PAD.right);
  const y = (value: number) =>
    PAD.top + ((1 - value) / (1 - low)) * (HEIGHT - PAD.top - PAD.bottom);
  const ticks = Array.from({ length: Math.round((1 - low) / 0.1) + 1 }, (_, i) => low + i * 0.1).filter(
    (_, index, all) => all.length <= 6 || index % 2 === 0,
  );
  const shown = hover === null ? undefined : points[hover];

  const onMove = (event: PointerEvent<SVGSVGElement>) => {
    const at = event.clientX - event.currentTarget.getBoundingClientRect().left;
    const ms = ((at - PAD.left) / (width - PAD.left - PAD.right)) * last;
    let nearest = 0;
    points.forEach((point, index) => {
      if (Math.abs(point.ms - ms) < Math.abs((points[nearest]?.ms ?? 0) - ms)) nearest = index;
    });
    setHover(nearest);
  };

  return (
    <figure>
      <figcaption className="flex flex-wrap gap-x-7 gap-y-2 text-sm">
        {MODES.map(({ mode, name, stroke }) => (
          <span key={mode} className="flex items-center gap-2">
            <span className="h-0.5 w-5" style={{ background: stroke }} />
            {name}
            <span className="w-9 text-ink-soft tabular-nums">
              {percent(shown?.[mode] ?? mean(points.map((point) => point[mode])))}
            </span>
          </span>
        ))}
        <span className="ml-auto text-ink-faint tabular-nums">
          {shown ? `at ${(shown.ms / 1000).toFixed(1)} s` : "average"}
        </span>
      </figcaption>
      <div ref={attach} className="mt-4">
        {width > 0 && (
          <svg
            width={width}
            height={HEIGHT}
            role="img"
            aria-label="Overlap between shown and true boxes over the length of a film"
            onPointerMove={onMove}
            onPointerLeave={() => setHover(null)}
          >
            {ticks.map((tick) => (
              <g key={tick.toFixed(1)}>
                <line x1={PAD.left} x2={width - PAD.right} y1={y(tick)} y2={y(tick)} stroke="var(--line)" />
                <text x={0} y={y(tick) + 4} className="fill-ink-faint text-xs tabular-nums">
                  {percent(tick)}
                </text>
              </g>
            ))}
            {Array.from({ length: Math.floor(last / 1000) + 1 }, (_, second) => (
              <text
                key={second}
                x={x(second * 1000)}
                y={HEIGHT - 6}
                textAnchor={second ? "middle" : "start"}
                className="fill-ink-faint text-xs"
              >
                {second} s
              </text>
            ))}
            {MODES.map(({ mode, stroke, width: thickness }) => (
              <polyline
                key={mode}
                points={points.map((point) => `${x(point.ms)},${y(point[mode])}`).join(" ")}
                fill="none"
                stroke={stroke}
                strokeWidth={thickness}
                strokeLinejoin="round"
              />
            ))}
            {shown && (
              <g>
                <line
                  x1={x(shown.ms)}
                  x2={x(shown.ms)}
                  y1={PAD.top}
                  y2={HEIGHT - PAD.bottom}
                  stroke="var(--ink-faint)"
                />
                {MODES.map(({ mode, stroke }) => (
                  <circle
                    key={mode}
                    cx={x(shown.ms)}
                    cy={y(shown[mode])}
                    r={4}
                    fill={stroke}
                    stroke="var(--canvas)"
                    strokeWidth={2}
                  />
                ))}
              </g>
            )}
          </svg>
        )}
      </div>
      <p className="mt-2 text-sm text-ink-faint">
        IoU between the tracked boxes and the true boxes. 100% would be a perfect match.
      </p>
    </figure>
  );
}

const mean = (values: number[]) =>
  values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
