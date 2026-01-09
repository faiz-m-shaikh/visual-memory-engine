import type { Box } from "@/api/types";
import { type Hue, NEW } from "@/lib/colors";

interface OutlineProps {
  box: Box;
  label?: string;
  /** From 0 to 1, shown after the label of the one in focus. */
  confidence?: number;
  hue?: Hue;
  strong?: boolean;
  dim?: boolean;
  moving?: boolean;
  testId?: string;
  onClick?: () => void;
}

const CORNERS = [
  "top-[-1px] left-[-1px] border-t-[3px] border-l-[3px] rounded-tl-[3px]",
  "top-[-1px] right-[-1px] border-t-[3px] border-r-[3px] rounded-tr-[3px]",
  "bottom-[-1px] left-[-1px] border-b-[3px] border-l-[3px] rounded-bl-[3px]",
  "bottom-[-1px] right-[-1px] border-b-[3px] border-r-[3px] rounded-br-[3px]",
];

/** Corner marks joined by a hairline, placed over a picture by percentages. */
export function Outline(props: OutlineProps) {
  const { box, label, confidence, hue = NEW, strong, dim, moving, testId, onClick } = props;
  const { fill, text } = hue;
  const left = Math.max(box.x1, 0);
  const top = Math.max(box.y1, 0);
  // Near the top edge there is no room for the tag above the box.
  const tagInside = top < 0.06;
  const Element = onClick ? "button" : "div";
  return (
    <Element
      type={onClick && "button"}
      aria-label={onClick && label}
      onClick={onClick}
      data-testid={testId}
      className={`absolute text-left transition-opacity duration-150 ${
        onClick ? "" : "pointer-events-none"
      } ${strong ? "z-10" : ""} ${dim ? "opacity-15" : ""} ${
        moving ? "transition-[left,top,width,height] duration-75 ease-linear" : ""
      }`}
      style={{
        left: `${left * 100}%`,
        top: `${top * 100}%`,
        width: `${(Math.min(box.x2, 1) - left) * 100}%`,
        height: `${(Math.min(box.y2, 1) - top) * 100}%`,
        color: fill,
        background: strong ? `color-mix(in srgb, ${fill} 16%, transparent)` : undefined,
      }}
    >
      <span className="absolute inset-0 rounded-[3px] border border-current opacity-55" />
      {CORNERS.map((corner) => (
        <span
          key={corner}
          className={`absolute h-[min(0.875rem,30%)] w-[min(0.875rem,30%)] border-current ${corner}`}
        />
      ))}
      {label && (
        <span
          className={`absolute left-[-1px] flex max-w-56 items-baseline gap-1.5 rounded-[3px] px-1.5 py-0.5 text-xs leading-4 font-medium whitespace-nowrap ${
            tagInside ? "top-1 left-1" : "bottom-full mb-1"
          }`}
          style={{ background: fill, color: text }}
        >
          <span className="truncate">{label}</span>
          {strong && confidence !== undefined && (
            <span className="font-normal tabular-nums opacity-80">{confidence.toFixed(2)}</span>
          )}
        </span>
      )}
    </Element>
  );
}
