import type { Box } from "@/api/types";

interface DetectionBoxProps {
  box: Box;
  label?: string;
  /** Dimmed boxes stay visible as context while another one is highlighted. */
  emphasis?: "normal" | "strong" | "dim";
}

/** Positioned over an image by percentages, so it holds at any size. */
export function DetectionBox({ box, label, emphasis = "normal" }: DetectionBoxProps) {
  return (
    <div
      className={`pointer-events-none absolute rounded-[2px] border-mark transition-opacity ${
        emphasis === "strong" ? "z-10 border-[3px]" : "border-2"
      } ${emphasis === "dim" ? "opacity-30" : ""}`}
      style={{
        left: `${box.x1 * 100}%`,
        top: `${box.y1 * 100}%`,
        width: `${(box.x2 - box.x1) * 100}%`,
        height: `${(box.y2 - box.y1) * 100}%`,
        // A dark hairline keeps the yellow legible over bright areas.
        boxShadow: "0 0 0 1px rgb(0 0 0 / 0.45), inset 0 0 0 1px rgb(0 0 0 / 0.3)",
      }}
    >
      {label && (
        <span
          className={`absolute left-[-2px] bg-mark px-1.5 text-2xs font-medium whitespace-nowrap text-on-mark ${
            box.y1 < 0.05 ? "top-0" : "bottom-full"
          }`}
        >
          {label}
        </span>
      )}
    </div>
  );
}
