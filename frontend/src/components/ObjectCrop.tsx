import { frameImageUrl, thumbnailUrl } from "@/api/client";
import type { Box } from "@/api/types";
import { cropWindow } from "@/lib/geometry";

interface ObjectCropProps {
  frameId: number;
  box: Box;
  width: number;
  height: number;
  alt: string;
}

/** A square view of one detected object, cut from its frame. */
export function ObjectCrop({ frameId, box, width, height, alt }: ObjectCropProps) {
  const view = cropWindow(box, width, height);
  // Enlarging a small part of a thumbnail looks blurry; use the full frame instead.
  const source = view.width < 0.4 ? frameImageUrl(frameId) : thumbnailUrl(frameId);
  return (
    <div className="relative aspect-square w-full overflow-hidden rounded-md bg-well">
      <img
        src={source}
        alt={alt}
        loading="lazy"
        decoding="async"
        className="absolute max-w-none"
        style={{
          width: `${100 / view.width}%`,
          height: `${100 / view.height}%`,
          left: `${(-view.left / view.width) * 100}%`,
          top: `${(-view.top / view.height) * 100}%`,
        }}
      />
    </div>
  );
}
