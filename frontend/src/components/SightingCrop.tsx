import type { Sighting } from "@/api/types";
import { ObjectCrop } from "./ObjectCrop";

export function SightingCrop({ sighting, alt = "" }: { sighting: Sighting; alt?: string }) {
  if (sighting.cover_frame_id === null) return <div className="aspect-square rounded-md bg-well" />;
  return (
    <ObjectCrop
      frameId={sighting.cover_frame_id}
      box={sighting.cover_box}
      width={sighting.width}
      height={sighting.height}
      alt={alt}
    />
  );
}
