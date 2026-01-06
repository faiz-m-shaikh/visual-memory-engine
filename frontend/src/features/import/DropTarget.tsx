import { ImagePlus, ScanSearch } from "lucide-react";
import { type DragEvent, type ReactNode, useEffect, useState } from "react";
import { isWeb } from "@/api/client";
import { useImageQuery } from "@/features/search/ImageQueryProvider";
import { useImport } from "./ImportProvider";

interface Drag {
  canSearch: boolean;
}

/**
 * Covers the window while files are dragged over it. A single image offers a
 * choice, because dropping it could mean "find this" as easily as "keep this".
 */
export function DropTarget() {
  const [drag, setDrag] = useState<Drag | null>(null);
  const { upload } = useImport();
  const { searchByImage } = useImageQuery();

  useEffect(() => {
    // Enter and leave fire for every element crossed, so count the nesting.
    let depth = 0;
    const carriesFiles = (event: globalThis.DragEvent) =>
      event.dataTransfer?.types.includes("Files") ?? false;
    const onEnter = (event: globalThis.DragEvent) => {
      if (!carriesFiles(event)) return;
      depth += 1;
      const items = event.dataTransfer?.items;
      setDrag({ canSearch: !isWeb && items?.length === 1 && !!items[0]?.type.startsWith("image/") });
    };
    const onLeave = (event: globalThis.DragEvent) => {
      if (!carriesFiles(event)) return;
      depth = Math.max(0, depth - 1);
      if (!depth) setDrag(null);
    };
    const onOver = (event: globalThis.DragEvent) => {
      if (carriesFiles(event)) event.preventDefault();
    };
    const onDrop = (event: globalThis.DragEvent) => {
      if (carriesFiles(event)) event.preventDefault();
      depth = 0;
      setDrag(null);
    };
    window.addEventListener("dragenter", onEnter);
    window.addEventListener("dragleave", onLeave);
    window.addEventListener("dragover", onOver);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragenter", onEnter);
      window.removeEventListener("dragleave", onLeave);
      window.removeEventListener("dragover", onOver);
      window.removeEventListener("drop", onDrop);
    };
  }, []);

  if (!drag) return null;
  return (
    <div className="fixed inset-0 z-40 flex gap-4 bg-canvas/85 p-8">
      {drag.canSearch && (
        <Zone
          icon={<ScanSearch size={26} strokeWidth={1.6} />}
          title="Find similar"
          detail="Search with this image without adding it"
          onFiles={([image]) => image && searchByImage(image)}
        />
      )}
      <Zone
        icon={<ImagePlus size={26} strokeWidth={1.6} />}
        title="Add to library"
        detail="Copy into the library and index"
        onFiles={upload}
      />
    </div>
  );
}

interface ZoneProps {
  icon: ReactNode;
  title: string;
  detail: string;
  onFiles: (files: File[]) => void;
}

function Zone({ icon, title, detail, onFiles }: ZoneProps) {
  const [over, setOver] = useState(false);
  return (
    <div
      onDragEnter={() => setOver(true)}
      onDragLeave={() => setOver(false)}
      onDrop={(event: DragEvent) => onFiles([...event.dataTransfer.files])}
      className={`flex flex-1 flex-col items-center justify-center rounded-xl border-2 text-center transition-colors ${
        over ? "border-ink bg-well" : "border-dashed border-line-strong bg-panel"
      }`}
    >
      {/* Without this, moving over the text would count as leaving the zone. */}
      <div className="pointer-events-none flex flex-col items-center">
        {icon}
        <p className="mt-3 text-lg font-semibold">{title}</p>
        <p className="mt-0.5 text-ink-soft">{detail}</p>
      </div>
    </div>
  );
}
