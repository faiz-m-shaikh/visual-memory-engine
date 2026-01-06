import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, FolderPlus, ScanSearch, Trash2, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router";
import { api } from "@/api/client";
import { refreshLibrary } from "@/api/queries";
import type { MediaDetail } from "@/api/types";
import { IconButton } from "@/components/Button";
import { ConfirmDialog } from "@/components/Dialog";
import { LoadError } from "@/components/Page";
import { useErrorToast, useToast } from "@/components/Toast";
import { AddToCollection } from "@/features/collections/AddToCollection";
import { scanUrl } from "@/features/scan/selection";
import { formatCount } from "@/lib/format";
import { Inspector } from "./Inspector";
import { FrameStrip, Stage } from "./Stage";
import { type ViewerItem, useViewer } from "./ViewerProvider";

export function Viewer() {
  const { current } = useViewer();
  // Keyed by item so that per-item state (frame, highlight, playback) starts fresh.
  return current && <OpenViewer key={`${current.mediaId}:${current.frameId}`} item={current} />;
}

function OpenViewer({ item }: { item: ViewerItem }) {
  const { close, step, position } = useViewer();
  const element = useRef<HTMLDialogElement>(null);
  const navigate = useNavigate();
  const detail = useQuery({
    queryKey: ["media-detail", item.mediaId],
    queryFn: () => api.mediaDetail(item.mediaId),
  });

  useEffect(() => {
    const dialog = element.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (target.closest("input, video, [role=dialog]")) return;
      if (event.key === "ArrowRight") step(1);
      if (event.key === "ArrowLeft") step(-1);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [step]);

  return (
    <dialog
      ref={element}
      aria-label={detail.data?.filename ?? "Media viewer"}
      onCancel={(event) => {
        event.preventDefault();
        // Escape inside a nested confirmation bubbles up here too.
        if (event.target === element.current) close();
      }}
      className="fixed inset-0 m-0 size-full max-h-none max-w-none bg-canvas p-0 text-ink"
    >
      <div className="flex h-full flex-col">
        <header className="flex h-12 shrink-0 items-center gap-1 border-b border-line px-3">
          <IconButton label="Close" onClick={close}>
            <X size={17} />
          </IconButton>
          <h2 className="ml-1 truncate text-sm font-medium">{detail.data?.filename}</h2>
          <div className="ml-auto flex items-center gap-1">
            {position && (
              <>
                <span className="mr-1 text-xs text-ink-faint tabular-nums">
                  {formatCount(position.index + 1)} of {formatCount(position.total)}
                </span>
                <IconButton
                  label="Previous (left arrow)"
                  disabled={position.index === 0}
                  onClick={() => step(-1)}
                >
                  <ChevronLeft size={18} />
                </IconButton>
                <IconButton
                  label="Next (right arrow)"
                  disabled={position.index === position.total - 1}
                  onClick={() => step(1)}
                >
                  <ChevronRight size={18} />
                </IconButton>
                <span className="mx-1 h-5 w-px bg-line" />
              </>
            )}
            {detail.data?.remembered && detail.data.status === "indexed" && (
              <Link to={scanUrl(item.mediaId)} className="mr-2 text-sm underline underline-offset-4">
                See detected objects
              </Link>
            )}
            <IconButton
              label="Find similar"
              onClick={() => void navigate(`/search?like=${item.mediaId}`)}
            >
              <ScanSearch size={17} />
            </IconButton>
            <AddToCollection
              mediaIds={[item.mediaId]}
              trigger={({ toggle }) => (
                <IconButton label="Add to collection" onClick={toggle}>
                  <FolderPlus size={17} />
                </IconButton>
              )}
            />
            {detail.data && <DeleteButton media={detail.data} onDeleted={close} />}
          </div>
        </header>
        {detail.isError && (
          <LoadError error={detail.error} retry={() => void detail.refetch()} />
        )}
        {detail.data && <Body media={detail.data} item={item} />}
      </div>
    </dialog>
  );
}

function Body({ media, item }: { media: MediaDetail; item: ViewerItem }) {
  const [frameId, setFrameId] = useState(item.frameId);
  const [highlighted, setHighlighted] = useState<number | null>(null);
  const [showBoxes, setShowBoxes] = useState(true);
  const frame = media.frames.find((candidate) => candidate.id === frameId) ?? media.frames[0];
  const matched = new Set(
    item.hit?.regions
      .map((region) => region.detection_id)
      .filter((id) => frame?.detections.some((detection) => detection.id === id)),
  );

  return (
    <div className="flex min-h-0 flex-1 max-md:flex-col max-md:overflow-y-auto">
      <div className="flex min-w-0 flex-1 flex-col bg-panel max-md:min-h-[55vh]">
        <Stage
          // A new frame also leaves playback.
          key={frame?.id}
          media={media}
          frame={frame}
          emphasized={highlighted === null ? matched : new Set([highlighted])}
          showBoxes={showBoxes}
        />
        {media.kind === "video" && media.frames.length > 1 && (
          <FrameStrip
            frames={media.frames}
            current={frame?.id}
            moments={item.hit?.moments ?? []}
            onSelect={setFrameId}
          />
        )}
      </div>
      <Inspector
        media={media}
        frame={frame}
        hit={item.hit}
        matched={matched}
        highlighted={highlighted}
        onHighlight={setHighlighted}
        showBoxes={showBoxes}
        onShowBoxes={setShowBoxes}
      />
    </div>
  );
}

function DeleteButton({ media, onDeleted }: { media: MediaDetail; onDeleted: () => void }) {
  const [confirming, setConfirming] = useState(false);
  const client = useQueryClient();
  const notify = useToast();
  const onError = useErrorToast();
  const remove = useMutation({
    mutationFn: () => api.deleteMedia([media.id]),
    onSuccess: () => {
      notify("Removed from your library");
      onDeleted();
      refreshLibrary(client);
    },
    onError,
  });
  return (
    <>
      <IconButton label="Remove from library" onClick={() => setConfirming(true)}>
        <Trash2 size={16} />
      </IconButton>
      {confirming && (
        <ConfirmDialog
          title="Remove from library?"
          body={
            media.locations.length
              ? "What was learned from it is forgotten. The original file stays in its folder."
              : "The copy kept here is deleted, along with what was learned from it."
          }
          action="Remove"
          busy={remove.isPending}
          onConfirm={() => remove.mutate()}
          onClose={() => setConfirming(false)}
        />
      )}
    </>
  );
}
