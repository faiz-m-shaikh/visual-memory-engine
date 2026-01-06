import { useMutation, useQueryClient } from "@tanstack/react-query";
import { FolderMinus, FolderPlus, Trash2 } from "lucide-react";
import { useState } from "react";
import { api } from "@/api/client";
import { refreshLibrary } from "@/api/queries";
import { Button } from "@/components/Button";
import { ConfirmDialog } from "@/components/Dialog";
import { useErrorToast, useToast } from "@/components/Toast";
import { AddToCollection } from "@/features/collections/AddToCollection";
import { formatCount, plural } from "@/lib/format";

interface SelectionBarProps {
  selected: ReadonlySet<number>;
  onClear: () => void;
  /** When viewing a collection, offers removing items from it. */
  collectionId?: number;
}

export function SelectionBar({ selected, onClear, collectionId }: SelectionBarProps) {
  const [confirming, setConfirming] = useState(false);
  const client = useQueryClient();
  const notify = useToast();
  const onError = useErrorToast();
  const ids = [...selected];

  const remove = useMutation({
    mutationFn: () => api.deleteMedia(ids),
    onSuccess: ({ count }) => {
      setConfirming(false);
      onClear();
      notify(`Removed ${plural(count, "item")} from your library`);
      refreshLibrary(client);
    },
    onError,
  });
  const removeFromCollection = useMutation({
    mutationFn: (id: number) => api.removeFromCollection(id, ids),
    onSuccess: () => {
      onClear();
      refreshLibrary(client);
    },
    onError,
  });

  if (!ids.length) return null;
  return (
    <div className="sticky bottom-4 z-20 mx-auto mt-4 flex w-fit items-center gap-1.5 rounded-lg border border-line-strong bg-raised p-1.5 pl-4 shadow-lg">
      <span className="mr-2 text-sm font-medium tabular-nums">
        {formatCount(ids.length)} selected
      </span>
      <AddToCollection
        mediaIds={ids}
        side="top"
        onAdded={onClear}
        trigger={({ toggle }) => (
          <Button variant="quiet" icon={<FolderPlus size={15} />} onClick={toggle}>
            Add to collection
          </Button>
        )}
      />
      {collectionId !== undefined && (
        <Button
          variant="quiet"
          icon={<FolderMinus size={15} />}
          onClick={() => removeFromCollection.mutate(collectionId)}
        >
          Take out of collection
        </Button>
      )}
      <Button variant="quiet" icon={<Trash2 size={15} />} onClick={() => setConfirming(true)}>
        Remove from library
      </Button>
      <Button variant="quiet" onClick={onClear}>
        Cancel
      </Button>
      {confirming && (
        <ConfirmDialog
          title={`Remove ${plural(ids.length, "item")} from your library?`}
          body="Their index data is deleted. Files imported from a folder stay where they are; copies of uploaded files are deleted."
          action="Remove"
          busy={remove.isPending}
          onConfirm={() => remove.mutate()}
          onClose={() => setConfirming(false)}
        />
      )}
    </div>
  );
}
