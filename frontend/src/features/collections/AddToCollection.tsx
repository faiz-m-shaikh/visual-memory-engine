import { useMutation, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, type ReactNode, useState } from "react";
import { api } from "@/api/client";
import { refreshLibrary, useCollections } from "@/api/queries";
import { Button } from "@/components/Button";
import { Popover } from "@/components/Popover";
import { useErrorToast, useToast } from "@/components/Toast";
import { fieldClass } from "@/components/fields";
import { formatCount } from "@/lib/format";

interface AddToCollectionProps {
  mediaIds: number[];
  trigger: (props: { open: boolean; toggle: () => void }) => ReactNode;
  side?: "top" | "bottom";
  onAdded?: () => void;
}

export function AddToCollection({ mediaIds, trigger, side, onAdded }: AddToCollectionProps) {
  return (
    <Popover label="Add to collection" align="end" side={side} trigger={trigger}>
      {(close) => (
        <CollectionMenu
          mediaIds={mediaIds}
          onAdded={() => {
            close();
            onAdded?.();
          }}
        />
      )}
    </Popover>
  );
}

function CollectionMenu({ mediaIds, onAdded }: { mediaIds: number[]; onAdded: () => void }) {
  const [name, setName] = useState("");
  const { data: collections = [] } = useCollections();
  const client = useQueryClient();
  const notify = useToast();
  const onError = useErrorToast();

  const add = useMutation({
    mutationFn: async (target: { id?: number; name: string }) => {
      const id = target.id ?? (await api.createCollection(target.name)).id;
      await api.addToCollection(id, mediaIds);
    },
    onSuccess: (_, target) => {
      notify(`Added to ${target.name}`);
      refreshLibrary(client);
      onAdded();
    },
    onError,
  });

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (name.trim()) add.mutate({ name: name.trim() });
  };

  return (
    <div className="w-64 text-sm">
      {collections.length > 0 && (
        <ul className="max-h-60 overflow-y-auto border-b border-line p-1">
          {collections.map((collection) => (
            <li key={collection.id}>
              <button
                type="button"
                disabled={add.isPending}
                onClick={() => add.mutate(collection)}
                className="flex h-8 w-full items-center justify-between rounded-md px-2.5 hover:bg-hover"
              >
                <span className="truncate">{collection.name}</span>
                <span className="text-xs text-ink-faint tabular-nums">
                  {formatCount(collection.item_count)}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
      <form onSubmit={onSubmit} className="flex gap-1.5 p-2">
        <input
          autoFocus
          value={name}
          maxLength={120}
          onChange={(event) => setName(event.target.value)}
          placeholder="New collection"
          aria-label="New collection name"
          className={`${fieldClass} min-w-0 flex-1`}
        />
        <Button type="submit" variant="primary" disabled={!name.trim() || add.isPending}>
          Create
        </Button>
      </form>
    </div>
  );
}
