import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, Pencil, Trash2 } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { api } from "@/api/client";
import { keys, useCollections } from "@/api/queries";
import { IconButton } from "@/components/Button";
import { ConfirmDialog } from "@/components/Dialog";
import { EmptyState, Page } from "@/components/Page";
import { useErrorToast } from "@/components/Toast";
import { MediaBrowser, useMediaPages } from "@/features/library/MediaBrowser";
import { plural } from "@/lib/format";
import { NameDialog } from "./NameDialog";

export function CollectionPage() {
  const id = Number(useParams().id);
  const { data: collections } = useCollections();
  const collection = collections?.find((candidate) => candidate.id === id);
  const pages = useMediaPages({ collection_id: id, sort: "captured", descending: true });
  const [dialog, setDialog] = useState<"rename" | "delete" | null>(null);
  const client = useQueryClient();
  const navigate = useNavigate();
  const onError = useErrorToast();
  const refresh = () => client.invalidateQueries({ queryKey: keys.collections });

  const rename = useMutation({
    mutationFn: (name: string) => api.renameCollection(id, name),
    onSuccess: () => {
      setDialog(null);
      return refresh();
    },
  });
  const remove = useMutation({
    mutationFn: () => api.deleteCollection(id),
    onSuccess: async () => {
      await navigate("/collections");
      await refresh();
    },
    onError,
  });

  if (collections && !collection) {
    return (
      <Page title="Collections">
        <EmptyState title="That collection no longer exists">
          <Link to="/collections" className="underline underline-offset-2">
            See all collections
          </Link>
        </EmptyState>
      </Page>
    );
  }

  return (
    <Page
      title={
        <span className="flex items-center gap-2">
          <Link
            to="/collections"
            aria-label="Back to Collections"
            className="text-ink-faint hover:text-ink"
          >
            <ArrowLeft size={17} />
          </Link>
          {collection?.name}
        </span>
      }
      detail={collection && plural(collection.item_count, "item")}
      actions={
        <>
          <IconButton label="Rename collection" onClick={() => setDialog("rename")}>
            <Pencil size={15} />
          </IconButton>
          <IconButton label="Delete collection" onClick={() => setDialog("delete")}>
            <Trash2 size={16} />
          </IconButton>
        </>
      }
    >
      <MediaBrowser
        pages={pages}
        collectionId={id}
        empty={
          <EmptyState title="Nothing in this collection yet">
            Select items in All Media or open one from a search, then choose Add to collection.
          </EmptyState>
        }
      />
      {dialog === "rename" && collection && (
        <NameDialog
          title="Rename collection"
          action="Rename"
          initial={collection.name}
          error={rename.error?.message}
          busy={rename.isPending}
          onSubmit={(name) => rename.mutate(name)}
          onClose={() => setDialog(null)}
        />
      )}
      {dialog === "delete" && (
        <ConfirmDialog
          title={`Delete “${collection?.name}”?`}
          body="The photos and videos in it stay in your library."
          action="Delete collection"
          busy={remove.isPending}
          onConfirm={() => remove.mutate()}
          onClose={() => setDialog(null)}
        />
      )}
    </Page>
  );
}
