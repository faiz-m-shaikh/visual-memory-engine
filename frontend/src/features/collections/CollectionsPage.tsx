import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Plus } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router";
import { api, thumbnailUrl } from "@/api/client";
import { keys, useCollections } from "@/api/queries";
import type { Collection } from "@/api/types";
import { Button } from "@/components/Button";
import { EmptyState, FrameCorners, LoadError, Page } from "@/components/Page";
import { plural } from "@/lib/format";
import { NameDialog } from "./NameDialog";

export function CollectionsPage() {
  const { data, error, refetch } = useCollections();
  const [creating, setCreating] = useState(false);
  const client = useQueryClient();
  const navigate = useNavigate();
  const create = useMutation({
    mutationFn: api.createCollection,
    onSuccess: (collection) => {
      void client.invalidateQueries({ queryKey: keys.collections });
      void navigate(`/collections/${collection.id}`);
    },
  });
  const newButton = (
    <Button icon={<Plus size={15} />} onClick={() => setCreating(true)}>
      New collection
    </Button>
  );

  return (
    <Page title="Collections" actions={data?.length ? newButton : undefined}>
      {error && <LoadError error={error} retry={() => void refetch()} />}
      {data?.length === 0 && (
        <EmptyState title="No collections yet" action={newButton}>
          Group results you want to keep together, whether or not they share a folder.
        </EmptyState>
      )}
      {data && data.length > 0 && (
        <ul className="grid grid-cols-[repeat(auto-fill,minmax(13rem,1fr))] gap-x-5 gap-y-7 px-6 py-5">
          {data.map((collection) => (
            <li key={collection.id}>
              <Link to={`/collections/${collection.id}`} className="group block">
                <Cover collection={collection} />
                <p className="mt-2 truncate font-medium group-hover:underline group-hover:underline-offset-2">
                  {collection.name}
                </p>
                <p className="text-sm text-ink-faint">{plural(collection.item_count, "item")}</p>
              </Link>
            </li>
          ))}
        </ul>
      )}
      {creating && (
        <NameDialog
          title="New collection"
          action="Create"
          error={create.error?.message}
          busy={create.isPending}
          onSubmit={(name) => create.mutate(name)}
          onClose={() => {
            setCreating(false);
            create.reset();
          }}
        />
      )}
    </Page>
  );
}

function Cover({ collection }: { collection: Collection }) {
  const [first, ...rest] = collection.cover_frame_ids;
  if (first === undefined) {
    return (
      <div className="flex aspect-[4/3] items-center justify-center  bg-well">
        <FrameCorners size={30} />
      </div>
    );
  }
  return (
    <div className="flex aspect-[4/3] gap-0.5 overflow-hidden  bg-well">
      <img src={thumbnailUrl(first)} alt="" className="h-full min-w-0 flex-[2] object-cover" />
      {rest.length > 0 && (
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          {rest.map((id) => (
            <img key={id} src={thumbnailUrl(id)} alt="" className="min-h-0 flex-1 object-cover" />
          ))}
        </div>
      )}
    </div>
  );
}
