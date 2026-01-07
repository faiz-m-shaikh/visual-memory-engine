import { useState } from "react";
import { Link } from "react-router";
import { useObjects } from "@/api/queries";
import { ObjectCrop } from "@/components/ObjectCrop";
import { EmptyState, LoadError, Page } from "@/components/Page";
import { fieldClass } from "@/components/fields";
import { labelName, plural } from "@/lib/format";

export function ObjectsPage() {
  const { data, error, refetch } = useObjects();
  const [search, setSearch] = useState("");
  const visible = data?.filter((c) => c.label.includes(search.trim().toLowerCase()));

  return (
    <Page
      title="Objects"
      detail={data && data.length > 0 && `${plural(data.length, "kind")} found in your library`}
      actions={
        data &&
        data.length > 0 && (
          <input
            type="search"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Find an object"
            aria-label="Find an object"
            className={`${fieldClass} w-48`}
          />
        )
      }
    >
      {error && <LoadError error={error} retry={() => void refetch()} />}
      {data?.length === 0 && (
        <EmptyState title="No objects detected yet">
          Once media is indexed, everything the detector recognizes is listed here.
        </EmptyState>
      )}
      {data && data.length > 0 && visible?.length === 0 && (
        <EmptyState title={`No detected object is called “${search}”`}>
          The detector may know it by another name.{" "}
          <Link
            to={`/search?q=${encodeURIComponent(search)}`}
            className="underline underline-offset-2"
          >
            Search by description
          </Link>{" "}
          to look for anything else.
        </EmptyState>
      )}
      <ul className="grid grid-cols-[repeat(auto-fill,minmax(9.5rem,1fr))] gap-x-4 gap-y-6 px-6 py-5">
        {visible?.map((category) => (
          <li key={category.label}>
            <Link to={`/objects/${encodeURIComponent(category.label)}`} className="group block">
              <div className="overflow-hidden ">
                <ObjectCrop
                  frameId={category.best.frame_id}
                  box={category.best.box}
                  width={category.best.width}
                  height={category.best.height}
                  alt=""
                />
              </div>
              <p className="mt-2 font-medium group-hover:underline group-hover:underline-offset-2">
                {labelName(category.label)}
              </p>
              <p className="text-xs text-ink-faint tabular-nums">
                {plural(category.occurrences, "sighting")} in {plural(category.media_count, "item")}
              </p>
            </Link>
          </li>
        ))}
      </ul>
    </Page>
  );
}
