import { ArrowDownWideNarrow, ArrowUpNarrowWide, Copy } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router";
import type { SortKey } from "@/api/types";
import { Button, IconButton } from "@/components/Button";
import { EmptyState, Page } from "@/components/Page";
import { fieldClass, selectClass } from "@/components/fields";
import { useImport } from "@/features/import/ImportProvider";
import { hasFilters, readFilters, writeFilters } from "@/lib/filters";
import { plural } from "@/lib/format";
import { useDebounced } from "@/lib/hooks";
import { FilterBar } from "./FilterBar";
import { MediaBrowser, useMediaPages } from "./MediaBrowser";

const SORTS: { value: SortKey; label: string }[] = [
  { value: "captured", label: "Date taken" },
  { value: "imported", label: "Date added" },
  { value: "name", label: "Name" },
  { value: "size", label: "File size" },
];

export function LibraryPage() {
  const [params, setParams] = useSearchParams();
  const { openFolderDialog } = useImport();
  const [nameInput, setNameInput] = useState(params.get("name") ?? "");
  const name = useDebounced(nameInput.trim(), 200);

  useEffect(() => {
    setParams(
      (previous) => {
        if ((previous.get("name") ?? "") === name) return previous;
        const next = new URLSearchParams(previous);
        if (name) next.set("name", name);
        else next.delete("name");
        return next;
      },
      { replace: true },
    );
  }, [name, setParams]);

  const filters = readFilters(params);
  const sort = SORTS.find((s) => s.value === params.get("sort"))?.value ?? "captured";
  const descending = params.get("order") !== "asc";
  const pages = useMediaPages({ ...filters, name: name || undefined, sort, descending });
  const total = pages.data?.pages[0]?.total;
  const narrowed = hasFilters(filters) || name !== "";

  const setParam = (key: string, value: string | null) => {
    const next = new URLSearchParams(params);
    if (value === null) next.delete(key);
    else next.set(key, value);
    setParams(next, { replace: true });
  };

  return (
    <Page
      title="Library"
      detail={total !== undefined && plural(total, "item")}
      actions={
        <Link
          to="/media/duplicates"
          className="inline-flex h-8 items-center gap-1.5 rounded-md px-3 text-sm font-medium text-ink-soft hover:bg-hover hover:text-ink"
        >
          <Copy size={15} />
          Duplicates
        </Link>
      }
      toolbar={
        <>
          <FilterBar
            filters={filters}
            onChange={(next) => setParams(writeFilters(params, next), { replace: true })}
          />
          <div className="flex flex-wrap items-center gap-2 sm:ml-auto">
            <input
              type="search"
              value={nameInput}
              onChange={(event) => setNameInput(event.target.value)}
              placeholder="File name"
              aria-label="Filter by file name"
              className={`${fieldClass} w-40`}
            />
            <select
              value={sort}
              onChange={(event) => setParam("sort", event.target.value)}
              aria-label="Sort by"
              className={selectClass}
            >
              {SORTS.map(({ value, label }) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
            <IconButton
              label={descending ? "Descending" : "Ascending"}
              onClick={() => setParam("order", descending ? "asc" : null)}
            >
              {descending ? <ArrowDownWideNarrow size={17} /> : <ArrowUpNarrowWide size={17} />}
            </IconButton>
          </div>
        </>
      }
    >
      <MediaBrowser
        pages={pages}
        empty={
          narrowed ? (
            <EmptyState title="Nothing matches these filters">
              Try removing one, or search by description instead.
            </EmptyState>
          ) : (
            <EmptyState
              title="Your library is empty"
              action={
                <Button variant="primary" onClick={openFolderDialog}>
                  Import photos and videos
                </Button>
              }
            >
              Import a folder, or drop files anywhere in this window.
            </EmptyState>
          )
        }
      />
    </Page>
  );
}
