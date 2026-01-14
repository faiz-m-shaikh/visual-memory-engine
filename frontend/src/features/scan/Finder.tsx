import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { type KeyboardEvent, useId, useState } from "react";
import { useNavigate } from "react-router";
import { api } from "@/api/client";
import type { Thing } from "@/api/types";
import { SightingCrop } from "@/components/SightingCrop";
import { countRecordings, formatSeconds, labelName, percent, titleOf } from "@/lib/format";
import { useDebounced } from "@/lib/hooks";
import { sightingUrl } from "./selection";

const SHOWN = 6;

/** Finds a thing across all recordings and jumps to where it was last seen. */
export function Finder() {
  const [text, setText] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const navigate = useNavigate();
  const id = useId();
  const q = useDebounced(text.trim(), 120);
  const { data } = useQuery({
    queryKey: ["find", q],
    queryFn: ({ signal }) => api.find(q, signal),
    enabled: q !== "",
    placeholderData: keepPreviousData,
  });
  const things = q ? (data?.things.slice(0, SHOWN) ?? []) : [];

  const show = (thing: Thing | undefined) => {
    const [last] = thing?.sightings ?? [];
    if (!thing || !last) return;
    setOpen(false);
    setText("");
    void navigate(sightingUrl(thing.id, last));
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Escape") setOpen(false);
    if (event.key === "Enter") show(things[active]);
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (!step || !things.length) return;
    event.preventDefault();
    setActive((active + step + things.length) % things.length);
  };

  return (
    <div
      className="relative w-full sm:w-[26rem]"
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
      }}
    >
      <div className="flex h-12 items-center rounded-md border border-line-strong focus-within:border-ink">
        <Search size={18} strokeWidth={1.75} className="ml-3.5 shrink-0 text-ink-soft" />
        <input
          role="combobox"
          aria-label="Find an object in any video"
          aria-expanded={open && q !== ""}
          aria-controls={id}
          autoComplete="off"
          placeholder="Search for an item."
          maxLength={300}
          value={text}
          onFocus={() => setOpen(true)}
          onKeyDown={onKeyDown}
          onChange={(event) => {
            setText(event.target.value);
            setActive(0);
            setOpen(true);
          }}
          className="h-full min-w-0 flex-1 bg-transparent px-3 placeholder:text-ink-faint focus:outline-none"
        />
      </div>
      {open && q !== "" && data && (
        <ul
          id={id}
          role="listbox"
          className="absolute inset-x-0 top-full z-30 mt-2 rounded-lg border border-line bg-canvas p-2 shadow-xl"
        >
          {things.map((thing, index) => (
            <li key={thing.id} role="option" aria-selected={index === active}>
              <button
                type="button"
                tabIndex={-1}
                onPointerMove={() => setActive(index)}
                onClick={() => show(thing)}
                className={`flex w-full items-center gap-3 rounded-md p-2 text-left ${
                  index === active ? "bg-well" : ""
                }`}
              >
                <span className="w-12 shrink-0">
                  {thing.sightings[0] && <SightingCrop sighting={thing.sightings[0]} />}
                </span>
                <span className="min-w-0">
                  <span className="block truncate font-medium">{labelName(thing.name)}</span>
                  <span className="block truncate text-sm text-ink-soft">{lastSeen(thing)}</span>
                </span>
                <span className="ml-auto shrink-0 pl-3 text-right text-sm text-ink-soft tabular-nums">
                  {thing.label}
                  <br />
                  {percent(thing.certainty)}
                </span>
              </button>
            </li>
          ))}
          {!things.length && (
            <li className="px-3 py-4 text-sm text-ink-soft">Nothing like that in any video yet.</li>
          )}
          {things.length > 0 && !data.certain && (
            <li className="px-3 pt-2 pb-1 text-sm text-ink-faint">
              No exact match. These look the most like it.
            </li>
          )}
        </ul>
      )}
    </div>
  );
}

function lastSeen({ sightings }: Thing): string {
  const [last] = sightings;
  if (!last) return "";
  const where = titleOf(last.filename);
  const when = last.media_kind === "video" ? ` at ${formatSeconds(last.cover_ms)}` : "";
  const more = sightings.length > 1 ? `, ${countRecordings(sightings.slice(1), "more ")}` : "";
  return `${where}${when}${more}`;
}
