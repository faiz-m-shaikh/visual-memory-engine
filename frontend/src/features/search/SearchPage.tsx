import { useQuery } from "@tanstack/react-query";
import { ImageUp, Search, X } from "lucide-react";
import { type FormEvent, type ReactNode, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { api, thumbnailUrl } from "@/api/client";
import { useObjects } from "@/api/queries";
import type { Filters, ImageScope, SearchHit, SearchResponse } from "@/api/types";
import { Button, IconButton } from "@/components/Button";
import { MediaGrid } from "@/components/MediaGrid";
import { EmptyState, LoadError, Page } from "@/components/Page";
import { Segmented } from "@/components/Segmented";
import { FilterBar } from "@/features/library/FilterBar";
import { useViewer } from "@/features/media/ViewerProvider";
import { readFilters, writeFilters } from "@/lib/filters";
import { formatMilliseconds, plural } from "@/lib/format";
import { type ImageQuery, useImageQuery } from "./ImageQueryProvider";

const STEP = 48;
const MAX_RESULTS = 300;

/** What the results are ranked against. Everything but an uploaded image is in the URL. */
type Subject =
  | { kind: "text"; query: string }
  | { kind: "image"; image: ImageQuery; scope: ImageScope }
  | { kind: "media"; mediaId: number }
  | { kind: "object"; detectionId: number };

function readSubject(params: URLSearchParams, image: ImageQuery | null): Subject | null {
  const query = params.get("q")?.trim();
  if (query) return { kind: "text", query };
  if (params.has("image") && image) {
    return { kind: "image", image, scope: params.get("scope") === "object" ? "object" : "scene" };
  }
  const mediaId = Number(params.get("like"));
  if (mediaId) return { kind: "media", mediaId };
  const detectionId = Number(params.get("object"));
  if (detectionId) return { kind: "object", detectionId };
  return null;
}

function runSearch(subject: Subject, filters: Filters, limit: number, signal: AbortSignal) {
  switch (subject.kind) {
    case "text":
      return api.searchText(subject.query, filters, limit, signal);
    case "image":
      return api.searchImage(subject.image.file, subject.scope, filters, limit, signal);
    case "media":
      return api.similarMedia(subject.mediaId, limit);
    case "object":
      return api.similarObjects(subject.detectionId, limit);
  }
}

function subjectKey(subject: Subject | null): string {
  if (subject?.kind === "image") return `image:${subject.image.id}:${subject.scope}`;
  return JSON.stringify(subject);
}

export function SearchPage() {
  const [params, setParams] = useSearchParams();
  const { image } = useImageQuery();
  const subject = readSubject(params, image);
  const key = subjectKey(subject);
  const filters = readFilters(params);
  // Filters apply where the user describes what they want, not when starting from an item.
  const filterable = !subject || subject.kind === "text" || subject.kind === "image";

  return (
    <Page
      title="Visual Search"
      toolbar={
        <div className="flex w-full flex-col gap-3">
          <SearchField key={params.get("q") ?? ""} subject={subject} />
          {filterable && (
            <div className="flex flex-wrap items-center gap-2">
              <FilterBar
                filters={filters}
                onChange={(next) => setParams(writeFilters(params, next), { replace: true })}
              />
            </div>
          )}
        </div>
      }
    >
      {subject ? (
        // Keyed so that "show more" starts over with each new search.
        <Results
          key={`${key}:${JSON.stringify(filters)}`}
          subject={subject}
          subjectId={key}
          filters={filterable ? filters : {}}
        />
      ) : (
        <Suggestions lostImage={params.has("image")} />
      )}
    </Page>
  );
}

function SearchField({ subject }: { subject: Subject | null }) {
  const [params, setParams] = useSearchParams();
  const [text, setText] = useState(params.get("q") ?? "");
  const { searchByImage } = useImageQuery();
  const picker = useRef<HTMLInputElement>(null);

  const search = (query: string) => {
    const next = writeFilters(new URLSearchParams(), readFilters(params));
    if (query) next.set("q", query);
    setParams(next);
  };
  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (text.trim()) search(text.trim());
  };
  const fromItem = subject && subject.kind !== "text";

  return (
    <div className="flex items-center gap-2">
      <form
        onSubmit={onSubmit}
        role="search"
        className="flex h-11 max-w-3xl flex-1 items-center rounded-lg border border-line-strong bg-raised focus-within:border-ink"
      >
        {fromItem ? (
          <SubjectChip subject={subject} onClear={() => search("")} />
        ) : (
          <Search size={17} className="ml-3.5 shrink-0 text-ink-faint" />
        )}
        <input
          id="visual-search"
          autoFocus
          autoComplete="off"
          maxLength={300}
          value={text}
          onChange={(event) => setText(event.target.value)}
          placeholder={fromItem ? "Or describe what you’re looking for" : "Describe a photo or a moment"}
          aria-label="Describe what you're looking for"
          className="h-full min-w-0 flex-1 bg-transparent px-3 text-base placeholder:text-ink-faint focus:outline-none"
        />
        {text && (
          <IconButton
            label="Clear search"
            onClick={() => {
              setText("");
              search("");
            }}
            className="mr-1"
          >
            <X size={16} />
          </IconButton>
        )}
        <span className="h-5 w-px bg-line" />
        <button
          type="button"
          onClick={() => picker.current?.click()}
          className="flex h-full items-center gap-2 rounded-r-lg px-3.5 text-sm text-ink-soft hover:text-ink"
        >
          <ImageUp size={16} />
          Use an image
        </button>
      </form>
      <input
        ref={picker}
        type="file"
        accept="image/*,.heic,.heif"
        className="hidden"
        onChange={(event) => {
          const file = event.target.files?.[0];
          if (file) searchByImage(file);
          event.target.value = "";
        }}
      />
      {subject?.kind === "image" && (
        <Segmented
          label="Compare with"
          value={subject.scope}
          options={[
            { value: "scene", label: "Whole pictures" },
            { value: "object", label: "Objects in them" },
          ]}
          onChange={(scope) => {
            const next = new URLSearchParams(params);
            if (scope === "object") next.set("scope", scope);
            else next.delete("scope");
            setParams(next, { replace: true });
          }}
        />
      )}
    </div>
  );
}

function SubjectChip({
  subject,
  onClear,
}: {
  subject: Exclude<Subject, { kind: "text" }>;
  onClear: () => void;
}) {
  const detail = useQuery({
    queryKey: ["media-detail", subject.kind === "media" ? subject.mediaId : null],
    queryFn: () => api.mediaDetail(subject.kind === "media" ? subject.mediaId : 0),
    enabled: subject.kind === "media",
  });
  const cover = detail.data?.cover_frame_id;
  const preview =
    subject.kind === "image" ? subject.image.previewUrl : cover ? thumbnailUrl(cover) : null;
  const label = {
    image: "Like this image",
    media: "Like this item",
    object: "Like this object",
  }[subject.kind];
  return (
    <span className="ml-1.5 flex h-8 shrink-0 items-center gap-2 rounded-md bg-well pr-1 pl-1 text-sm">
      {preview && (
        <img
          src={preview}
          alt=""
          // Most browsers can't display HEIC, although searching with it works.
          onError={(event) => event.currentTarget.remove()}
          className="size-6 rounded-[3px] object-cover"
        />
      )}
      <span className="pl-1 max-sm:sr-only">{label}</span>
      <IconButton label="Stop searching by this" onClick={onClear} className="size-6">
        <X size={14} />
      </IconButton>
    </span>
  );
}

interface ResultsProps {
  subject: Subject;
  subjectId: string;
  filters: Filters;
}

function Results({ subject, subjectId, filters }: ResultsProps) {
  const [limit, setLimit] = useState(STEP);
  const { data, error, isFetching, refetch } = useQuery({
    queryKey: ["search", subjectId, filters, limit],
    queryFn: ({ signal }) => runSearch(subject, filters, limit, signal),
    placeholderData: (previous) => previous,
  });

  if (error) return <LoadError error={error} retry={() => void refetch()} />;
  if (!data) return <p className="px-6 py-5 text-sm text-ink-soft">Searching…</p>;
  if (!data.results.length) {
    return (
      <EmptyState title="No results">
        {Object.keys(filters).length
          ? "Nothing passes the current filters."
          : "Nothing has been indexed yet, or this item has no comparable images."}
      </EmptyState>
    );
  }

  const strong = data.results.filter((hit) => hit.relevance !== "weak");
  const weak = data.results.filter((hit) => hit.relevance === "weak");
  const more = data.results.length < data.total && limit < MAX_RESULTS;
  return (
    <div className="px-6 py-4">
      <Summary data={data} filters={filters} />
      {strong.length > 0 && <HitGrid hits={strong} all={data.results} />}
      {weak.length > 0 && (
        <>
          <p className={`text-sm text-ink-soft ${strong.length ? "mt-6 border-t border-line pt-4" : ""} pb-4`}>
            {strong.length
              ? "Weaker matches. These may not show what you described."
              : "Nothing clearly matches that description. These are the closest."}
          </p>
          <HitGrid hits={weak} all={data.results} />
        </>
      )}
      {more && (
        <div className="flex justify-center py-6">
          <Button
            disabled={isFetching}
            onClick={() => setLimit((current) => Math.min(current + STEP * 2, MAX_RESULTS))}
          >
            {isFetching ? "Loading…" : "Show more"}
          </Button>
        </div>
      )}
    </div>
  );
}

function Summary({ data, filters }: { data: SearchResponse; filters: Filters }) {
  const [params, setParams] = useSearchParams();
  const required = filters.objects ?? [];
  const optional = data.recognized_objects.filter((label) => !required.includes(label));
  return (
    <div className="mb-4 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-ink-faint">
      <span
        className="tabular-nums"
        title={data.exact ? "Compared with every vector" : "Found with the approximate HNSW index"}
      >
        Best {plural(data.results.length, "match", "matches")} in{" "}
        {formatMilliseconds(data.elapsed_ms)}
        {data.cached && " (cached)"}
      </span>
      {optional.map((label) => (
        <button
          key={label}
          type="button"
          onClick={() =>
            setParams(writeFilters(params, { ...filters, objects: [...required, label] }))
          }
          className="text-ink-soft underline decoration-line-strong underline-offset-3 hover:text-ink hover:decoration-ink"
        >
          Only where a {label} was detected
        </button>
      ))}
    </div>
  );
}

function HitGrid({ hits, all }: { hits: SearchHit[]; all: SearchHit[] }) {
  const { open } = useViewer();
  const items = hits.map((hit) => ({
    media: hit.media,
    frameId: hit.frame_id,
    timestampMs: hit.moments.find((moment) => moment.frame_id === hit.frame_id)?.timestamp_ms,
    regions: hit.regions,
    caption: <Score hit={hit} />,
  }));
  return (
    <MediaGrid
      items={items}
      rowHeight={210}
      onOpen={({ media }) =>
        open(
          all.map((hit) => ({
            mediaId: hit.media.id,
            frameId: hit.media.kind === "video" ? hit.frame_id : undefined,
            hit,
          })),
          all.findIndex((hit) => hit.media.id === media.id),
        )
      }
    />
  );
}

function Score({ hit }: { hit: SearchHit }): ReactNode {
  const tip = hit.signals.length
    ? "Combined score. Open the item to see how it was reached."
    : "Cosine similarity";
  return (
    <span title={tip} className="flex items-center gap-2 text-xs text-ink-soft">
      <span className="h-1 w-12 overflow-hidden rounded-full bg-well">
        <span
          className="block h-full rounded-full bg-mark"
          style={{ width: `${Math.max(hit.score, 0) * 100}%` }}
        />
      </span>
      <span className="tabular-nums">{hit.score.toFixed(2)}</span>
      <span className="truncate text-ink-faint">
        {[...new Set(hit.regions.map((region) => region.label))].slice(0, 2).join(", ")}
      </span>
    </span>
  );
}

const EXAMPLES = ["a dog on a couch", "people eating outdoors", "snow on mountains"];

/** Examples built from what this library contains, so that each one finds something. */
function Suggestions({ lostImage }: { lostImage: boolean }) {
  const { data: objects } = useObjects();
  const known = (objects ?? [])
    .filter((category) => category.label !== "person")
    .slice(0, 4)
    .map(({ label }) => `${/^[aeiou]/.test(label) ? "an" : "a"} ${label}`);
  const examples = objects?.length ? [...known, "people outdoors"] : EXAMPLES;
  return (
    <EmptyState title={lostImage ? "Choose the image again" : "Search by what’s in the picture"}>
      <p>
        {lostImage
          ? "Example images aren't kept after a reload."
          : "Describe a scene or an object, or drop in an image to find others like it."}
      </p>
      <ul className="mt-5 flex flex-wrap justify-center gap-2">
        {examples.map((example) => (
          <li key={example}>
            <Link
              to={`/search?q=${encodeURIComponent(example)}`}
              className="inline-flex h-8 items-center rounded-md border border-line-strong px-3 text-sm text-ink hover:bg-hover"
            >
              {example}
            </Link>
          </li>
        ))}
      </ul>
    </EmptyState>
  );
}
