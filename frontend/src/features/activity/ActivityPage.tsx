import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Pause, Play, RotateCw } from "lucide-react";
import { useState } from "react";
import { useSearchParams } from "react-router";
import { api, thumbnailUrl } from "@/api/client";
import { keys, queuedCount, useActivity } from "@/api/queries";
import type { Activity, Job, JobGroup, JobStatus } from "@/api/types";
import { Button } from "@/components/Button";
import { EmptyState, Page, SectionHeading } from "@/components/Page";
import { ProgressBar } from "@/components/ProgressBar";
import { useErrorToast, useToast } from "@/components/Toast";
import { useViewer } from "@/features/media/ViewerProvider";
import { formatCount, formatMilliseconds, plural, timeAgo } from "@/lib/format";
import { Scans } from "./Scans";

const PAGE_SIZE = 50;

const STATUS_TEXT: Record<JobStatus, string> = {
  pending: "Queued",
  preparing: "Reading file",
  prepared: "Waiting for analysis",
  analyzing: "Analyzing",
  indexed: "Indexed",
  failed: "Failed",
};

export function ActivityPage() {
  const { data } = useActivity();
  const client = useQueryClient();
  const notify = useToast();
  const onError = useErrorToast();
  const refresh = () => {
    void client.invalidateQueries({ queryKey: keys.activity });
    void client.invalidateQueries({ queryKey: ["jobs"] });
  };
  const pause = useMutation({
    mutationFn: (paused: boolean) => (paused ? api.pause() : api.resume()),
    onSuccess: refresh,
    onError,
  });
  const retry = useMutation({
    mutationFn: api.retry,
    onSuccess: ({ count }) => {
      notify(`Retrying ${plural(count, "file")}`);
      refresh();
    },
    onError,
  });

  return (
    <Page
      title="Indexing Activity"
      detail={data && statusLine(data)}
      actions={
        data && (
          <Button
            icon={data.paused ? <Play size={14} /> : <Pause size={14} />}
            disabled={pause.isPending}
            onClick={() => pause.mutate(!data.paused)}
          >
            {data.paused ? "Resume" : "Pause"}
          </Button>
        )
      }
    >
      {data && (
        <div className="flex max-w-5xl flex-col gap-9 px-6 py-6">
          <Pipeline activity={data} />
          <Scans />
          <Jobs activity={data} onRetry={retry.mutate} retrying={retry.isPending} />
        </div>
      )}
    </Page>
  );
}

function statusLine(activity: Activity): string {
  const queued = queuedCount(activity);
  if (activity.maintenance) return activity.maintenance;
  if (activity.paused) return `Paused with ${formatCount(queued)} left`;
  if (queued && !activity.models_ready) return "Waiting for the models to be downloaded";
  return queued ? `${formatCount(queued)} left` : "Up to date";
}

const STAGES = [
  { key: "prepare", name: "Read", detail: "Decode, thumbnail, perceptual hash" },
  { key: "embed", name: "Embed", detail: "CLIP vector for the whole frame" },
  { key: "detect", name: "Detect", detail: "Objects, boxes and names" },
  { key: "regions", name: "Embed objects", detail: "CLIP vector per detected object" },
];

function Pipeline({ activity }: { activity: Activity }) {
  const { counts, stage_timings_ms: timings } = activity;
  const total = Object.values(counts).reduce((sum, value) => sum + value, 0);
  const measured = STAGES.some((stage) => timings[stage.key] !== undefined);
  return (
    <section>
      <SectionHeading aside={measured && "Average per frame over the last 100 items"}>
        Pipeline
      </SectionHeading>
      <ol className="grid grid-cols-2 border-y border-line lg:grid-cols-4">
        {STAGES.map((stage) => (
          <li
            key={stage.key}
            className="border-line px-4 py-3 first:pl-0 lg:border-l lg:first:border-l-0"
          >
            <p className="font-medium">{stage.name}</p>
            <p className="text-xs text-ink-faint">{stage.detail}</p>
            <p className="mt-2 text-lg font-semibold tabular-nums">
              {timings[stage.key] === undefined
                ? "–"
                : formatMilliseconds(timings[stage.key] as number)}
            </p>
          </li>
        ))}
      </ol>
      {total > 0 && queuedCount(activity) > 0 && (
        <div className="mt-4">
          <p className="mb-1.5 text-sm text-ink-soft tabular-nums">
            {formatCount(counts.indexed)} of {formatCount(total)} indexed
          </p>
          <ProgressBar value={counts.indexed / total} label="Items indexed" />
        </div>
      )}
    </section>
  );
}

interface JobsProps {
  activity: Activity;
  onRetry: (mediaIds?: number[]) => void;
  retrying: boolean;
}

function Jobs({ activity, onRetry, retrying }: JobsProps) {
  const [params, setParams] = useSearchParams();
  const [page, setPage] = useState(0);
  const requested = params.get("tab");
  const group: JobGroup =
    requested === "completed" || requested === "failed" ? requested : "active";
  const counts: Record<JobGroup, number> = {
    active: queuedCount(activity),
    completed: activity.counts.indexed,
    failed: activity.counts.failed,
  };
  const busy = counts.active > 0 && !activity.paused;
  const { data } = useQuery({
    queryKey: ["jobs", group, page],
    queryFn: () => api.jobs(group, page * PAGE_SIZE, PAGE_SIZE),
    placeholderData: keepPreviousData,
    refetchInterval: busy ? 1_500 : false,
  });

  const show = (next: JobGroup) => {
    setPage(0);
    setParams(next === "active" ? {} : { tab: next }, { replace: true });
  };

  return (
    <section>
      <div role="tablist" className="flex items-center gap-5 border-b border-line">
        {(["active", "completed", "failed"] as const).map((name) => (
          <button
            key={name}
            type="button"
            role="tab"
            aria-selected={group === name}
            onClick={() => show(name)}
            className={`-mb-px border-b-2 pb-2 text-sm ${
              group === name
                ? "border-ink font-medium"
                : "border-transparent text-ink-soft hover:text-ink"
            }`}
          >
            {{ active: "Queue", completed: "Completed", failed: "Failed" }[name]}
            <span className="ml-1.5 text-ink-faint tabular-nums">{formatCount(counts[name])}</span>
          </button>
        ))}
        {group === "failed" && counts.failed > 0 && (
          <Button
            variant="quiet"
            className="mb-1 ml-auto"
            icon={<RotateCw size={14} />}
            disabled={retrying}
            onClick={() => onRetry()}
          >
            Retry all
          </Button>
        )}
      </div>
      {data?.items.length === 0 && (
        <EmptyState
          title={
            {
              active: "Nothing is waiting",
              completed: "Nothing has been indexed yet",
              failed: "No failures",
            }[group]
          }
        >
          {group === "active" && "New imports appear here while they are processed."}
        </EmptyState>
      )}
      <ul>
        {data?.items.map((job) => (
          <JobRow key={job.media.id} job={job} onRetry={() => onRetry([job.media.id])} />
        ))}
      </ul>
      {data && data.total > PAGE_SIZE && (
        <div className="flex items-center justify-end gap-3 py-3 text-sm text-ink-soft">
          <span className="tabular-nums">
            {formatCount(page * PAGE_SIZE + 1)} to{" "}
            {formatCount(Math.min((page + 1) * PAGE_SIZE, data.total))} of {formatCount(data.total)}
          </span>
          <Button disabled={page === 0} onClick={() => setPage(page - 1)}>
            Previous
          </Button>
          <Button
            disabled={(page + 1) * PAGE_SIZE >= data.total}
            onClick={() => setPage(page + 1)}
          >
            Next
          </Button>
        </div>
      )}
    </section>
  );
}

function JobRow({ job, onRetry }: { job: Job; onRetry: () => void }) {
  const { open } = useViewer();
  const { media } = job;
  const elapsed = Object.values(job.timings_ms).reduce((sum, value) => sum + value, 0);
  const partial = media.status === "analyzing" && media.frames_total > 1;
  return (
    <li className="flex items-center gap-3 border-b border-line py-2 text-sm">
      <div className="h-9 w-12 shrink-0 overflow-hidden rounded-[3px] bg-well">
        {media.cover_frame_id !== null && (
          <img
            src={thumbnailUrl(media.cover_frame_id)}
            alt=""
            loading="lazy"
            className="size-full object-cover"
          />
        )}
      </div>
      <div className="min-w-0 flex-1">
        <button
          type="button"
          onClick={() => open([{ mediaId: media.id }], 0)}
          className="block max-w-full truncate text-left hover:underline hover:underline-offset-2"
        >
          {media.filename}
        </button>
        {media.error && <p className="text-xs text-danger">{media.error}</p>}
      </div>
      {partial && (
        <div className="w-28">
          <ProgressBar value={media.frames_done / media.frames_total} label="Frames analyzed" />
        </div>
      )}
      <span className="w-40 text-right text-xs text-ink-faint tabular-nums">
        {media.status === "indexed" && job.finished_at
          ? `${plural(media.frames_total, "frame")}, ${formatMilliseconds(elapsed)}`
          : partial
            ? `${media.frames_done} of ${media.frames_total} frames`
            : STATUS_TEXT[media.status]}
      </span>
      {media.status === "failed" ? (
        <Button variant="quiet" onClick={onRetry}>
          Retry
        </Button>
      ) : (
        job.finished_at && (
          <span className="w-24 text-right text-xs text-ink-faint">{timeAgo(job.finished_at)}</span>
        )
      )}
    </li>
  );
}
