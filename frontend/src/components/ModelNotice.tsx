import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Download } from "lucide-react";
import { api, isWeb } from "@/api/client";
import { keys, useActivity, useModels } from "@/api/queries";
import type { Model } from "@/api/types";
import { formatBytes } from "@/lib/format";
import { Button } from "./Button";
import { ProgressBar } from "./ProgressBar";
import { useErrorToast } from "./Toast";

/** First-run prompt for the model weights, and the place runtime problems show up. */
export function ModelNotice() {
  const { data: activity } = useActivity();
  if (activity?.blocked_reason) {
    return (
      <Banner tone="danger">
        <p>
          <strong className="font-semibold">Analysis has stopped.</strong> {activity.blocked_reason}
        </p>
      </Banner>
    );
  }
  return activity && !activity.models_ready ? <DownloadPrompt /> : null;
}

/** On the website the models load by themselves, so there it only tells how far along they are. */
export function DownloadPrompt() {
  const { data: models } = useModels();
  const client = useQueryClient();
  const onError = useErrorToast();
  const download = useMutation({
    mutationFn: api.downloadModels,
    onSuccess: () => client.invalidateQueries({ queryKey: keys.models }),
    onError,
  });
  const needed = models?.filter((model) => model.active && model.state !== "ready") ?? [];
  if (!needed.length) return null;

  const running = needed.some((m) => m.state === "downloading" || m.state === "queued");
  const failure = needed.find((model) => model.state === "failed");
  const sum = (pick: (model: Model) => number) =>
    needed.reduce((total, model) => total + pick(model), 0);
  const done = sum((model) => model.downloaded_bytes);
  const total = sum((model) => model.size_bytes);

  if (running || (isWeb && !failure)) {
    return (
      <Banner>
        <div className="flex-1">
          <p className="mb-1.5 tabular-nums">
            {done < total
              ? `Loading the vision models, ${formatBytes(done)} of ${formatBytes(total)}. This only happens the first time.`
              : "Starting up"}
          </p>
          <ProgressBar value={done / total} label="Model download" />
        </div>
      </Banner>
    );
  }
  return (
    <Banner tone={failure ? "danger" : "neutral"}>
      <p className="flex-1">
        {failure?.error ?? (
          <>
            <strong className="font-semibold">One download is needed first.</strong> The vision
            models ({formatBytes(total)}) run on your computer, so your videos never leave it.
          </>
        )}
      </p>
      <Button
        variant="primary"
        icon={<Download size={15} />}
        disabled={download.isPending}
        onClick={() => download.mutate()}
      >
        {failure ? "Try again" : "Download models"}
      </Button>
    </Banner>
  );
}

function Banner({
  tone = "neutral",
  children,
}: {
  tone?: "neutral" | "danger";
  children: React.ReactNode;
}) {
  return (
    <div
      role="status"
      className={`mx-auto mb-2 flex w-[min(72rem,calc(100%-2rem))] shrink-0 items-center gap-4 rounded-lg px-5 py-3 text-left text-sm text-ink ${
        tone === "danger" ? "bg-danger-soft" : "bg-panel"
      }`}
    >
      {children}
    </div>
  );
}
