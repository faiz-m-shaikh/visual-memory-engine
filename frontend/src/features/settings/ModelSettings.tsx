import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Download } from "lucide-react";
import { useState } from "react";
import { api } from "@/api/client";
import { keys, useModels } from "@/api/queries";
import type { Model } from "@/api/types";
import { Button } from "@/components/Button";
import { Dialog } from "@/components/Dialog";
import { useErrorToast } from "@/components/Toast";
import { formatBytes, percent } from "@/lib/format";
import { Section, type SettingsSectionProps } from "./controls";

const ROLES = [
  { role: "embedder", title: "Search model", hint: "Turns pictures and text into comparable vectors." },
  { role: "detector", title: "Object detector", hint: "Finds and names the objects in each picture." },
] as const;

export function ModelSettings({ preferences, save }: SettingsSectionProps) {
  const { data: models = [] } = useModels();
  const [candidate, setCandidate] = useState<Model | null>(null);
  return (
    <Section title="Models">
      {ROLES.map(({ role, title, hint }) => (
        <fieldset key={role} className="py-3">
          <legend className="contents">
            <span className="text-sm font-medium">{title}</span>
          </legend>
          <p className="mb-2 text-sm text-ink-soft">{hint}</p>
          <div className="divide-y divide-line rounded-lg border border-line-strong">
            {models
              .filter((model) => model.role === role)
              .map((model) => (
                <ModelOption key={model.key} model={model} onSelect={() => setCandidate(model)} />
              ))}
          </div>
        </fieldset>
      ))}
      {candidate && (
        <Dialog title={`Switch to ${candidate.name}?`} onClose={() => setCandidate(null)}>
          <p className="text-ink-soft">
            Results from different models can&rsquo;t be mixed, so your whole library will be
            analyzed again. Until that finishes, searches only cover what has been redone.
            {candidate.state !== "ready" &&
              ` The model (${formatBytes(candidate.size_bytes)}) has to be downloaded first.`}
          </p>
          <div className="mt-5 flex justify-end gap-2">
            <Button onClick={() => setCandidate(null)}>Cancel</Button>
            <Button
              variant="primary"
              onClick={() => {
                const models = { ...preferences.models, [candidate.role]: candidate.key };
                void save({ ...preferences, models });
                setCandidate(null);
              }}
            >
              Switch and re-analyze
            </Button>
          </div>
        </Dialog>
      )}
    </Section>
  );
}

function ModelOption({ model, onSelect }: { model: Model; onSelect: () => void }) {
  return (
    <label className="flex items-start gap-3 px-3.5 py-2.5">
      <input
        type="radio"
        name={model.role}
        checked={model.active}
        onChange={onSelect}
        className="mt-1 accent-ink"
      />
      <span className="min-w-0 flex-1 text-sm">
        <span className="font-medium">{model.name}</span>
        <span className="block text-ink-soft">{model.description}</span>
        <span className="text-xs text-ink-faint">
          {formatBytes(model.size_bytes)}, {model.license} license
        </span>
      </span>
      <ModelState model={model} />
    </label>
  );
}

function ModelState({ model }: { model: Model }) {
  const client = useQueryClient();
  const onError = useErrorToast();
  const download = useMutation({
    mutationFn: api.downloadModels,
    onSuccess: () => client.invalidateQueries({ queryKey: keys.models }),
    onError,
  });
  if (model.state === "ready") return <span className="text-xs text-ok">Downloaded</span>;
  if (model.state === "queued") return <span className="text-xs text-ink-faint">Queued</span>;
  if (model.state === "downloading") {
    return (
      <span className="text-xs text-ink-soft tabular-nums">
        {percent(model.downloaded_bytes / model.size_bytes)}
      </span>
    );
  }
  if (!model.active) return null;
  return (
    <Button icon={<Download size={14} />} onClick={() => download.mutate()}>
      {model.state === "failed" ? "Try again" : "Download"}
    </Button>
  );
}
