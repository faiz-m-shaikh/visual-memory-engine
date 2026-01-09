import { useQuery } from "@tanstack/react-query";
import { api } from "@/api/client";
import { keys } from "@/api/queries";
import { formatBytes } from "@/lib/format";
import { Section } from "./controls";

const NAMES: Record<string, string> = {
  originals: "Copies of uploaded files",
  frames: "Sampled video frames",
  thumbnails: "Thumbnails and previews",
  database: "Database and vectors",
  indexes: "Search indexes",
  models: "Models",
};

const DEVICES: Record<string, string> = {
  mps: "Apple GPU",
  cuda: "NVIDIA GPU",
  cpu: "Processor",
  coreml: "Core ML",
};

export function StorageInfo() {
  const { data } = useQuery({ queryKey: keys.system, queryFn: api.system });
  if (!data) return null;
  const entries = Object.entries(data.storage_bytes);
  const total = entries.reduce((sum, [, bytes]) => sum + bytes, 0);
  const { embedder, detector } = data.runtime;
  return (
    <Section title="Storage and privacy">
      <p className="mt-1 text-sm text-ink-soft">
        Everything is kept in <span className="font-medium text-ink">{data.data_dir}</span>. Nothing
        is uploaded, and there is no tracking. The network is used only to download models.
      </p>
      <dl className="mt-4 text-sm">
        {entries.map(([key, bytes]) => (
          <div key={key} className="flex justify-between border-b border-line py-2">
            <dt>{NAMES[key] ?? key}</dt>
            <dd className="text-ink-soft tabular-nums">{formatBytes(bytes)}</dd>
          </div>
        ))}
        <div className="flex justify-between py-2 font-medium">
          <dt>Total</dt>
          <dd className="tabular-nums">{formatBytes(total)}</dd>
        </div>
      </dl>
      {embedder && detector && (
        <p className="mt-3 text-sm text-ink-soft">
          Search model running on {DEVICES[embedder] ?? embedder}, object detector on{" "}
          {DEVICES[detector] ?? detector}. Version {data.version}.
        </p>
      )}
    </Section>
  );
}
