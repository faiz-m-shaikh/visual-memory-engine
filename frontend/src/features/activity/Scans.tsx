import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";
import { api } from "@/api/client";
import { keys } from "@/api/queries";
import type { Scan } from "@/api/types";
import { SectionHeading } from "@/components/Page";
import { ProgressBar } from "@/components/ProgressBar";
import { formatCount, plural, timeAgo } from "@/lib/format";

export function Scans() {
  const client = useQueryClient();
  const { data } = useQuery({
    queryKey: ["scans"],
    queryFn: api.scans,
    refetchInterval: ({ state }) =>
      state.data?.some((scan) => scan.status === "running") ? 700 : false,
  });
  const running = data?.some((scan) => scan.status === "running");
  useEffect(() => {
    // The queue fills while a scan runs and right after it ends.
    void client.invalidateQueries({ queryKey: keys.activity });
  }, [client, running]);

  if (!data?.length) return null;
  return (
    <section>
      <SectionHeading>Folder imports</SectionHeading>
      <ul className="border-t border-line">
        {data.slice(0, 5).map((scan) => (
          <ScanRow key={scan.id} scan={scan} />
        ))}
      </ul>
    </section>
  );
}

function ScanRow({ scan }: { scan: Scan }) {
  const handled = scan.imported + scan.duplicates + scan.unchanged + scan.failed;
  const running = scan.status === "running";
  const parts = [`${formatCount(scan.imported)} new`];
  if (scan.unchanged) parts.push(`${formatCount(scan.unchanged)} unchanged`);
  if (scan.duplicates) parts.push(`${formatCount(scan.duplicates)} duplicate`);
  if (scan.failed) parts.push(`${formatCount(scan.failed)} unreadable`);
  return (
    <li className="border-b border-line py-2.5 text-sm">
      <div className="flex items-baseline justify-between gap-4">
        <span className="truncate" title={scan.path}>
          {scan.path}
        </span>
        <span className="shrink-0 text-xs text-ink-faint tabular-nums">
          {running
            ? `${formatCount(handled)} of ${formatCount(scan.found)}`
            : `${parts.join(", ")}${scan.status === "completed" ? "" : ` (${scan.status})`} · ${timeAgo(scan.started_at)}`}
        </span>
      </div>
      {running && (
        <div className="mt-2">
          <ProgressBar value={scan.found ? handled / scan.found : 0} label="Files read" />
        </div>
      )}
      {scan.errors.length > 0 && (
        <details className="mt-1 text-xs text-ink-soft">
          <summary className="cursor-pointer">
            {plural(scan.failed, "file")} couldn&rsquo;t be read
          </summary>
          <ul className="mt-1 max-h-40 overflow-y-auto">
            {scan.errors.map((error) => (
              <li key={`${error.file}${error.reason}`} className="py-0.5">
                <span className="font-medium">{error.file}</span> {error.reason}
              </li>
            ))}
          </ul>
        </details>
      )}
    </li>
  );
}
