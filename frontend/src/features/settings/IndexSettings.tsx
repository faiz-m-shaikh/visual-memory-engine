import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "@/api/client";
import { keys } from "@/api/queries";
import type { Preferences } from "@/api/types";
import { Button } from "@/components/Button";
import { Segmented } from "@/components/Segmented";
import { useErrorToast, useToast } from "@/components/Toast";
import { formatCount } from "@/lib/format";
import { NumberField, Row, Section, type SettingsSectionProps } from "./controls";

const SPACE_NAMES = { frame: "Whole pictures", region: "Detected objects" };

export function IndexSettings({ preferences, save }: SettingsSectionProps) {
  const { index } = preferences;
  const client = useQueryClient();
  const notify = useToast();
  const onError = useErrorToast();
  const { data: system } = useQuery({
    queryKey: keys.system,
    queryFn: api.system,
    refetchInterval: ({ state }) => (state.data?.maintenance ? 1_000 : 10_000),
  });
  const refresh = () => client.invalidateQueries({ queryKey: keys.system });
  const rebuild = useMutation({ mutationFn: api.rebuildIndex, onSuccess: refresh, onError });
  const repair = useMutation({
    mutationFn: api.repairIndex,
    onSuccess: (spaces) => {
      notify(
        spaces.every((space) => space.consistent)
          ? "The index matches the library"
          : "Some vectors are still being indexed",
      );
      return refresh();
    },
    onError,
  });
  const set = (change: Partial<Preferences["index"]>) =>
    void save({ ...preferences, index: { ...index, ...change } });
  const busy = Boolean(system?.maintenance);

  return (
    <Section title="Search index">
      <Row
        label="Method"
        hint="Exact compares every vector. HNSW follows a graph: much faster on large libraries, but it can miss a few neighbors. Automatic picks by size."
      >
        <Segmented
          label="Index method"
          value={index.mode}
          options={[
            { value: "auto", label: "Automatic" },
            { value: "exact", label: "Exact" },
            { value: "hnsw", label: "HNSW" },
          ]}
          onChange={(mode) => set({ mode })}
        />
      </Row>
      {index.mode === "auto" && (
        <Row label="Switch to HNSW at" htmlFor="hnsw-min">
          <NumberField
            id="hnsw-min"
            value={index.hnsw_min_vectors}
            min={0}
            max={10_000_000}
            step={1000}
            unit="vectors"
            onCommit={(hnsw_min_vectors) => set({ hnsw_min_vectors })}
          />
        </Row>
      )}
      {index.mode !== "exact" && (
        <>
          <Row
            label="Links per vector (M)"
            hint="More links find more neighbors and use more memory. Changing it rebuilds the graph."
            htmlFor="hnsw-m"
          >
            <NumberField
              id="hnsw-m"
              value={index.hnsw_m}
              min={4}
              max={64}
              onCommit={(hnsw_m) => set({ hnsw_m })}
            />
          </Row>
          <Row
            label="Search effort (efSearch)"
            hint="How many candidates each search explores. Takes effect immediately."
            htmlFor="hnsw-ef"
          >
            <NumberField
              id="hnsw-ef"
              value={index.hnsw_ef_search}
              min={8}
              max={2048}
              step={16}
              onCommit={(hnsw_ef_search) => set({ hnsw_ef_search })}
            />
          </Row>
        </>
      )}
      {system && (
        <table className="mt-3 w-full text-sm">
          <thead>
            <tr className="border-b border-line text-left text-xs text-ink-faint">
              <th className="py-1.5 font-normal">Index</th>
              <th className="font-normal">Method in use</th>
              <th className="text-right font-normal">Vectors</th>
              <th className="text-right font-normal">State</th>
            </tr>
          </thead>
          <tbody>
            {system.indexes.map((space) => (
              <tr key={space.space} className="border-b border-line">
                <td className="py-2">{SPACE_NAMES[space.space]}</td>
                <td>{space.kind === "hnsw" ? "HNSW" : "Exact"}</td>
                <td className="text-right tabular-nums">{formatCount(space.vectors)}</td>
                <td className={`text-right ${space.consistent ? "text-ok" : "text-ink-soft"}`}>
                  {space.consistent ? "Matches library" : "Catching up"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <div className="mt-4 flex items-center gap-2">
        <Button disabled={busy || repair.isPending} onClick={() => repair.mutate()}>
          Check and repair
        </Button>
        <Button disabled={busy || rebuild.isPending} onClick={() => rebuild.mutate()}>
          Rebuild index
        </Button>
        <span className="text-sm text-ink-soft">
          {system?.maintenance ? `${system.maintenance}…` : system?.maintenance_error}
        </span>
      </div>
    </Section>
  );
}
