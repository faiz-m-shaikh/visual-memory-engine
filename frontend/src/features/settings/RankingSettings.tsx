import { useState } from "react";
import type { Preferences } from "@/api/types";
import { Button } from "@/components/Button";
import { NumberField, Row, Section, type SettingsSectionProps } from "./controls";

type Weights = Preferences["ranking"];

const DEFAULTS: Weights = { semantic: 0.4, region: 0.4, objects: 0.2 };

const SIGNALS: { key: keyof Weights; label: string; hint: string }[] = [
  { key: "semantic", label: "Whole picture", hint: "How well the entire frame fits the description." },
  { key: "region", label: "Best matching object", hint: "How well the closest detected object fits it." },
  {
    key: "objects",
    label: "Named objects",
    hint: "Whether the detector found the things you named. Unused if you name none.",
  },
];

export function RankingSettings({ preferences, save }: SettingsSectionProps) {
  const { ranking } = preferences;
  // Only set while a slider is being dragged; otherwise the saved weights show.
  const [draft, setDraft] = useState<Weights | null>(null);
  const shown = draft ?? ranking;
  const total = shown.semantic + shown.region + shown.objects;
  const changed = SIGNALS.some(({ key }) => ranking[key] !== DEFAULTS[key]);

  const commit = (weights: Weights | null) => {
    setDraft(null);
    if (weights) void save({ ...preferences, ranking: weights });
  };

  return (
    <Section title="Ranking">
      {SIGNALS.map(({ key, label, hint }) => (
        <Row key={key} label={label} hint={hint} htmlFor={`weight-${key}`}>
          <input
            id={`weight-${key}`}
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={shown[key]}
            onChange={(event) => setDraft({ ...shown, [key]: Number(event.target.value) })}
            onPointerUp={() => commit(draft)}
            onKeyUp={() => commit(draft)}
            className="w-36 accent-ink"
          />
          <span className="w-10 text-right text-sm text-ink-soft tabular-nums">
            {total ? Math.round((shown[key] / total) * 100) : 0}%
          </span>
        </Row>
      ))}
      <Row
        label="Near-duplicate sensitivity"
        hint="How many of a perceptual hash's 64 bits may differ between two versions of a photo."
        htmlFor="max-distance"
      >
        <NumberField
          id="max-distance"
          value={preferences.duplicates.max_distance}
          min={0}
          max={12}
          unit="bits"
          onCommit={(max_distance) =>
            void save({ ...preferences, duplicates: { max_distance: Math.round(max_distance) } })
          }
        />
      </Row>
      {changed && (
        <Button variant="quiet" className="-ml-3" onClick={() => commit(DEFAULTS)}>
          Restore default weights
        </Button>
      )}
    </Section>
  );
}
