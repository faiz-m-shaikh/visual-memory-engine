import { type ReactNode, useState } from "react";
import type { Preferences } from "@/api/types";
import { fieldClass } from "@/components/fields";

export interface SettingsSectionProps {
  preferences: Preferences;
  save: (preferences: Preferences) => Promise<void>;
}

export function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="py-7">
      <h2 className="headline mb-3 text-xl">{title}</h2>
      {children}
    </section>
  );
}

interface RowProps {
  label: string;
  hint?: ReactNode;
  htmlFor?: string;
  children: ReactNode;
}

export function Row({ label, hint, htmlFor, children }: RowProps) {
  return (
    <div className="flex items-center justify-between gap-8 py-3">
      <div className="min-w-0">
        <label htmlFor={htmlFor} className="text-sm font-medium">
          {label}
        </label>
        {hint && <p className="max-w-md text-sm text-ink-soft">{hint}</p>}
      </div>
      <div className="flex shrink-0 items-center gap-2">{children}</div>
    </div>
  );
}

interface NumberFieldProps {
  id: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  unit?: string;
  onCommit: (value: number) => void;
}

/** Commits on blur or Enter, so half-typed numbers are never saved. */
export function NumberField({ id, value, min, max, step = 1, unit, onCommit }: NumberFieldProps) {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = () => {
    if (draft === null) return;
    const parsed = Number(draft);
    setDraft(null);
    if (draft.trim() === "" || Number.isNaN(parsed)) return;
    const next = Math.min(Math.max(parsed, min), max);
    if (next !== value) onCommit(next);
  };
  return (
    <>
      <input
        id={id}
        type="number"
        value={draft ?? value}
        min={min}
        max={max}
        step={step}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={commit}
        onKeyDown={(event) => event.key === "Enter" && commit()}
        className={`${fieldClass} w-24 text-right tabular-nums`}
      />
      <span className="w-14 text-sm text-ink-faint">{unit}</span>
    </>
  );
}

interface ToggleProps {
  id: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}

export function Toggle({ id, checked, onChange }: ToggleProps) {
  return (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className={`relative h-5 w-9 rounded-full transition-colors ${checked ? "bg-ink" : "bg-line-strong"}`}
    >
      <span
        className={`absolute top-0.5 size-4 rounded-full bg-canvas transition-[left] ${checked ? "left-[18px]" : "left-0.5"}`}
      />
    </button>
  );
}
