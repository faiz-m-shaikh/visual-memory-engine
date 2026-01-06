import { CalendarRange, ChevronDown, RectangleHorizontal, ScanLine, X } from "lucide-react";
import { type ReactNode, useState } from "react";
import { useObjects } from "@/api/queries";
import type { Filters } from "@/api/types";
import { Button } from "@/components/Button";
import { Popover } from "@/components/Popover";
import { Segmented } from "@/components/Segmented";
import { fieldClass } from "@/components/fields";
import { hasFilters } from "@/lib/filters";
import { capitalize,
  labelName, formatCount, percent } from "@/lib/format";

interface FilterBarProps {
  filters: Filters;
  onChange: (filters: Filters) => void;
}

const KINDS = [
  { value: "all", label: "All" },
  { value: "image", label: "Photos" },
  { value: "video", label: "Videos" },
] as const;

export function FilterBar({ filters, onChange }: FilterBarProps) {
  const update = (change: Partial<Filters>) => onChange({ ...filters, ...change });
  return (
    <>
      <Segmented
        label="Media type"
        value={filters.kind ?? "all"}
        options={KINDS}
        onChange={(kind) => update({ kind: kind === "all" ? undefined : kind })}
      />
      <ObjectFilter filters={filters} update={update} />
      <DateFilter filters={filters} update={update} />
      <ShapeFilter filters={filters} update={update} />
      {hasFilters(filters) && (
        <Button variant="quiet" onClick={() => onChange({})}>
          Clear filters
        </Button>
      )}
    </>
  );
}

interface FilterProps {
  filters: Filters;
  update: (change: Partial<Filters>) => void;
}

function FilterButton({
  icon,
  active,
  open,
  onClick,
  children,
}: {
  icon: ReactNode;
  active: boolean;
  open: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      aria-expanded={open}
      onClick={onClick}
      className={`inline-flex h-8 items-center gap-1.5 rounded-md border px-2.5 text-sm transition-colors ${
        active
          ? "border-ink font-medium"
          : "border-line-strong text-ink-soft hover:bg-hover hover:text-ink"
      }`}
    >
      {icon}
      {children}
      <ChevronDown size={14} className="text-ink-faint" />
    </button>
  );
}

function ObjectFilter({ filters, update }: FilterProps) {
  const selected = filters.objects ?? [];
  const joiner = filters.object_match === "any" ? " or " : " + ";
  const summary =
    selected.length === 0
      ? "Objects"
      : selected.length <= 2
        ? selected.map(labelName).join(joiner)
        : `${selected.length} objects`;
  return (
    <Popover
      label="Filter by objects"
      trigger={({ open, toggle }) => (
        <FilterButton
          icon={<ScanLine size={15} />}
          active={selected.length > 0}
          open={open}
          onClick={toggle}
        >
          {summary}
        </FilterButton>
      )}
    >
      {() => <ObjectPicker filters={filters} update={update} />}
    </Popover>
  );
}

function ObjectPicker({ filters, update }: FilterProps) {
  const [search, setSearch] = useState("");
  const { data: categories = [] } = useObjects();
  const selected = filters.objects ?? [];
  const confidence = filters.min_confidence ?? 0;
  const visible = categories.filter((c) => c.label.includes(search.trim().toLowerCase()));

  const toggle = (label: string) => {
    const next = selected.includes(label)
      ? selected.filter((item) => item !== label)
      : [...selected, label];
    // Match mode and confidence mean nothing without an object to apply to.
    update(
      next.length
        ? { objects: next }
        : { objects: undefined, object_match: undefined, min_confidence: undefined },
    );
  };

  return (
    <div className="w-72">
      <div className="p-2">
        <input
          autoFocus
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          placeholder="Find an object"
          aria-label="Find an object"
          className={`${fieldClass} w-full`}
        />
      </div>
      <ul className="max-h-64 overflow-y-auto px-2 pb-2">
        {visible.map((category) => (
          <li key={category.label}>
            <label className="flex h-8 items-center gap-2.5 rounded-md px-2 text-sm hover:bg-hover">
              <input
                type="checkbox"
                checked={selected.includes(category.label)}
                onChange={() => toggle(category.label)}
                className="accent-ink"
              />
              <span className="flex-1">{labelName(category.label)}</span>
              <span className="text-xs text-ink-faint tabular-nums">
                {formatCount(category.media_count)}
              </span>
            </label>
          </li>
        ))}
        {!visible.length && (
          <li className="px-2 py-3 text-sm text-ink-soft">
            {categories.length ? "No detected object has that name." : "No objects detected yet."}
          </li>
        )}
      </ul>
      {selected.length > 0 && (
        <div className="flex flex-col gap-3 border-t border-line p-3">
          {selected.length > 1 && (
            <Segmented
              label="How to combine objects"
              value={filters.object_match ?? "all"}
              options={[
                { value: "all", label: "Has all of them" },
                { value: "any", label: "Has any" },
              ]}
              onChange={(object_match) => update({ object_match })}
            />
          )}
          <label className="text-sm">
            <span className="flex justify-between">
              Minimum confidence
              <span className="text-ink-faint tabular-nums">{percent(confidence)}</span>
            </span>
            <input
              type="range"
              min={0}
              max={0.95}
              step={0.05}
              value={confidence}
              onChange={(event) =>
                update({ min_confidence: Number(event.target.value) || undefined })
              }
              className="mt-1 w-full accent-ink"
            />
          </label>
        </div>
      )}
    </div>
  );
}

function DateFilter({ filters, update }: FilterProps) {
  const { captured_from: from, captured_to: to } = filters;
  const summary = from && to ? `${from} to ${to}` : from ? `Since ${from}` : to ? `Until ${to}` : "Date";
  return (
    <Popover
      label="Filter by date"
      trigger={({ open, toggle }) => (
        <FilterButton
          icon={<CalendarRange size={15} />}
          active={Boolean(from ?? to)}
          open={open}
          onClick={toggle}
        >
          {summary}
        </FilterButton>
      )}
    >
      {() => (
        <div className="flex w-56 flex-col gap-3 p-3 text-sm">
          <DateField label="From" value={from} max={to} onChange={(d) => update({ captured_from: d })} />
          <DateField label="To" value={to} min={from} onChange={(d) => update({ captured_to: d })} />
        </div>
      )}
    </Popover>
  );
}

interface DateFieldProps {
  label: string;
  value?: string;
  min?: string;
  max?: string;
  onChange: (value: string | undefined) => void;
}

function DateField({ label, value, min, max, onChange }: DateFieldProps) {
  return (
    <label className="flex items-center justify-between gap-2">
      {label}
      <span className="flex items-center gap-1">
        <input
          type="date"
          value={value ?? ""}
          min={min}
          max={max}
          onChange={(event) => onChange(event.target.value || undefined)}
          className={fieldClass}
        />
        {value && (
          <button type="button" aria-label={`Clear ${label}`} onClick={() => onChange(undefined)}>
            <X size={14} />
          </button>
        )}
      </span>
    </label>
  );
}

const SHAPES = ["landscape", "portrait", "square"] as const;

function ShapeFilter({ filters, update }: FilterProps) {
  return (
    <Popover
      label="Filter by shape"
      trigger={({ open, toggle }) => (
        <FilterButton
          icon={<RectangleHorizontal size={15} />}
          active={filters.orientation !== undefined}
          open={open}
          onClick={toggle}
        >
          {filters.orientation ? capitalize(filters.orientation) : "Shape"}
        </FilterButton>
      )}
    >
      {(close) => (
        <ul className="w-40 p-1">
          {[undefined, ...SHAPES].map((shape) => (
            <li key={shape ?? "any"}>
              <button
                type="button"
                onClick={() => {
                  update({ orientation: shape });
                  close();
                }}
                className={`h-8 w-full rounded-md px-2.5 text-left text-sm hover:bg-hover ${
                  filters.orientation === shape ? "font-medium" : "text-ink-soft"
                }`}
              >
                {shape ? capitalize(shape) : "Any shape"}
              </button>
            </li>
          ))}
        </ul>
      )}
    </Popover>
  );
}
