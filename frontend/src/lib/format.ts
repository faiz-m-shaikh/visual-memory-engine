const count = new Intl.NumberFormat();
const day = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" });
const dayAndTime = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

export const formatCount = (value: number) => count.format(value);
export const formatDay = (iso: string) => day.format(new Date(iso));
export const formatDateTime = (iso: string) => dayAndTime.format(new Date(iso));

export function plural(value: number, singular: string, many = `${singular}s`): string {
  return `${formatCount(value)} ${value === 1 ? singular : many}`;
}

/** "2 videos", or "1 video and 1 photo" when a photo is among them. */
export function countRecordings(found: { media_kind: "image" | "video" }[], more = ""): string {
  const photos = found.filter((one) => one.media_kind === "image").length;
  return [
    [found.length - photos, "video"] as const,
    [photos, "photo"] as const,
  ]
    .filter(([count]) => count > 0)
    .map(([count, kind]) => plural(count, `${more}${kind}`))
    .join(" and ");
}

export function formatBytes(bytes: number): string {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1000 && unit < units.length - 1) {
    value /= 1000;
    unit += 1;
  }
  return `${unit === 0 || value >= 100 ? Math.round(value) : value.toFixed(1)} ${units[unit]}`;
}

/** 75000 -> "1:15", 3675000 -> "1:01:15" */
export function formatTimestamp(ms: number): string {
  const total = Math.floor(ms / 1000);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = String(total % 60).padStart(2, "0");
  return hours ? `${hours}:${String(minutes).padStart(2, "0")}:${seconds}` : `${minutes}:${seconds}`;
}

export function formatMilliseconds(ms: number): string {
  if (ms < 10) return `${ms.toFixed(1)} ms`;
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

export function timeAgo(iso: string, now = Date.now()): string {
  const seconds = Math.round((now - new Date(iso).getTime()) / 1000);
  if (seconds < 45) return "just now";
  if (seconds < 3600) return `${Math.max(1, Math.round(seconds / 60))} min ago`;
  if (seconds < 86_400) return `${Math.round(seconds / 3600)} h ago`;
  return formatDay(iso);
}

export const percent = (fraction: number) => `${Math.round(fraction * 100)}%`;

export const capitalize = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

/** Display form of a detector label. */
export const labelName = (label: string) => 
  capitalize(label.replace(/^(tv|usb|vr|lego|id|dvd)\b/, (word) => word.toUpperCase()));

/** What to call a recording: its file name without the ending. */
export const titleOf = (filename: string) => filename.replace(/\.[a-z0-9]{2,4}$/i, "");

/** 2917 -> "2.92 s" */
export const formatSeconds = (ms: number) => `${(ms / 1000).toFixed(2)} s`;
