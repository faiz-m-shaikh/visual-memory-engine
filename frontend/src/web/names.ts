import vocabulary from "./vocabulary.json";

export const LABELS: readonly string[] = vocabulary.labels;
const CATEGORIES: readonly string[] = vocabulary.categories;
const DEPICTIONS = new Set(vocabulary.depictions);
const CATEGORY_OF = new Map(LABELS.map((label, index) => [label, CATEGORIES[index] ?? ""]));

/** Similarities differ by hundredths; this turns them into usable odds. */
const SHARPNESS = 40;

/** Walls, shadows and door handles are recognized so that they can be left out. */
export const isItem = (label: string) => !!CATEGORY_OF.get(label);
export const categoryOf = (label: string) => CATEGORY_OF.get(label) || "Other";
export const showsPictures = (label: string) => DEPICTIONS.has(label);
export const isAlive = (label: string) => categoryOf(label) === "People and animals";
/** Whether something seen inside this is a piece of it, not something on or in it. */
export const hasParts = (label: string) =>
  isItem(label) && categoryOf(label) !== "Furniture" && !showsPictures(label);

export function bestName(scores: ArrayLike<number>): string {
  let best = 0;
  for (let index = 1; index < scores.length; index++)
    if ((scores[index] as number) > (scores[best] as number)) best = index;
  return LABELS[best] ?? "thing";
}

/** The likeliest names with their probabilities, leaving out what is not an object. */
export function rankedNames(scores: ArrayLike<number>, count: number): [string, number][] {
  let top = -Infinity;
  for (let index = 0; index < scores.length; index++) top = Math.max(top, scores[index] as number);
  const totals = new Map<string, number>();
  let sum = 0;
  for (let index = 0; index < scores.length; index++) {
    const weight = Math.exp(((scores[index] as number) - top) * SHARPNESS);
    sum += weight;
    const label = LABELS[index] as string;
    if (CATEGORIES[index]) totals.set(label, (totals.get(label) ?? 0) + weight);
  }
  return [...totals]
    .map(([label, weight]): [string, number] => [label, weight / sum])
    .sort((a, b) => b[1] - a[1])
    .slice(0, count);
}

export function averageScores(rows: { names: Float32Array; weight: number }[]): Float32Array {
  const total = new Float32Array(rows[0]?.names.length ?? 0);
  const weights = rows.reduce((sum, row) => sum + row.weight, 0);
  for (const { names, weight } of rows)
    for (let index = 0; index < total.length; index++)
      total[index] = (total[index] as number) + ((names[index] as number) * weight) / weights;
  return total;
}
