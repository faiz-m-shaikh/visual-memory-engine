import { dot } from "./boxes";
import { categoryOf } from "./names";
import type { Details, Item, Recording, State, Vector } from "./types";

// The same rules as `library/memory.py`; see there for how the numbers were found.
export const SAME_LOOK = 0.82;
const SAME_THING = 0.86;
const UNMISTAKABLE = 0.9;
/** This remembers belongings. Recognizing people is deliberately left out. */
const NEVER_REMEMBERED = "person";

/** A thing with its sightings, latest first. */
export interface Remembered {
  details: Details;
  sightings: { item: Item; recording: Recording }[];
}

export const seenAt = ({ item, recording }: { item: Item; recording: Recording }) =>
  new Date(Date.parse(recording.capturedAt) + item.firstMs);

export const surest = (thing: Remembered): Item =>
  thing.sightings
    .map(({ item }) => item)
    .reduce((best, item) =>
      item.certainty * item.confidence > best.certainty * best.confidence ? item : best,
    );

export const nameOf = (thing: Remembered) => thing.details.name ?? surest(thing).label;

export function categoryOfThing(thing: Remembered): string {
  const named = categoryOf((thing.details.name ?? "").toLowerCase());
  return named === "Other" ? categoryOf(surest(thing).label) : named;
}

export const plausibleNames = (item: Pick<Item, "label" | "alternatives">) => [
  item.label,
  ...item.alternatives.slice(0, 2),
];

/** Everything known, most recently seen first. */
export function allThings(state: State): Remembered[] {
  const recordings = new Map(state.recordings.map((one) => [one.id, one]));
  const details = new Map(state.things.map((one) => [one.id, one]));
  const things = new Map<number, Remembered>();
  const sightings = state.items
    .flatMap((item) => {
      const recording = recordings.get(item.recordingId);
      return recording && item.thingId !== null && !item.dismissed ? [{ item, recording }] : [];
    })
    .sort((a, b) => seenAt(b).getTime() - seenAt(a).getTime() || a.item.id - b.item.id);
  for (const sighting of sightings) {
    const id = sighting.item.thingId as number;
    const known = details.get(id);
    if (!known) continue;
    if (!things.has(id)) things.set(id, { details: known, sightings: [] });
    things.get(id)?.sightings.push(sighting);
  }
  return [...things.values()];
}

/** How closely new looks resemble known ones: the best match of each, averaged. */
export function likenessOf(known: readonly Vector[], views: readonly Vector[]): number {
  const best = views.map((view) => Math.max(0, ...known.map((one) => dot(one, view))));
  return best.reduce((sum, value) => sum + value, 0) / Math.max(best.length, 1);
}

/** The things something could be, most alike first. */
export function candidates(
  things: readonly Remembered[],
  views: readonly Vector[],
  names: readonly string[],
  neededLook = SAME_THING,
): { id: number; likeness: number }[] {
  if (names[0] === NEVER_REMEMBERED) return [];
  return things
    .flatMap((thing) => {
      const likeness = likenessOf(
        thing.sightings.flatMap(({ item }) => item.views),
        views,
      );
      const itsNames = new Set(thing.sightings.flatMap(({ item }) => plausibleNames(item)));
      if (thing.details.name) itsNames.add(thing.details.name.toLowerCase());
      const needed = names.some((name) => itsNames.has(name)) ? neededLook : UNMISTAKABLE;
      return likeness >= needed ? [{ id: thing.details.id, likeness }] : [];
    })
    .sort((a, b) => b.likeness - a.likeness);
}

/** Link a recording's new items with things already known, or start new things. */
export function remember(state: State, recordingId: number): State {
  const own = state.items.filter((item) => item.recordingId === recordingId);
  // Things already accounted for here: two mugs in one picture are two mugs.
  const taken = new Set(own.map((item) => item.thingId).filter((id) => id !== null));
  const fresh = own.filter(
    (item) => item.thingId === null && !item.dismissed && item.label !== NEVER_REMEMBERED,
  );
  const known = allThings(state);
  const options = fresh
    .flatMap((item) =>
      candidates(known, item.views, plausibleNames(item)).map(
        ({ id, likeness }) => ({ item, id, likeness }),
      ),
    )
    .sort((a, b) => b.likeness - a.likeness);
  const links = new Map<number, number>();
  for (const { item, id } of options) {
    if (links.has(item.id) || taken.has(id)) continue;
    links.set(item.id, id);
    taken.add(id);
  }
  let { nextId } = state;
  const things = [...state.things];
  for (const item of fresh) {
    if (links.has(item.id)) continue;
    links.set(item.id, nextId);
    things.push({ id: nextId++, name: null });
  }
  return {
    ...state,
    nextId,
    things,
    items: state.items.map((item) => ({ ...item, thingId: links.get(item.id) ?? item.thingId })),
  };
}

/** Drop things that no recording shows anymore. */
export function forgetUnseen(state: State): State {
  const seen = new Set(state.items.map((item) => item.thingId));
  return { ...state, things: state.things.filter(({ id }) => seen.has(id)) };
}

// --- asking ---------------------------------------------------------------------

const QUESTION =
  /^\s*(?:where(?:'s|’s|\s+is|\s+are|\s+was|\s+were|\s+did\s+i|\s+have\s+i|\s+can\s+i)?|what(?:'s|’s|\s+is|\s+was)|have\s+(?:you|i)|did\s+(?:you|i)|when\s+did\s+i|find|show(?:\s+me)?|i\s+(?:lost|need|can't\s+find))\b\s*/i;
const VERB = /^(?:last\s+)?(?:see|seen|saw|leave|left|put|find|keep|have|lose|lost)\b\s*/i;
const LEADING = /^(?:(?:in|on|at|my|the|our|a|an|all|some|any|of)\s+)+/i;
const FILLER = new Set("my the a an our is are at in on last seen it to of".split(" "));

/** Everyday words for what the detector calls something else. */
const SYNONYMS: Record<string, string> = {
  phone: "cell phone",
  iphone: "cell phone",
  sofa: "couch",
  fridge: "refrigerator",
  television: "tv",
  screen: "monitor",
  shades: "sunglasses",
  specs: "glasses",
  plant: "potted plant",
  rucksack: "backpack",
  luggage: "suitcase",
  stereo: "radio",
  notebook: "laptop",
  macbook: "laptop",
  flask: "thermos",
  controller: "game controller",
  photo: "picture frame",
  headset: "headphones",
};

/** Things by name, as in "where did I leave my keys?". */
export function find(state: State, question: string): Remembered[] {
  const cleaned = question.trim().replace(/\s+/g, " ").replace(/[?.!\s]+$/, "");
  const subject =
    cleaned.replace(QUESTION, "").replace(VERB, "").replace(LEADING, "").trim() || cleaned;
  const things = allThings(state);
  const words = subject
    .toLowerCase()
    .split(/[^\p{L}\p{N}'-]+/u)
    .filter((word) => word && !FILLER.has(word));
  const matching = (wanted: string[]) =>
    things.filter(
      (thing) => wanted.length > 0 && wanted.every((word) => hasWord(searchable(thing), word)),
    );
  let found = matching(words);
  if (!found.length) found = matching(words.map((word) => SYNONYMS[word] ?? SYNONYMS[singular(word)] ?? word));
  const exact = (thing: Remembered) => nameOf(thing).toLowerCase() === words.join(" ");
  // "charger" means the charger before it means the laptop charger.
  return found.sort((a, b) => Number(exact(b)) - Number(exact(a)));
}

const searchable = (thing: Remembered) =>
  `${nameOf(thing)} ${surest(thing).label} ${categoryOfThing(thing)}`.toLowerCase();

const singular = (word: string) => (word.length > 3 && word.endsWith("s") ? word.slice(0, -1) : word);

function hasWord(text: string, word: string): boolean {
  const start = singular(word);
  return text.split(/[^\p{L}\p{N}'-]+/u).some((own) => own.startsWith(start)) || text.includes(` ${word}`);
}
