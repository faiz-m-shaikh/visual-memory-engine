import type { Box, LiveObject, Thing } from "@/api/types";
import { iou, move, onlyObjects, visibleShare } from "./boxes";
import { SAME_LOOK, allThings, candidates } from "./memory";
import { Movement, toGray } from "./motion";
import { averageScores, rankedNames } from "./names";
import { getState } from "./store";
import { pair } from "./tracking";
import type { Found, State } from "./types";
import * as vision from "./vision";

const MAX_MISSES = 2;
const LOOKS = 6;
const SURE_AT_FIRST_SIGHT = 0.5;

interface Followed {
  id: number;
  box: Box;
  found: Found[];
  names: [string, number][];
  looks: number;
  misses: number;
  thingId: number | null;
}

/**
 * When the camera moves fast, an object can be found anew before its old box is given up.
 * Of two that are the same thing or overlap under one name, keep the one just seen.
 */
export function withoutEchoes<T extends Pick<Followed, "box" | "misses" | "names" | "thingId">>(
  followed: T[],
): T[] {
  const freshFirst = [...followed].sort((a, b) => a.misses - b.misses);
  return freshFirst.filter((one, index) =>
    freshFirst.slice(0, index).every((kept) => {
      if (one.misses === 0 && one.thingId === null) return true;
      const sameThing = one.thingId !== null && one.thingId === kept.thingId;
      const sameName = one.names[0]?.[0] === kept.names[0]?.[0];
      return !sameThing && !(sameName && iou(one.box, kept.box) > 0.2);
    }),
  );
}

/**
 * The same approach as `live.py`: every picture moves the known boxes along with the
 * camera, while the models look at the latest one in the background.
 */
export class LiveView {
  private followed: Followed[] = [];
  private readonly movement = new Movement();
  private moved = { dx: 0, dy: 0 };
  private scene = 0;
  private looking = false;
  private nextId = 1;

  async show(file: Blob, describe: (state: State, id: number) => Thing | null) {
    const picture = await createImageBitmap(file);
    const shift = this.movement.next(toGray(picture, picture.width, picture.height));
    if (shift) {
      this.moved.dx += shift.dx;
      this.moved.dy += shift.dy;
      for (const one of this.followed) one.box = move(one.box, shift.dx, shift.dy);
    } else {
      this.followed = [];
      this.scene++;
    }
    this.followed = this.followed.filter(({ box }) => visibleShare(box) > 0.25);
    if (this.looking) picture.close();
    else void this.look(picture);
    const state = await getState();
    return this.followed
      .filter(({ looks, found }) => looks > 1 || (found[0]?.confidence ?? 0) >= SURE_AT_FIRST_SIGHT)
      .map(({ id, box, names, thingId }): LiveObject => {
        const known = thingId === null ? null : describe(state, thingId);
        const [label, certainty] = names[0] ?? ["thing", 0];
        return { id, box, name: known?.name ?? label, certainty, known };
      });
  }

  private async look(picture: ImageBitmap): Promise<void> {
    this.looking = true;
    this.moved = { dx: 0, dy: 0 };
    const { scene } = this;
    try {
      const found = onlyObjects(await vision.look(picture));
      if (scene !== this.scene) return;
      // The camera kept moving while the models were busy.
      const { dx, dy } = this.moved;
      const now = found.map((one) => ({ one, box: move(one.box, dx, dy) }));
      const pairs = pair(this.followed, now, (known, fresh) => iou(known.box, fresh.box), 0.3);
      for (const known of this.followed) {
        const fresh = pairs.get(known);
        if (!fresh) {
          known.misses++;
          continue;
        }
        known.box = fresh.box;
        known.misses = 0;
        known.looks++;
        known.found = [fresh.one, ...known.found].slice(0, LOOKS);
      }
      const used = new Set(pairs.values());
      this.followed = this.followed.filter(({ misses }) => misses <= MAX_MISSES);
      for (const fresh of now)
        if (!used.has(fresh))
          this.followed.push({
            id: this.nextId++,
            box: fresh.box,
            found: [fresh.one],
            names: [],
            looks: 1,
            misses: 0,
            thingId: null,
          });
      const things = allThings(await getState());
      for (const known of this.followed) {
        const scores = averageScores(known.found.map(({ names }) => ({ names, weight: 1 })));
        known.names = rankedNames(scores, 3);
        const views = known.found.map(({ look }) => look);
        const names = known.names.map(([name]) => name);
        known.thingId = candidates(things, views, names, SAME_LOOK)[0]?.id ?? null;
      }
      this.followed = withoutEchoes(this.followed);
    } catch (error) {
      // The next picture gets another try.
      console.error("Live detection failed", error);
    } finally {
      this.looking = false;
    }
  }
}
