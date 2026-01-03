"""The memory: which things exist, and in which recordings each was seen.

Every recording yields items, the objects visible in it. Here items are linked into
things: the camera in today's video and the one filmed last week are recognized as the
same camera. That is what makes it possible to say where something was last seen.
"""

import re
import threading
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, selectinload

from vme.db.models import (
    Detection,
    Embedding,
    EmbeddingKind,
    Item,
    Media,
    Thing,
    VisionModel,
)
from vme.db.session import Database
from vme.errors import NotFoundError
from vme.indexing.items import feature
from vme.search.query import recognize_objects
from vme.vision.types import Vectors, VisionBackend
from vme.vision.vocabulary import CATEGORY_OF, ITEM_LABELS, OTHER_CATEGORY

# Cosine similarity between two looks at a thing, chosen on half of the objects in the
# rendered benchmark. On the other half it links 85% of repeated sightings, and 96% of the
# links are right. CLIP's embeddings, used before, linked 59%.
_SAME_LOOK = 0.82
# Recordings are compared look by look and averaged. Many looks give chance many tries, and
# a mistake stays in the memory, so more is asked for than while a camera is running.
_SAME_THING = 0.86
# Without a name to go by, only a near-perfect match will do.
_UNMISTAKABLE = 0.9
_VIEWS_PER_THING = 24
_PLAUSIBLE_NAMES = 3
# This remembers belongings. Recognizing people is deliberately left out.
_NEVER_REMEMBERED = frozenset(["person"])
# How well a description must fit a thing's looks before it is offered as an answer.
_LOOKS_LIKE_WORDS = 0.24
_MAX_GUESSES = 6

_QUESTION = re.compile(
    r"""^\s*(?:(?:hey|please|ok)\s+)*
    (?:where(?:'s|\s+is|\s+are|\s+was|\s+were|\s+did\s+i|\s+have\s+i|\s+do\s+i|\s+can\s+i)?
      |what(?:'s|\s+is|\s+was)|have\s+(?:you|i)|did\s+(?:you|i)|when\s+did\s+i|find|show(?:\s+me)?
      |i\s+(?:lost|need|can't\s+find))?\b\s*
    (?:last\s+)?(?:(?:see|seen|saw|leave|left|put|find|keep|have|lose|lost)\b)?\s*
    (?:(?:in|on|at|my|the|our|a|an|all|some|any|of)\s+)*""",
    re.IGNORECASE | re.VERBOSE,
)
_FILLER = frozenset(
    ("my", "the", "a", "an", "our", "is", "are", "at", "in", "on", "last", "seen", "it", "to", "of")
)


@dataclass(slots=True)
class Remembered:
    """A thing with its sightings, latest first."""

    thing: Thing
    sightings: list[Item]

    @property
    def last(self) -> Item:
        return self.sightings[0]

    @property
    def surest(self) -> Item:
        return max(self.sightings, key=lambda item: item.certainty * item.confidence)

    @property
    def name(self) -> str:
        return self.thing.name or self.surest.label

    @property
    def category(self) -> str:
        """From the user's name if it is a known word, else from the detector's."""
        known = CATEGORY_OF.get((self.thing.name or "").lower())
        return known or CATEGORY_OF.get(self.surest.label, OTHER_CATEGORY)


@dataclass(frozen=True, slots=True)
class Answer:
    things: list[Remembered]
    # False when nothing has that name and these merely look like the description.
    certain: bool = True


@dataclass(frozen=True, slots=True)
class Evidence:
    """What a sighting rests on."""

    # In how many analyzed pictures it was detected.
    looks: int
    # Similarity to the other sightings of the same thing, by their ids.
    likeness: dict[int, float]


@dataclass(frozen=True, slots=True)
class _Views:
    """Every remembered view of every thing, for matching something new against."""

    vectors: Vectors
    owners: np.ndarray[Any, np.dtype[np.int64]]
    names: dict[int, frozenset[str]]

    def best(
        self, views: Vectors, names: Iterable[str], needed_look: float
    ) -> list[tuple[float, int]]:
        """Things this could be, with their similarity, most alike first."""
        if not len(self.owners):
            return []
        closeness = self.vectors @ views.T
        wanted = frozenset(names)
        passed = []
        for thing_id in np.unique(self.owners).tolist():
            score = float(closeness[self.owners == thing_id].max(axis=0).mean())
            needed = needed_look if wanted & self.names[thing_id] else _UNMISTAKABLE
            if score >= needed:
                passed.append((score, thing_id))
        return sorted(passed, reverse=True)


class Memory:
    def __init__(
        self, database: Database, vision: VisionBackend, on_change: Callable[[], None]
    ) -> None:
        self._database = database
        self._vision = vision
        self._on_change = on_change
        self._lock = threading.Lock()
        self._views: _Views | None = None

    # --- learning -----------------------------------------------------------------

    def remember(self, session: Session, media_id: int) -> None:
        """Link a recording's new items with things already known, or start new things."""
        items = session.scalars(select(Item).where(Item.media_id == media_id)).all()
        # Things already accounted for here: two mugs in one picture are two mugs.
        taken = {item.thing_id for item in items if item.thing_id is not None}
        fresh = [
            item
            for item in items
            if item.thing_id is None and not item.dismissed and item.label not in _NEVER_REMEMBERED
        ]
        known = self._load_views(session)
        own_views = _views_by_item(session, [item.id for item in fresh], self._fingerprint)
        options = sorted(
            (
                (score, index, thing_id)
                for index, item in enumerate(fresh)
                if item.id in own_views
                for score, thing_id in known.best(
                    own_views[item.id], _plausible_names(item), _SAME_THING
                )
            ),
            reverse=True,
        )
        for _, index, thing_id in options:
            if fresh[index].thing_id is None and thing_id not in taken:
                fresh[index].thing_id = thing_id
                taken.add(thing_id)
        for item in fresh:
            if item.thing_id is None:
                item.thing = Thing()
        session.flush()
        for item in items:
            session.refresh(item, ["thing"])
            feature(session, item)
        _forget_unseen(session)
        self._forget_views()

    def recognize(self, views: Vectors, names: Iterable[str]) -> int | None:
        """The known thing that something in front of the camera most likely is."""
        names = frozenset(names)
        if names & _NEVER_REMEMBERED:
            return None
        with self._lock:
            known = self._views
        if known is None:
            with self._database.read() as session:
                known = self._load_views(session)
            with self._lock:
                self._views = known
        matches = known.best(views, names, _SAME_LOOK)
        return matches[0][1] if matches else None

    # --- recalling ----------------------------------------------------------------

    def things(self) -> list[Remembered]:
        """Everything known, most recently seen first."""
        return self._load()

    def thing(self, thing_id: int) -> Remembered:
        found = self._load(Item.thing_id == thing_id)
        if not found:
            raise NotFoundError("That thing is no longer in the memory")
        return found[0]

    def find(self, question: str) -> Answer:
        """Things by name, as in "where did I leave my keys?", or else by looks."""
        cleaned = " ".join(question.split()).strip(" ?.!")
        subject = _QUESTION.sub("", cleaned, count=1).strip() or cleaned
        found = self._load()
        words = [w for w in re.findall(r"[\w'-]+", subject.lower()) if w not in _FILLER]
        exact = [e for e in found if words and all(_has_word(_searchable(e), w) for w in words)]
        if exact:
            # "charger" means the charger before it means the laptop charger.
            exact.sort(key=lambda e: e.name.lower().split() != words)
            return Answer(exact)
        labels = set(recognize_objects(subject, ITEM_LABELS))
        same_kind = [e for e in found if {e.surest.label, (e.thing.name or "").lower()} & labels]
        if same_kind:
            return Answer(same_kind)
        return Answer(self._by_looks(subject, found), certain=False)

    def _by_looks(self, subject: str, found: list[Remembered]) -> list[Remembered]:
        if not found or not self._vision.is_ready():
            return []
        words = self._vision.embed_texts([f"a photo of a {subject}"])[0]
        with self._database.read() as session:
            rows = session.execute(
                select(Item.thing_id, Embedding.vector)
                .join(Detection, Detection.item_id == Item.id)
                .join(Embedding, Embedding.detection_id == Detection.id)
                .join(VisionModel, VisionModel.id == Embedding.model_id)
                .where(
                    Embedding.kind == EmbeddingKind.REGION,
                    VisionModel.fingerprint == self._vision.embedder.fingerprint,
                )
            ).all()
        scores: dict[int, float] = defaultdict(float)
        for thing_id, vector in rows:
            if thing_id is not None:
                likeness = float(np.frombuffer(vector, np.float32) @ words)
                scores[thing_id] = max(scores[thing_id], likeness)
        likely = [e for e in found if scores[e.thing.id] >= _LOOKS_LIKE_WORDS]
        return sorted(likely, key=lambda e: -scores[e.thing.id])[:_MAX_GUESSES]

    def items_of(self, media_id: int) -> list[Item]:
        with self._database.read() as session:
            query = select(Item).where(Item.media_id == media_id).order_by(Item.first_ms, Item.id)
            return list(session.scalars(query.options(*_WITH_CONTEXT)))

    def recordings_per_thing(self) -> dict[int, int]:
        with self._database.read() as session:
            rows = session.execute(
                select(Item.thing_id, func.count(Item.media_id.distinct()))
                .where(Item.thing_id.is_not(None))
                .group_by(Item.thing_id)
            )
            return {thing_id: count for thing_id, count in rows if thing_id is not None}

    def evidence(self, item_id: int) -> Evidence:
        with self._database.read() as session:
            item = _get_item(session, item_id)
            looks = session.scalar(
                select(func.count()).select_from(Detection).where(Detection.item_id == item_id)
            )
            ids = [item_id]
            if item.thing_id is not None:
                ids += session.scalars(select(Item.id).where(Item.thing_id == item.thing_id))
            views = _views_by_item(session, ids, self._fingerprint)
        own = views.pop(item_id, None)
        likeness = {
            other: float((theirs @ own.T).max(axis=0).mean())
            for other, theirs in views.items()
            if own is not None
        }
        return Evidence(looks or 0, likeness)

    # --- correcting ---------------------------------------------------------------

    def rename(self, thing_id: int, name: str | None) -> Remembered:
        """None goes back to the detector's name."""
        with self._database.write() as session:
            thing = session.get(Thing, thing_id)
            if thing is None:
                raise NotFoundError("That thing is no longer in the memory")
            thing.name = name
            session.flush()
            for item in thing.items:
                feature(session, item)
        self._changed()
        return self.thing(thing_id)

    def separate(self, item_id: int) -> Remembered:
        """Take one sighting out of a thing it does not belong to."""
        with self._database.write() as session:
            item = _get_item(session, item_id)
            item.thing = Thing()
            item.dismissed = False
            session.flush()
            thing_id = item.thing.id
            feature(session, item)
            _forget_unseen(session)
        self._changed()
        return self.thing(thing_id)

    def forget(self, thing_id: int) -> None:
        """Remove a thing with all its sightings. The recordings stay."""
        for sighting in self.thing(thing_id).sightings:
            self.dismiss(sighting.id)

    def dismiss(self, item_id: int) -> None:
        """Drop a sighting that is not a thing at all."""
        with self._database.write() as session:
            item = _get_item(session, item_id)
            item.thing, item.dismissed = None, True
            session.flush()
            feature(session, item)
            _forget_unseen(session)
        self._changed()

    def tidy(self) -> None:
        """Drop things whose every recording has been deleted."""
        with self._database.write() as session:
            _forget_unseen(session)
        self._changed()

    # --- shared -------------------------------------------------------------------

    @property
    def _fingerprint(self) -> str:
        return self._vision.detector.fingerprint

    def _changed(self) -> None:
        self._forget_views()
        self._on_change()

    def _forget_views(self) -> None:
        with self._lock:
            self._views = None

    def _load(self, *conditions: Any) -> list[Remembered]:
        with self._database.read() as session:
            items = session.scalars(
                select(Item)
                .join(Media)
                .where(Item.thing_id.is_not(None), Item.dismissed.is_(False), *conditions)
                .options(*_WITH_CONTEXT)
                .order_by(Media.captured_at.desc(), Media.id.desc(), Item.first_ms, Item.id)
            ).all()
        grouped: dict[int, Remembered] = {}
        for item in items:
            if item.thing is not None:
                entry = grouped.setdefault(item.thing.id, Remembered(item.thing, []))
                entry.sightings.append(item)
        return list(grouped.values())

    def _load_views(self, session: Session) -> _Views:
        items = session.scalars(
            select(Item)
            .where(Item.thing_id.is_not(None), Item.dismissed.is_(False))
            .options(*_WITH_CONTEXT)
        ).all()
        views = _views_by_item(session, [item.id for item in items], self._fingerprint)
        names: dict[int, set[str]] = defaultdict(set)
        rows: dict[int, list[Vectors]] = defaultdict(list)
        for item in items:
            if item.thing_id is None or item.id not in views:
                continue
            names[item.thing_id] |= _plausible_names(item)
            if item.thing and item.thing.name:
                names[item.thing_id].add(item.thing.name.lower())
            rows[item.thing_id].append(views[item.id])
        stacks = {thing_id: _spread(np.concatenate(parts)) for thing_id, parts in rows.items()}
        return _Views(
            vectors=np.concatenate(list(stacks.values())) if stacks else np.empty((0, 0), "f4"),
            owners=np.repeat(
                np.array(list(stacks), dtype=np.int64), [len(v) for v in stacks.values()]
            ),
            names={thing_id: frozenset(names[thing_id]) for thing_id in stacks},
        )


_WITH_CONTEXT = (
    selectinload(Item.media),
    selectinload(Item.thing),
    selectinload(Item.cover_frame),
)


def seen_at(item: Item) -> datetime:
    return item.media.captured_at + timedelta(milliseconds=item.first_ms)


def _plausible_names(item: Item) -> frozenset[str]:
    return frozenset([item.label, *item.alternatives[: _PLAUSIBLE_NAMES - 1]])


def _spread(views: Vectors) -> Vectors:
    """A limited number of views, evenly spaced over all of them."""
    if len(views) <= _VIEWS_PER_THING:
        return views
    return views[np.linspace(0, len(views) - 1, _VIEWS_PER_THING).round().astype(int)]


def _views_by_item(session: Session, item_ids: Sequence[int], detector: str) -> dict[int, Vectors]:
    rows = session.execute(
        select(Detection.item_id, Detection.look)
        .join(VisionModel, VisionModel.id == Detection.model_id)
        .where(
            Detection.item_id.in_(item_ids),
            Detection.look.is_not(None),
            VisionModel.fingerprint == detector,
        )
        .order_by(Detection.id)
    )
    grouped: dict[int, list[Vectors]] = defaultdict(list)
    for item_id, look in rows:
        if item_id is not None and look is not None:
            grouped[item_id].append(np.frombuffer(look, np.float32))
    return {item_id: np.stack(vectors) for item_id, vectors in grouped.items()}


def _get_item(session: Session, item_id: int) -> Item:
    item = session.get(Item, item_id)
    if item is None:
        raise NotFoundError("That sighting is no longer in the memory")
    return item


def _forget_unseen(session: Session) -> None:
    seen = select(Item.thing_id).where(Item.thing_id.is_not(None))
    session.execute(delete(Thing).where(Thing.id.not_in(seen)))


def _searchable(entry: Remembered) -> str:
    return f"{entry.name} {entry.surest.label} {entry.category}".lower()


def _has_word(text: str, word: str) -> bool:
    singular = word[:-1] if len(word) > 3 and word.endswith("s") else word
    return re.search(rf"\b{re.escape(singular)}", text) is not None
