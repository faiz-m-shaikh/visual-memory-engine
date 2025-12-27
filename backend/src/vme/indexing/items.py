"""Stores the objects tracked in one recording as sightings of things."""

from collections.abc import Sequence
from itertools import pairwise

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from vme.db.models import Detection, Frame, Item
from vme.indexing.tracking import Track
from vme.vision.regions import iou
from vme.vision.vocabulary import ITEM_LABELS

_SAME_PLACE = 0.4


def store_items(session: Session, media_id: int, tracks: Sequence[Track]) -> None:
    """Replace the recording's items. New ones in the same spot stay the same thing."""
    before = session.scalars(select(Item).where(Item.media_id == media_id)).all()
    for item in before:
        session.expunge(item)
    session.execute(delete(Item).where(Item.media_id == media_id))

    frames = {
        timestamp: frame_id
        for frame_id, timestamp in session.execute(
            select(Frame.id, Frame.timestamp_ms).where(Frame.media_id == media_id)
        )
    }
    items = []
    for track in tracks:
        label, certainty = track.names[0]
        cover = track.cover
        items.append(
            Item(
                media_id=media_id,
                label=label,
                confidence=track.confidence,
                certainty=certainty,
                alternatives=[name for name, _ in track.names[1:]],
                first_ms=track.segments[0][0][0],
                last_ms=track.segments[-1][-1][0],
                segments=[[list(point) for point in segment] for segment in track.segments],
                cover_frame_id=frames.get(cover.timestamp_ms),
                cover_box=list(cover.found.box),
                dismissed=False,
            )
        )
    _carry_over(before, items)
    session.add_all(items)
    session.flush()

    session.execute(update(Detection).where(Detection.media_id == media_id).values(featured=False))
    for track, item in zip(tracks, items, strict=True):
        session.execute(
            update(Detection)
            .where(Detection.id.in_([s.detection_id for s in track.sightings]))
            .values(item_id=item.id)
        )
        feature(session, item, track.cover.detection_id)


def feature(session: Session, item: Item, cover_detection_id: int | None = None) -> None:
    """Make the item's detections agree with its current name and visibility."""
    name = item.thing.name if item.thing else None
    label = name if name in ITEM_LABELS else item.label
    session.execute(update(Detection).where(Detection.item_id == item.id).values(label=label))
    if cover_detection_id is None:
        cover_detection_id = session.scalar(
            select(Detection.id)
            .where(Detection.item_id == item.id, Detection.frame_id == item.cover_frame_id)
            .limit(1)
        )
    session.execute(
        update(Detection)
        .where(Detection.id == cover_detection_id)
        .values(featured=not item.dismissed)
    )


def _carry_over(before: Sequence[Item], items: Sequence[Item]) -> None:
    taken: set[int] = set()
    for old in before:
        overlaps = [
            (_overlap(old, new), index) for index, new in enumerate(items) if index not in taken
        ]
        best, index = max(overlaps, default=(0.0, -1))
        if best >= _SAME_PLACE:
            taken.add(index)
            items[index].thing_id = old.thing_id
            items[index].dismissed = old.dismissed


def _overlap(a: Item, b: Item) -> float:
    """How well two items coincide, on average over the time that `a` was visible."""
    moments = [point[0] for segment in a.segments for point in segment]
    scores = []
    for moment in moments:
        there, here = box_at(a, moment), box_at(b, moment)
        scores.append(iou(there, here) if there and here else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def box_at(item: Item, moment: float) -> list[float] | None:
    """Interpolated position at a point in time, or None while out of view."""
    for segment in item.segments:
        if not segment[0][0] <= moment <= segment[-1][0]:
            continue
        for start, end in pairwise(segment):
            if moment <= end[0]:
                share = (moment - start[0]) / max(end[0] - start[0], 1)
                return [a + (b - a) * share for a, b in zip(start[1:], end[1:], strict=True)]
        return segment[-1][1:]
    return None
