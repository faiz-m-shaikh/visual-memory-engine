"""Aggregations over detected objects."""

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import Row, func, select
from sqlalchemy.orm import aliased

from vme.db.models import Detection, Frame, Media
from vme.db.session import Database


@dataclass(frozen=True, slots=True)
class Occurrence:
    """One detected object together with where it was seen."""

    detection: Detection
    timestamp_ms: int
    media: Media


@dataclass(frozen=True, slots=True)
class ObjectCategory:
    label: str
    media_count: int
    occurrences: int
    best: Occurrence


@dataclass(frozen=True, slots=True)
class OccurrencePage:
    items: list[Occurrence]
    total: int
    seen_with: list[tuple[str, int]]


class ObjectCatalog:
    def __init__(self, database: Database) -> None:
        self._database = database

    def categories(self) -> list[ObjectCategory]:
        """Every detected label, most widespread first, with its clearest example."""
        with self._database.read() as session:
            counts = session.execute(
                select(
                    Detection.label,
                    func.count(Detection.media_id.distinct()),
                    func.count(),
                )
                .where(Detection.featured)
                .group_by(Detection.label)
                .order_by(func.count(Detection.media_id.distinct()).desc(), Detection.label)
            ).all()
            # Weighting by size as well avoids illustrating a label with a distant speck.
            area = (Detection.x2 - Detection.x1) * (Detection.y2 - Detection.y1)
            position = func.row_number().over(
                partition_by=Detection.label,
                order_by=(Detection.confidence * func.min(area, 0.15)).desc(),
            )
            ranked = (
                select(Detection.id, position.label("position"))
                .where(Detection.featured)
                .subquery()
            )
            examples = {
                row.Detection.label: _occurrence(row)
                for row in session.execute(
                    _occurrences()
                    .join(ranked, ranked.c.id == Detection.id)
                    .where(ranked.c.position == 1)
                )
            }
        return [
            ObjectCategory(label, media_count, total, examples[label])
            for label, media_count, total in counts
        ]

    def occurrences(
        self, label: str, *, min_confidence: float = 0.0, offset: int = 0, limit: int = 60
    ) -> OccurrencePage:
        matching = (
            Detection.label == label,
            Detection.confidence >= min_confidence,
            Detection.featured,
        )
        with self._database.read() as session:
            total = session.scalar(select(func.count()).select_from(Detection).where(*matching))
            rows = session.execute(
                _occurrences()
                .where(*matching)
                .order_by(Detection.confidence.desc(), Detection.id)
                .offset(offset)
                .limit(limit)
            )
            items = [_occurrence(row) for row in rows]

            other = aliased(Detection)
            shared_frames = func.count(other.frame_id.distinct())
            seen_with = session.execute(
                select(other.label, shared_frames)
                .join(Detection, Detection.frame_id == other.frame_id)
                .where(*matching, other.label != label)
                .group_by(other.label)
                .order_by(shared_frames.desc(), other.label)
                .limit(8)
            ).all()
        return OccurrencePage(items, total or 0, [(name, count) for name, count in seen_with])

    def recent_discoveries(self, limit: int) -> list[Occurrence]:
        """The clearest object of each kind among the most recently analyzed media."""
        with self._database.read() as session:
            newest = (
                select(Detection.media_id)
                .group_by(Detection.media_id)
                .order_by(func.max(Detection.id).desc())
                .limit(120)
            )
            rows = session.execute(
                _occurrences()
                .where(Detection.media_id.in_(newest), Detection.featured)
                .order_by(Detection.confidence.desc())
            )
            best: dict[str, Occurrence] = {}
            for row in rows:
                best.setdefault(row.Detection.label, _occurrence(row))
        latest_first = sorted(best.values(), key=lambda o: o.detection.id, reverse=True)
        return latest_first[:limit]


def _occurrences():  # type: ignore[no-untyped-def]
    return (
        select(Detection, Frame.timestamp_ms, Media)
        .join(Frame, Frame.id == Detection.frame_id)
        .join(Media, Media.id == Detection.media_id)
    )


def _occurrence(row: Row[tuple[Detection, int, Media]]) -> Occurrence:
    return Occurrence(row.Detection, row.timestamp_ms, row.Media)


def labels_by_media(database: Database, media_ids: Sequence[int]) -> dict[int, list[str]]:
    """Distinct labels per item, most confident first."""
    grouped: dict[int, list[str]] = {}
    with database.read() as session:
        rows = session.execute(
            select(Detection.media_id, Detection.label)
            .where(Detection.media_id.in_(media_ids))
            .group_by(Detection.media_id, Detection.label)
            .order_by(func.max(Detection.confidence).desc())
        )
        for media_id, label in rows:
            grouped.setdefault(media_id, []).append(label)
    return grouped
