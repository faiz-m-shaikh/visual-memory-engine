"""Translation from domain objects to API contracts."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from vme.api import schemas
from vme.db.models import Detection, Item, Media
from vme.library.media import MediaCard, MediaLibrary
from vme.library.memory import Remembered, seen_at
from vme.library.objects import Occurrence
from vme.media.formats import format_for_mime
from vme.search.results import SearchOutcome


def media_summary(card: MediaCard) -> schemas.MediaSummary:
    media, job = card.media, card.job
    return schemas.MediaSummary(
        id=media.id,
        kind=media.kind,
        filename=media.filename,
        width=media.width,
        height=media.height,
        duration_ms=media.duration_ms,
        size_bytes=media.size_bytes,
        captured_at=media.captured_at,
        imported_at=media.imported_at,
        status=job.status,
        error=job.error,
        frames_total=job.frames_total,
        frames_done=job.frames_done,
        cover_frame_id=card.cover_frame_id,
        remembered=media.remembered,
    )


def media_detail(media: Media, embedded_detections: set[int]) -> schemas.MediaDetail:
    paths = [Path(source.path) for source in media.sources]
    cover = media.frames[0].id if media.frames else None
    summary = media_summary(MediaCard(media, media.job, cover))
    return schemas.MediaDetail(
        **summary.model_dump(),
        mime_type=media.mime_type,
        browser_native=format_for_mime(media.mime_type).browser_native,
        fps=media.fps,
        captured_at_source="metadata" if media.captured_at_source == "metadata" else "file",
        locations=[abbreviate_home(source.path) for source in media.sources if not source.managed],
        original_available=any(path.is_file() for path in paths),
        timings_ms=media.job.timings_ms,
        frames=[
            schemas.FrameOut(
                id=frame.id,
                timestamp_ms=frame.timestamp_ms,
                detections=[
                    schemas.DetectionOut(
                        id=d.id,
                        label=d.label,
                        confidence=d.confidence,
                        box=detection_box(d),
                        searchable=d.id in embedded_detections,
                    )
                    for d in frame.detections
                ],
            )
            for frame in media.frames
        ],
    )


def occurrence(found: Occurrence) -> schemas.OccurrenceOut:
    detection, media = found.detection, found.media
    return schemas.OccurrenceOut(
        detection_id=detection.id,
        label=detection.label,
        confidence=detection.confidence,
        box=detection_box(detection),
        frame_id=detection.frame_id,
        timestamp_ms=found.timestamp_ms,
        media_id=media.id,
        media_kind=media.kind,
        filename=media.filename,
        width=media.width,
        height=media.height,
    )


def sighting(item: Item) -> schemas.SightingOut:
    media = item.media
    return schemas.SightingOut(
        id=item.id,
        media_id=media.id,
        media_kind=media.kind,
        filename=media.filename,
        seen_at=seen_at(item),
        width=media.width,
        height=media.height,
        cover_ms=_cover_ms(item),
        cover_frame_id=item.cover_frame_id,
        cover_box=_box(*item.cover_box),
    )


def _cover_ms(item: Item) -> int:
    return item.cover_frame.timestamp_ms if item.cover_frame else item.first_ms


def remembered(entry: Remembered) -> schemas.ThingOut:
    thing, surest = entry.thing, entry.surest
    return schemas.ThingOut(
        id=thing.id,
        name=entry.name,
        renamed=thing.name is not None,
        label=surest.label,
        category=entry.category,
        certainty=surest.certainty,
        alternatives=surest.alternatives,
        sightings=[sighting(item) for item in entry.sightings],
    )


def media_items(
    items: Sequence[Item], recordings: Mapping[int, int]
) -> list[schemas.TrackedItemOut]:
    return [
        schemas.TrackedItemOut(
            id=item.id,
            thing_id=item.thing_id,
            name=(item.thing.name if item.thing else None) or item.label,
            renamed=item.thing is not None and item.thing.name is not None,
            label=item.label,
            confidence=item.confidence,
            certainty=item.certainty,
            alternatives=item.alternatives,
            dismissed=item.dismissed,
            seen_elsewhere=max(recordings.get(item.thing_id or 0, 1) - 1, 0),
            first_ms=item.first_ms,
            last_ms=item.last_ms,
            cover_ms=_cover_ms(item),
            cover_frame_id=item.cover_frame_id,
            cover_box=_box(*item.cover_box),
            segments=item.segments,
        )
        for item in items
    ]


def search_out(outcome: SearchOutcome, library: MediaLibrary) -> schemas.SearchOut:
    cards = library.cards([result.media_id for result in outcome.results])
    hits = [
        schemas.SearchHitOut(
            media=media_summary(cards[result.media_id]),
            frame_id=result.frame_id,
            score=result.score,
            relevance=result.relevance,
            signals=[schemas.SignalOut.model_validate(signal) for signal in result.signals],
            regions=[
                schemas.RegionOut(
                    detection_id=region.detection_id,
                    label=region.label,
                    confidence=region.confidence,
                    box=_box(*region.box),
                    similarity=region.similarity,
                )
                for region in result.regions
            ],
            moments=[schemas.MomentOut.model_validate(moment) for moment in result.moments],
        )
        for result in outcome.results
        if result.media_id in cards
    ]
    return schemas.SearchOut(
        results=hits,
        total=outcome.total,
        subject=outcome.subject,
        recognized_objects=list(outcome.recognized_objects),
        exact=outcome.exact,
        cached=outcome.cached,
        elapsed_ms=outcome.elapsed_ms,
    )


def detection_box(detection: Detection) -> schemas.Box:
    return _box(detection.x1, detection.y1, detection.x2, detection.y2)


def abbreviate_home(path: str) -> str:
    try:
        return str(Path("~") / Path(path).relative_to(Path.home()))
    except ValueError:
        return path


def _box(x1: float, y1: float, x2: float, y2: float) -> schemas.Box:
    return schemas.Box(x1=x1, y1=y1, x2=x2, y2=y2)
