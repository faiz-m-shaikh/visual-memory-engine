"""Read models for the overview and indexing screens."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import func, select

from vme.db.models import Detection, FolderScan, Frame, IndexJob, JobStatus, Media, MediaKind
from vme.db.session import Database
from vme.library.media import MediaCard, card_query

JobGroup = Literal["active", "completed", "failed"]

_GROUPS: dict[JobGroup, tuple[JobStatus, ...]] = {
    "active": (
        JobStatus.ANALYZING,
        JobStatus.PREPARING,
        JobStatus.PREPARED,
        JobStatus.PENDING,
    ),
    "completed": (JobStatus.INDEXED,),
    "failed": (JobStatus.FAILED,),
}
_RECENT_JOBS = 100


@dataclass(frozen=True, slots=True)
class LibraryTotals:
    images: int
    videos: int
    indexed_images: int
    video_frames: int
    detections: int
    categories: int


class ActivityLog:
    def __init__(self, database: Database) -> None:
        self._database = database

    def totals(self) -> LibraryTotals:
        with self._database.read() as session:
            kinds = {
                (kind, status): count
                for kind, status, count in session.execute(
                    select(Media.kind, IndexJob.status, func.count())
                    .join(IndexJob)
                    .group_by(Media.kind, IndexJob.status)
                )
            }
            video_frames = session.scalar(
                select(func.count())
                .select_from(Frame)
                .join(Media)
                .where(Media.kind == MediaKind.VIDEO)
            )
            detections, categories = session.execute(
                select(func.count(), func.count(Detection.label.distinct()))
            ).one()
        return LibraryTotals(
            images=sum(n for (kind, _), n in kinds.items() if kind is MediaKind.IMAGE),
            videos=sum(n for (kind, _), n in kinds.items() if kind is MediaKind.VIDEO),
            indexed_images=kinds.get((MediaKind.IMAGE, JobStatus.INDEXED), 0),
            video_frames=video_frames or 0,
            detections=detections,
            categories=categories,
        )

    def status_counts(self) -> dict[JobStatus, int]:
        with self._database.read() as session:
            found = {
                status: count
                for status, count in session.execute(
                    select(IndexJob.status, func.count()).group_by(IndexJob.status)
                )
            }
        return {status: found.get(status, 0) for status in JobStatus}

    def jobs(self, group: JobGroup, offset: int, limit: int) -> tuple[list[MediaCard], int]:
        statuses = _GROUPS[group]
        in_group = IndexJob.status.in_(statuses)
        with self._database.read() as session:
            total = session.scalar(select(func.count()).select_from(IndexJob).where(in_group))
            query = card_query(in_group)
            if group == "active":
                # Work in flight first, then the queue in the order it will run.
                running = IndexJob.status.in_([JobStatus.ANALYZING, JobStatus.PREPARING])
                query = query.order_by(running.desc(), IndexJob.queued_at, IndexJob.media_id)
            else:
                query = query.order_by(IndexJob.finished_at.desc(), IndexJob.media_id.desc())
            rows = session.execute(query.offset(offset).limit(limit))
            return [MediaCard(media, job, cover) for media, job, cover in rows], total or 0

    def stage_timings(self) -> dict[str, float]:
        """Mean milliseconds per frame for each stage, over the latest completed items."""
        with self._database.read() as session:
            recent = session.execute(
                select(IndexJob.timings_ms, IndexJob.frames_total)
                .where(IndexJob.status == JobStatus.INDEXED)
                .order_by(IndexJob.finished_at.desc())
                .limit(_RECENT_JOBS)
            ).all()
        frames = sum(row.frames_total for row in recent)
        totals: dict[str, float] = {}
        for row in recent:
            for stage, elapsed in row.timings_ms.items():
                totals[stage] = totals.get(stage, 0.0) + elapsed
        return (
            {stage: round(value / frames, 1) for stage, value in totals.items()} if frames else {}
        )

    def scans(self, limit: int) -> Sequence[FolderScan]:
        with self._database.read() as session:
            return session.scalars(
                select(FolderScan).order_by(FolderScan.id.desc()).limit(limit)
            ).all()
