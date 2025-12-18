"""Relational schema.

A video is sampled into frames and an image is treated as a single frame, so
everything downstream (detections, embeddings, search) only deals with frames.

Tables whose ids escape the database (vector ids, thumbnail file names, cached
URLs) use AUTOINCREMENT so that a deleted id is never handed out again.
"""

import enum
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    LargeBinary,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator


def utcnow() -> datetime:
    return datetime.now(UTC)


class UtcDateTime(TypeDecorator[datetime]):
    """SQLite drops timezone info; store UTC and restore it on the way out."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Any) -> datetime | None:
        return value.astimezone(UTC).replace(tzinfo=None) if value else None

    def process_result_value(self, value: datetime | None, dialect: Any) -> datetime | None:
        return value.replace(tzinfo=UTC) if value else None


class MediaKind(enum.StrEnum):
    IMAGE = "image"
    VIDEO = "video"


class JobStatus(enum.StrEnum):
    PENDING = "pending"
    PREPARING = "preparing"
    PREPARED = "prepared"
    ANALYZING = "analyzing"
    INDEXED = "indexed"
    FAILED = "failed"


class EmbeddingKind(enum.StrEnum):
    FRAME = "frame"
    REGION = "region"


class ModelRole(enum.StrEnum):
    EMBEDDER = "embedder"
    DETECTOR = "detector"


def _enum(cls: type[enum.StrEnum]) -> Enum:
    return Enum(
        cls,
        native_enum=False,
        length=16,
        values_callable=lambda e: [member.value for member in e],
    )


class Base(DeclarativeBase):
    pass


class Media(Base):
    __tablename__ = "media"

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[MediaKind] = mapped_column(_enum(MediaKind), index=True)
    filename: Mapped[str] = mapped_column(String(512))
    mime_type: Mapped[str] = mapped_column(String(64))
    content_hash: Mapped[str] = mapped_column(String(64), unique=True)
    size_bytes: Mapped[int]
    width: Mapped[int]
    height: Mapped[int]
    duration_ms: Mapped[int | None]
    fps: Mapped[float | None]
    captured_at: Mapped[datetime] = mapped_column(UtcDateTime, index=True)
    captured_at_source: Mapped[str] = mapped_column(String(16))
    imported_at: Mapped[datetime] = mapped_column(UtcDateTime, default=utcnow, index=True)
    # Whether the things in it join the memory. Off for photos from an imported folder,
    # which are mostly not about belongings.
    remembered: Mapped[bool] = mapped_column(default=False, server_default=text("0"))

    sources: Mapped[list["MediaSource"]] = relationship(
        back_populates="media", cascade="all, delete-orphan", passive_deletes=True
    )
    frames: Mapped[list["Frame"]] = relationship(
        back_populates="media",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Frame.timestamp_ms",
    )
    job: Mapped["IndexJob"] = relationship(
        back_populates="media", cascade="all, delete-orphan", passive_deletes=True, uselist=False
    )

    __table_args__ = (
        CheckConstraint("width > 0 AND height > 0", name="positive_dimensions"),
        {"sqlite_autoincrement": True},
    )


class MediaSource(Base):
    """A file on disk holding this media. Several rows means exact duplicates exist."""

    __tablename__ = "media_sources"

    id: Mapped[int] = mapped_column(primary_key=True)
    media_id: Mapped[int] = mapped_column(ForeignKey("media.id", ondelete="CASCADE"), index=True)
    path: Mapped[str] = mapped_column(String(4096), unique=True)
    managed: Mapped[bool]
    size_bytes: Mapped[int]
    mtime_ns: Mapped[int]

    media: Mapped[Media] = relationship(back_populates="sources")


class Frame(Base):
    __tablename__ = "frames"

    id: Mapped[int] = mapped_column(primary_key=True)
    media_id: Mapped[int] = mapped_column(ForeignKey("media.id", ondelete="CASCADE"))
    timestamp_ms: Mapped[int] = mapped_column(default=0)
    # Signed 64-bit pHash. NULL when the frame is too uniform to hash meaningfully.
    phash: Mapped[int | None]

    media: Mapped[Media] = relationship(back_populates="frames")
    detections: Mapped[list["Detection"]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True, order_by="Detection.confidence.desc()"
    )

    __table_args__ = (
        UniqueConstraint("media_id", "timestamp_ms"),
        {"sqlite_autoincrement": True},
    )


class Detection(Base):
    """A detected object. Box corners are normalized to [0, 1] of the upright frame."""

    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(primary_key=True)
    frame_id: Mapped[int] = mapped_column(ForeignKey("frames.id", ondelete="CASCADE"), index=True)
    media_id: Mapped[int] = mapped_column(ForeignKey("media.id", ondelete="CASCADE"), index=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"))
    label: Mapped[str] = mapped_column(String(64))
    confidence: Mapped[float]
    x1: Mapped[float]
    y1: Mapped[float]
    x2: Mapped[float]
    y2: Mapped[float]
    item_id: Mapped[int | None] = mapped_column(
        ForeignKey("items.id", ondelete="SET NULL"), index=True
    )
    # How it looks to the detector, for telling whether it is a thing seen before.
    look: Mapped[bytes | None] = mapped_column(LargeBinary)
    # Off for repeat sightings of a video's item, so that listings show each thing once.
    featured: Mapped[bool] = mapped_column(default=True, server_default=text("1"))

    __table_args__ = (
        # The inverted index behind object search: label -> postings of (confidence, media).
        # It covers the filter query, so matching media are found without touching the table.
        Index("ix_detections_postings", "label", "confidence", "media_id"),
        CheckConstraint("confidence BETWEEN 0 AND 1", name="confidence_range"),
        CheckConstraint("x1 < x2 AND y1 < y2", name="box_ordered"),
        {"sqlite_autoincrement": True},
    )


class Thing(Base):
    """A physical object the memory knows, linking its sightings across recordings."""

    __tablename__ = "things"

    id: Mapped[int] = mapped_column(primary_key=True)
    # The user's own name for it, if the detector's was not good enough.
    name: Mapped[str | None] = mapped_column(String(120))
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=utcnow)

    items: Mapped[list["Item"]] = relationship(back_populates="thing", passive_deletes=True)

    __table_args__ = ({"sqlite_autoincrement": True},)


class Item(Base):
    """One sighting of a thing: an object in one recording, joined from its detections."""

    __tablename__ = "items"

    id: Mapped[int] = mapped_column(primary_key=True)
    media_id: Mapped[int] = mapped_column(ForeignKey("media.id", ondelete="CASCADE"), index=True)
    label: Mapped[str] = mapped_column(String(64))
    # How sure the detector is that something is there, and of what it is called.
    confidence: Mapped[float]
    certainty: Mapped[float]
    alternatives: Mapped[list[str]] = mapped_column(JSON, default=list)
    first_ms: Mapped[int]
    last_ms: Mapped[int]
    # Where it is over time: unbroken stretches of [timestamp_ms, x1, y1, x2, y2].
    segments: Mapped[list[list[list[float]]]] = mapped_column(JSON)
    cover_frame_id: Mapped[int | None] = mapped_column(ForeignKey("frames.id", ondelete="SET NULL"))
    cover_box: Mapped[list[float]] = mapped_column(JSON)
    dismissed: Mapped[bool] = mapped_column(default=False)
    thing_id: Mapped[int | None] = mapped_column(
        ForeignKey("things.id", ondelete="SET NULL"), index=True
    )

    media: Mapped[Media] = relationship()
    cover_frame: Mapped[Frame | None] = relationship()
    thing: Mapped[Thing | None] = relationship(back_populates="items")

    __table_args__ = ({"sqlite_autoincrement": True},)


class Embedding(Base):
    """Unit-length float32 vectors. Rows are the source of truth; FAISS files are derived."""

    __tablename__ = "embeddings"

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[EmbeddingKind] = mapped_column(_enum(EmbeddingKind))
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"))
    media_id: Mapped[int] = mapped_column(ForeignKey("media.id", ondelete="CASCADE"), index=True)
    frame_id: Mapped[int] = mapped_column(ForeignKey("frames.id", ondelete="CASCADE"), index=True)
    detection_id: Mapped[int | None] = mapped_column(
        ForeignKey("detections.id", ondelete="CASCADE"), index=True
    )
    vector: Mapped[bytes] = mapped_column(LargeBinary)

    __table_args__ = (
        Index("ix_embeddings_space", "model_id", "kind", "media_id"),
        CheckConstraint(
            "(kind = 'region') = (detection_id IS NOT NULL)", name="region_has_detection"
        ),
        {"sqlite_autoincrement": True},
    )


class VisionModel(Base):
    """A model configuration that has produced data in this library."""

    __tablename__ = "models"

    id: Mapped[int] = mapped_column(primary_key=True)
    role: Mapped[ModelRole] = mapped_column(_enum(ModelRole))
    key: Mapped[str] = mapped_column(String(64))
    # Hash of weights and preprocessing; vectors are only comparable within one fingerprint.
    fingerprint: Mapped[str] = mapped_column(String(64), unique=True)
    dimension: Mapped[int | None]


class IndexJob(Base):
    __tablename__ = "index_jobs"

    media_id: Mapped[int] = mapped_column(
        ForeignKey("media.id", ondelete="CASCADE"), primary_key=True
    )
    status: Mapped[JobStatus] = mapped_column(_enum(JobStatus), default=JobStatus.PENDING)
    frames_total: Mapped[int] = mapped_column(default=0)
    frames_done: Mapped[int] = mapped_column(default=0)
    attempts: Mapped[int] = mapped_column(default=0)
    error: Mapped[str | None] = mapped_column(String(1000))
    timings_ms: Mapped[dict[str, float]] = mapped_column(JSON, default=dict)
    queued_at: Mapped[datetime] = mapped_column(UtcDateTime, default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    finished_at: Mapped[datetime | None] = mapped_column(UtcDateTime)

    media: Mapped[Media] = relationship(back_populates="job")

    __table_args__ = (Index("ix_index_jobs_queue", "status", "queued_at", "media_id"),)


class FolderScan(Base):
    __tablename__ = "folder_scans"

    id: Mapped[int] = mapped_column(primary_key=True)
    path: Mapped[str] = mapped_column(String(4096))
    status: Mapped[str] = mapped_column(String(16), default="running")
    found: Mapped[int] = mapped_column(default=0)
    imported: Mapped[int] = mapped_column(default=0)
    duplicates: Mapped[int] = mapped_column(default=0)
    unchanged: Mapped[int] = mapped_column(default=0)
    failed: Mapped[int] = mapped_column(default=0)
    errors: Mapped[list[dict[str, str]]] = mapped_column(JSON, default=list)
    started_at: Mapped[datetime] = mapped_column(UtcDateTime, default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(UtcDateTime)


class Collection(Base):
    __tablename__ = "collections"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=utcnow)


class CollectionItem(Base):
    __tablename__ = "collection_items"

    collection_id: Mapped[int] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), primary_key=True
    )
    media_id: Mapped[int] = mapped_column(
        ForeignKey("media.id", ondelete="CASCADE"), primary_key=True, index=True
    )
    added_at: Mapped[datetime] = mapped_column(
        UtcDateTime, default=utcnow, server_default=text("CURRENT_TIMESTAMP")
    )


class PreferenceRow(Base):
    __tablename__ = "preferences"

    id: Mapped[int] = mapped_column(primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSON)

    __table_args__ = (CheckConstraint("id = 1", name="singleton"),)
