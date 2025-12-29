"""Hard constraints on which media may appear. Filters never influence ranking."""

from datetime import date, datetime, time, timedelta
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import ColumnElement, select
from sqlalchemy.orm import Session

from vme.db.models import (
    CollectionItem,
    Detection,
    Embedding,
    EmbeddingKind,
    IndexJob,
    JobStatus,
    Media,
    MediaKind,
    VisionModel,
)
from vme.indexing.vector_index import Ids
from vme.vision.vocabulary import ITEM_LABELS


class SearchFilters(BaseModel):
    kind: MediaKind | None = None
    objects: list[str] = Field(default_factory=list, max_length=20)
    object_match: Literal["all", "any"] = "all"
    min_confidence: float = Field(0.0, ge=0, le=1)
    captured_from: date | None = None
    captured_to: date | None = None
    collection_id: int | None = None
    orientation: Literal["landscape", "portrait", "square"] | None = None
    status: JobStatus | None = None

    @field_validator("objects")
    @classmethod
    def _known_labels(cls, value: list[str]) -> list[str]:
        if unknown := set(value) - set(ITEM_LABELS):
            raise ValueError(f"Unknown object: {', '.join(sorted(unknown))}")
        return sorted(set(value))

    @property
    def is_empty(self) -> bool:
        return self == SearchFilters()


def media_conditions(filters: SearchFilters) -> list[ColumnElement[bool]]:
    """SQL conditions on `Media` equivalent to the filters."""
    conditions: list[ColumnElement[bool]] = []
    if filters.kind:
        conditions.append(Media.kind == filters.kind)
    if filters.objects:
        conditions += _object_conditions(filters)
    if filters.captured_from:
        conditions.append(Media.captured_at >= _local_midnight(filters.captured_from))
    if filters.captured_to:
        end = _local_midnight(filters.captured_to + timedelta(days=1))
        conditions.append(Media.captured_at < end)
    if filters.collection_id is not None:
        members = select(CollectionItem.media_id).where(
            CollectionItem.collection_id == filters.collection_id
        )
        conditions.append(Media.id.in_(members))
    if filters.orientation == "landscape":
        conditions.append(Media.width > Media.height)
    elif filters.orientation == "portrait":
        conditions.append(Media.width < Media.height)
    elif filters.orientation == "square":
        conditions.append(Media.width == Media.height)
    if filters.status:
        jobs = select(IndexJob.media_id).where(IndexJob.status == filters.status)
        conditions.append(Media.id.in_(jobs))
    return conditions


def allowed_vectors(
    session: Session, filters: SearchFilters, space: EmbeddingKind, fingerprint: str
) -> Ids | None:
    """Vector ids belonging to media that pass the filters; None means no restriction."""
    if filters.is_empty:
        return None
    query = (
        select(Embedding.id)
        .join(VisionModel, VisionModel.id == Embedding.model_id)
        .join(Media, Media.id == Embedding.media_id)
        .where(
            VisionModel.fingerprint == fingerprint,
            Embedding.kind == space,
            *media_conditions(filters),
        )
    )
    return np.array(session.scalars(query).all(), dtype=np.int64)


def _object_conditions(filters: SearchFilters) -> list[ColumnElement[bool]]:
    """One postings lookup per label, answered from the covering detections index."""

    def containing(labels: ColumnElement[bool]) -> ColumnElement[bool]:
        postings = select(Detection.media_id).where(
            labels, Detection.confidence >= filters.min_confidence
        )
        return Media.id.in_(postings)

    if filters.object_match == "any":
        return [containing(Detection.label.in_(filters.objects))]
    return [containing(Detection.label == label) for label in filters.objects]


def _local_midnight(day: date) -> datetime:
    return datetime.combine(day, time.min).astimezone()
