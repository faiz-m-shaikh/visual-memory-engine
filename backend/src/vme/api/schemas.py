"""Typed HTTP contracts. `frontend/src/api/types.ts` mirrors these."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from vme.db.models import JobStatus, MediaKind
from vme.search.filters import SearchFilters
from vme.search.ranking import Relevance, SignalName


class ApiModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Box(ApiModel):
    x1: float
    y1: float
    x2: float
    y2: float


class MediaSummary(ApiModel):
    id: int
    kind: MediaKind
    filename: str
    width: int
    height: int
    duration_ms: int | None
    size_bytes: int
    captured_at: datetime
    imported_at: datetime
    status: JobStatus
    error: str | None
    frames_total: int
    frames_done: int
    cover_frame_id: int | None
    remembered: bool


class MediaPageOut(ApiModel):
    items: list[MediaSummary]
    total: int


class DetectionOut(ApiModel):
    id: int
    label: str
    confidence: float
    box: Box
    searchable: bool


class FrameOut(ApiModel):
    id: int
    timestamp_ms: int
    detections: list[DetectionOut]


class MediaDetail(MediaSummary):
    mime_type: str
    browser_native: bool
    fps: float | None
    captured_at_source: Literal["metadata", "file"]
    locations: list[str]
    original_available: bool
    timings_ms: dict[str, float]
    frames: list[FrameOut]


class ImportOut(ApiModel):
    media_id: int
    outcome: Literal["imported", "duplicate", "unchanged"]


class MediaIds(BaseModel):
    media_ids: list[int] = Field(min_length=1, max_length=5000)


class CountOut(ApiModel):
    count: int


class DuplicateFile(ApiModel):
    media: MediaSummary
    copies: int


class DuplicatesOut(ApiModel):
    exact: list[DuplicateFile]
    near: list[list[MediaSummary]]
    max_distance: int


class TextSearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    filters: SearchFilters = SearchFilters()
    limit: int = Field(48, ge=1, le=300)


class SignalOut(ApiModel):
    name: SignalName
    raw: float
    value: float
    weight: float
    contribution: float


class RegionOut(ApiModel):
    detection_id: int
    label: str
    confidence: float
    box: Box
    similarity: float | None


class MomentOut(ApiModel):
    frame_id: int
    timestamp_ms: int
    similarity: float


class SearchHitOut(ApiModel):
    media: MediaSummary
    frame_id: int
    score: float
    relevance: Relevance | None
    signals: list[SignalOut]
    regions: list[RegionOut]
    moments: list[MomentOut]


class SearchOut(ApiModel):
    results: list[SearchHitOut]
    total: int
    subject: str | None
    recognized_objects: list[str]
    exact: bool
    cached: bool
    elapsed_ms: float


class OccurrenceOut(ApiModel):
    detection_id: int
    label: str
    confidence: float
    box: Box
    frame_id: int
    timestamp_ms: int
    media_id: int
    media_kind: MediaKind
    filename: str
    width: int
    height: int


class ObjectCategoryOut(ApiModel):
    label: str
    media_count: int
    occurrences: int
    best: OccurrenceOut


class SeenWith(ApiModel):
    label: str
    frames: int


class OccurrencePageOut(ApiModel):
    items: list[OccurrenceOut]
    total: int
    seen_with: list[SeenWith]


class SightingOut(ApiModel):
    """One thing in one recording."""

    id: int
    media_id: int
    media_kind: MediaKind
    filename: str
    seen_at: datetime
    width: int
    height: int
    # The moment that shows it best.
    cover_ms: int
    cover_frame_id: int | None
    cover_box: Box


class ThingOut(ApiModel):
    id: int
    # What to call it: the user's name if there is one, else the detector's.
    name: str
    renamed: bool
    label: str
    category: str
    certainty: float
    alternatives: list[str]
    # Latest first.
    sightings: list[SightingOut]


class TrackedItemOut(ApiModel):
    id: int
    thing_id: int | None
    name: str
    renamed: bool
    label: str
    # Of the detection, and of the name.
    confidence: float
    certainty: float
    alternatives: list[str]
    dismissed: bool
    # In how many other recordings the same thing was seen.
    seen_elsewhere: int
    first_ms: int
    last_ms: int
    cover_ms: int
    cover_frame_id: int | None
    cover_box: Box
    # Unbroken stretches of [timestamp_ms, x1, y1, x2, y2].
    segments: list[list[list[float]]]


class AnswerOut(ApiModel):
    certain: bool
    things: list[ThingOut]


class EvidenceOut(ApiModel):
    looks: int
    likeness: dict[int, float]


class LiveObjectOut(ApiModel):
    # Stays the same while the object is followed.
    id: int
    name: str
    certainty: float
    box: Box
    known: ThingOut | None


class CollectionOut(ApiModel):
    id: int
    name: str
    item_count: int
    cover_frame_ids: list[int]


class CollectionName(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=120)


class FolderIn(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


class ScanOut(ApiModel):
    id: int
    path: str
    status: str
    found: int
    imported: int
    duplicates: int
    unchanged: int
    failed: int
    errors: list[dict[str, str]]
    started_at: datetime
    finished_at: datetime | None


class JobOut(ApiModel):
    media: MediaSummary
    attempts: int
    queued_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    timings_ms: dict[str, float]


class JobPageOut(ApiModel):
    items: list[JobOut]
    total: int


class ActivityOut(ApiModel):
    counts: dict[JobStatus, int]
    paused: bool
    models_ready: bool
    blocked_reason: str | None
    maintenance: str | None
    stage_timings_ms: dict[str, float]


class ReprocessIn(BaseModel):
    resample_videos: bool = False


class TotalsOut(ApiModel):
    images: int
    videos: int
    indexed_images: int
    video_frames: int
    detections: int
    categories: int


class OverviewOut(ApiModel):
    totals: TotalsOut
    recent: list[MediaSummary]
    discoveries: list[OccurrenceOut]


class ModelOut(ApiModel):
    key: str
    role: Literal["embedder", "detector"]
    name: str
    description: str
    license: str
    size_bytes: int
    active: bool
    state: Literal["missing", "queued", "downloading", "ready", "failed"]
    downloaded_bytes: int
    error: str | None


class SpaceOut(ApiModel):
    space: str
    kind: str
    vectors: int
    tombstones: int
    stored_vectors: int
    missing: int
    orphaned: int
    consistent: bool


class CacheOut(ApiModel):
    size: int
    capacity: int
    hits: int
    misses: int


class SystemOut(ApiModel):
    version: str
    data_dir: str
    runtime: dict[str, str]
    storage_bytes: dict[str, int]
    indexes: list[SpaceOut]
    search_cache: CacheOut
    maintenance: str | None
    maintenance_error: str | None
