"""What a search returns, including the evidence behind each result."""

from dataclasses import dataclass
from enum import StrEnum

from vme.search.ranking import Relevance, Signal


class ImageScope(StrEnum):
    """What a query image is compared with: whole frames, or objects inside them."""

    SCENE = "scene"
    OBJECT = "object"


@dataclass(frozen=True, slots=True)
class Region:
    detection_id: int
    frame_id: int
    label: str
    confidence: float
    box: tuple[float, float, float, float]
    similarity: float | None = None


@dataclass(frozen=True, slots=True)
class Moment:
    """A matching point in a video."""

    frame_id: int
    timestamp_ms: int
    similarity: float


@dataclass(frozen=True, slots=True)
class SearchResult:
    media_id: int
    frame_id: int
    score: float
    relevance: Relevance | None
    signals: tuple[Signal, ...] = ()
    regions: tuple[Region, ...] = ()
    moments: tuple[Moment, ...] = ()


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    results: list[SearchResult]
    total: int
    subject: str | None = None
    recognized_objects: tuple[str, ...] = ()
    exact: bool = True
    cached: bool = False
    elapsed_ms: float = 0.0
