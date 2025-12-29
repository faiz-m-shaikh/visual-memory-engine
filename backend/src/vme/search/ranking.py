"""Combining retrieval signals into one explained score.

Each signal is first mapped to [0, 1], then the score is their weighted mean:

    score = sum(weight * value) / sum(weight)      over the active signals

Cosine similarities are mapped linearly from a fixed range measured on real
captions. Scaling within each result list instead would give the best result full
marks even when nothing relevant exists.
"""

import enum
import heapq
from collections.abc import Iterable
from dataclasses import dataclass

from vme.config import RankingWeights


class SignalName(enum.StrEnum):
    SEMANTIC = "semantic"
    REGION = "region"
    OBJECTS = "objects"


class Relevance(enum.StrEnum):
    STRONG = "strong"
    POSSIBLE = "possible"
    WEAK = "weak"


# CLIP text-to-image cosines live in a narrow band. For a caption against its own
# photo the 5th to 95th percentile was 0.23 to 0.38; against unrelated photos the
# median was 0.05 and the 95th percentile 0.17.
_COSINE_FLOOR, _COSINE_CEILING = 0.10, 0.40
_STRONG_COSINE = 0.28
_WEAK_COSINE = 0.22


@dataclass(frozen=True, slots=True)
class Candidate:
    """Raw evidence for one media item. `None` means the evidence does not exist."""

    media_id: int
    frame_cosine: float
    region_cosine: float | None = None
    # Mean over the objects named in the query; `None` if it names none.
    object_confidence: float | None = None


@dataclass(frozen=True, slots=True)
class Signal:
    name: SignalName
    raw: float
    value: float
    weight: float

    @property
    def contribution(self) -> float:
        return self.value * self.weight


@dataclass(frozen=True, slots=True)
class RankedResult:
    media_id: int
    score: float
    relevance: Relevance
    signals: tuple[Signal, ...]


def score_candidate(candidate: Candidate, weights: RankingWeights) -> RankedResult:
    frame = calibrate(candidate.frame_cosine)
    region_cosine = candidate.region_cosine
    region = calibrate(region_cosine) if region_cosine is not None else 0.0
    values = [
        (SignalName.SEMANTIC, candidate.frame_cosine, frame, weights.semantic),
        # Regions may only raise a score. A landscape has no objects to crop, and
        # treating that as a zero would push it below busier, less relevant photos.
        (
            SignalName.REGION,
            region_cosine
            if region > frame and region_cosine is not None
            else candidate.frame_cosine,
            max(region, frame),
            weights.region,
        ),
    ]
    if candidate.object_confidence is not None:
        confidence = candidate.object_confidence
        values.append((SignalName.OBJECTS, confidence, confidence, weights.objects))

    total = sum(weight for *_, weight in values)
    signals = tuple(
        Signal(name, raw, value, weight / total) for name, raw, value, weight in values if weight
    )
    return RankedResult(
        media_id=candidate.media_id,
        score=sum(signal.contribution for signal in signals),
        relevance=_relevance(candidate),
        signals=signals,
    )


def rank(
    candidates: Iterable[Candidate], weights: RankingWeights, limit: int
) -> list[RankedResult]:
    """The `limit` best results, best first; ties go to the lower media id.

    A bounded heap keeps this O(n log k), and it never holds more than k results.
    """
    scored = (score_candidate(candidate, weights) for candidate in candidates)
    return heapq.nsmallest(limit, scored, key=lambda result: (-result.score, result.media_id))


def calibrate(cosine: float) -> float:
    position = (cosine - _COSINE_FLOOR) / (_COSINE_CEILING - _COSINE_FLOOR)
    return min(max(position, 0.0), 1.0)


def _relevance(candidate: Candidate) -> Relevance:
    best = max(candidate.frame_cosine, candidate.region_cosine or 0.0)
    if best >= _STRONG_COSINE:
        return Relevance.STRONG
    if best < _WEAK_COSINE and not candidate.object_confidence:
        return Relevance.WEAK
    return Relevance.POSSIBLE
