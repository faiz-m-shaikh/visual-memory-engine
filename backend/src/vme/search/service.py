"""Search orchestration: generate candidates, score them, attach the evidence."""

import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from vme.config import Preferences, RankingWeights
from vme.db.models import Detection, Embedding, EmbeddingKind, Frame, Media, VisionModel
from vme.db.session import Database
from vme.errors import NotFoundError
from vme.indexing.manager import IndexManager
from vme.media.images import RgbArray
from vme.search.cache import CacheStats, LruCache
from vme.search.filters import SearchFilters, allowed_vectors, media_conditions
from vme.search.query import parse_query
from vme.search.ranking import Candidate, RankedResult, rank
from vme.search.results import ImageScope, Moment, Region, SearchOutcome, SearchResult
from vme.vision.catalog import detector_labels
from vme.vision.types import Vectors, VisionBackend

_MIN_POOL = 200
_MAX_MOMENTS = 5
_RESULT_CACHE = 256
_QUERY_VECTOR_CACHE = 512


@dataclass(slots=True)
class _Evidence:
    """Similarities of one media item's vectors to the query."""

    frames: dict[int, float] = field(default_factory=dict)
    regions: dict[int, float] = field(default_factory=dict)


class SearchService:
    def __init__(
        self,
        database: Database,
        vision: VisionBackend,
        indexes: IndexManager,
        preferences: Callable[[], Preferences],
    ) -> None:
        self._database = database
        self._vision = vision
        self._indexes = indexes
        self._preferences = preferences
        self._results: LruCache[SearchOutcome] = LruCache(_RESULT_CACHE)
        self._query_vectors: LruCache[Vectors] = LruCache(_QUERY_VECTOR_CACHE)

    def invalidate(self) -> None:
        """Drop cached results after the library, its index or the ranking changes.

        Query vectors survive: they depend only on the text and the model, and the
        model's fingerprint is part of their key.
        """
        self._results.invalidate()

    def cache_stats(self) -> CacheStats:
        return self._results.stats()

    def by_text(self, text: str, filters: SearchFilters, limit: int) -> SearchOutcome:
        started = time.perf_counter()
        weights = self._preferences().ranking
        key = (text, filters.model_dump_json(), limit, weights.model_dump_json())
        version = self._results.version
        if cached := self._results.get(key):
            return _timed(cached, started, cached=True)
        outcome = self._search_text(text, filters, limit, weights)
        self._results.put(key, outcome, version)
        return _timed(outcome, started)

    def by_image(
        self, image: RgbArray, scope: ImageScope, filters: SearchFilters, limit: int
    ) -> SearchOutcome:
        started = time.perf_counter()
        vector = self._vision.embed_images([image], interactive=True)[0]
        return _timed(self._nearest(vector, _space(scope), filters, limit), started)

    def similar_to_media(self, media_id: int, limit: int) -> SearchOutcome:
        """Media that look like this one, judged on its first frame."""
        started = time.perf_counter()
        vector = self._stored_vector(
            Embedding.media_id == media_id, Embedding.kind == EmbeddingKind.FRAME
        )
        outcome = self._nearest(
            vector, EmbeddingKind.FRAME, SearchFilters(), limit, exclude=media_id
        )
        return _timed(outcome, started)

    def similar_to_region(self, detection_id: int, limit: int) -> SearchOutcome:
        """Media containing an object that looks like this detected one."""
        started = time.perf_counter()
        with self._database.read() as session:
            detection = session.get(Detection, detection_id)
        if detection is None:
            raise NotFoundError("That object is no longer in the library")
        vector = self._stored_vector(Embedding.detection_id == detection_id)
        outcome = self._nearest(
            vector, EmbeddingKind.REGION, SearchFilters(), limit, exclude=detection.media_id
        )
        return _timed(outcome, started)

    # --- text --------------------------------------------------------------------

    def _search_text(
        self, text: str, filters: SearchFilters, limit: int, weights: RankingWeights
    ) -> SearchOutcome:
        query = parse_query(text, detector_labels(self._vision.detector.key))
        vector = self._embed_query(query.prompt)
        pool = max(_MIN_POOL, limit * 4)

        with self._database.read() as session:
            media_ids, exact = self._text_candidates(session, vector, query.objects, filters, pool)
            evidence = self._score_all_vectors(session, vector, media_ids)
            objects = _object_confidences(session, query.objects, evidence)
            candidates = [
                Candidate(
                    media_id=media_id,
                    frame_cosine=max(found.frames.values()),
                    region_cosine=max(found.regions.values(), default=None),
                    object_confidence=objects.get(media_id, 0.0) if query.objects else None,
                )
                for media_id, found in evidence.items()
                if found.frames
            ]
            ranked = rank(candidates, weights, limit)
            results = self._explain(session, ranked, evidence, query.objects)
        return SearchOutcome(results, len(candidates), query.subject, query.objects, exact)

    def _text_candidates(
        self,
        session: Session,
        vector: Vectors,
        objects: tuple[str, ...],
        filters: SearchFilters,
        pool: int,
    ) -> tuple[set[int], bool]:
        """Union of the best frames, the best regions and the surest detections.

        Any one source alone has blind spots: a small mug barely affects the embedding
        of the whole frame, and a sunset is not something the detector knows about.
        """
        media_ids: set[int] = set()
        exact = True
        for space in EmbeddingKind:
            allowed = allowed_vectors(session, filters, space, self._fingerprint)
            hits = self._indexes.search(space, vector, pool, allowed)
            exact = exact and hits.exact
            media_ids |= set(_media_of(session, hits.ids.tolist()).values())
        if objects:
            best = func.max(Detection.confidence)
            query = (
                select(Detection.media_id)
                .where(Detection.label.in_(objects))
                .group_by(Detection.media_id)
                .order_by(func.count(Detection.label.distinct()).desc(), best.desc())
                .limit(pool)
            )
            if not filters.is_empty:
                query = query.join(Media, Media.id == Detection.media_id).where(
                    *media_conditions(filters)
                )
            media_ids |= set(session.scalars(query))
        return media_ids, exact

    def _score_all_vectors(
        self, session: Session, vector: Vectors, media_ids: set[int]
    ) -> dict[int, _Evidence]:
        """Exact similarity for every vector of the candidates.

        A candidate found through one source has no score from the others yet, and
        ranking must not confuse "not retrieved" with "not similar".
        """
        evidence: dict[int, _Evidence] = defaultdict(_Evidence)
        rows = session.execute(
            select(Embedding.id, Embedding.kind, Embedding.media_id)
            .join(VisionModel, VisionModel.id == Embedding.model_id)
            .where(Embedding.media_id.in_(media_ids), VisionModel.fingerprint == self._fingerprint)
        ).all()
        owners = {row.id: row.media_id for row in rows}
        for space in EmbeddingKind:
            ids = np.array([row.id for row in rows if row.kind is space], dtype=np.int64)
            hits = self._indexes.score(space, vector, ids)
            for vector_id, score in zip(hits.ids.tolist(), hits.scores.tolist(), strict=True):
                found = evidence[owners[vector_id]]
                target = found.frames if space is EmbeddingKind.FRAME else found.regions
                target[vector_id] = score
        return evidence

    def _explain(
        self,
        session: Session,
        ranked: list[RankedResult],
        evidence: dict[int, _Evidence],
        objects: tuple[str, ...],
    ) -> list[SearchResult]:
        """Attach the best frame, video moments and supporting regions to each result."""
        top_vectors = [
            vector_id
            for result in ranked
            for vector_id in (
                *_best(evidence[result.media_id].frames, _MAX_MOMENTS),
                *_best(evidence[result.media_id].regions, 1),
            )
        ]
        placed = _locate(session, top_vectors)
        named = _detections_of(session, [r.media_id for r in ranked], objects)

        results = []
        for result in ranked:
            found = evidence[result.media_id]
            moments = [
                Moment(row.frame_id, row.timestamp_ms, found.frames[vector_id])
                for vector_id in _best(found.frames, _MAX_MOMENTS)
                if (row := placed.get(vector_id))
            ]
            if not moments:
                continue  # Deleted while the search was running.
            regions = [
                _region(row, found.regions[vector_id])
                for vector_id in _best(found.regions, 1)
                if (row := placed.get(vector_id))
            ]
            # A region that beats the whole frame is the better thumbnail.
            best_region = regions[0] if regions else None
            decisive = (
                best_region is not None and (best_region.similarity or 0) > moments[0].similarity
            )
            frame_id = best_region.frame_id if best_region and decisive else moments[0].frame_id
            shown = {region.detection_id: region for region in regions if decisive}
            for region in named.get(result.media_id, ()):
                if region.frame_id == frame_id:
                    shown.setdefault(region.detection_id, region)
            results.append(
                SearchResult(
                    media_id=result.media_id,
                    frame_id=frame_id,
                    score=result.score,
                    relevance=result.relevance,
                    signals=result.signals,
                    regions=tuple(shown.values()),
                    moments=tuple(sorted(moments, key=lambda m: m.timestamp_ms)),
                )
            )
        return results

    # --- nearest neighbor -------------------------------------------------------

    def _nearest(
        self,
        vector: Vectors,
        space: EmbeddingKind,
        filters: SearchFilters,
        limit: int,
        exclude: int | None = None,
    ) -> SearchOutcome:
        """Rank media by their single most similar vector."""
        with self._database.read() as session:
            allowed = allowed_vectors(session, filters, space, self._fingerprint)
            # Several vectors can belong to one item, so ask for more until enough
            # distinct items turn up or the index is exhausted.
            wanted = limit + (exclude is not None)
            k = max(_MIN_POOL, wanted * 4)
            while True:
                hits = self._indexes.search(space, vector, k, allowed)
                owners = _media_of(session, hits.ids.tolist())
                best: dict[int, tuple[int, float]] = {}
                for vector_id, score in zip(hits.ids.tolist(), hits.scores.tolist(), strict=True):
                    media_id = owners.get(vector_id)
                    if media_id is not None and media_id != exclude:
                        best.setdefault(media_id, (vector_id, score))
                if len(best) >= limit or len(hits.ids) < k:
                    break
                k *= 4

            top = list(best.items())[:limit]
            placed = _locate(session, [vector_id for _, (vector_id, _) in top])
        results = []
        for media_id, (vector_id, score) in top:
            row = placed.get(vector_id)
            if row is None:
                continue
            results.append(
                SearchResult(
                    media_id=media_id,
                    frame_id=row.frame_id,
                    score=score,
                    relevance=None,
                    regions=(_region(row, score),) if space is EmbeddingKind.REGION else (),
                    moments=(Moment(row.frame_id, row.timestamp_ms, score),),
                )
            )
        return SearchOutcome(results, len(best), exact=hits.exact)

    # --- shared ------------------------------------------------------------------

    @property
    def _fingerprint(self) -> str:
        return self._vision.embedder.fingerprint

    def _embed_query(self, prompt: str) -> Vectors:
        key = (self._fingerprint, prompt)
        version = self._query_vectors.version
        vector = self._query_vectors.get(key)
        if vector is None:
            vector = self._vision.embed_texts([prompt])[0]
            self._query_vectors.put(key, vector, version)
        return vector

    def _stored_vector(self, *conditions: object) -> Vectors:
        with self._database.read() as session:
            blob = session.scalar(
                select(Embedding.vector)
                .join(VisionModel, VisionModel.id == Embedding.model_id)
                .where(VisionModel.fingerprint == self._fingerprint, *conditions)  # type: ignore[arg-type]
                .order_by(Embedding.id)
                .limit(1)
            )
        if blob is None:
            raise NotFoundError("This item has not been analyzed yet")
        return np.frombuffer(blob, dtype=np.float32)


def _space(scope: ImageScope) -> EmbeddingKind:
    return EmbeddingKind.FRAME if scope is ImageScope.SCENE else EmbeddingKind.REGION


def _best(scores: dict[int, float], count: int) -> list[int]:
    return sorted(scores, key=lambda vector_id: -scores[vector_id])[:count]


def _media_of(session: Session, vector_ids: list[int]) -> dict[int, int]:
    rows = session.execute(
        select(Embedding.id, Embedding.media_id).where(Embedding.id.in_(vector_ids))
    )
    return {row.id: row.media_id for row in rows}


def _locate(session: Session, vector_ids: list[int]) -> dict[int, "_Placement"]:
    rows = session.execute(
        select(Embedding.id, Frame.id, Frame.timestamp_ms, Detection)
        .join(Frame, Frame.id == Embedding.frame_id)
        .outerjoin(Detection, Detection.id == Embedding.detection_id)
        .where(Embedding.id.in_(vector_ids))
    )
    return {
        vector_id: _Placement(frame_id, timestamp_ms, detection)
        for vector_id, frame_id, timestamp_ms, detection in rows
    }


@dataclass(frozen=True, slots=True)
class _Placement:
    frame_id: int
    timestamp_ms: int
    detection: Detection | None


def _region(placed: _Placement, similarity: float) -> Region:
    if placed.detection is None:
        raise ValueError("A region vector must belong to a detection")
    return _as_region(placed.detection, similarity)


def _as_region(detection: Detection, similarity: float | None = None) -> Region:
    return Region(
        detection_id=detection.id,
        frame_id=detection.frame_id,
        label=detection.label,
        confidence=detection.confidence,
        box=(detection.x1, detection.y1, detection.x2, detection.y2),
        similarity=similarity,
    )


def _object_confidences(
    session: Session, objects: tuple[str, ...], media_ids: Iterable[int]
) -> dict[int, float]:
    """Mean over the named objects of the best detection of each; absent ones count as zero."""
    if not objects:
        return {}
    totals: dict[int, float] = defaultdict(float)
    rows = session.execute(
        select(Detection.media_id, func.max(Detection.confidence))
        .where(Detection.label.in_(objects), Detection.media_id.in_(list(media_ids)))
        .group_by(Detection.media_id, Detection.label)
    )
    for media_id, confidence in rows:
        totals[media_id] += confidence / len(objects)
    return totals


def _detections_of(
    session: Session, media_ids: list[int], labels: tuple[str, ...]
) -> dict[int, list[Region]]:
    grouped: dict[int, list[Region]] = defaultdict(list)
    if labels:
        rows = session.scalars(
            select(Detection)
            .where(Detection.media_id.in_(media_ids), Detection.label.in_(labels))
            .order_by(Detection.confidence.desc())
        )
        for detection in rows:
            grouped[detection.media_id].append(_as_region(detection))
    return grouped


def _timed(outcome: SearchOutcome, started: float, cached: bool = False) -> SearchOutcome:
    elapsed = (time.perf_counter() - started) * 1000
    return SearchOutcome(
        results=outcome.results,
        total=outcome.total,
        subject=outcome.subject,
        recognized_objects=outcome.recognized_objects,
        exact=outcome.exact,
        cached=cached,
        elapsed_ms=round(elapsed, 2),
    )
