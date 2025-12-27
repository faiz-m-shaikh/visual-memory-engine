"""Keeps the FAISS indexes in step with the embeddings stored in SQLite.

There are two spaces, whole frames and detected regions, each with its own index.
SQLite is the source of truth: after a crash, a lost file or a settings change,
an index can be repaired or rebuilt without running any model.
"""

import logging
import shutil
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from sqlalchemy import func, select

from vme.config import IndexPreferences
from vme.db.models import Embedding, EmbeddingKind, VisionModel
from vme.db.session import Database
from vme.errors import IndexCorruptError
from vme.indexing.vector_index import HnswParams, Ids, IndexKind, SearchHits, VectorIndex, Vectors
from vme.vision.types import ModelIdentity

logger = logging.getLogger(__name__)

_LOAD_CHUNK = 5_000
_MAX_DEAD_FRACTION = 0.2
_SAVE_AFTER_CHANGES = 5_000


@dataclass(frozen=True, slots=True)
class SpaceStatus:
    space: str
    kind: str
    vectors: int
    tombstones: int
    stored_vectors: int
    missing: int
    orphaned: int

    @property
    def consistent(self) -> bool:
        return self.missing == 0 and self.orphaned == 0


class IndexManager:
    """Thread-safe owner of both vector indexes.

    `_lock` guards the live indexes and is only held briefly. Rebuilds can take
    minutes on a large library, so they happen beside the live index: a new one is
    built from SQLite, swapped in, and reconciled with whatever changed meanwhile.
    `_maintenance` keeps those rebuilds one at a time.
    """

    def __init__(
        self,
        database: Database,
        directory: Path,
        model: ModelIdentity,
        preferences: IndexPreferences,
    ) -> None:
        self._database = database
        self._directory = directory
        self._model = model
        self._preferences = preferences
        self._lock = threading.RLock()
        self._maintenance = threading.RLock()
        self._indexes = {space: self._empty() for space in EmbeddingKind}
        self._unsaved = dict.fromkeys(EmbeddingKind, 0)

    def open(self) -> None:
        """Load both spaces from disk, then repair or rebuild whatever does not match."""
        with self._maintenance:
            for space in EmbeddingKind:
                try:
                    index = VectorIndex.load(self._path(space), self._model.fingerprint)
                except IndexCorruptError as error:
                    if self._stored_count(space):
                        logger.warning(
                            "Rebuilding vector index",
                            extra={"space": space.value, "reason": str(error)},
                        )
                    self._rebuild(space)
                    continue
                with self._lock:
                    self._indexes[space] = index
                    index.params = replace(index.params, ef_search=self._preferences.hnsw_ef_search)
                    self._reconcile(space)
                if self._wants_different_structure(space):
                    self._rebuild(space)

    def configure(self, model: ModelIdentity, preferences: IndexPreferences) -> None:
        """Switch model and settings at once. Follow with `restructure` to apply them fully."""
        with self._lock:
            model_changed = model != self._model
            self._model = model
            self._preferences = preferences
            for space in EmbeddingKind:
                if model_changed:
                    # Old vectors mean nothing to the new model; stop serving them now.
                    self._indexes[space] = self._empty()
                index = self._indexes[space]
                # ef_search is a query-time setting and needs no rebuild.
                index.params = replace(index.params, ef_search=preferences.hnsw_ef_search)

    def restructure(self) -> None:
        """Bring each index in line with the current model and settings."""
        with self._maintenance:
            for space in EmbeddingKind:
                if self._wants_different_structure(space):
                    self._rebuild(space)
                else:
                    with self._lock:
                        self._reconcile(space)
                        self._save(space)

    def add(self, space: EmbeddingKind, ids: Ids, vectors: Vectors) -> None:
        with self._lock:
            index = self._indexes[space]
            # A concurrent repair may have picked these up from SQLite already.
            new = np.array([int(i) not in index for i in ids], dtype=bool)
            index.add(ids[new], vectors[new])
            self._unsaved[space] += int(new.sum())
            due = self._unsaved[space] >= _SAVE_AFTER_CHANGES
        if due:
            self.flush()

    def remove(self, space: EmbeddingKind, ids: list[int]) -> None:
        with self._lock:
            self._unsaved[space] += self._indexes[space].remove(ids)

    def search(
        self, space: EmbeddingKind, query: Vectors, k: int, allowed: Ids | None = None
    ) -> SearchHits:
        with self._lock:
            return self._indexes[space].search(query, k, allowed)

    def score(self, space: EmbeddingKind, query: Vectors, ids: Ids) -> SearchHits:
        with self._lock:
            return self._indexes[space].score(query, ids)

    def flush(self) -> None:
        """Write unsaved changes, compacting or changing index type where warranted."""
        with self._maintenance:
            for space in EmbeddingKind:
                with self._lock:
                    if not self._unsaved[space]:
                        continue
                    index = self._indexes[space]
                    dead_fraction = index.tombstones / max(len(index) + index.tombstones, 1)
                if dead_fraction > _MAX_DEAD_FRACTION or self._wants_different_structure(space):
                    self._rebuild(space)
                else:
                    with self._lock:
                        self._save(space)

    def rebuild(self) -> float:
        """Rebuild both spaces from SQLite and return the seconds taken."""
        started = time.perf_counter()
        with self._maintenance:
            for space in EmbeddingKind:
                self._rebuild(space)
        return time.perf_counter() - started

    def status(self) -> list[SpaceStatus]:
        with self._lock:
            statuses = []
            for space in EmbeddingKind:
                index = self._indexes[space]
                stored, indexed = self._stored_ids(space), index.ids()
                statuses.append(
                    SpaceStatus(
                        space=space.value,
                        kind=index.kind.value,
                        vectors=len(index),
                        tombstones=index.tombstones,
                        stored_vectors=len(stored),
                        missing=len(np.setdiff1d(stored, indexed, assume_unique=True)),
                        orphaned=len(np.setdiff1d(indexed, stored, assume_unique=True)),
                    )
                )
            return statuses

    def repair(self) -> None:
        with self._lock:
            for space in EmbeddingKind:
                self._reconcile(space)
        self.flush()

    def _reconcile(self, space: EmbeddingKind) -> None:
        """Apply the difference between what SQLite holds and what the index holds."""
        index = self._indexes[space]
        stored, indexed = self._stored_ids(space), index.ids()
        missing = np.setdiff1d(stored, indexed, assume_unique=True)
        orphaned = np.setdiff1d(indexed, stored, assume_unique=True)
        if not len(missing) and not len(orphaned):
            return
        logger.info(
            "Repairing vector index",
            extra={"space": space.value, "missing": len(missing), "orphaned": len(orphaned)},
        )
        index.remove(orphaned)
        for start in range(0, len(missing), 500):
            chunk = missing[start : start + 500]
            with self._database.read() as session:
                rows = session.execute(
                    select(Embedding.id, Embedding.vector).where(Embedding.id.in_(chunk.tolist()))
                ).all()
            index.add(*_stack([(row.id, row.vector) for row in rows], self._dimension))
        self._unsaved[space] += len(missing) + len(orphaned)

    def _rebuild(self, space: EmbeddingKind) -> None:
        index = VectorIndex(self._dimension, self._target_kind(space), self._hnsw_params())
        for ids, vectors in self._stored_vectors(space):
            index.add(ids, vectors)
        with self._lock:
            self._indexes[space] = index
            self._reconcile(space)
            self._save(space)

    def _empty(self) -> VectorIndex:
        return VectorIndex(self._dimension, IndexKind.EXACT, self._hnsw_params())

    def _save(self, space: EmbeddingKind) -> None:
        path = self._path(space)
        try:
            self._indexes[space].save(path, self._model.fingerprint)
        except OSError:
            # Searching still works from memory, and startup repairs from SQLite.
            logger.exception("Could not save vector index", extra={"space": space.value})
            shutil.rmtree(path, ignore_errors=True)
        self._unsaved[space] = 0

    def _wants_different_structure(self, space: EmbeddingKind) -> bool:
        index = self._indexes[space]
        if index.kind is not self._target_kind(space):
            return True
        wanted = self._hnsw_params()
        return index.kind is IndexKind.HNSW and (index.params.m, index.params.ef_construction) != (
            wanted.m,
            wanted.ef_construction,
        )

    def _target_kind(self, space: EmbeddingKind) -> IndexKind:
        mode = self._preferences.mode
        if mode != "auto":
            return IndexKind(mode)
        count, threshold = self._stored_count(space), self._preferences.hnsw_min_vectors
        current = self._indexes.get(space)
        if current is not None and current.kind is IndexKind.HNSW:
            # Hysteresis, so a library near the threshold does not rebuild back and forth.
            threshold = threshold * 4 // 5
        return IndexKind.HNSW if count >= threshold else IndexKind.EXACT

    def _hnsw_params(self) -> HnswParams:
        p = self._preferences
        return HnswParams(p.hnsw_m, p.hnsw_ef_construction, p.hnsw_ef_search)

    @property
    def _dimension(self) -> int:
        if self._model.dimension is None:
            raise ValueError(f"Model '{self._model.key}' does not produce embeddings")
        return self._model.dimension

    def _path(self, space: EmbeddingKind) -> Path:
        return self._directory / space.value

    def _stored_count(self, space: EmbeddingKind) -> int:
        with self._database.read() as session:
            return (
                session.scalar(
                    select(func.count())
                    .select_from(Embedding)
                    .join(VisionModel)
                    .where(
                        Embedding.kind == space, VisionModel.fingerprint == self._model.fingerprint
                    )
                )
                or 0
            )

    def _stored_ids(self, space: EmbeddingKind) -> Ids:
        with self._database.read() as session:
            ids = session.scalars(
                select(Embedding.id)
                .join(VisionModel)
                .where(Embedding.kind == space, VisionModel.fingerprint == self._model.fingerprint)
            ).all()
        return np.array(ids, dtype=np.int64)

    def _stored_vectors(self, space: EmbeddingKind) -> Iterator[tuple[Ids, Vectors]]:
        last_id = 0
        while True:
            with self._database.read() as session:
                rows = session.execute(
                    select(Embedding.id, Embedding.vector)
                    .join(VisionModel)
                    .where(
                        Embedding.kind == space,
                        VisionModel.fingerprint == self._model.fingerprint,
                        Embedding.id > last_id,
                    )
                    .order_by(Embedding.id)
                    .limit(_LOAD_CHUNK)
                ).all()
            if not rows:
                return
            yield _stack([(row.id, row.vector) for row in rows], self._dimension)
            last_id = rows[-1].id


def _stack(rows: list[tuple[int, bytes]], dimension: int) -> tuple[Ids, Vectors]:
    ids = np.array([row_id for row_id, _ in rows], dtype=np.int64)
    vectors = np.frombuffer(b"".join(blob for _, blob in rows), dtype=np.float32)
    return ids, vectors.reshape(len(rows), dimension)
