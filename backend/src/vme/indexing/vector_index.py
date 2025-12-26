"""A FAISS-backed vector index with stable ids, deletion, filtering and persistence.

FAISS numbers vectors by insertion position. HNSW cannot remove a vector without
rebuilding its graph, so both index kinds are treated the same way here: vectors
are append-only and deletion clears a bit, leaving a tombstone. The manager rebuilds
an index once enough of it is dead. An id array maps positions to database ids and a dict maps back.
"""

import json
import os
import uuid
import zipfile
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import faiss
import numpy as np
import numpy.typing as npt

from vme.errors import IndexCorruptError

Ids = npt.NDArray[np.int64]
Vectors = npt.NDArray[np.float32]

_FORMAT_VERSION = 1


class IndexKind(StrEnum):
    EXACT = "exact"
    HNSW = "hnsw"


@dataclass(frozen=True, slots=True)
class HnswParams:
    m: int = 32
    ef_construction: int = 200
    ef_search: int = 128


@dataclass(frozen=True, slots=True)
class SearchHits:
    """Matches in descending order of cosine similarity."""

    ids: Ids
    scores: npt.NDArray[np.float32]
    exact: bool


class VectorIndex:
    """Cosine similarity over unit vectors, computed as inner product.

    Not thread-safe: callers serialize writers against readers.
    """

    # HNSW walks its graph through filtered-out nodes too, so when few vectors
    # qualify it burns its whole search budget on rejects and misses real
    # neighbors. Below this share of the index, scanning the subset is both exact
    # and faster (measured in benchmarks/bench_index.py).
    SCAN_FRACTION = 0.1

    def __init__(self, dimension: int, kind: IndexKind, params: HnswParams | None = None) -> None:
        self.dimension = dimension
        self.kind = kind
        self.params = params or HnswParams()
        self._index = _create(dimension, kind, self.params)
        self._ids: Ids = np.empty(0, dtype=np.int64)
        self._alive = np.empty(0, dtype=bool)
        self._positions: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._positions)

    def __contains__(self, vector_id: int) -> bool:
        return vector_id in self._positions

    @property
    def tombstones(self) -> int:
        return len(self._ids) - len(self._positions)

    def ids(self) -> Ids:
        return self._ids[self._alive]

    def add(self, ids: Ids, vectors: Vectors) -> None:
        ids = np.asarray(ids, dtype=np.int64)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.shape != (len(ids), self.dimension):
            raise ValueError(f"Expected {(len(ids), self.dimension)}, got {vectors.shape}")
        if not len(ids):
            return
        fresh = set(ids.tolist())
        if len(fresh) != len(ids) or not fresh.isdisjoint(self._positions):
            raise ValueError("Vector ids must be unique")
        start = len(self._ids)
        self._index.add(vectors)
        self._ids = np.concatenate([self._ids, ids])
        self._alive = np.concatenate([self._alive, np.ones(len(ids), dtype=bool)])
        self._positions.update(zip(ids.tolist(), range(start, start + len(ids)), strict=True))

    def remove(self, ids: Ids | list[int]) -> int:
        positions = [p for i in ids if (p := self._positions.pop(int(i), None)) is not None]
        self._alive[positions] = False
        return len(positions)

    def search(self, query: Vectors, k: int, allowed: Ids | None = None) -> SearchHits:
        """The `k` nearest live vectors, optionally restricted to the `allowed` ids."""
        query = np.ascontiguousarray(query, dtype=np.float32).reshape(1, self.dimension)
        mask = self._alive if allowed is None else self._mask(allowed)
        eligible = len(self) if allowed is None else int(mask.sum())
        k = min(k, eligible)
        if k == 0:
            return SearchHits(np.empty(0, np.int64), np.empty(0, np.float32), exact=True)

        if self.kind is IndexKind.HNSW and eligible < self.SCAN_FRACTION * len(self._ids):
            return self._scan(query, k, np.flatnonzero(mask))

        restrict = eligible < len(self._ids)
        # The selector only borrows the bitmap, so `bitmap` must outlive the search.
        bitmap = np.packbits(mask, bitorder="little") if restrict else None
        selector = faiss.IDSelectorBitmap(bitmap) if restrict else None
        if self.kind is IndexKind.HNSW:
            parameters = faiss.SearchParametersHNSW(
                sel=selector, efSearch=max(self.params.ef_search, k)
            )
        else:
            parameters = faiss.SearchParameters(sel=selector)
        scores, positions = self._index.search(query, k, params=parameters)
        found = positions[0] >= 0
        return SearchHits(
            self._ids[positions[0][found]],
            scores[0][found],
            exact=self.kind is IndexKind.EXACT,
        )

    def score(self, query: Vectors, ids: Ids) -> SearchHits:
        """Exact similarity for specific vectors, in the order given. Unknown ids are dropped."""
        known = [(i, p) for i in ids.tolist() if (p := self._positions.get(i)) is not None]
        positions = np.array([p for _, p in known], dtype=np.int64)
        scores = self._vectors_at(positions) @ np.asarray(query, np.float32).reshape(-1)
        return SearchHits(np.array([i for i, _ in known], dtype=np.int64), scores, exact=True)

    def save(self, directory: Path, fingerprint: str) -> None:
        """Persist atomically: data files get fresh names, then the manifest switches over."""
        directory.mkdir(parents=True, exist_ok=True)
        generation = uuid.uuid4().hex[:12]
        index_file = f"{generation}.faiss"
        ids_file = f"{generation}.npz"
        faiss.write_index(self._index, str(directory / index_file))
        np.savez(directory / ids_file, ids=self._ids, alive=self._alive)
        manifest = {
            "format": _FORMAT_VERSION,
            "fingerprint": fingerprint,
            "dimension": self.dimension,
            "kind": self.kind.value,
            "params": asdict(self.params),
            "index_file": index_file,
            "ids_file": ids_file,
            "count": len(self),
        }
        pending = directory / "manifest.json.partial"
        with pending.open("w") as handle:
            json.dump(manifest, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        pending.replace(directory / "manifest.json")
        for stale in directory.iterdir():
            if stale.suffix in (".faiss", ".npz") and stale.stem != generation:
                stale.unlink()

    @classmethod
    def load(cls, directory: Path, fingerprint: str) -> "VectorIndex":
        """Load a saved index, refusing one built from a different model."""
        try:
            manifest = json.loads((directory / "manifest.json").read_text())
            if manifest["format"] != _FORMAT_VERSION:
                raise IndexCorruptError("Index was written by an incompatible version")
            if manifest["fingerprint"] != fingerprint:
                raise IndexCorruptError("Index was built with a different embedding model")
            loaded = cls(
                manifest["dimension"], IndexKind(manifest["kind"]), HnswParams(**manifest["params"])
            )
            loaded._index = faiss.read_index(str(directory / manifest["index_file"]))
            with np.load(directory / manifest["ids_file"]) as arrays:
                loaded._ids, loaded._alive = arrays["ids"], arrays["alive"]
        except IndexCorruptError:
            raise
        except (
            OSError,
            KeyError,
            ValueError,
            TypeError,
            RuntimeError,
            zipfile.BadZipFile,
        ) as error:
            raise IndexCorruptError(f"Index could not be read: {error}") from error

        live = np.flatnonzero(loaded._alive)
        loaded._positions = dict(zip(loaded._ids[live].tolist(), live.tolist(), strict=True))
        if (
            loaded._index.ntotal != len(loaded._ids)
            or loaded._index.d != loaded.dimension
            or len(loaded) != manifest["count"]
        ):
            raise IndexCorruptError("Index files disagree about their contents")
        return loaded

    def _mask(self, allowed: Ids) -> npt.NDArray[np.bool_]:
        mask = np.zeros(len(self._ids), dtype=bool)
        positions = [p for i in allowed.tolist() if (p := self._positions.get(i)) is not None]
        mask[positions] = True
        return mask

    def _scan(self, query: Vectors, k: int, positions: Ids) -> SearchHits:
        scores = self._vectors_at(positions) @ query[0]
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return SearchHits(self._ids[positions[top]], scores[top], exact=True)

    def _vectors_at(self, positions: Ids) -> Vectors:
        if not len(positions):
            return np.empty((0, self.dimension), dtype=np.float32)
        return self._index.reconstruct_batch(positions.astype(np.int64))


def _create(dimension: int, kind: IndexKind, params: HnswParams) -> faiss.Index:
    if kind is IndexKind.EXACT:
        return faiss.IndexFlatIP(dimension)
    index = faiss.IndexHNSWFlat(dimension, params.m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = params.ef_construction
    return index
