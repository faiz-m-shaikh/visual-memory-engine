from pathlib import Path

import numpy as np
import pytest

from vme.errors import IndexCorruptError
from vme.indexing.vector_index import IndexKind, VectorIndex

DIMENSION = 32


def unit_vectors(count: int, seed: int = 0) -> np.ndarray:
    vectors = np.random.default_rng(seed).normal(size=(count, DIMENSION)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def build(kind: IndexKind, count: int = 1000) -> tuple[VectorIndex, np.ndarray, np.ndarray]:
    vectors = unit_vectors(count)
    ids = np.arange(count, dtype=np.int64) * 7 + 100  # Ids deliberately unlike positions.
    index = VectorIndex(DIMENSION, kind)
    index.add(ids, vectors)
    return index, ids, vectors


def brute_force(query: np.ndarray, ids: np.ndarray, vectors: np.ndarray, k: int) -> list[int]:
    return ids[np.argsort(-(vectors @ query))[:k]].tolist()


def test_exact_search_matches_brute_force() -> None:
    index, ids, vectors = build(IndexKind.EXACT)
    for query in unit_vectors(20, seed=1):
        hits = index.search(query, 10)
        assert hits.exact
        assert hits.ids.tolist() == brute_force(query, ids, vectors, 10)


def test_hnsw_finds_nearly_everything_exact_search_does() -> None:
    index, ids, vectors = build(IndexKind.HNSW, 3000)
    found = 0
    for query in unit_vectors(50, seed=1):
        hits = index.search(query, 10)
        assert not hits.exact
        found += len(set(hits.ids.tolist()) & set(brute_force(query, ids, vectors, 10)))
    assert found / 500 > 0.95


@pytest.mark.parametrize("kind", list(IndexKind))
@pytest.mark.parametrize("share", [0.02, 0.5])
def test_filtered_search_only_returns_allowed_ids(kind: IndexKind, share: float) -> None:
    index, ids, vectors = build(kind)
    allowed = np.random.default_rng(3).choice(ids, int(len(ids) * share), replace=False)
    chosen = np.isin(ids, allowed)
    query = unit_vectors(1, seed=4)[0]

    hits = index.search(query, 10, allowed)
    assert set(hits.ids.tolist()) <= set(allowed.tolist())
    assert len(hits.ids) == 10
    if hits.exact:
        assert hits.ids.tolist() == brute_force(query, ids[chosen], vectors[chosen], 10)


def test_selective_filters_on_hnsw_fall_back_to_an_exact_scan() -> None:
    index, ids, _ = build(IndexKind.HNSW)
    query = unit_vectors(1, seed=4)[0]
    assert index.search(query, 5, ids[:20]).exact
    assert not index.search(query, 5, ids[:900]).exact


@pytest.mark.parametrize("kind", list(IndexKind))
def test_removed_vectors_never_come_back(kind: IndexKind) -> None:
    index, ids, vectors = build(kind)
    query = vectors[5]
    assert index.search(query, 1).ids[0] == ids[5]

    assert index.remove([int(ids[5]), 999_999]) == 1
    assert ids[5] not in index.search(query, 50).ids
    assert ids[5] not in index.search(query, 50, ids[:300]).ids
    assert (len(index), index.tombstones) == (999, 1)


@pytest.mark.parametrize("kind", list(IndexKind))
def test_save_and_load_round_trip(tmp_path: Path, kind: IndexKind) -> None:
    index, ids, vectors = build(kind)
    index.remove(ids[:10].tolist())
    index.save(tmp_path, "model-a")
    index.save(tmp_path, "model-a")
    assert len(list(tmp_path.iterdir())) == 3  # Older generations are cleaned up.

    loaded = VectorIndex.load(tmp_path, "model-a")
    assert (len(loaded), loaded.kind, loaded.tombstones) == (990, kind, 10)
    expected = index.search(vectors[20], 10)
    actual = loaded.search(vectors[20], 10)
    assert actual.ids.tolist() == expected.ids.tolist()
    loaded.add(np.array([1]), unit_vectors(1, seed=9))
    assert 1 in loaded


def test_an_index_from_another_model_is_refused(tmp_path: Path) -> None:
    build(IndexKind.EXACT)[0].save(tmp_path, "model-a")
    with pytest.raises(IndexCorruptError, match="different embedding model"):
        VectorIndex.load(tmp_path, "model-b")


@pytest.mark.parametrize("suffix", [".faiss", ".npz", ".json"])
def test_damaged_files_are_reported(tmp_path: Path, suffix: str) -> None:
    build(IndexKind.EXACT)[0].save(tmp_path, "model-a")
    target = next(path for path in tmp_path.iterdir() if path.suffix == suffix)
    target.write_bytes(target.read_bytes()[:20])
    with pytest.raises(IndexCorruptError):
        VectorIndex.load(tmp_path, "model-a")


def test_score_is_exact_and_ignores_unknown_ids() -> None:
    index, ids, vectors = build(IndexKind.HNSW)
    query = unit_vectors(1, seed=5)[0]
    hits = index.score(query, np.array([ids[3], 12345678, ids[1]]))
    assert hits.ids.tolist() == [ids[3], ids[1]]
    np.testing.assert_allclose(hits.scores, vectors[[3, 1]] @ query, rtol=1e-4)


def test_edge_cases() -> None:
    index = VectorIndex(DIMENSION, IndexKind.HNSW)
    query = unit_vectors(1)[0]
    assert len(index.search(query, 10).ids) == 0

    index.add(np.array([1, 2]), unit_vectors(2))
    assert len(index.search(query, 10).ids) == 2
    assert len(index.search(query, 10, np.array([], dtype=np.int64)).ids) == 0
    with pytest.raises(ValueError, match="unique"):
        index.add(np.array([2]), unit_vectors(1))
    with pytest.raises(ValueError, match="Expected"):
        index.add(np.array([3]), np.zeros((1, 5), np.float32))
