"""Exact search against HNSW as the number of vectors grows.

    python benchmarks/bench_index.py --sizes 1000 10000 50000

Vectors are synthetic. Uniform random vectors have no neighborhood structure, which
is unlike real embeddings and unfairly hard for a graph index, so these are drawn
from clusters with skewed sizes. Pass --library to measure real embeddings as well.
"""

import argparse
import sqlite3
import time
from typing import Any

import numpy as np

from common import LIBRARY, latencies_ms, save
from vme.indexing.vector_index import HnswParams, IndexKind, VectorIndex

DIMENSION = 512
QUERIES = 200
K = 10


def clustered_vectors(count: int, seed: int) -> np.ndarray:
    """Unit vectors around shared centers, with variation confined to 64 directions."""
    shared = np.random.default_rng(0)
    centers = shared.normal(size=(400, DIMENSION)).astype(np.float32)
    basis = shared.normal(size=(64, DIMENSION)).astype(np.float32) / 8
    rng = np.random.default_rng(seed)
    weights = 1 / np.arange(1, len(centers) + 1) ** 0.7
    chosen = rng.choice(len(centers), size=count, p=weights / weights.sum())
    vectors = centers[chosen] + rng.normal(size=(count, 64)).astype(np.float32) @ basis
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def library_vectors() -> np.ndarray | None:
    database = LIBRARY / "library.db"
    if not database.exists():
        return None
    with sqlite3.connect(database) as connection:
        rows = connection.execute("SELECT vector FROM embeddings").fetchall()
    return np.frombuffer(b"".join(row[0] for row in rows), np.float32).reshape(len(rows), -1)


def build(vectors: np.ndarray, kind: IndexKind) -> tuple[VectorIndex, float]:
    index = VectorIndex(vectors.shape[1], kind, HnswParams())
    ids = np.arange(len(vectors))
    started = time.perf_counter()
    # In batches, the way the application adds them.
    for start in range(0, len(vectors), 5000):
        index.add(ids[start : start + 5000], vectors[start : start + 5000])
    return index, time.perf_counter() - started


def recall(index: VectorIndex, truth: list[set[int]], queries: np.ndarray) -> float:
    found = sum(
        len(set(index.search(q, K).ids.tolist()) & t) for q, t in zip(queries, truth, strict=True)
    )
    return round(found / sum(len(t) for t in truth), 4)


def compare(vectors: np.ndarray, queries: np.ndarray, efs: list[int]) -> dict[str, Any]:
    exact, exact_build = build(vectors, IndexKind.EXACT)
    truth = [set(exact.search(q, K).ids.tolist()) for q in queries]
    hnsw, hnsw_build = build(vectors, IndexKind.HNSW)
    links_mb = len(vectors) * hnsw.params.m * 2 * 4 / 1e6
    result: dict[str, Any] = {
        "vectors": len(vectors),
        "vector_mb": round(vectors.nbytes / 1e6, 1),
        "hnsw_link_mb": round(links_mb, 1),
        "exact": {
            "build_s": round(exact_build, 3),
            **latencies_ms(lambda i: exact.search(queries[i], K), len(queries)),
        },
        "hnsw": {"build_s": round(hnsw_build, 3), "by_ef": []},
    }
    for ef in efs:
        hnsw.params = HnswParams(ef_search=ef)
        result["hnsw"]["by_ef"].append(
            {
                "ef_search": ef,
                "recall_at_10": recall(hnsw, truth, queries),
                **latencies_ms(lambda i: hnsw.search(queries[i], K), len(queries)),
            }
        )
    return result


def compare_filtered(vectors: np.ndarray, queries: np.ndarray) -> list[dict[str, Any]]:
    """What a filter does to HNSW, with and without the fallback to scanning."""
    exact, _ = build(vectors, IndexKind.EXACT)
    hnsw, _ = build(vectors, IndexKind.HNSW)
    rng = np.random.default_rng(1)
    rows = []
    for share in (0.005, 0.02, 0.05, 0.1, 0.25, 0.5):
        allowed = np.sort(rng.choice(len(vectors), int(len(vectors) * share), replace=False))
        truth = [set(exact.search(q, K, allowed).ids.tolist()) for q in queries]
        row: dict[str, Any] = {"share": share}
        for name, threshold in (("graph", 0.0), ("scan", 1.0)):
            hnsw.SCAN_FRACTION = threshold
            found = sum(
                len(set(hnsw.search(q, K, allowed).ids.tolist()) & t)
                for q, t in zip(queries, truth, strict=True)
            )
            row[name] = {
                "recall_at_10": round(found / sum(map(len, truth)), 4),
                **latencies_ms(lambda i, a=allowed: hnsw.search(queries[i], K, a), len(queries)),
            }
        rows.append(row)
        print(f"  filter {share:.1%}: {row}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1_000, 5_000, 20_000, 50_000])
    parser.add_argument("--ef", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--library", action="store_true", help="also measure real embeddings")
    args = parser.parse_args()

    results: dict[str, Any] = {"k": K, "dimension": DIMENSION, "queries": QUERIES, "scaling": []}
    queries = clustered_vectors(QUERIES, seed=2)
    for size in args.sizes:
        row = compare(clustered_vectors(size, seed=1), queries, args.ef)
        results["scaling"].append(row)
        print(f"{size:>8}: exact {row['exact']}  hnsw {row['hnsw']}", flush=True)
    results["filtered_vectors"] = min(20_000, max(args.sizes))
    results["filtered"] = compare_filtered(
        clustered_vectors(results["filtered_vectors"], seed=1), queries
    )

    if args.library and (real := library_vectors()) is not None:
        order = np.random.default_rng(3).permutation(len(real))
        held_out, indexed = real[order[:QUERIES]], real[order[QUERIES:]]
        results["library"] = compare(indexed, held_out, args.ef)
        print(f"library: {results['library']}")
    save("index", results)


if __name__ == "__main__":
    main()
