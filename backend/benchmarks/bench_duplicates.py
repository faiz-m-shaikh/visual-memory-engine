"""Near-duplicate grouping: banded hash lookup against comparing every pair.

python benchmarks/bench_duplicates.py
"""

import argparse
import time

import numpy as np

from common import save
from vme.search.duplicates import DisjointSet, group_near_duplicates

MAX_DISTANCE = 6


def hashes_with_copies(count: int) -> list[int]:
    """Random hashes in which one in ten is a slightly altered copy of another."""
    rng = np.random.default_rng(0)
    values = rng.integers(-(2**63), 2**63, size=count, dtype=np.int64)
    copies = rng.choice(count, size=count // 10, replace=False)
    for target in copies:
        value = int(values[rng.integers(count)])
        for bit in rng.choice(63, size=rng.integers(0, MAX_DISTANCE + 1), replace=False):
            value ^= 1 << int(bit)
        values[target] = value
    return values.tolist()


def group_by_comparing_all(hashes: list[int]) -> list[list[int]]:
    """Every pair, vectorized a row at a time so the comparison is not a straw man."""
    values = np.array(hashes, dtype=np.int64).view(np.uint64)
    linked = DisjointSet()
    for i in range(1, len(values)):
        distances = np.bitwise_count(values[:i] ^ values[i])
        for j in np.flatnonzero(distances <= MAX_DISTANCE):
            linked.union(i, int(j))
    return sorted(linked.groups())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1_000, 10_000, 50_000])
    args = parser.parse_args()
    rows = []
    for size in args.sizes:
        hashes = hashes_with_copies(size)
        started = time.perf_counter()
        banded = group_near_duplicates(enumerate(hashes), MAX_DISTANCE)
        banded_s = time.perf_counter() - started
        started = time.perf_counter()
        compared = group_by_comparing_all(hashes)
        all_pairs_s = time.perf_counter() - started
        assert banded == compared, "Banded lookup must find exactly the same groups"
        rows.append(
            {
                "hashes": size,
                "groups": len(banded),
                "banded_s": round(banded_s, 3),
                "all_pairs_s": round(all_pairs_s, 3),
            }
        )
        print(rows[-1], flush=True)
    save("duplicates", {"max_distance": MAX_DISTANCE, "rows": rows})


if __name__ == "__main__":
    main()
