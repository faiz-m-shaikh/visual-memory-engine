"""Near-duplicate grouping by perceptual hash.

This finds re-saves, resizes and light edits of the same picture. Two different
photos of the same subject are semantically similar but not near-duplicates, and
belong to image search instead.
"""

from collections import defaultdict
from collections.abc import Iterable, Iterator

import numpy as np
import numpy.typing as npt

Hashes = npt.NDArray[np.uint64]

_HASH_BITS = 64
_ROWS_AT_ONCE = 1024


def hamming(a: int, b: int) -> int:
    return ((a ^ b) & 0xFFFF_FFFF_FFFF_FFFF).bit_count()


def close_pairs(hashes: Hashes, max_distance: int) -> Iterator[tuple[int, int]]:
    """Positions of every pair within `max_distance` bits, without comparing all pairs.

    Split each hash into `max_distance + 1` bands. If two hashes differ in at most
    `max_distance` bits then, by the pigeonhole principle, at least one band is
    identical. So it is enough to bucket the hashes by each band's value and compare
    within buckets: every true pair shares one, and most other pairs never meet.
    Pairs that share several bands are yielded more than once.
    """
    for shift, mask in _band_layout(max_distance + 1):
        parts = (hashes >> np.uint64(shift)) & np.uint64(mask)
        order = np.argsort(parts, kind="stable")
        edges = np.flatnonzero(np.diff(parts[order])) + 1
        for bucket in np.split(order, edges):
            if len(bucket) > 1:
                yield from _compare_bucket(hashes, bucket, max_distance)


def _compare_bucket(
    hashes: Hashes, bucket: npt.NDArray[np.intp], max_distance: int
) -> Iterator[tuple[int, int]]:
    # Row blocks bound memory when many similar pictures land in one bucket.
    for start in range(0, len(bucket), _ROWS_AT_ONCE):
        rows, others = bucket[start : start + _ROWS_AT_ONCE], bucket[start:]
        distances = np.bitwise_count(hashes[rows, None] ^ hashes[None, others])
        for i, j in np.argwhere(np.triu(distances <= max_distance, k=1)):
            yield int(rows[i]), int(others[j])


class DisjointSet:
    """Union-find with path halving and union by size."""

    def __init__(self) -> None:
        self._parent: dict[int, int] = {}
        self._size: dict[int, int] = {}

    def find(self, item: int) -> int:
        self._parent.setdefault(item, item)
        self._size.setdefault(item, 1)
        while self._parent[item] != item:
            self._parent[item] = self._parent[self._parent[item]]
            item = self._parent[item]
        return item

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self._size[a] < self._size[b]:
            a, b = b, a
        self._parent[b] = a
        self._size[a] += self._size[b]

    def groups(self) -> list[list[int]]:
        members: dict[int, list[int]] = defaultdict(list)
        for item in self._parent:
            members[self.find(item)].append(item)
        return [sorted(group) for group in members.values() if len(group) > 1]


def group_near_duplicates(hashes: Iterable[tuple[int, int]], max_distance: int) -> list[list[int]]:
    """Group keys whose hashes are linked by steps of at most `max_distance` bits."""
    keys_by_hash: dict[int, list[int]] = defaultdict(list)
    for key, value in hashes:
        keys_by_hash[value].append(key)

    linked = DisjointSet()
    for keys in keys_by_hash.values():
        for key in keys[1:]:
            linked.union(keys[0], key)
    representatives = [keys[0] for keys in keys_by_hash.values()]
    # Stored as signed 64-bit integers; the comparison only cares about the bits.
    distinct = np.array(list(keys_by_hash), dtype=np.int64).view(np.uint64)
    for i, j in close_pairs(distinct, max_distance):
        linked.union(representatives[i], representatives[j])
    return sorted(linked.groups())


def _band_layout(count: int) -> list[tuple[int, int]]:
    """(shift, mask) pairs covering all 64 bits as evenly as possible."""
    base, extra = divmod(_HASH_BITS, count)
    layout, shift = [], 0
    for i in range(count):
        width = base + (1 if i < extra else 0)
        layout.append((shift, (1 << width) - 1))
        shift += width
    return layout
