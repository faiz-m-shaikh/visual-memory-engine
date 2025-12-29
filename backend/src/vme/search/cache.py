"""A small thread-safe LRU cache with versioned invalidation."""

import threading
from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Generic, TypeVar

V = TypeVar("V")


@dataclass(frozen=True, slots=True)
class CacheStats:
    size: int
    capacity: int
    hits: int
    misses: int


class LruCache(Generic[V]):
    """Least-recently-used eviction over an ordered dict.

    `put` takes the version that was current when the value's computation *began*.
    If `invalidate` ran in the meantime the value was derived from old data, and it
    is dropped instead of being cached after the fact.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("Capacity must be positive")
        self._capacity = capacity
        self._entries: OrderedDict[Hashable, V] = OrderedDict()
        self._lock = threading.Lock()
        self._version = 0
        self._hits = 0
        self._misses = 0

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def get(self, key: Hashable) -> V | None:
        with self._lock:
            if key not in self._entries:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return self._entries[key]

    def put(self, key: Hashable, value: V, version: int) -> None:
        with self._lock:
            if version != self._version:
                return
            self._entries[key] = value
            self._entries.move_to_end(key)
            if len(self._entries) > self._capacity:
                self._entries.popitem(last=False)

    def invalidate(self) -> None:
        with self._lock:
            self._version += 1
            self._entries.clear()

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(len(self._entries), self._capacity, self._hits, self._misses)
