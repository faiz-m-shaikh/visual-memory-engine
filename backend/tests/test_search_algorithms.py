import random

import pytest

from vme.config import RankingWeights
from vme.search.cache import LruCache
from vme.search.duplicates import group_near_duplicates, hamming
from vme.search.query import parse_query
from vme.search.ranking import Candidate, Relevance, SignalName, rank, score_candidate

WEIGHTS = RankingWeights(semantic=0.4, region=0.4, objects=0.2)


@pytest.mark.parametrize(
    ("text", "subject", "objects"),
    [
        ("Find images containing a red backpack.", "a red backpack", ("backpack",)),
        ("Show me pictures of laptops on a desk.", "laptops on a desk", ("laptop",)),
        ("Show me all pictures containing bicycles.", "bicycles", ("bicycle",)),
        ("Find outdoor scenes with people.", "outdoor scenes with people", ("person",)),
        ("Find images containing a coffee mug.", "a coffee mug", ("cup",)),
        ("a dog sitting on a couch", "a dog sitting on a couch", ("dog", "couch")),
        ("sunset over the sea", "sunset over the sea", ()),
    ],
)
def test_query_parsing(text: str, subject: str, objects: tuple[str, ...]) -> None:
    query = parse_query(text)
    assert (query.subject, query.objects) == (subject, objects)


def test_longest_object_name_wins() -> None:
    assert parse_query("a teddy bear next to two wine glasses").objects == (
        "teddy bear",
        "wine glass",
    )


def test_object_words_inside_other_words_do_not_count() -> None:
    assert parse_query("a scary carpet in the category of catastrophes").objects == ()


def test_a_query_that_is_only_a_command_is_kept() -> None:
    assert parse_query("find").subject == "find"


def test_region_evidence_raises_but_never_lowers_a_score() -> None:
    alone = score_candidate(Candidate(1, frame_cosine=0.30), WEIGHTS).score
    weaker = score_candidate(Candidate(1, 0.30, region_cosine=0.15), WEIGHTS).score
    better = score_candidate(Candidate(1, 0.30, region_cosine=0.36), WEIGHTS).score
    assert alone == pytest.approx(weaker)
    assert better > alone


def test_missing_objects_lower_the_score_only_when_the_query_names_some() -> None:
    not_asked = score_candidate(Candidate(1, 0.30), WEIGHTS)
    absent = score_candidate(Candidate(1, 0.30, object_confidence=0.0), WEIGHTS)
    present = score_candidate(Candidate(1, 0.30, object_confidence=0.9), WEIGHTS)
    assert absent.score < not_asked.score < present.score
    assert SignalName.OBJECTS not in {signal.name for signal in not_asked.signals}


def test_contributions_explain_the_whole_score() -> None:
    result = score_candidate(Candidate(1, 0.27, 0.33, 0.8), WEIGHTS)
    assert sum(s.weight for s in result.signals) == pytest.approx(1)
    assert sum(s.contribution for s in result.signals) == pytest.approx(result.score)


def test_rank_returns_the_best_in_a_stable_order() -> None:
    candidates = [Candidate(i, frame_cosine=c) for i, c in [(4, 0.2), (3, 0.3), (1, 0.3), (2, 0.1)]]
    assert [r.media_id for r in rank(candidates, WEIGHTS, 3)] == [1, 3, 4]
    assert rank([], WEIGHTS, 3) == []


def test_relevance_flags_unrelated_results() -> None:
    assert score_candidate(Candidate(1, 0.12), WEIGHTS).relevance is Relevance.WEAK
    assert score_candidate(Candidate(1, 0.31), WEIGHTS).relevance is Relevance.STRONG


@pytest.mark.parametrize("max_distance", [0, 3, 6, 12])
def test_banded_lookup_finds_exactly_the_brute_force_pairs(max_distance: int) -> None:
    rng = random.Random(max_distance)
    hashes: list[int] = []
    for _ in range(80):
        base = rng.getrandbits(64)
        hashes.append(base)
        for _ in range(3):
            flipped = base
            for bit in rng.sample(range(64), rng.randint(0, 14)):
                flipped ^= 1 << bit
            hashes.append(flipped)
    # The database stores them as signed integers.
    signed = [h - 2**64 if h >= 2**63 else h for h in hashes]

    linked = {i: {i} for i in range(len(signed))}
    for i, a in enumerate(signed):
        for j in range(i):
            if hamming(a, signed[j]) <= max_distance and linked[i] is not linked[j]:
                merged = linked[i] | linked[j]
                for member in merged:
                    linked[member] = merged
    expected = sorted({tuple(sorted(group)) for group in linked.values() if len(group) > 1})
    actual = [tuple(g) for g in group_near_duplicates(enumerate(signed), max_distance)]
    assert actual == expected


def test_lru_cache_evicts_the_least_recently_used() -> None:
    cache: LruCache[int] = LruCache(2)
    cache.put("a", 1, cache.version)
    cache.put("b", 2, cache.version)
    assert cache.get("a") == 1
    cache.put("c", 3, cache.version)
    assert (cache.get("a"), cache.get("b"), cache.get("c")) == (1, None, 3)


def test_values_computed_before_an_invalidation_are_not_cached() -> None:
    cache: LruCache[int] = LruCache(2)
    version = cache.version
    cache.invalidate()
    cache.put("a", 1, version)
    assert cache.get("a") is None
