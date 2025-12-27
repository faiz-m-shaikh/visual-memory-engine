"""Deciding what a detected object is called.

The detector and CLIP both compare an object with the same list of words, but they were
trained differently and are wrong about different things. Adding their similarities
settles most of the cases that either one gets wrong alone.
"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from vme.vision.regions import share_inside
from vme.vision.types import DetectedObject, Vectors, VisionBackend
from vme.vision.vocabulary import CATEGORY_OF, DEPICTIONS, LIVING, VOCABULARY

# Cosine similarities differ by hundredths; this turns them into usable odds.
_SHARPNESS = 40.0
_TEXT_BATCH = 64
# Inside a screen or a picture, only clear detections count as something in front of it.
_IN_FRONT_CONFIDENCE = 0.55
_INSIDE = 0.85
PART_SHARE = 0.6


class Namer:
    def __init__(self, vision: VisionBackend) -> None:
        self._vision = vision
        self._fingerprint: str | None = None
        self._words: Vectors | None = None

    def refine(
        self, detections: Sequence[DetectedObject], regions: dict[int, Vectors]
    ) -> tuple[list[DetectedObject], dict[int, Vectors]]:
        """Rename with CLIP's opinion included, then drop what is not an object.

        `regions` maps positions in `detections` to CLIP embeddings; both are returned
        with matching positions. Detectors with a fixed list of names pass through.
        """
        named = []
        for index, found in enumerate(detections):
            if found.name_scores is None:
                return list(detections), regions
            scores = found.name_scores
            if index in regions:
                scores = scores + self._vocabulary() @ regions[index]
            named.append(
                replace(found, label=VOCABULARY[int(np.argmax(scores))].label, name_scores=scores)
            )
        kept = [i for i, found in enumerate(named) if _is_object(found, named)]
        return (
            [named[i] for i in kept],
            {new: regions[old] for new, old in enumerate(kept) if old in regions},
        )

    def _vocabulary(self) -> Vectors:
        """CLIP embeddings of every word, computed once per embedding model."""
        fingerprint = self._vision.embedder.fingerprint
        if self._words is None or self._fingerprint != fingerprint:
            prompts = [entry.prompt for entry in VOCABULARY]
            self._words = np.concatenate(
                [
                    self._vision.embed_texts(prompts[start : start + _TEXT_BATCH])
                    for start in range(0, len(prompts), _TEXT_BATCH)
                ]
            )
            self._fingerprint = fingerprint
        return self._words


def odds(scores: Vectors) -> Vectors:
    """Similarities to each word as probabilities."""
    weights = np.exp((scores - np.max(scores)) * _SHARPNESS)
    return np.asarray(weights / weights.sum(), np.float32)


def ranked_names(scores: Vectors, count: int) -> list[tuple[str, float]]:
    """The likeliest object names and their probabilities."""
    totals: dict[str, float] = {}
    for entry, chance in zip(VOCABULARY, odds(scores).tolist(), strict=True):
        if entry.is_item:
            totals[entry.label] = totals.get(entry.label, 0.0) + chance
    return sorted(totals.items(), key=lambda pair: -pair[1])[:count]


_IS_ITEM = {entry.label: entry.is_item for entry in VOCABULARY}


def has_parts(label: str) -> bool:
    """Whether something seen inside this is a piece of it, not something on or in it."""
    return CATEGORY_OF.get(label) not in (None, "Furniture") and label not in DEPICTIONS


def _is_object(found: DetectedObject, everything: Sequence[DetectedObject]) -> bool:
    if not _IS_ITEM.get(found.label, True):
        return False
    for other in everything:
        if other is found or other.area < found.area * 1.3:
            continue
        if share_inside(found.box, other.box) < _INSIDE:
            continue
        if other.label == found.label:
            return False  # A piece of the same thing.
        if other.label in DEPICTIONS and (
            found.label in LIVING or found.confidence < _IN_FRONT_CONFIDENCE
        ):
            return False
        part = found.area < other.area * PART_SHARE and found.confidence < other.confidence
        if part and has_parts(other.label):
            return False
    return True
