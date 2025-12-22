"""Interfaces between the models and the rest of the application.

Nothing here imports a model runtime. Adding a model means writing an `Embedder`
or `Detector` and listing it in the catalog.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import numpy.typing as npt

RgbArray = npt.NDArray[np.uint8]
Vectors = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class DetectedObject:
    """An object with corners normalized to [0, 1] of the image it was found in."""

    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    # Only open-vocabulary detectors fill these in. The embedding describes the object's
    # appearance; the scores are its cosine similarity to each `VOCABULARY` entry.
    embedding: Vectors | None = field(default=None, compare=False, repr=False)
    name_scores: Vectors | None = field(default=None, compare=False, repr=False)

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)


class Embedder(Protocol):
    """Maps images and text into one space, as unit-length float32 rows."""

    def embed_images(self, images: Sequence[RgbArray]) -> Vectors: ...

    def embed_texts(self, texts: Sequence[str]) -> Vectors: ...


class Detector(Protocol):
    def detect(
        self, images: Sequence[RgbArray], min_confidence: float, fast: bool = False
    ) -> list[list[DetectedObject]]:
        """`fast` trades some small objects for speed, for use on a live picture."""
        ...


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    key: str
    fingerprint: str
    dimension: int | None


class VisionBackend(Protocol):
    """What indexing and search need from the vision layer."""

    @property
    def embedder(self) -> ModelIdentity: ...

    @property
    def detector(self) -> ModelIdentity: ...

    def is_ready(self) -> bool:
        """Whether the weights for both active models are present locally."""
        ...

    def embed_images(self, images: Sequence[RgbArray], *, interactive: bool = False) -> Vectors: ...

    def embed_texts(self, texts: Sequence[str]) -> Vectors: ...

    def detect(
        self, images: Sequence[RgbArray], min_confidence: float, *, live: bool = False
    ) -> list[list[DetectedObject]]: ...
