"""A deterministic stand-in for the models that still looks at the pixels.

The embedding is the share of red, green, blue and gray in the image, and text
embeds by the color words it contains, so "red" really does retrieve red images.
The detector reports pure magenta patches as cups and pure cyan ones as dogs.
"""

from collections.abc import Sequence

import numpy as np

from vme.errors import InferenceError
from vme.vision.types import DetectedObject, ModelIdentity, RgbArray, Vectors

COLORS = ("red", "green", "blue", "gray")
MARKERS = {"cup": (255, 0, 255), "dog": (0, 255, 255)}
# One pixel of this value makes inference fail, like an input a model cannot handle.
POISON = (1, 2, 3)


class FakeVision:
    def __init__(self) -> None:
        self.embedder = ModelIdentity("fake-embedder", "fake-embedder-v1", len(COLORS))
        self.detector = ModelIdentity("fake-detector", "fake-detector-v1", None)
        self.ready = True
        self.text_calls = 0

    def is_ready(self) -> bool:
        return self.ready

    def embed_images(self, images: Sequence[RgbArray], *, interactive: bool = False) -> Vectors:
        for image in images:
            if (image == POISON).all(axis=-1).any():
                raise InferenceError("Bad input")
        return np.stack([_color_vector(image) for image in images])

    def embed_texts(self, texts: Sequence[str]) -> Vectors:
        self.text_calls += 1
        return np.stack(
            [_unit([1.0 if color in text else 0.05 for color in COLORS]) for text in texts]
        )

    def detect(
        self, images: Sequence[RgbArray], min_confidence: float, *, live: bool = False
    ) -> list[list[DetectedObject]]:
        return [_find_markers(image) for image in images]


def _color_vector(image: RgbArray) -> Vectors:
    r, g, b = (image[..., i].astype(np.float32) for i in range(3))
    strongest = np.maximum(np.maximum(r, g), b)
    gray = strongest - np.minimum(np.minimum(r, g), b) < 30
    # Near ties count for both, since video decoders round magenta differently.
    shares = [float(((c > strongest - 10) & ~gray).mean()) for c in (r, g, b)]
    return _unit([*shares, float(gray.mean())])


def _find_markers(image: RgbArray) -> list[DetectedObject]:
    height, width = image.shape[:2]
    found = []
    for label, color in MARKERS.items():
        rows, columns = np.nonzero(np.abs(image.astype(int) - color).max(axis=-1) < 40)
        if len(rows) > 50:
            found.append(
                DetectedObject(
                    label,
                    0.9,
                    float(columns.min() / width),
                    float(rows.min() / height),
                    float((columns.max() + 1) / width),
                    float((rows.max() + 1) / height),
                )
            )
    return found


def _unit(values: Sequence[float]) -> Vectors:
    vector = np.asarray(values, dtype=np.float32) + 1e-3
    return vector / np.linalg.norm(vector)
