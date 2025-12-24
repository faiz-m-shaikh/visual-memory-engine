"""Choosing and cropping detected objects for region embeddings."""

from collections.abc import Sequence

import numpy as np

from vme.vision.types import DetectedObject, RgbArray, Vectors

_CONTEXT = 0.12
_MIN_SIDE_PX = 24


def select_regions(
    detections: Sequence[DetectedObject], width: int, height: int, limit: int
) -> list[int]:
    """Indices of the detections worth embedding, most prominent first.

    Tiny boxes hold too few pixels for a meaningful embedding. The square root
    keeps a large, vague box from always beating a small, confident one.
    """
    usable = [
        i
        for i, d in enumerate(detections)
        if (d.x2 - d.x1) * width >= _MIN_SIDE_PX and (d.y2 - d.y1) * height >= _MIN_SIDE_PX
    ]
    usable.sort(key=lambda i: detections[i].confidence * detections[i].area ** 0.5, reverse=True)
    return usable[:limit]


def crop_region(image: RgbArray, box: DetectedObject) -> RgbArray:
    """A square crop around the box with a little context.

    CLIP center-crops its input, so passing a tall or wide box as it is would cut
    the ends off the object.
    """
    height, width = image.shape[:2]
    left, right = box.x1 * width, box.x2 * width
    top, bottom = box.y1 * height, box.y2 * height
    side = min(max(right - left, bottom - top) * (1 + 2 * _CONTEXT), max(width, height))
    x1, x2 = _window((left + right) / 2, side, width)
    y1, y2 = _window((top + bottom) / 2, side, height)
    return np.ascontiguousarray(image[y1:y2, x1:x2])


def iou(a: Sequence[float] | Vectors, b: Sequence[float] | Vectors) -> float:
    """Overlap of two (x1, y1, x2, y2) boxes as a share of their union."""
    shared = _intersection(a, b)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return float(shared / union) if union > 0 else 0.0


def share_inside(inner: Sequence[float], outer: Sequence[float]) -> float:
    """How much of `inner` lies within `outer`."""
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return float(_intersection(inner, outer) / area) if area > 0 else 0.0


def _intersection(a: Sequence[float] | Vectors, b: Sequence[float] | Vectors) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return max(width, 0.0) * max(height, 0.0)


def _window(center: float, side: float, limit: int) -> tuple[int, int]:
    """Place an interval inside [0, limit], sliding it rather than shrinking it at edges."""
    length = min(max(round(side), 1), limit)
    start = min(max(round(center - side / 2), 0), limit - length)
    return start, start + length
