"""Content hashing (exact identity) and perceptual hashing (visual near-identity)."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

_CHUNK = 1024 * 1024
_HASH_SIDE = 8
_MIN_CONTRAST = 4.0


def content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(rgb: npt.NDArray[np.uint8]) -> int | None:
    """64-bit average hash as a signed integer, or None for nearly uniform images.

    Each bit records whether a cell of the shrunken picture is brighter than the mean.
    A flat image has only noise there, and would "match" every other flat image,
    so it gets no hash.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (_HASH_SIDE, _HASH_SIDE), interpolation=cv2.INTER_AREA)
    if small.std() < _MIN_CONTRAST:
        return None
    bits = small.ravel() > small.mean()
    return int(np.packbits(bits).view(">i8")[0])
