"""Content hashing (exact identity) and perceptual hashing (visual near-identity)."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

_CHUNK = 1024 * 1024
_DCT_INPUT = 32
_HASH_SIDE = 8
_MIN_CONTRAST = 4.0


def content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(rgb: npt.NDArray[np.uint8]) -> int | None:
    """64-bit DCT hash as a signed integer, or None for nearly uniform images.

    The low-frequency DCT block describes coarse structure, which survives
    resizing and recompression. Each bit records whether a coefficient is above
    the block's median. A flat image has only noise there, and would "match"
    every other flat image, so it gets no hash.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (_DCT_INPUT, _DCT_INPUT), interpolation=cv2.INTER_AREA)
    if small.std() < _MIN_CONTRAST:
        return None
    low = cv2.dct(small.astype(np.float32))[:_HASH_SIDE, :_HASH_SIDE].ravel()
    # The DC term is mean brightness and dwarfs the rest, so it is left out of the median.
    bits = low > np.median(low[1:])
    return int(np.packbits(bits).view(">i8")[0])
