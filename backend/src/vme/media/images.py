"""Still image decoding, EXIF handling and derived image files."""

import io
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import pillow_heif
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError

from vme.errors import InvalidMediaError

pillow_heif.register_heif_opener()

RgbArray = npt.NDArray[np.uint8]

ANALYSIS_SIDE = 1280
THUMBNAIL_SIDE = 640
PREVIEW_SIDE = 2400
_MAX_PIXELS = 300_000_000

# Pillow's own limit only warns; _check_dimensions enforces ours before decoding.
Image.MAX_IMAGE_PIXELS = None


@dataclass(frozen=True, slots=True)
class ImageInfo:
    width: int
    height: int
    captured_at: datetime | None


def read_info(path: Path) -> ImageInfo:
    """Upright dimensions and capture date, verifying that the pixels decode."""
    try:
        with Image.open(path) as image:
            _check_dimensions(image)
            exif = image.getexif()
            width, height = image.size
            if exif.get(ExifTags.Base.Orientation, 1) in (5, 6, 7, 8):
                width, height = height, width
            captured_at = _capture_date(exif)
            image.draft("RGB", (64, 64))
            image.load()
    except InvalidMediaError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise InvalidMediaError(f"Image could not be decoded: {error}") from error
    return ImageInfo(width, height, captured_at)


def load_rgb(source: Path | bytes, max_side: int = ANALYSIS_SIDE) -> RgbArray:
    """Decode to an upright RGB array no larger than `max_side`."""
    try:
        with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as image:
            _check_dimensions(image)
            # For JPEG this decodes at a reduced DCT scale, several times faster than
            # a full decode for camera-sized photos. Other formats ignore it.
            image.draft("RGB", (max_side, max_side))
            upright = ImageOps.exif_transpose(image)
            upright.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            return np.asarray(_flatten(upright))
    except InvalidMediaError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise InvalidMediaError(f"Image could not be decoded: {error}") from error


def save_scaled(rgb: RgbArray, path: Path, max_side: int, quality: int = 82) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(rgb)
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    # Written under another name first so that a reader never sees a partial file.
    partial = path.with_name(f"{path.name}.partial")
    image.save(partial, format="WEBP" if path.suffix == ".webp" else "JPEG", quality=quality)
    partial.replace(path)


def _check_dimensions(image: Image.Image) -> None:
    if image.width * image.height > _MAX_PIXELS:
        raise InvalidMediaError(f"Image is too large ({image.width}x{image.height})")


def _flatten(image: Image.Image) -> Image.Image:
    """Composite transparency onto white; converting straight to RGB exposes hidden pixels."""
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def _capture_date(exif: Image.Exif) -> datetime | None:
    details = exif.get_ifd(ExifTags.IFD.Exif)
    raw = details.get(ExifTags.Base.DateTimeOriginal) or exif.get(ExifTags.Base.DateTime)
    if not isinstance(raw, str):
        return None
    offset = details.get(ExifTags.Base.OffsetTimeOriginal)
    try:
        taken = datetime.strptime(raw.strip("\x00 "), "%Y:%m:%d %H:%M:%S")
        if isinstance(offset, str) and offset.strip("\x00 "):
            return datetime.fromisoformat(f"{taken.isoformat()}{offset.strip(chr(0) + ' ')}")
    except ValueError:
        return None
    # EXIF without an offset is local time where the photo was taken; assume that is here.
    return taken.astimezone() if taken.year > 1900 else None


def sharpness(image: RgbArray) -> float:
    """Variance of the Laplacian: high for crisp detail, low for blur. Relative only."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())
