"""Video probing and frame sampling."""

import struct
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
import numpy.typing as npt

from vme.errors import InvalidMediaError
from vme.media.images import ANALYSIS_SIDE, RgbArray

# Below this interval decoding straight through beats seeking, which restarts from
# the previous keyframe every time (typically 2 to 10 seconds back).
_SEEK_INTERVAL_MS = 6_000
_STATIC_GRID = (64, 36)
_STATIC_MAX_CHANGE = 12
_QUICKTIME_EPOCH = datetime(1904, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class VideoInfo:
    width: int
    height: int
    duration_ms: int
    fps: float
    captured_at: datetime | None


@dataclass(frozen=True, slots=True)
class SampledFrame:
    timestamp_ms: int
    rgb: RgbArray


def read_info(path: Path) -> VideoInfo:
    with open_video(path) as capture:
        ok, first = capture.read()
        if not ok:
            raise InvalidMediaError("Video contains no decodable frames")
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if 0 < fps < 240 else 30.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_ms = round(frame_count / fps * 1000)
        if frame_count <= 1:
            # Browsers write recordings without a length, so play it through to find out.
            while capture.grab():
                duration_ms = max(duration_ms, round(capture.get(cv2.CAP_PROP_POS_MSEC)))
            duration_ms = max(duration_ms, round(1000 / fps))
    height, width = first.shape[:2]
    return VideoInfo(
        width=width,
        height=height,
        duration_ms=duration_ms,
        fps=round(fps, 3),
        captured_at=_container_date(path),
    )


def sampling_interval_ms(duration_ms: int, interval_s: float, max_frames: int) -> int:
    """Widen the interval for long videos so samples span the whole clip within budget."""
    return max(round(interval_s * 1000), -(-duration_ms // max_frames), 1)


def sample_frames(
    path: Path, interval_ms: int, max_frames: int, skip_static: bool = True
) -> Iterator[SampledFrame]:
    """Yield frames roughly `interval_ms` apart, holding one decoded frame at a time."""
    previous: npt.NDArray[np.int16] | None = None
    produced = 0
    with open_video(path) as capture:
        walk = _by_seeking if interval_ms >= _SEEK_INTERVAL_MS else _by_reading
        for timestamp_ms, bgr in walk(capture, interval_ms):
            signature = _signature(bgr)
            if skip_static and previous is not None and _is_static(signature, previous):
                continue
            previous = signature
            yield SampledFrame(timestamp_ms, _to_analysis_rgb(bgr))
            produced += 1
            if produced >= max_frames:
                return


def _by_reading(
    capture: cv2.VideoCapture, interval_ms: int
) -> Iterator[tuple[int, npt.NDArray[np.uint8]]]:
    due = 0
    while capture.grab():
        timestamp = round(capture.get(cv2.CAP_PROP_POS_MSEC))
        if timestamp < due:
            continue
        ok, frame = capture.retrieve()
        if ok:
            yield timestamp, frame
        due = timestamp - timestamp % interval_ms + interval_ms


def _by_seeking(
    capture: cv2.VideoCapture, interval_ms: int
) -> Iterator[tuple[int, npt.NDArray[np.uint8]]]:
    target, last = 0, -1
    while capture.set(cv2.CAP_PROP_POS_MSEC, target):
        ok, frame = capture.read()
        timestamp = round(capture.get(cv2.CAP_PROP_POS_MSEC))
        # Seeking past the end pins to the last frame in some containers.
        if not ok or timestamp <= last:
            return
        yield timestamp, frame
        last = timestamp
        target += interval_ms


def _signature(bgr: npt.NDArray[np.uint8]) -> npt.NDArray[np.int16]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, _STATIC_GRID, interpolation=cv2.INTER_AREA).astype(np.int16)


def _is_static(a: npt.NDArray[np.int16], b: npt.NDArray[np.int16]) -> bool:
    # The largest change rather than the mean: someone walking through a fixed shot
    # barely moves the average, but that frame is exactly the one worth keeping.
    return int(np.abs(a - b).max()) < _STATIC_MAX_CHANGE


def _to_analysis_rgb(bgr: npt.NDArray[np.uint8]) -> RgbArray:
    height, width = bgr.shape[:2]
    scale = ANALYSIS_SIDE / max(height, width)
    if scale < 1:
        size = (max(round(width * scale), 1), max(round(height * scale), 1))
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@contextmanager
def open_video(path: Path) -> Iterator[cv2.VideoCapture]:
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise InvalidMediaError("Video could not be opened; it may be corrupt")
        yield capture
    finally:
        capture.release()


def _container_date(path: Path) -> datetime | None:
    """Creation time from an MP4/QuickTime `moov/mvhd` box, which OpenCV does not expose."""
    try:
        with path.open("rb") as handle:
            moov = _find_box(handle, b"moov", path.stat().st_size)
            if moov is None:
                return None
            mvhd = _find_box(handle, b"mvhd", moov)
            if mvhd is None:
                return None
            version = handle.read(4)[0]
            size, code = (8, ">Q") if version == 1 else (4, ">I")
            (seconds,) = struct.unpack(code, handle.read(size))
            created = _QUICKTIME_EPOCH + timedelta(seconds=seconds)
    except (OSError, struct.error, OverflowError, IndexError):
        return None
    # Many encoders leave the field at zero, which decodes to 1904.
    return created if 1970 < created.year <= datetime.now(UTC).year + 1 else None


def _find_box(handle: BinaryIO, wanted: bytes, end: int) -> int | None:
    """Move to the payload of `wanted` among sibling boxes and return where it ends."""
    while handle.tell() + 8 <= end:
        start = handle.tell()
        size, name = struct.unpack(">I4s", handle.read(8))
        if size == 1:
            (size,) = struct.unpack(">Q", handle.read(8))
        elif size == 0:
            size = end - start
        if size < 8:
            return None
        if name == wanted:
            return start + size
        handle.seek(start + size)
    return None
