"""Following image content between video frames with sparse optical flow."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from vme.media.video import open_video

Points = npt.NDArray[np.float32]
Box = tuple[float, float, float, float]

_SIDE = 480
_GRID_STEP = 14
_MAX_ROUND_TRIP_PX = 1.5
_MIN_POINTS = 4
_CUT_FOLLOWED = 0.15
_CUT_CHANGE = 25.0
# Zoom between two neighboring frames is slight; more than this is a bad estimate.
_SCALE_LIMITS = (0.93, 1.07)


@dataclass(frozen=True, slots=True)
class Motion:
    """Where a grid of points moved between two frames, in [0, 1] coordinates."""

    before: Points
    after: Points
    # The picture changed so much that nothing in it could be followed.
    is_cut: bool = False

    def move(self, box: Box) -> Box:
        x1, y1, x2, y2 = box
        inside = (
            (self.before[:, 0] >= x1)
            & (self.before[:, 0] <= x2)
            & (self.before[:, 1] >= y1)
            & (self.before[:, 1] <= y2)
        )
        if inside.sum() >= _MIN_POINTS:
            before, after = self.before[inside], self.after[inside]
            spread = before.std(axis=0).sum()
            scale = after.std(axis=0).sum() / spread if spread > 1e-3 else 1.0
            scale = float(np.clip(scale, *_SCALE_LIMITS))
        elif len(self.before):
            # Nothing to hold on to here: assume it moved with the rest of the view.
            before, after, scale = self.before, self.after, 1.0
        else:
            return box
        dx, dy = np.median(after - before, axis=0).tolist()
        cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
        half_w, half_h = (x2 - x1) * scale / 2, (y2 - y1) * scale / 2
        return cx - half_w, cy - half_h, cx + half_w, cy + half_h


def read_motion(path: Path, step_ms: int) -> Iterator[tuple[int, Motion | None]]:
    """Motion since the previously yielded frame, about every `step_ms`."""
    previous: npt.NDArray[np.uint8] | None = None
    due = 0
    with open_video(path) as capture:
        while capture.grab():
            timestamp = round(capture.get(cv2.CAP_PROP_POS_MSEC))
            if timestamp < due:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                continue
            due = timestamp - timestamp % step_ms + step_ms
            gray = small_gray(frame)
            yield timestamp, None if previous is None else measure(previous, gray)
            previous = gray


def small_gray(bgr: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    height, width = bgr.shape[:2]
    scale = min(_SIDE / max(height, width), 1.0)
    small = cv2.resize(
        bgr, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
    )
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def measure(before: npt.NDArray[np.uint8], after: npt.NDArray[np.uint8]) -> Motion:
    height, width = before.shape
    ys, xs = np.mgrid[_GRID_STEP // 2 : height : _GRID_STEP, _GRID_STEP // 2 : width : _GRID_STEP]
    points = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)[:, None]
    options = {"winSize": (21, 21), "maxLevel": 4, "minEigThreshold": 1e-3}
    moved, found, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, **options)
    returned, found_back, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None, **options)
    # Points that do not come back to where they started were not really followed.
    drift = np.abs(returned - points).max(axis=(1, 2))
    good = (found.ravel() == 1) & (found_back.ravel() == 1) & (drift < _MAX_ROUND_TRIP_PX)
    size = np.array([width, height], np.float32)
    changed = float(cv2.absdiff(before, after).mean())
    is_cut = good.mean() < _CUT_FOLLOWED and changed > _CUT_CHANGE
    return Motion(points[good, 0] / size, moved[good, 0] / size, is_cut)
