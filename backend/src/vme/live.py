"""Naming what a live camera sees, and recalling where it was seen before.

Pictures arrive far faster than the models can look at them. Each one only moves the
known boxes along by optical flow, which takes a few milliseconds, while the models work
on the most recent picture in the background. When they finish, their boxes are carried
forward over whatever motion happened meanwhile, so nothing lags behind the camera.
"""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from vme.errors import InvalidMediaError, ModelsUnavailableError
from vme.library.memory import Memory, Remembered
from vme.media.images import RgbArray
from vme.media.motion import Box, Motion, measure, small_gray
from vme.vision.naming import Namer, ranked_names
from vme.vision.regions import crop_region, iou, select_regions, share_inside
from vme.vision.types import DetectedObject, Vectors, VisionBackend

logger = logging.getLogger(__name__)

_MAX_REGIONS = 14
_MIN_MATCH = 0.3
_MAX_MISSES = 2
_MIN_VISIBLE = 0.25
# A name settles over the last few looks, so labels do not flicker.
_REMEMBERED_LOOKS = 6
_SURE_AT_FIRST_SIGHT = 0.5
_MOTION_HISTORY = 240
_IDLE_S = 20.0


@dataclass(slots=True)
class LiveObject:
    id: int
    box: Box
    confidence: float
    label: str
    certainty: float = 1.0
    known: Remembered | None = None
    scores: deque[Vectors] = field(default_factory=lambda: deque(maxlen=_REMEMBERED_LOOKS))
    views: deque[Vectors] = field(default_factory=lambda: deque(maxlen=_REMEMBERED_LOOKS))
    looks: int = 1
    misses: int = 0

    @property
    def shown(self) -> bool:
        return self.looks > 1 or self.confidence >= _SURE_AT_FIRST_SIGHT


class LiveSession:
    def __init__(
        self,
        vision: VisionBackend,
        namer: Namer,
        memory: Memory,
        min_confidence: Callable[[], float],
    ) -> None:
        self._vision = vision
        self._namer = namer
        self._memory = memory
        self._min_confidence = min_confidence
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live")
        self._lock = threading.Lock()
        self._previous: np.ndarray | None = None
        self._motions: deque[tuple[int, Motion]] = deque(maxlen=_MOTION_HISTORY)
        self._sequence = 0
        self._objects: list[LiveObject] = []
        self._next_id = 1
        self._last_cut = 0
        self._looking: Future[None] | None = None
        self.last_used = time.monotonic()

    def show(self, encoded: bytes) -> list[LiveObject]:
        """Take in the camera's next picture and say what is where in it."""
        self.last_used = time.monotonic()
        if not self._vision.is_ready():
            raise ModelsUnavailableError("Model weights have not been downloaded yet")
        bgr = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise InvalidMediaError("The camera picture could not be read")
        gray = small_gray(bgr)
        with self._lock:
            self._sequence += 1
            if self._previous is not None and self._previous.shape == gray.shape:
                motion = measure(self._previous, gray)
                self._motions.append((self._sequence, motion))
                if motion.is_cut:
                    self._objects, self._last_cut = [], self._sequence
                for known in self._objects:
                    known.box = motion.move(known.box)
            elif self._previous is not None:
                self._objects, self._previous = [], None  # The camera was turned or switched.
                self._motions.clear()
            self._previous = gray
            self._objects = [o for o in self._objects if _visible(o.box) >= _MIN_VISIBLE]
            if self._looking is None or self._looking.done():
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self._looking = self._pool.submit(self._look, rgb, self._sequence, gray.shape)
            return [o for o in self._objects if o.shown]

    def wait(self) -> None:
        """Until the models have finished with the picture they are looking at."""
        if self._looking:
            self._looking.result()

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _look(self, image: RgbArray, sequence: int, shape: tuple[int, ...]) -> None:
        try:
            (found,) = self._vision.detect([image], self._min_confidence(), live=True)
            height, width = image.shape[:2]
            chosen = select_regions(found, width, height, _MAX_REGIONS)
            regions: dict[int, Vectors] = {}
            if chosen:
                crops = [crop_region(image, found[i]) for i in chosen]
                vectors = self._vision.embed_images(crops, interactive=True)
                regions = dict(zip(chosen, vectors, strict=True))
            found, regions = self._namer.refine(found, regions)
        except Exception:
            # The next picture gets another try; one failure should not end the session.
            logger.exception("Live detection failed")
            return
        with self._lock:
            if self._previous is None or self._previous.shape != shape:
                return
            if sequence < self._last_cut:
                return  # What was seen is no longer in front of the camera.
            self._update(found, regions, sequence)
            objects = list(self._objects)
        for known in objects:
            if known.views and known.misses == 0:
                names = [known.label, *(name for name, _ in _names(known)[1:3])]
                thing_id = self._memory.recognize(np.stack(known.views), names)
                if thing_id != (known.known.thing.id if known.known else None):
                    known.known = self._memory.thing(thing_id) if thing_id else None

    def _update(
        self, found: list[DetectedObject], regions: dict[int, Vectors], sequence: int
    ) -> None:
        later = [motion for number, motion in self._motions if number > sequence]
        boxes = [_carry(detection.box, later) for detection in found]
        pairs = sorted(
            (
                (score, o, d)
                for o, known in enumerate(self._objects)
                for d, box in enumerate(boxes)
                if (score := iou(known.box, box) + 0.2 * (known.label == found[d].label))
                >= _MIN_MATCH
            ),
            reverse=True,
        )
        used_objects: set[int] = set()
        used_boxes: set[int] = set()
        for _, o, d in pairs:
            if o in used_objects or d in used_boxes:
                continue
            used_objects.add(o)
            used_boxes.add(d)
            known = self._objects[o]
            known.box, known.confidence = boxes[d], found[d].confidence
            known.looks += 1
            known.misses = 0
            _take_note(known, found[d], regions.get(d))
        for o, known in enumerate(self._objects):
            if o not in used_objects:
                known.misses += 1
        self._objects = [o for o in self._objects if o.misses <= _MAX_MISSES]
        for d, detection in enumerate(found):
            if d not in used_boxes and _visible(boxes[d]) >= _MIN_VISIBLE:
                fresh = LiveObject(self._next_id, boxes[d], detection.confidence, detection.label)
                self._next_id += 1
                _take_note(fresh, detection, regions.get(d))
                self._objects.append(fresh)


class LiveSessions:
    """Open cameras, one per browser tab. Abandoned ones are closed after a while."""

    def __init__(self, create: Callable[[], LiveSession]) -> None:
        self._create = create
        self._sessions: dict[str, LiveSession] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> LiveSession:
        with self._lock:
            now = time.monotonic()
            for stale in [k for k, s in self._sessions.items() if now - s.last_used > _IDLE_S]:
                self._sessions.pop(stale).close()
            if key not in self._sessions:
                self._sessions[key] = self._create()
            return self._sessions[key]

    def end(self, key: str) -> None:
        with self._lock:
            session = self._sessions.pop(key, None)
        if session:
            session.close()

    def close(self) -> None:
        for key in list(self._sessions):
            self.end(key)


def _take_note(known: LiveObject, seen: DetectedObject, region: Vectors | None) -> None:
    look = seen.embedding if seen.embedding is not None else region
    if look is not None:
        known.views.append(look)
    if seen.name_scores is None:
        known.label, known.certainty = seen.label, seen.confidence
        return
    known.scores.append(seen.name_scores)
    known.label, known.certainty = _names(known)[0]


def _names(known: LiveObject) -> list[tuple[str, float]]:
    if not known.scores:
        return [(known.label, known.certainty)]
    return ranked_names(np.mean(np.stack(known.scores), axis=0, dtype=np.float32), 3)


def _carry(box: Box, motions: list[Motion]) -> Box:
    for motion in motions:
        box = motion.move(box)
    return box


def _visible(box: Box) -> float:
    return share_inside(box, (0.0, 0.0, 1.0, 1.0))
