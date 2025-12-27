"""Joining the detections of a video into the individual objects it shows.

Frames are analyzed a few times a second. In between, boxes are carried along by optical
flow, and at each analyzed frame the carried boxes are matched with what was detected
there. The result is one track per object: a single name agreed on over all of its
sightings, and a path that a player can draw smoothly over the running video.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vme.media.motion import Box, Motion, read_motion
from vme.vision.naming import PART_SHARE, has_parts, ranked_names
from vme.vision.regions import iou, share_inside
from vme.vision.types import DetectedObject, Vectors
from vme.vision.vocabulary import DEPICTIONS, LIVING

_MOTION_STEP_MS = 60
# With analyzed frames further apart than this, flow has too much to bridge.
_MAX_FLOW_INTERVAL_MS = 2_500
_MAX_MISSES = 2
_MIN_VISIBLE = 0.3
_MIN_MATCH = 0.35
# Appearance similarity runs from about 0.6 for unrelated objects to 1.
_LOOK_FLOOR = 0.6
_SAME_LOOK = 0.9
_LONE_SIGHTING_CONFIDENCE = 0.5
_PATH_TOLERANCE = 0.004
_EDGE = 0.01
_ALTERNATIVES = 5
# Furniture this large never fits in view, so its looks change as the camera moves.
_LARGE_AREA = 0.3
_LONG_ABSENCE_MS = 3_000
_INSIDE = 0.85
_IN_FRONT_CONFIDENCE = 0.55


@dataclass(frozen=True, slots=True)
class Sighting:
    """An object as detected in one analyzed frame."""

    detection_id: int
    timestamp_ms: int
    found: DetectedObject
    # Of the whole frame; motion blur makes for poor evidence and worse pictures.
    sharpness: float = 1.0


PathPoint = tuple[int, float, float, float, float]


@dataclass(slots=True)
class Track:
    sightings: list[Sighting]
    # Unbroken stretches of (timestamp, box); the object is out of view between them.
    segments: list[list[PathPoint]]
    names: list[tuple[str, float]] = field(default_factory=list)

    @property
    def cover(self) -> Sighting:
        """The clearest view: sure, sharp and not cut off by the edge of the picture."""
        return max(self.sightings, key=_clarity)

    @property
    def confidence(self) -> float:
        best = sorted((s.found.confidence for s in self.sightings), reverse=True)[:3]
        return sum(best) / len(best)


@dataclass(slots=True)
class _Active:
    sightings: list[Sighting]
    box: Box
    path: list[PathPoint]
    # Length of `path` when the object was last actually detected.
    confirmed: int = 1
    misses: int = 0


class Tracker:
    def __init__(self) -> None:
        self._active: list[_Active] = []
        self._finished: list[_Active] = []

    def advance(self, timestamp_ms: int, motion: Motion) -> None:
        for track in self._active:
            track.box = motion.move(track.box)
            if timestamp_ms > track.path[-1][0]:
                track.path.append((timestamp_ms, *track.box))

    def observe(self, timestamp_ms: int, sightings: Sequence[Sighting]) -> None:
        """Match what was detected in one frame with the objects being followed."""
        scores = sorted(
            (
                (score, t, s)
                for t, track in enumerate(self._active)
                for s, sighting in enumerate(sightings)
                if (score := _match(track, sighting)) >= _MIN_MATCH
            ),
            reverse=True,
        )
        matched_tracks: set[int] = set()
        matched_sightings: set[int] = set()
        for _, t, s in scores:
            if t in matched_tracks or s in matched_sightings:
                continue
            matched_tracks.add(t)
            matched_sightings.add(s)
            _confirm(self._active[t], sightings[s])
        still_active: list[_Active] = []
        for t, track in enumerate(self._active):
            if t not in matched_tracks:
                track.misses += 1
            lost = track.misses > _MAX_MISSES or _visible(track.box) < _MIN_VISIBLE
            (self._finished if lost else still_active).append(track)
        for s, sighting in enumerate(sightings):
            if s not in matched_sightings:
                box = sighting.found.box
                still_active.append(_Active([sighting], box, [(timestamp_ms, *box)]))
        self._active = still_active

    def finish(self, analyzed_frames: int) -> list[Track]:
        fragments = [*self._finished, *self._active]
        fragments.sort(key=lambda track: track.path[0][0])
        tracks: list[Track] = []
        for fragment in fragments:
            piece = Track(fragment.sightings, [_simplify(fragment.path[: fragment.confirmed])])
            earlier = next((t for t in reversed(tracks) if _same_object(t, piece)), None)
            if earlier:
                earlier.sightings += piece.sightings
                earlier.segments += piece.segments
            else:
                tracks.append(piece)
        needed = 2 if analyzed_frames >= 4 else 1
        tracks = [
            track
            for track in tracks
            if len(track.sightings) >= needed or track.confidence >= _LONE_SIGHTING_CONFIDENCE
        ]
        for track in tracks:
            track.names = _agree_on_name(track.sightings)
        return [track for track in _rejoin(tracks) if not _is_pictured(track, tracks)]


def follow_objects(
    path: Path, frames: Sequence[tuple[int, Sequence[Sighting]]], interval_ms: int
) -> list[Track]:
    """`frames` holds the analyzed frames in order, with what was detected in each."""
    tracker = Tracker()
    pending = list(frames)
    if interval_ms <= _MAX_FLOW_INTERVAL_MS:
        for timestamp, motion in read_motion(path, _MOTION_STEP_MS):
            if motion is not None:
                tracker.advance(timestamp, motion)
            while pending and pending[0][0] <= timestamp:
                tracker.observe(*pending.pop(0))
            if not pending:
                break
    for timestamp, sightings in pending:
        tracker.observe(timestamp, sightings)
    return tracker.finish(len(frames))


def objects_in_still(sightings: Sequence[Sighting]) -> list[Track]:
    tracker = Tracker()
    tracker.observe(0, sightings)
    return tracker.finish(analyzed_frames=1)


def average_scores(sightings: Iterable[Sighting]) -> Vectors | None:
    """Name scores over all sightings, trusting the clearer ones more."""
    rows = [(s.found.name_scores, _clarity(s)) for s in sightings]
    known = [(scores, weight) for scores, weight in rows if scores is not None]
    if not known:
        return None
    weights = np.array([weight for _, weight in known], np.float32)
    stacked = np.stack([scores for scores, _ in known])
    return np.asarray((stacked * weights[:, None]).sum(axis=0) / weights.sum(), np.float32)


def _agree_on_name(sightings: list[Sighting]) -> list[tuple[str, float]]:
    scores = average_scores(sightings)
    if scores is not None:
        return ranked_names(scores, _ALTERNATIVES)
    votes: dict[str, float] = {}
    for sighting in sightings:
        found = sighting.found
        votes[found.label] = votes.get(found.label, 0.0) + found.confidence
    total = sum(votes.values())
    return sorted(((n, v / total) for n, v in votes.items()), key=lambda pair: -pair[1])


def _match(track: _Active, sighting: Sighting) -> float:
    found, last = sighting.found, track.sightings[-1].found
    overlap = iou(_clip(track.box), found.box)
    if found.embedding is None or last.embedding is None:
        return overlap if found.label == last.label else 0.0
    look = float(found.embedding @ last.embedding)
    if overlap < 0.1:
        return 0.0
    return 0.6 * overlap + 0.4 * max(look - _LOOK_FLOOR, 0.0) / (1 - _LOOK_FLOOR)


def _confirm(track: _Active, sighting: Sighting) -> None:
    """Accept a detection, spreading the flow's accumulated error over the way there."""
    start, now = track.path[track.confirmed - 1][0], sighting.timestamp_ms
    target = sighting.found.box
    error = [have - want for have, want in zip(track.box, target, strict=True)]
    for index in range(track.confirmed, len(track.path)):
        timestamp, *box = track.path[index]
        share = min((timestamp - start) / max(now - start, 1), 1.0)
        x1, y1, x2, y2 = (v - e * share for v, e in zip(box, error, strict=True))
        track.path[index] = (timestamp, x1, y1, x2, y2)
    if track.path[-1][0] < now:
        track.path.append((now, *target))
    track.sightings.append(sighting)
    track.box, track.misses, track.confirmed = target, 0, len(track.path)


def _same_object(earlier: Track, later: Track) -> bool:
    """Whether an object that left the view is the one that came back."""
    if earlier.segments[-1][-1][0] >= later.segments[0][0][0]:
        return False
    before, after = earlier.cover.found, later.cover.found
    if before.embedding is None or after.embedding is None or before.label != after.label:
        return False
    return float(before.embedding @ after.embedding) >= _SAME_LOOK


def _rejoin(tracks: list[Track]) -> list[Track]:
    """Reunite large furniture that was lost and found while panning along it."""
    joined: list[Track] = []
    for track in tracks:
        for earlier in joined:
            gap = track.segments[0][0][0] - earlier.segments[-1][-1][0]
            if (
                earlier.names[0][0] == track.names[0][0]
                and -_MAX_FLOW_INTERVAL_MS < gap < _LONG_ABSENCE_MS
                and min(earlier.cover.found.area, track.cover.found.area) > _LARGE_AREA
            ):
                earlier.sightings += track.sightings
                earlier.segments = _concatenate(earlier.segments, track.segments)
                break
        else:
            joined.append(track)
    return joined


def _concatenate(
    earlier: list[list[PathPoint]], later: list[list[PathPoint]]
) -> list[list[PathPoint]]:
    end = earlier[-1][-1][0]
    trimmed = [[point for point in segment if point[0] > end] for segment in later]
    return earlier + [segment for segment in trimmed if segment]


def _is_pictured(track: Track, everything: Sequence[Track]) -> bool:
    """Whether this is only shown on a screen or in a photo, not really there."""
    label = track.names[0][0]
    box, when = track.cover.found.box, track.cover.timestamp_ms
    for other in everything:
        if other is track or other.cover.found.area < track.cover.found.area:
            continue
        around = next((s.found.box for s in other.sightings if s.timestamp_ms == when), None)
        if around is None or share_inside(box, around) < _INSIDE:
            continue
        if other.names[0][0] == label or _is_part(track, other):
            return True  # Not pictured, but a piece of something already listed.
        shows_things = any(name in DEPICTIONS for name, _ in other.names[:3])
        if shows_things and (label in LIVING or track.confidence < _IN_FRONT_CONFIDENCE):
            return True
    return False


def _is_part(track: Track, whole: Track) -> bool:
    """A radio's speaker or a clock's bell, as opposed to a cup on a table."""
    small = track.cover.found.area < whole.cover.found.area * PART_SHARE
    return has_parts(whole.names[0][0]) and small and track.confidence < whole.confidence


def _clarity(sighting: Sighting) -> float:
    x1, y1, x2, y2 = sighting.found.box
    cut_off = x1 < _EDGE or y1 < _EDGE or x2 > 1 - _EDGE or y2 > 1 - _EDGE
    return sighting.found.confidence * (0.6 if cut_off else 1.0) * sighting.sharpness**0.25


def _simplify(path: list[PathPoint]) -> list[PathPoint]:
    """Drop points that straight-line interpolation would reproduce anyway."""
    kept = [path[0]]
    anchor = 0
    for index in range(2, len(path)):
        start, end = path[anchor], path[index]
        for middle in path[anchor + 1 : index]:
            share = (middle[0] - start[0]) / (end[0] - start[0])
            if any(
                abs(a + (b - a) * share - m) > _PATH_TOLERANCE
                for a, b, m in zip(start[1:], end[1:], middle[1:], strict=True)
            ):
                anchor = index - 1
                kept.append(path[anchor])
                break
    if len(path) > 1:
        kept.append(path[-1])
    return [(t, *(round(v, 4) for v in _clip(box))) for t, *box in kept]  # type: ignore[misc]


def _clip(box: Sequence[float]) -> Box:
    x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in box)
    return x1, y1, x2, y2


def _visible(box: Box) -> float:
    return share_inside(box, (0.0, 0.0, 1.0, 1.0))
