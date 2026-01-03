"""Following objects through a video."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlalchemy import select

from fakes import MARKERS
from media_factory import textured
from vme.db.models import Detection, IndexJob, Item, JobStatus
from vme.indexing.items import box_at
from vme.indexing.tracking import Sighting, Tracker, follow_objects
from vme.media.motion import Motion
from vme.vision.naming import Namer
from vme.vision.types import DetectedObject
from vme.vision.vocabulary import VOCABULARY


def write_moving_cup(path: Path, seconds: float = 3.0, fps: int = 10) -> Path:
    """A cup that slides from left to right across a textured background."""
    background = textured((120, 120, 120), seed=3)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for index in range(int(seconds * fps)):
        frame = background.copy()
        frame[80:140, 20 + index * 6 : 90 + index * 6] = MARKERS["cup"]
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    return path


def seen(label: str, box: tuple[float, ...], look: int = 0, confidence: float = 0.6):
    embedding = np.eye(8, dtype=np.float32)[look]
    scores = np.array([0.4 if e.label == label else 0.2 for e in VOCABULARY], np.float32)
    return DetectedObject(label, confidence, *box, embedding=embedding, name_scores=scores)


def track(frames: list[tuple[int, list[DetectedObject]]]):
    ids = iter(range(1, 1000))
    prepared = [(t, [Sighting(next(ids), t, d) for d in found]) for t, found in frames]
    return follow_objects(Path("unused"), prepared, interval_ms=10_000)


BOX = (0.4, 0.4, 0.6, 0.6)


def test_moving_object_becomes_one_item_that_follows_it(services, photos, import_folder):
    write_moving_cup(photos / "desk.mp4")
    import_folder(photos)
    with services.database.read() as session:
        (item,) = session.scalars(select(Item)).all()
        job = session.scalars(select(IndexJob)).one()
        detections = session.scalars(select(Detection)).all()
    assert item.label == "cup"
    assert job.status is JobStatus.INDEXED
    assert len(detections) > 5
    assert {d.item_id for d in detections} == {item.id}
    assert sum(d.featured for d in detections) == 1
    for moment in (450, 1450, 2350):  # Between analyzed frames.
        box = box_at(item, moment)
        assert box is not None
        assert box[0] == pytest.approx((20 + moment / 100 * 6) / 320, abs=0.04)
    assert [c.occurrences for c in services.objects.categories()] == [1]


def test_name_is_agreed_over_all_sightings():
    names = ["mug", "vase", "mug", "mug"]
    (found,) = track([(i * 300, [seen(name, BOX)]) for i, name in enumerate(names)])
    assert found.names[0][0] == "mug"
    assert found.names[1][0] == "vase"


def test_flicker_is_ignored_and_neighbors_stay_apart():
    left, right = (0.1, 0.1, 0.3, 0.3), (0.6, 0.1, 0.8, 0.3)
    frames = [(i * 300, [seen("mug", left, 0), seen("vase", right, 1)]) for i in range(5)]
    frames[2][1].append(seen("shoe", (0.4, 0.7, 0.5, 0.8), 2, confidence=0.36))
    assert [t.names[0][0] for t in track(frames)] == ["mug", "vase"]


def test_people_in_a_photo_are_not_in_the_room():
    frame, face = (0.1, 0.1, 0.7, 0.7), (0.3, 0.3, 0.4, 0.5)
    found = track(
        [(i * 300, [seen("picture frame", frame), seen("person", face, 1)]) for i in range(4)]
    )
    assert [t.names[0][0] for t in found] == ["picture frame"]


def test_parts_of_a_thing_are_not_things_but_what_stands_on_furniture_is():
    whole, part = (0.1, 0.1, 0.7, 0.7), (0.2, 0.2, 0.4, 0.5)
    for container, expected in (("radio", ["radio"]), ("desk", ["desk", "speaker"])):
        frames = [
            (i * 300, [seen(container, whole, 0, 0.7), seen("speaker", part, 1)]) for i in range(4)
        ]
        assert [t.names[0][0] for t in track(frames)] == expected


def test_boxes_are_corrected_smoothly_toward_detections():
    tracker = Tracker()
    still = np.random.default_rng(0).uniform(size=(200, 2)).astype(np.float32)
    tracker.observe(0, [Sighting(1, 0, seen("mug", BOX))])
    for moment in (100, 200):
        tracker.advance(moment, Motion(still, still))
    tracker.observe(200, [Sighting(2, 200, seen("mug", (0.44, 0.4, 0.64, 0.6)))])
    (found,) = tracker.finish(2)
    lefts = np.interp([0, 100, 200], *zip(*[(p[0], p[1]) for p in found.segments[0]], strict=True))
    assert lefts == pytest.approx([0.4, 0.42, 0.44], abs=0.005)


def test_namer_combines_both_models_and_drops_surfaces():
    words = [e.label for e in VOCABULARY]
    vectors = np.eye(len(words), dtype=np.float32)

    class Vision:
        class embedder:
            fingerprint = "x"

        calls = 0

        def embed_texts(self, texts):
            start, self.calls = self.calls, self.calls + len(texts)
            return vectors[start : start + len(texts)]

    fan, ferris = seen("fan", BOX), "ferris wheel model"
    wall = seen("wall", (0, 0, 1, 1), 1, confidence=0.9)  # Surer, yet nothing is a part of it.
    named, regions = Namer(Vision()).refine([wall, fan], {1: vectors[words.index(ferris)]})
    assert [d.label for d in named] == [ferris]
    assert list(regions) == [0]
