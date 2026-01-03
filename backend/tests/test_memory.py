"""Recognizing the same things again, and answering questions about them."""

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from fakes import MARKERS
from media_factory import BLUE, RED, textured, write_image
from test_tracking import write_moving_cup
from vme.db.models import (
    Detection,
    Embedding,
    EmbeddingKind,
    Frame,
    IndexJob,
    Item,
    JobStatus,
    Media,
    ModelRole,
    Thing,
    VisionModel,
)
from vme.db.session import SCHEMA_VERSION, Database
from vme.errors import NotFoundError
from vme.library.memory import Memory
from vme.services import Services

DAY = datetime(2026, 3, 1, 12, tzinfo=UTC)
KEYS, KEYS_AGAIN, MUG, OTHER_MUG = (
    (1.0, 0.0, 0.0, 0.0),
    (0.9, 0.435, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.8, 0.6),
)


class Film:
    """Puts finished recordings straight into the database, with chosen looks."""

    def __init__(self, services: Services) -> None:
        self.services = services
        self.count = 0

    def __call__(self, things: list[tuple[str, tuple[float, ...]]], day: int = 0) -> int:
        self.count += 1
        with self.services.database.write() as session:
            media = Media(
                kind="video",
                filename=f"clip-{self.count}.mov",
                mime_type="video/quicktime",
                content_hash=str(self.count),
                size_bytes=1,
                width=100,
                height=100,
                duration_ms=1000,
                captured_at=DAY + timedelta(days=day),
                captured_at_source="metadata",
                remembered=True,
            )
            media.job = IndexJob(timings_ms={}, status=JobStatus.INDEXED)
            media.frames = [Frame(timestamp_ms=0, phash=None)]
            session.add(media)
            session.flush()
            fingerprint = self.services.vision.embedder.fingerprint
            seer = self.services.vision.detector.fingerprint
            model = session.scalar(
                select(VisionModel).where(VisionModel.fingerprint == fingerprint)
            )
            if model is None:
                model = VisionModel(
                    role=ModelRole.EMBEDDER, key="fake", fingerprint=fingerprint, dimension=4
                )
                detector = VisionModel(
                    role=ModelRole.DETECTOR, key="seer", fingerprint=seer, dimension=None
                )
                session.add_all([model, detector])
                session.flush()
            detector_id = session.scalars(
                select(VisionModel.id).where(VisionModel.fingerprint == seer)
            ).one()
            for label, look in things:
                item = Item(
                    media_id=media.id,
                    label=label,
                    confidence=0.8,
                    certainty=0.8,
                    alternatives=[],
                    first_ms=0,
                    last_ms=500,
                    segments=[[[0, 0.1, 0.1, 0.5, 0.5]]],
                    cover_frame_id=media.frames[0].id,
                    cover_box=[0.1, 0.1, 0.5, 0.5],
                )
                session.add(item)
                session.flush()
                detection = Detection(
                    frame_id=media.frames[0].id,
                    media_id=media.id,
                    model_id=detector_id,
                    label=label,
                    confidence=0.8,
                    x1=0.1,
                    y1=0.1,
                    x2=0.5,
                    y2=0.5,
                    item_id=item.id,
                    look=np.array(look, np.float32).tobytes(),
                )
                session.add(detection)
                session.flush()
                session.add(
                    Embedding(
                        kind=EmbeddingKind.REGION,
                        model_id=model.id,
                        media_id=media.id,
                        frame_id=media.frames[0].id,
                        detection_id=detection.id,
                        vector=np.array(look, np.float32).tobytes(),
                    )
                )
            session.flush()
            self.services.memory.remember(session, media.id)
            return media.id


@pytest.fixture
def film(services: Services) -> Film:
    return Film(services)


@pytest.fixture
def memory(services: Services) -> Memory:
    return services.memory


def names(entries) -> list[str]:
    return [entry.name for entry in entries]


def test_same_thing_is_recognized_in_another_recording(film: Film, memory: Memory):
    film([("keys", KEYS)])
    film([("keys", KEYS_AGAIN)], day=2)
    (keys,) = memory.things()
    assert len(keys.sightings) == 2
    assert keys.last.media.filename == "clip-2.mov"


def test_two_alike_in_one_recording_stay_two(film: Film, memory: Memory):
    film([("mug", MUG), ("mug", MUG)])
    assert len(memory.things()) == 2
    film([("mug", MUG), ("mug", MUG)], day=1)
    assert [len(entry.sightings) for entry in memory.things()] == [2, 2]


def test_different_kinds_are_not_confused(film: Film, memory: Memory):
    film([("keys", KEYS)])
    film([("wallet", KEYS_AGAIN)], day=1)
    assert len(memory.things()) == 2


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Where did I leave my keys?", ["keys"]),
        ("where are the keys", ["keys"]),
        ("have you seen my mugs", ["mug"]),
        ("keys", ["keys"]),
        ("where's my rucksack?", ["backpack"]),
    ],
)
def test_questions(film: Film, memory: Memory, question: str, expected: list[str]):
    film([("keys", KEYS), ("mug", MUG)], day=1)
    film([("backpack", (0, 1, 0, 0))])
    answer = memory.find(question)
    assert answer.certain
    assert names(answer.things) == expected


def test_unknown_name_falls_back_to_looks(film: Film, memory: Memory):
    film([("keys", KEYS)])  # The stand-in model finds this vector "red".
    answer = memory.find("where is my red gadget")
    assert (answer.certain, names(answer.things)) == (False, ["keys"])


def test_corrections(film: Film, memory: Memory, services: Services):
    film([("mug", MUG)])
    film([("mug", MUG)], day=1)
    (mug,) = memory.things()
    memory.separate(mug.sightings[1].id)
    assert len(memory.things()) == 2
    memory.dismiss(mug.sightings[1].id)
    assert len(memory.things()) == 1
    memory.rename(mug.thing.id, "vase")
    assert "vase" in [c.label for c in services.objects.categories()]
    assert memory.rename(mug.thing.id, None).name == "mug"
    with pytest.raises(NotFoundError):
        memory.rename(999, "x")


def test_evidence_and_forgetting(film: Film, memory: Memory):
    film([("keys", KEYS), ("mug", MUG)])
    film([("keys", KEYS_AGAIN)], day=1)
    keys = memory.find("keys").things[0]
    evidence = memory.evidence(keys.sightings[0].id)
    assert evidence.looks == 1
    assert evidence.likeness == {keys.sightings[1].id: pytest.approx(0.9, abs=0.01)}
    memory.forget(keys.thing.id)
    assert names(memory.things()) == ["mug"]


def test_deleting_a_recording_forgets_only_what_nothing_else_shows(
    film: Film, memory: Memory, services: Services
):
    first = film([("keys", KEYS), ("mug", MUG)])
    film([("keys", KEYS)], day=1)
    services.library.delete([first])
    assert names(memory.things()) == ["keys"]


def test_edits_survive_analyzing_again(services: Services, photos: Path, import_folder):
    write_moving_cup(photos / "desk.mp4")
    import_folder(photos)
    (cup,) = services.memory.things()
    services.memory.rename(cup.thing.id, "Blue mug")
    services.worker.reanalyze_all(resample_videos=True)
    services.worker.run_until_idle()
    (again,) = services.memory.things()
    assert again.last.id != cup.last.id
    assert (again.thing.id, again.name) == (cup.thing.id, "Blue mug")


def test_photos_from_a_folder_stay_out_but_chosen_ones_join(
    services: Services, photos: Path, import_folder, tmp_path: Path
):
    write_image(photos / "cup.jpg", RED, marker="cup")
    import_folder(photos)
    assert services.memory.things() == []
    chosen = write_image(tmp_path / "chosen.jpg", BLUE, marker="cup")
    services.importer.import_upload(chosen, "chosen.jpg")
    services.worker.run_until_idle()
    assert names(services.memory.things()) == ["cup"]


def picture(shift: int = 0) -> bytes:
    pixels = textured((120, 120, 120), 3)
    pixels[80:140, 40 + shift : 110 + shift] = MARKERS["cup"]
    _, encoded = cv2.imencode(".jpg", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
    return encoded.tobytes()


def test_people_are_never_remembered(film: Film, memory: Memory):
    film([("person", KEYS), ("mug", MUG)])
    assert names(memory.things()) == ["mug"]
    assert memory.recognize(np.array([MUG], np.float32), ["person", "mug"]) is None


def test_exact_name_comes_first(film: Film, memory: Memory):
    film([("charger", KEYS)])
    film([("laptop charger", MUG)], day=1)
    assert names(memory.find("where is my charger?").things) == ["charger", "laptop charger"]


def test_live_forgets_boxes_when_the_scene_changes(services: Services):
    session = services.live.get("cut-test")
    session.show(picture())
    session.wait()
    assert len(session.show(picture(shift=6))) == 1
    noise = np.random.default_rng(5).integers(0, 255, (240, 320, 3), np.uint8)
    _, encoded = cv2.imencode(".jpg", noise)
    assert session.show(encoded.tobytes()) == []


def test_live_boxes_follow_and_recall(services: Services, photos: Path, import_folder):
    write_moving_cup(photos / "desk.mp4")
    import_folder(photos)
    (cup,) = services.memory.things()
    services.memory.rename(cup.thing.id, "Lucky mug")
    session = services.live.get("test-tab")
    assert session.show(picture()) == []  # Nothing is known before the first look.
    session.wait()
    (seen,) = session.show(picture(shift=6))
    number, left = seen.id, seen.box[0]
    assert left == pytest.approx(46 / 320, abs=0.02)
    assert seen.known is not None
    assert seen.known.name == "Lucky mug"
    for shift in range(12, 60, 6):
        (seen,) = session.show(picture(shift))
    session.wait()
    assert seen.id == number
    assert seen.box[0] == pytest.approx((40 + 54) / 320, abs=0.04)


def test_api(client: TestClient, tmp_path: Path):
    assert client.get("/api/things").json() == []
    assert client.get("/api/find", params={"q": "where are my keys?"}).json()["things"] == []
    assert client.get("/api/things/99").status_code == 404
    assert client.delete("/api/things/99").status_code == 404
    assert client.get("/api/sightings/99/evidence").status_code == 404
    assert client.post("/api/live/test-tab-1", content=b"not a picture").status_code == 422
    assert client.post("/api/live/test-tab-1", content=picture()).json() == []
    assert client.delete("/api/live/test-tab-1").status_code == 204

    path = write_image(tmp_path / "shot.jpg", BLUE, marker="dog")
    sent = client.post("/api/media", params={"filename": "shot.jpg"}, content=path.read_bytes())
    assert client.get(f"/api/media/{sent.json()['media_id']}").json()["remembered"]


V1_DETECTIONS = "CREATE TABLE detections (id INTEGER PRIMARY KEY, label TEXT)"


def downgrade(path: Path, version: int) -> None:
    """Take a new, empty library back to an earlier schema."""
    with sqlite3.connect(path) as old:
        old.execute("ALTER TABLE media DROP COLUMN remembered")
        old.execute("DROP TABLE items")
        old.execute("DROP TABLE things")
        if version == 1:
            old.execute("DROP TABLE detections")
            old.execute(V1_DETECTIONS)
            old.execute("INSERT INTO detections (label) VALUES ('cup')")
        else:
            old.execute("ALTER TABLE detections DROP COLUMN look")
            old.execute(
                """CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, media_id INTEGER,
                label TEXT, name VARCHAR(120), note VARCHAR(1000), value DOUBLE,
                dismissed BOOLEAN)"""
            )
            old.executemany(
                "INSERT INTO items (label, name, dismissed) VALUES (?, ?, ?)",
                [("cup", "Blue mug", 0), ("wall", None, 1)],
            )
        old.execute(f"PRAGMA user_version = {version}")


@pytest.mark.parametrize("version", [1, 2])
def test_existing_library_is_upgraded(tmp_path: Path, version: int):
    path = tmp_path / "library.db"
    database = Database(path)
    database.initialize()
    database.dispose()
    downgrade(path, version)
    database = Database(path)
    database.initialize()
    with database.read() as session:
        things = session.scalars(select(Thing)).all()
        if version == 1:
            rows = session.execute(select(Detection.label, Detection.featured)).all()
            assert (things, rows) == ([], [("cup", True)])
        else:
            assert [thing.name for thing in things] == ["Blue mug"]
            assert session.scalars(select(Item.thing_id).order_by(Item.id)).all() == [1, None]
    database.dispose()
    with sqlite3.connect(path) as upgraded:
        assert upgraded.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 4
