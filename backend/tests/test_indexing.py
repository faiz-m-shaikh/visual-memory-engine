"""Import, indexing and index maintenance, end to end on real files."""

import os
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sqlalchemy import func, select

from fakes import POISON, FakeVision
from media_factory import BLUE, GREEN, RED, textured, write_image, write_video
from vme.config import Settings
from vme.db.models import (
    Detection,
    Embedding,
    EmbeddingKind,
    Frame,
    IndexJob,
    JobStatus,
    Media,
    MediaSource,
)
from vme.errors import ConflictError, ModelsUnavailableError, PathNotAllowedError
from vme.indexing.vector_index import IndexKind
from vme.search.filters import SearchFilters
from vme.services import Services
from vme.vision.types import ModelIdentity

ImportFolder = Callable[[Path], None]


def statuses(services: Services) -> dict[str, JobStatus]:
    with services.database.read() as session:
        rows = session.execute(select(Media.filename, IndexJob.status).join(IndexJob))
        return {name: status for name, status in rows}


def count(services: Services, table: type) -> int:
    with services.database.read() as session:
        return session.scalar(select(func.count()).select_from(table)) or 0


def assert_consistent(services: Services) -> None:
    assert all(space.consistent for space in services.indexes.status())


def test_images_and_videos_are_fully_indexed(
    services: Services, photos: Path, import_folder: ImportFolder
) -> None:
    write_image(photos / "mug.jpg", RED, marker="cup")
    write_video(photos / "clip.mp4", [GREEN, BLUE])
    import_folder(photos)

    assert set(statuses(services).values()) == {JobStatus.INDEXED}
    with services.database.read() as session:
        clip = session.scalars(select(Media).where(Media.filename == "clip.mp4")).one()
        times = session.scalars(select(Frame.timestamp_ms).where(Frame.media_id == clip.id)).all()
        assert times == [0, 2100]
        detection = session.scalars(select(Detection)).one()
        assert detection.label == "cup"
        assert detection.x1 == pytest.approx(80 / 320, abs=0.02)
        assert detection.y2 == pytest.approx(140 / 240, abs=0.02)
    spaces = {s.space: s.vectors for s in services.indexes.status()}
    assert spaces == {"frame": 3, "region": 1}
    assert_consistent(services)


def test_rescanning_only_picks_up_changes(
    services: Services, photos: Path, import_folder: ImportFolder
) -> None:
    write_image(photos / "a.jpg", RED, seed=1)
    write_image(photos / "b.jpg", RED, seed=2)
    import_folder(photos)
    write_image(photos / "c.jpg", RED, seed=3)
    import_folder(photos)

    latest = services.activity.scans(1)[0]
    assert (latest.imported, latest.unchanged, latest.duplicates) == (1, 2, 0)
    assert count(services, Media) == 3


def test_exact_copies_share_one_item(
    services: Services, photos: Path, import_folder: ImportFolder
) -> None:
    write_image(photos / "a.jpg")
    shutil.copy(photos / "a.jpg", photos / "copy.jpg")
    import_folder(photos)
    assert (count(services, Media), count(services, MediaSource)) == (1, 2)
    (_, copies), *_ = services.library.duplicates(6).exact
    assert copies == 2


def test_near_duplicates_are_grouped(
    services: Services, photos: Path, import_folder: ImportFolder
) -> None:
    write_image(photos / "original.png", RED, seed=1, size=(640, 480))
    with Image.open(photos / "original.png") as image:
        image.resize((320, 240)).save(photos / "small.jpg", quality=60)
    write_image(photos / "other.png", RED, seed=2, size=(640, 480))
    import_folder(photos)
    (group,) = services.library.duplicates(6).near
    assert {card.media.filename for card in group} == {"original.png", "small.jpg"}


def test_a_file_edited_in_place_replaces_its_old_content(
    services: Services, photos: Path, import_folder: ImportFolder
) -> None:
    path = write_image(photos / "a.jpg", RED)
    import_folder(photos)
    write_image(path, BLUE, seed=5)
    os.utime(path, ns=(1, 1))
    import_folder(photos)

    assert count(services, Media) == 1
    assert services.search.by_text("blue", SearchFilters(), 5).results[0].signals[0].raw > 0.9
    assert_consistent(services)


def test_corrupt_files_do_not_stop_a_scan(
    services: Services, photos: Path, import_folder: ImportFolder
) -> None:
    write_image(photos / "good.jpg")
    (photos / "bad.jpg").write_bytes(b"\xff\xd8\xff" + b"junk" * 50)
    (photos / "empty.png").touch()
    import_folder(photos)
    scan = services.activity.scans(1)[0]
    assert (scan.status, scan.imported, scan.failed) == ("completed", 1, 2)
    assert {error["file"] for error in scan.errors} == {"bad.jpg", "empty.png"}


def test_scans_stay_inside_the_allowed_roots(
    services: Services, photos: Path, tmp_path: Path, import_folder: ImportFolder
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    write_image(outside / "secret.jpg")
    for path in (str(outside), str(photos / ".." / "outside"), "photos", "/etc"):
        with pytest.raises(PathNotAllowedError):
            services.importer.start_scan(path)

    (photos / "link").symlink_to(outside)
    (photos / "secret.jpg").symlink_to(outside / "secret.jpg")
    import_folder(photos)
    assert count(services, Media) == 0


def test_a_bad_input_fails_alone_and_can_be_retried(
    services: Services, photos: Path, import_folder: ImportFolder
) -> None:
    write_image(photos / "good.png", RED, seed=1)
    poisoned = textured(GREEN, seed=2)
    poisoned[0, 0] = POISON
    Image.fromarray(poisoned).save(photos / "poison.png")
    import_folder(photos)
    assert statuses(services) == {
        "good.png": JobStatus.INDEXED,
        "poison.png": JobStatus.FAILED,
    }

    services.vision.embed_images = lambda images, interactive=False: np.tile(  # type: ignore[method-assign]
        np.array([1, 0, 0, 0], np.float32), (len(images), 1)
    )
    assert services.worker.retry() == 1
    services.worker.run_until_idle()
    assert set(statuses(services).values()) == {JobStatus.INDEXED}
    assert_consistent(services)


def test_a_missing_original_fails_with_a_clear_reason(services: Services, photos: Path) -> None:
    path = write_image(photos / "a.jpg")
    services.importer.start_scan(str(photos))
    services.importer.wait_for_scan()
    path.unlink()
    services.worker.run_until_idle()
    (job,), _ = services.activity.jobs("failed", 0, 10)
    assert "moved or deleted" in (job.job.error or "")


def test_media_waits_for_models_and_then_continues(
    services: Services, vision: FakeVision, photos: Path, import_folder: ImportFolder
) -> None:
    vision.ready = False
    write_image(photos / "a.jpg")
    import_folder(photos)
    assert statuses(services) == {"a.jpg": JobStatus.PREPARED}
    assert services.library.page(SearchFilters()).items[0].cover_frame_id is not None

    vision.ready = True
    services.worker.run_until_idle()
    assert statuses(services) == {"a.jpg": JobStatus.INDEXED}


def test_a_runtime_that_cannot_start_does_not_fail_the_media(
    services: Services, vision: FakeVision, photos: Path, import_folder: ImportFolder
) -> None:
    def broken(*_: object, **__: object) -> None:
        raise ModelsUnavailableError("no runtime")

    vision.embed_images = broken  # type: ignore[assignment, method-assign]
    write_image(photos / "a.jpg")
    import_folder(photos)
    assert statuses(services) == {"a.jpg": JobStatus.PREPARED}
    assert services.worker.blocked_reason == "no runtime"


def test_results_from_a_replaced_model_are_discarded(
    services: Services, vision: FakeVision, photos: Path, import_folder: ImportFolder
) -> None:
    original = vision.detect

    def switch_models_midway(*args: object) -> object:
        vision.embedder = ModelIdentity("other", "other-v1", 4)
        vision.detect = original  # type: ignore[method-assign]
        return original(*args)  # type: ignore[arg-type]

    vision.detect = switch_models_midway  # type: ignore[assignment, method-assign]
    write_image(photos / "a.jpg")
    services.importer.start_scan(str(photos))
    services.importer.wait_for_scan()
    services.worker.step()
    services.worker.step()
    assert count(services, Embedding) == 0
    assert statuses(services) == {"a.jpg": JobStatus.PREPARED}


def test_deleting_media_updates_everything(
    services: Services, photos: Path, import_folder: ImportFolder
) -> None:
    kept = write_image(photos / "keep.jpg", BLUE, seed=1)
    gone = write_image(photos / "drop.jpg", RED, seed=2, marker="cup")
    import_folder(photos)
    target = next(
        c.media.id
        for c in services.library.page(SearchFilters()).items
        if c.media.filename == "drop.jpg"
    )
    assert services.search.by_text("red", SearchFilters(), 1).results[0].media_id == target

    assert services.library.delete([target, 999]) == 1
    assert [r.media_id for r in services.search.by_text("red", SearchFilters(), 5).results] != []
    assert target not in {
        r.media_id for r in services.search.by_text("red", SearchFilters(), 5).results
    }
    assert count(services, Detection) == 0
    assert len(list(services.settings.paths.thumbnails.rglob("*.webp"))) == 1
    assert_consistent(services)
    assert kept.exists() and gone.exists()  # The user's own files are never deleted.


def test_uploads_are_copied_and_the_copy_is_deleted_with_the_item(
    services: Services, tmp_path: Path
) -> None:
    first = services.importer.import_upload(write_image(tmp_path / "x.jpg"), "holiday.jpg")
    again = services.importer.import_upload(write_image(tmp_path / "x.jpg"), "again.jpg")
    assert (first.outcome, again.outcome) == ("imported", "duplicate")
    assert first.media_id == again.media_id
    path, _ = services.library.original_path(first.media_id)
    assert path.is_relative_to(services.settings.paths.originals)
    services.library.delete([first.media_id])
    assert not path.exists()


def test_restart_repairs_whatever_a_crash_left_behind(
    services: Services, settings: Settings, photos: Path, import_folder: ImportFolder
) -> None:
    for seed in range(4):
        write_image(photos / f"{seed}.jpg", RED, seed=seed)
    import_folder(photos)
    with services.database.read() as session:
        frames = select(Embedding.id).where(Embedding.kind == EmbeddingKind.FRAME)
        ids = list(session.scalars(frames))
    # One vector lost from the index, and one the database no longer knows.
    services.indexes.remove(EmbeddingKind.FRAME, ids[:1])
    services.indexes.add(
        EmbeddingKind.FRAME, np.array([5000]), np.array([[1, 0, 0, 0]], np.float32)
    )
    services.indexes.flush()
    with services.database.write() as session:
        session.get_one(IndexJob, 1).status = JobStatus.ANALYZING

    restarted = Services(settings, FakeVision())
    restarted.indexes.open()
    restarted.worker.recover()
    assert_consistent(restarted)
    assert JobStatus.PREPARED in statuses(restarted).values()
    restarted.close()


def test_a_lost_index_is_rebuilt_without_running_models(
    services: Services, settings: Settings, photos: Path, import_folder: ImportFolder
) -> None:
    write_image(photos / "a.jpg", RED, marker="cup")
    import_folder(photos)
    services.indexes.flush()
    shutil.rmtree(settings.paths.indexes)

    offline = FakeVision()
    offline.ready = False
    restarted = Services(settings, offline)
    restarted.indexes.open()
    assert {s.space: s.vectors for s in restarted.indexes.status()} == {"frame": 1, "region": 1}
    restarted.close()


def test_the_index_switches_to_hnsw_as_the_library_grows(
    services: Services, photos: Path, import_folder: ImportFolder
) -> None:
    updated = services.preferences.get()
    updated.index.hnsw_min_vectors = 3
    services.update_preferences(updated)
    services.maintenance.wait()
    write_image(photos / "0.jpg", RED, seed=0)
    import_folder(photos)
    assert services.indexes.status()[0].kind == IndexKind.EXACT
    for seed in range(1, 5):
        write_image(photos / f"{seed}.jpg", RED, seed=seed)
    import_folder(photos)
    assert services.indexes.status()[0].kind == IndexKind.HNSW
    assert_consistent(services)


def test_only_one_scan_runs_at_a_time(services: Services, photos: Path) -> None:
    services.importer._scan_guard.acquire()
    with pytest.raises(ConflictError):
        services.importer.start_scan(str(photos))
    services.importer._scan_guard.release()
