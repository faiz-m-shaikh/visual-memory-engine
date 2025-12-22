from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from media_factory import BLUE, GREEN, RED, textured, write_image, write_video
from vme.db.models import MediaKind
from vme.errors import InvalidMediaError
from vme.media import images, video
from vme.media.formats import identify
from vme.media.hashing import content_hash, perceptual_hash
from vme.media.importer import inspect_file
from vme.search.duplicates import hamming


def test_type_comes_from_content_not_extension(tmp_path: Path) -> None:
    disguised = write_image(tmp_path / "photo.png").rename(tmp_path / "photo.mp4")
    assert identify(disguised).mime_type == "image/png"

    script = tmp_path / "script.jpg"
    script.write_bytes(b"#!/bin/sh\necho nope")
    with pytest.raises(InvalidMediaError):
        identify(script)


def test_exif_rotation_gives_upright_size_and_pixels(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # Stored rotated a quarter turn.
    exif[0x0132] = "2021:06:05 10:20:30"
    path = write_image(tmp_path / "rotated.jpg", size=(320, 240), exif=exif)

    info = images.read_info(path)
    assert (info.width, info.height) == (240, 320)
    assert info.captured_at is not None and info.captured_at.year == 2021
    assert images.load_rgb(path).shape[:2] == (320, 240)


def test_transparent_pixels_become_white(tmp_path: Path) -> None:
    path = tmp_path / "clear.png"
    Image.new("RGBA", (50, 50), (255, 0, 0, 0)).save(path)
    assert (images.load_rgb(path) == 255).all()


@pytest.mark.parametrize("damage", ["truncated", "empty", "garbage"])
def test_corrupt_images_are_rejected(tmp_path: Path, damage: str) -> None:
    path = write_image(tmp_path / "broken.png")
    data = path.read_bytes()
    path.write_bytes(
        {"truncated": data[: len(data) // 3], "empty": b"", "garbage": data[:16] + b"x" * 500}[
            damage
        ]
    )
    with pytest.raises(InvalidMediaError):
        inspect_file(path)


def test_corrupt_video_is_rejected(tmp_path: Path) -> None:
    path = write_video(tmp_path / "clip.mp4", [RED])
    path.write_bytes(path.read_bytes()[:400])
    with pytest.raises(InvalidMediaError):
        inspect_file(path)


def test_inspecting_a_video(tmp_path: Path) -> None:
    found = inspect_file(write_video(tmp_path / "clip.mp4", [RED, BLUE], scene_seconds=3))
    assert found.format.kind is MediaKind.VIDEO
    assert (found.width, found.height, found.duration_ms) == (320, 240, 6000)


@pytest.mark.parametrize(("interval_ms", "scene_seconds"), [(2000, 2), (7000, 7)])
def test_samples_carry_the_timestamp_they_came_from(
    tmp_path: Path, interval_ms: int, scene_seconds: int
) -> None:
    """Covers both sequential reading (short intervals) and seeking (long ones)."""
    path = write_video(tmp_path / "clip.mp4", [RED, GREEN, BLUE], scene_seconds)
    samples = list(video.sample_frames(path, interval_ms, max_frames=100))
    assert [s.timestamp_ms for s in samples] == [0, interval_ms, interval_ms * 2]
    assert [int(s.rgb.mean(axis=(0, 1)).argmax()) for s in samples] == [0, 1, 2]


def test_static_frames_are_skipped_only_when_asked(tmp_path: Path) -> None:
    path = write_video(tmp_path / "still.avi", [RED, RED], scene_seconds=4)
    # Same color, different texture: two distinct shots of four seconds each.
    assert len(list(video.sample_frames(path, 1000, 100, skip_static=True))) == 2
    assert len(list(video.sample_frames(path, 1000, 100, skip_static=False))) == 8


def test_long_videos_widen_the_interval_instead_of_stopping_early() -> None:
    assert video.sampling_interval_ms(10_000, 2.0, 400) == 2000
    assert video.sampling_interval_ms(3_600_000, 2.0, 400) == 9000


def test_container_date_ignores_unset_values(tmp_path: Path) -> None:
    path = write_video(tmp_path / "clip.mp4", [RED])
    data = bytearray(path.read_bytes())
    at = data.index(b"mvhd") + 8
    data[at : at + 4] = (0).to_bytes(4, "big")
    path.write_bytes(data)
    assert video.read_info(path).captured_at is None

    moment = datetime(2020, 2, 3, 4, 5, 6, tzinfo=UTC)
    seconds = int((moment - datetime(1904, 1, 1, tzinfo=UTC)).total_seconds())
    data[at : at + 4] = seconds.to_bytes(4, "big")
    path.write_bytes(data)
    assert video.read_info(path).captured_at == moment


def test_perceptual_hash_survives_resizing_and_recompression(tmp_path: Path) -> None:
    original = textured(RED, seed=1, size=(640, 480))
    path = tmp_path / "small.jpg"
    Image.fromarray(original).resize((200, 150)).save(path, quality=40)
    first, second = perceptual_hash(original), perceptual_hash(images.load_rgb(path))
    assert first is not None and second is not None
    assert hamming(first, second) <= 4

    different = perceptual_hash(textured(RED, seed=2, size=(640, 480)))
    assert different is not None and hamming(first, different) > 12


def test_flat_images_have_no_perceptual_hash() -> None:
    assert perceptual_hash(np.full((100, 100, 3), 200, np.uint8)) is None


def test_content_hash_tracks_bytes(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"same"), b.write_bytes(b"same")
    assert content_hash(a) == content_hash(b)
    b.write_bytes(b"different")
    assert content_hash(a) != content_hash(b)
