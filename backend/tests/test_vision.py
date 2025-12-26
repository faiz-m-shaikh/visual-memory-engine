import hashlib
import threading
import time
from dataclasses import replace
from pathlib import Path

import httpx
import numpy as np
import pytest

from vme.errors import InferenceError, ModelsUnavailableError
from vme.vision.catalog import CATALOG
from vme.vision.downloads import DownloadManager, DownloadState, ModelStore
from vme.vision.process import PriorityGate, VisionProcess
from vme.vision.regions import crop_region, select_regions
from vme.vision.types import DetectedObject

WEIGHTS = bytes(range(256)) * 8000
SPEC = replace(
    CATALOG["yolox-s"],
    size_bytes=len(WEIGHTS),
    sha256=hashlib.sha256(WEIGHTS).hexdigest(),
    url="https://models.test/weights",
)


def store_with(directory: Path, handler) -> ModelStore:  # type: ignore[no-untyped-def]
    return ModelStore(directory, httpx.Client(transport=httpx.MockTransport(handler)))


def test_download_verifies_and_reports_progress(tmp_path: Path) -> None:
    store = store_with(tmp_path, lambda _: httpx.Response(200, content=WEIGHTS))
    seen: list[int] = []
    assert store.fetch(SPEC, seen.append).read_bytes() == WEIGHTS
    assert seen[-1] == len(WEIGHTS)
    assert store.is_ready(SPEC)


def test_download_resumes_where_it_stopped(tmp_path: Path) -> None:
    (tmp_path / f"{SPEC.filename}.partial").write_bytes(WEIGHTS[:5000])

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["range"] == "bytes=5000-"
        return httpx.Response(206, content=WEIGHTS[5000:])

    assert store_with(tmp_path, handler).fetch(SPEC).read_bytes() == WEIGHTS


def test_a_server_that_ignores_ranges_restarts_the_file(tmp_path: Path) -> None:
    (tmp_path / f"{SPEC.filename}.partial").write_bytes(b"stale")
    store = store_with(tmp_path, lambda _: httpx.Response(200, content=WEIGHTS))
    assert store.fetch(SPEC).read_bytes() == WEIGHTS


def test_tampered_weights_are_discarded(tmp_path: Path) -> None:
    store = store_with(tmp_path, lambda _: httpx.Response(200, content=WEIGHTS[::-1]))
    with pytest.raises(ModelsUnavailableError, match="integrity"):
        store.fetch(SPEC)
    assert list(tmp_path.iterdir()) == []


def test_background_download_reports_failure(tmp_path: Path) -> None:
    finished = threading.Event()
    store = store_with(tmp_path, lambda _: httpx.Response(503))
    manager = DownloadManager(store, on_ready=finished.set)
    manager.start([SPEC])
    assert finished.wait(5)
    status = manager.status(SPEC)
    assert status.state is DownloadState.FAILED
    assert status.error is not None and "internet connection" in status.error


def test_missing_weights_are_reported_before_starting_a_process(tmp_path: Path) -> None:
    vision = VisionProcess(ModelStore(tmp_path), CATALOG["clip-vit-b-32"], CATALOG["yolox-s"])
    with pytest.raises(ModelsUnavailableError, match="downloaded"):
        vision.embed_texts(["hello"])


def test_interactive_callers_go_first() -> None:
    gate = PriorityGate()
    order: list[str] = []

    def worker(name: str, interactive: bool) -> None:
        with gate.hold(interactive=interactive):
            order.append(name)

    with gate.hold(interactive=False):
        threads = [threading.Thread(target=worker, args=(f"background{i}", False)) for i in (1, 2)]
        threads.append(threading.Thread(target=worker, args=("search", True)))
        for thread in threads:
            thread.start()
            time.sleep(0.03)
    for thread in threads:
        thread.join()
    assert order[0] == "search"
    assert len(order) == 3


def test_region_selection_skips_specks_and_respects_the_limit() -> None:
    boxes = [
        DetectedObject("cup", 0.9, 0.0, 0.0, 0.01, 0.01),
        DetectedObject("person", 0.6, 0.0, 0.0, 0.9, 0.9),
        DetectedObject("dog", 0.95, 0.2, 0.2, 0.8, 0.8),
        DetectedObject("cat", 0.4, 0.2, 0.2, 0.4, 0.4),
    ]
    assert select_regions(boxes, 640, 480, limit=2) == [2, 1]


@pytest.mark.parametrize(
    "box", [(0.0, 0.0, 0.1, 0.5), (0.9, 0.9, 1.0, 1.0), (0.0, 0.4, 1.0, 0.6), (0.4, 0.4, 0.5, 0.5)]
)
def test_crops_stay_inside_the_image_and_cover_the_box(
    box: tuple[float, float, float, float],
) -> None:
    image = np.zeros((200, 400, 3), np.uint8)
    x1, y1, x2, y2 = box
    image[int(y1 * 200) : int(y2 * 200), int(x1 * 400) : int(x2 * 400)] = 255
    crop = crop_region(image, DetectedObject("cup", 0.9, *box))
    assert (crop == 255).sum() == (image == 255).sum()
    assert crop.shape[0] <= 200 and crop.shape[1] <= 400


@pytest.mark.models
def test_real_models_end_to_end() -> None:
    """Uses the weights in the default data directory, or VME_DATA_DIR if set."""
    import cv2

    from vme.config import Settings

    store = ModelStore(Settings().paths.models)
    vision = VisionProcess(store, CATALOG["clip-vit-b-32"], CATALOG["yolox-s"])
    if not vision.is_ready():
        pytest.skip("Model weights are not downloaded")
    try:
        red = np.full((300, 300, 3), (220, 20, 20), np.uint8)
        blue = np.full((300, 300, 3), (20, 20, 220), np.uint8)
        clock = np.full((640, 640, 3), 235, np.uint8)
        cv2.circle(clock, (320, 320), 200, (20, 20, 20), 14)
        for hour in range(12):
            angle = hour * np.pi / 6
            at = (int(320 + 165 * np.sin(angle)) - 14, int(320 - 165 * np.cos(angle)) + 10)
            cv2.putText(clock, str(hour or 12), at, cv2.FONT_HERSHEY_SIMPLEX, 1, (20, 20, 20), 3)
        cv2.line(clock, (320, 320), (320, 200), (20, 20, 20), 10)
        cv2.line(clock, (320, 320), (410, 360), (20, 20, 20), 10)

        images = vision.embed_images([red, blue])
        texts = vision.embed_texts(["the color red", "the color blue"])
        np.testing.assert_allclose(np.linalg.norm(images, axis=1), 1, atol=1e-4)
        assert (images @ texts.T).argmax(axis=1).tolist() == [0, 1]

        (found, nothing) = vision.detect([clock, red], 0.35)
        assert "clock" in {d.label for d in found}
        assert nothing == []

        with pytest.raises(InferenceError):
            vision.embed_images([np.zeros((0, 0, 3), np.uint8)])
        assert vision.embed_texts(["still running"]).shape == (1, 512)
    finally:
        vision.close()
