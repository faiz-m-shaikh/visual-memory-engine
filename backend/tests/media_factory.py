"""Writes small, real image and video files for tests."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fakes import MARKERS

RED, GREEN, BLUE = (200, 40, 40), (40, 180, 40), (40, 40, 200)


def textured(color: tuple[int, int, int], seed: int, size: tuple[int, int] = (320, 240)):
    """A mostly solid image with coarse random structure, so perceptual hashes differ."""
    width, height = size
    rng = np.random.default_rng(seed)
    shade = cv2.resize(
        rng.uniform(0.55, 1.0, (6, 8)).astype(np.float32), size, interpolation=cv2.INTER_CUBIC
    )
    image = np.ones((height, width, 3), np.float32) * np.array(color, np.float32)
    return np.clip(image * shade[..., None], 0, 255).astype(np.uint8)


def write_image(
    path: Path,
    color: tuple[int, int, int] = RED,
    seed: int = 0,
    marker: str | None = None,
    size: tuple[int, int] = (320, 240),
    **save_options: object,
) -> Path:
    pixels = textured(color, seed, size)
    if marker:
        pixels[60:140, 80:180] = MARKERS[marker]
    Image.fromarray(pixels).save(path, **save_options)
    return path


def write_video(
    path: Path, scenes: list[tuple[int, int, int]], scene_seconds: float = 2.0, fps: int = 10
) -> Path:
    codec = {".mp4": "mp4v", ".avi": "MJPG"}[path.suffix]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (320, 240))
    for index, color in enumerate(scenes):
        frame = cv2.cvtColor(textured(color, seed=index), cv2.COLOR_RGB2BGR)
        for _ in range(int(scene_seconds * fps)):
            writer.write(frame)
    writer.release()
    return path
