"""Runs the vision models over a batch of frames. No persistence happens here."""

import time
from dataclasses import dataclass, field

from vme.config import DetectionPreferences
from vme.media.images import RgbArray
from vme.vision.naming import Namer
from vme.vision.regions import crop_region, select_regions
from vme.vision.types import DetectedObject, Vectors, VisionBackend

_DETECT_CHUNK = 4
_REGION_BATCH = 32


@dataclass(frozen=True, slots=True)
class FrameTask:
    frame_id: int
    media_id: int
    image: RgbArray


@dataclass(slots=True)
class FrameAnalysis:
    task: FrameTask
    embedding: Vectors
    detections: list[DetectedObject]
    # Region vectors keyed by index into `detections`.
    regions: dict[int, Vectors] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BatchAnalysis:
    frames: list[FrameAnalysis]
    # Mean milliseconds per frame for each step.
    timings_ms: dict[str, float]


def analyze_frames(
    vision: VisionBackend,
    namer: Namer,
    tasks: list[FrameTask],
    settings: DetectionPreferences,
) -> BatchAnalysis:
    images = [task.image for task in tasks]

    started = time.perf_counter()
    embeddings = vision.embed_images(images)
    embedded = time.perf_counter()

    detections: list[list[DetectedObject]] = []
    # Small chunks give an interactive search a chance to run in between.
    for start in range(0, len(images), _DETECT_CHUNK):
        chunk = images[start : start + _DETECT_CHUNK]
        detections += vision.detect(chunk, settings.min_confidence)
    detected = time.perf_counter()

    frames = [
        FrameAnalysis(task, embedding, found)
        for task, embedding, found in zip(tasks, embeddings, detections, strict=True)
    ]
    if settings.embed_regions:
        _embed_regions(vision, frames, settings.max_regions_per_frame)
    for frame in frames:
        frame.detections, frame.regions = namer.refine(frame.detections, frame.regions)
    finished = time.perf_counter()

    elapsed = {
        "embed": embedded - started,
        "detect": detected - embedded,
        "regions": finished - detected,
    }
    return BatchAnalysis(
        frames, {step: seconds * 1000 / len(tasks) for step, seconds in elapsed.items()}
    )


def _embed_regions(vision: VisionBackend, frames: list[FrameAnalysis], limit: int) -> None:
    targets = []
    for frame in frames:
        height, width = frame.task.image.shape[:2]
        targets += [
            (frame, index) for index in select_regions(frame.detections, width, height, limit)
        ]
    for start in range(0, len(targets), _REGION_BATCH):
        chunk = targets[start : start + _REGION_BATCH]
        crops = [crop_region(frame.task.image, frame.detections[i]) for frame, i in chunk]
        for (frame, index), vector in zip(chunk, vision.embed_images(crops), strict=True):
            frame.regions[index] = vector
