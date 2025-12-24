"""YOLOX object detection through ONNX Runtime."""

import logging
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import onnxruntime as ort

from vme.vision.coco import COCO_LABELS
from vme.vision.types import DetectedObject, RgbArray

logger = logging.getLogger(__name__)

_STRIDES = (8, 16, 32)
_PAD_VALUE = 114
_NMS_IOU = 0.45
_ACCELERATORS = ("CUDAExecutionProvider", "CoreMLExecutionProvider")


class YoloxDetector:
    def __init__(self, weights: Path, input_size: int, device: str) -> None:
        self._size = input_size
        self._session = _create_session(weights, device)
        self._input = self._session.get_inputs()[0].name
        self._grid, self._stride = _anchor_points(input_size)

    @property
    def provider(self) -> str:
        return self._session.get_providers()[0]

    def detect(
        self, images: Sequence[RgbArray], min_confidence: float, fast: bool = False
    ) -> list[list[DetectedObject]]:
        # The published models are exported with a fixed batch size of one.
        return [self._detect_one(image, min_confidence) for image in images]

    def _detect_one(self, image: RgbArray, min_confidence: float) -> list[DetectedObject]:
        tensor, scale = letterbox(image, self._size)
        (output,) = self._session.run(None, {self._input: tensor[None]})
        boxes, scores, classes = self._decode(output[0], min_confidence)
        if not len(boxes):
            return []
        keep = _suppress(boxes, scores, classes, _NMS_IOU)
        height, width = image.shape[:2]
        limits = np.array([width, height, width, height], dtype=np.float32)
        found = []
        for index in keep:
            x1, y1, x2, y2 = np.clip(boxes[index] / scale / limits, 0.0, 1.0).tolist()
            if x2 - x1 > 1e-4 and y2 - y1 > 1e-4:
                label = COCO_LABELS[int(classes[index])]
                found.append(DetectedObject(label, float(scores[index]), x1, y1, x2, y2))
        return found

    def _decode(
        self, raw: npt.NDArray[np.float32], min_confidence: float
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Turn grid-relative predictions into pixel corners, dropping weak ones first."""
        class_scores = raw[:, 5:] * raw[:, 4:5]
        classes = class_scores.argmax(axis=1)
        scores = class_scores[np.arange(len(raw)), classes]
        strong = scores >= min_confidence
        raw, stride = raw[strong], self._stride[strong]
        centers = (raw[:, :2] + self._grid[strong]) * stride
        half = np.exp(raw[:, 2:4]) * stride / 2
        corners = np.concatenate([centers - half, centers + half], axis=1)
        return corners.astype(np.float32), np.minimum(scores[strong], 1.0), classes[strong]


def _suppress(
    boxes: npt.NDArray[np.float32],
    scores: npt.NDArray[np.float32],
    classes: npt.NDArray[np.int64],
    threshold: float,
) -> list[int]:
    """Greedy non-maximum suppression within each class."""
    keep: list[int] = []
    for index in scores.argsort()[::-1]:
        overlaps = (
            classes[index] == classes[other] and _overlap(boxes[index], boxes[other]) > threshold
            for other in keep
        )
        if not any(overlaps):
            keep.append(int(index))
    return keep


def _overlap(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    shared = max(width, 0.0) * max(height, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return float(shared / union) if union > 0 else 0.0


def letterbox(image: RgbArray, size: int) -> tuple[npt.NDArray[np.float32], float]:
    """Fit into a square anchored top-left, as BGR CHW with raw 0-255 values."""
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    resized = cv2.resize(
        image,
        (max(round(width * scale), 1), max(round(height * scale), 1)),
        interpolation=cv2.INTER_LINEAR,
    )
    canvas = np.full((size, size, 3), _PAD_VALUE, dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    chw = canvas[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(chw, dtype=np.float32), scale


def _anchor_points(size: int) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    grids, strides = [], []
    for stride in _STRIDES:
        cells = size // stride
        ys, xs = np.meshgrid(np.arange(cells), np.arange(cells), indexing="ij")
        grids.append(np.stack([xs.ravel(), ys.ravel()], axis=1))
        strides.append(np.full((cells * cells, 1), stride))
    return (
        np.concatenate(grids).astype(np.float32),
        np.concatenate(strides).astype(np.float32),
    )


def _create_session(weights: Path, device: str) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    available = ort.get_available_providers()
    if device != "cpu":
        for provider in _ACCELERATORS:
            if provider not in available:
                continue
            try:
                return ort.InferenceSession(
                    str(weights), options, providers=[provider, "CPUExecutionProvider"]
                )
            except Exception as error:
                logger.warning(
                    "Accelerator unavailable, trying the next option",
                    extra={"provider": provider, "error": str(error)},
                )
    return ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
