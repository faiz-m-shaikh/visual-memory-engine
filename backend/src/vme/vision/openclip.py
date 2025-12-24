"""OpenCLIP embedder. Imports torch, so it is only loaded in the inference process."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

from vme.vision.types import RgbArray, Vectors


def pick_device(preference: str) -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class OpenClipEmbedder:
    def __init__(self, architecture: str, weights: Path, device: str) -> None:
        self.device = pick_device(device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            architecture, pretrained=str(weights)
        )
        # Half precision is faster on GPUs and leaves the embeddings unchanged for
        # retrieval (cosine to full precision above 0.9999). CPUs gain nothing from it.
        self._dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        self._model = model.eval().to(self.device, self._dtype)
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(architecture)
        # Resizing is a large share of the time and Pillow releases the GIL for it.
        self._pool = ThreadPoolExecutor(max_workers=4)

    @torch.inference_mode()
    def embed_images(self, images: Sequence[RgbArray]) -> Vectors:
        batch = torch.stack(list(self._pool.map(self._prepare, images)))
        return _unit_rows(self._model.encode_image(batch.to(self.device, self._dtype)))

    @torch.inference_mode()
    def embed_texts(self, texts: Sequence[str]) -> Vectors:
        tokens = self._tokenizer(list(texts)).to(self.device)
        return _unit_rows(self._model.encode_text(tokens))

    def _prepare(self, image: RgbArray) -> torch.Tensor:
        return self._preprocess(Image.fromarray(image))


def _unit_rows(features: torch.Tensor) -> Vectors:
    vectors = torch.nn.functional.normalize(features.float(), dim=-1)
    return vectors.cpu().numpy().astype(np.float32)
