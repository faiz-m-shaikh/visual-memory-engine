"""OWLv2 open-vocabulary detection. Imports torch, so it only loads in the inference process.

The model finds objects without being told what to look for: an objectness score says
how much each patch looks like the center of a thing. Naming is a separate step that
compares an embedding of the object with embeddings of words, so the list of names is
ordinary data (see `vocabulary`) and growing it costs next to nothing per image.

Only inference is implemented, from the published weights. The layout follows CLIP
ViT-B/16 with small box, objectness and class heads on the patch tokens.
"""

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import open_clip
import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from vme.vision.openclip import pick_device
from vme.vision.regions import iou
from vme.vision.types import DetectedObject, RgbArray, Vectors
from vme.vision.vocabulary import VOCABULARY

_PATCH = 16
_TEXT_LENGTH = 16
_MEAN = (0.48145466, 0.4578275, 0.40821073)
_STD = (0.26862954, 0.26130258, 0.27577711)
# The weights were trained with a mid-gray border around non-square images.
_PAD = 0.5
_MAX_CANDIDATES = 200
_TEXT_BATCH = 64
_NMS_IOU = 0.5
# Raw scores run low even for obvious objects (0.6 is about the highest). This spreads
# them out so that one confidence threshold means much the same for every detector.
_CONFIDENCE_EXPONENT = 0.65
# Three times faster than full size, and still finds nearly everything within reach.
_FAST_SIDE = 640
_TRAINED_GRID = 60
_SIZE_EXPONENT = 0.3


class _Attention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x: Tensor, causal: bool) -> Tensor:
        batch, length, width = x.shape
        q, k, v = (
            proj(x).view(batch, length, self.heads, -1).transpose(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.out_proj(mixed.transpose(1, 2).reshape(batch, length, width))


class _Layer(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.self_attn = _Attention(width, heads)
        self.layer_norm1 = nn.LayerNorm(width)
        self.layer_norm2 = nn.LayerNorm(width)
        self.mlp = nn.ModuleDict(
            {"fc1": nn.Linear(width, width * 4), "fc2": nn.Linear(width * 4, width)}
        )

    def forward(self, x: Tensor, causal: bool = False) -> Tensor:
        x = x + self.self_attn(self.layer_norm1(x), causal)
        hidden = self.mlp["fc1"](self.layer_norm2(x))
        # CLIP's "quick" GELU approximation; the exact one shifts the outputs.
        return x + self.mlp["fc2"](hidden * torch.sigmoid(1.702 * hidden))


class _TextModel(nn.Module):
    def __init__(self, width: int = 512, heads: int = 8, layers: int = 12) -> None:
        super().__init__()
        self.tokens = nn.Embedding(49408, width)
        self.positions = nn.Embedding(_TEXT_LENGTH, width)
        self.layers = nn.ModuleList(_Layer(width, heads) for _ in range(layers))
        self.final_layer_norm = nn.LayerNorm(width)
        self.projection = nn.Linear(width, 512, bias=False)

    def forward(self, tokens: Tensor) -> Tensor:
        x = self.tokens(tokens) + self.positions.weight[: tokens.shape[1]]
        for layer in self.layers:
            x = layer(x, causal=True)
        x = self.final_layer_norm(x)
        # The end-of-text token has the highest id and sees the whole phrase.
        summary = x[torch.arange(len(x), device=x.device), tokens.argmax(dim=-1)]
        return F.normalize(self.projection(summary), dim=-1)


class _ImageModel(nn.Module):
    def __init__(self, side: int, width: int = 768, heads: int = 12, layers: int = 12) -> None:
        super().__init__()
        self.grid = side // _PATCH
        self.class_embedding = nn.Parameter(torch.empty(width))
        self.patch_embedding = nn.Conv2d(3, width, _PATCH, _PATCH, bias=False)
        self.position_embedding = nn.Embedding(self.grid**2 + 1, width)
        self.pre_layernorm = nn.LayerNorm(width)
        self.layers = nn.ModuleList(_Layer(width, heads) for _ in range(layers))
        self.post_layernorm = nn.LayerNorm(width)
        self.layer_norm = nn.LayerNorm(width)
        self.box_head = _head(width, 4)
        self.objectness_head = _head(width, 1)
        self.class_head = nn.ModuleDict(
            {
                "dense0": nn.Linear(width, 512),
                "logit_shift": nn.Linear(width, 1),
                "logit_scale": nn.Linear(width, 1),
            }
        )
        self._layouts: dict[int, tuple[Tensor, Tensor]] = {}

    def forward(self, pixels: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Boxes (cx, cy, w, h), objectness, and what is needed to score names."""
        patches = self.patch_embedding(pixels).flatten(2).transpose(1, 2)
        summary = self.class_embedding.expand(len(pixels), 1, -1)
        grid = pixels.shape[-1] // _PATCH
        positions, box_bias = self._layout(grid)
        x = torch.cat([summary, patches], dim=1) + positions
        x = self.pre_layernorm(x)
        for layer in self.layers:
            x = layer(x)
        x = self.post_layernorm(x)
        features = self.layer_norm(x[:, 1:] * x[:, :1])
        boxes = torch.sigmoid(_run_head(self.box_head, features).float() + box_bias)
        objectness = torch.sigmoid(_run_head(self.objectness_head, features).float())[..., 0]
        embedded = F.normalize(self.class_head["dense0"](features).float(), dim=-1)
        shift = self.class_head["logit_shift"](features).float()
        scale = F.elu(self.class_head["logit_scale"](features).float()) + 1
        return boxes, objectness, embedded, shift, scale

    def _layout(self, grid: int) -> tuple[Tensor, Tensor]:
        """Position embeddings and box offsets, resampled when the input is not full size."""
        if grid not in self._layouts:
            learned = self.position_embedding.weight
            positions = learned
            if grid != self.grid:
                square = learned[1:].float().T.reshape(1, -1, self.grid, self.grid)
                resized = F.interpolate(square, (grid, grid), mode="bicubic", antialias=True)
                patches = resized.reshape(len(square[0]), -1).T.to(learned.dtype)
                positions = torch.cat([learned[:1], patches])
            self._layouts[grid] = positions, _box_bias(grid).to(learned.device)
        return self._layouts[grid]


def _head(width: int, out: int) -> nn.ModuleDict:
    return nn.ModuleDict(
        {
            "dense0": nn.Linear(width, width),
            "dense1": nn.Linear(width, width),
            "dense2": nn.Linear(width, out),
        }
    )


def _run_head(head: nn.ModuleDict, x: Tensor) -> Tensor:
    return head["dense2"](F.gelu(head["dense1"](F.gelu(head["dense0"](x)))))


def _box_bias(grid: int) -> Tensor:
    """Every patch predicts a box relative to its own position and size.

    The model learned these offsets on its full grid, where the published code measures
    from the far corner of a patch. With fewer, larger patches that would shift every box
    by some pixels and make it a quarter too large. So the position is taken from the
    middle of the patch plus the offset seen in training. For the size, objects come out
    right between "as in training" and "as large as the patch": the exponent was fitted
    on ten rendered pictures, and raises the overlap on others from 0.63 to 0.82.
    """
    middle = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid
    steps = middle + 0.5 / _TRAINED_GRID
    xs, ys = torch.meshgrid(steps, steps, indexing="xy")
    centers = torch.stack([xs, ys], dim=-1).reshape(-1, 2).clamp(0.0, 1.0)
    size = (_TRAINED_GRID / grid) ** _SIZE_EXPONENT / _TRAINED_GRID
    return torch.cat([_logit(centers), _logit(torch.full_like(centers, size))], dim=-1)


def _logit(p: Tensor) -> Tensor:
    return torch.log(p + 1e-4) - torch.log1p(-p + 1e-4)


class Owlv2Detector:
    def __init__(self, weights: Path, input_size: int, device: str) -> None:
        self.device = pick_device(device)
        self._size = input_size
        self._dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        image_model, text_model = _load(weights, input_size, self.device, self._dtype)
        self._images = image_model.eval()
        self._names = self._embed_vocabulary(text_model.eval())
        # The text half is only needed once; dropping it frees about 125 MB.
        del text_model

    @property
    def provider(self) -> str:
        return self.device.type

    @torch.inference_mode()
    def detect(
        self, images: Sequence[RgbArray], min_confidence: float, fast: bool = False
    ) -> list[list[DetectedObject]]:
        side = min(_FAST_SIDE, self._size) if fast else self._size
        # One at a time: 3,600 patches attend to each other, so batches only add memory.
        return [self._detect_one(image, min_confidence, side) for image in images]

    def _detect_one(
        self, image: RgbArray, min_confidence: float, side: int
    ) -> list[DetectedObject]:
        pixels, extent = prepare(image, side)
        tensor = torch.from_numpy(pixels)[None].to(self.device, self._dtype)
        boxes, objectness, embedded, shift, scale = (part[0] for part in self._images(tensor))
        top = objectness.topk(min(_MAX_CANDIDATES, len(objectness))).indices
        cosine = embedded[top] @ self._names.T
        named = torch.sigmoid((cosine + shift[top]) * scale[top]).amax(dim=-1)
        return decode(
            boxes[top].cpu().numpy(),
            objectness[top].cpu().numpy(),
            named.cpu().numpy(),
            cosine.cpu().numpy(),
            embedded[top].cpu().numpy(),
            extent,
            min_confidence,
        )

    @torch.inference_mode()
    def _embed_vocabulary(self, model: _TextModel) -> Tensor:
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        tokens = tokenizer([entry.prompt for entry in VOCABULARY], context_length=_TEXT_LENGTH)
        rows = torch.cat(
            [model(tokens[i : i + _TEXT_BATCH]) for i in range(0, len(tokens), _TEXT_BATCH)]
        )
        return rows.to(self.device)


def prepare(image: RgbArray, size: int) -> tuple[npt.NDArray[np.float32], tuple[float, float]]:
    """Pad to a square at the bottom right, resize, normalize.

    Also returns the share of the square's width and height the image covers.
    """
    height, width = image.shape[:2]
    scale = size / max(height, width)
    fitted = (max(round(width * scale), 1), max(round(height * scale), 1))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    canvas = np.full((size, size, 3), _PAD, dtype=np.float32)
    resized = cv2.resize(image, fitted, interpolation=method)
    canvas[: fitted[1], : fitted[0]] = resized.astype(np.float32) / 255
    normalized = (canvas - np.array(_MEAN, np.float32)) / np.array(_STD, np.float32)
    extent = (fitted[0] / size, fitted[1] / size)
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)), extent


def decode(
    boxes: Vectors,
    objectness: Vectors,
    named: Vectors,
    cosine: Vectors,
    embedded: Vectors,
    extent: tuple[float, float],
    min_confidence: float,
) -> list[DetectedObject]:
    """Turn raw predictions into distinct objects, surest first.

    `objectness` alone also likes shirt buttons and light reflections, and the best name
    alone also likes texture. Things that are real *and* have a name score well on both.
    """
    confidence = np.sqrt(objectness * named) ** _CONFIDENCE_EXPONENT
    half = boxes[:, 2:] / 2
    corners = np.concatenate([boxes[:, :2] - half, boxes[:, :2] + half], axis=1)
    corners = np.clip(corners / np.array(extent * 2, np.float32), 0.0, 1.0)
    kept: list[int] = []
    for index in np.argsort(-confidence).tolist():
        if confidence[index] < min_confidence:
            break
        x1, y1, x2, y2 = corners[index]
        if x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
            continue
        if all(iou(corners[index], corners[other]) < _NMS_IOU for other in kept):
            kept.append(index)
    found = []
    for i in kept:
        x1, y1, x2, y2 = corners[i].tolist()
        found.append(
            DetectedObject(
                VOCABULARY[int(np.argmax(cosine[i]))].label,
                min(float(confidence[i]), 1.0),
                x1,
                y1,
                x2,
                y2,
                embedding=embedded[i].astype(np.float32),
                name_scores=cosine[i].astype(np.float32),
            )
        )
    return found


def _load(
    weights: Path, input_size: int, device: torch.device, dtype: torch.dtype
) -> tuple[_ImageModel, _TextModel]:
    # Built without memory behind them, then handed the file's tensors directly.
    with torch.device("meta"):
        image_model, text_model = _ImageModel(input_size), _TextModel()
    image_state: dict[str, Tensor] = {}
    text_state: dict[str, Tensor] = {}
    with safe_open(str(weights), "pt") as file:
        for name in file.keys():  # noqa: SIM118 - not a dict
            if name.startswith("owlv2.vision_model."):
                key = name.removeprefix("owlv2.vision_model.")
                key = key.removeprefix("encoder.").removeprefix("embeddings.")
                image_state[key] = file.get_tensor(name).to(device, dtype)
            elif name.startswith("owlv2.text_model."):
                key = name.removeprefix("owlv2.text_model.").removeprefix("encoder.")
                key = key.replace("embeddings.token_embedding", "tokens")
                key = key.replace("embeddings.position_embedding", "positions")
                text_state[key] = file.get_tensor(name)
            elif name == "owlv2.text_projection.weight":
                text_state["projection.weight"] = file.get_tensor(name)
            elif not name.startswith("owlv2."):
                image_state[name] = file.get_tensor(name).to(device, dtype)
    image_model.load_state_dict(image_state, assign=True)
    text_model.load_state_dict(text_state, assign=True)
    return image_model, text_model
