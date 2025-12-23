"""Supported models. Weights are pinned by URL and SHA-256."""

import hashlib
from dataclasses import dataclass

from vme.db.models import ModelRole
from vme.errors import NotFoundError
from vme.vision.coco import COCO_LABELS
from vme.vision.types import ModelIdentity
from vme.vision.vocabulary import ITEM_LABELS

_YOLOX = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0"
_LAION = "https://huggingface.co/laion"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    key: str
    role: ModelRole
    name: str
    description: str
    license: str
    url: str
    filename: str
    size_bytes: int
    sha256: str
    # Bump when preprocessing changes in a way that makes old output incomparable.
    preprocessing: str
    architecture: str = ""
    input_size: int = 0
    dimension: int | None = None

    @property
    def identity(self) -> ModelIdentity:
        material = f"{self.sha256}:{self.architecture}:{self.input_size}:{self.preprocessing}"
        fingerprint = hashlib.sha256(material.encode()).hexdigest()
        return ModelIdentity(self.key, fingerprint, self.dimension)


_SPECS = (
    ModelSpec(
        key="clip-vit-b-32",
        role=ModelRole.EMBEDDER,
        name="OpenCLIP ViT-B/32",
        description="Fast general-purpose embeddings. Recommended for CPU-only machines.",
        license="MIT",
        url=f"{_LAION}/CLIP-ViT-B-32-laion2B-s34B-b79K/resolve/"
        "1a25a446712ba5ee05982a381eed697ef9b435cf/open_clip_model.safetensors",
        filename="clip-vit-b-32-laion2b.safetensors",
        size_bytes=605_143_316,
        sha256="ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6",
        preprocessing="clip-center-crop-v1",
        architecture="ViT-B-32",
        input_size=224,
        dimension=512,
    ),
    ModelSpec(
        key="clip-vit-b-16",
        role=ModelRole.EMBEDDER,
        name="OpenCLIP ViT-B/16",
        description="Finer image patches: better on small details, several times more compute.",
        license="MIT",
        url=f"{_LAION}/CLIP-ViT-B-16-laion2B-s34B-b88K/resolve/"
        "7288da5a0d6f0b51c4a2b27c624837a9236d0112/open_clip_model.safetensors",
        filename="clip-vit-b-16-laion2b.safetensors",
        size_bytes=598_516_980,
        sha256="3f25d29d3cc74e1d25d47e0593b4dd0864ced1e9b4d8e486a247ca4502f227f1",
        preprocessing="clip-center-crop-v1",
        architecture="ViT-B-16",
        input_size=224,
        dimension=512,
    ),
    ModelSpec(
        key="owlv2-base",
        role=ModelRole.DETECTOR,
        name="OWLv2 Base",
        description=f"Finds objects of any kind and names them from {len(ITEM_LABELS)} everyday "
        "words. Much more thorough, about 0.7 s per frame on an M1.",
        license="Apache-2.0",
        url="https://huggingface.co/google/owlv2-base-patch16-ensemble/resolve/"
        "cfd3195ba4ea9592eec887ded089f4c08eff231d/model.safetensors",
        filename="owlv2-base-p16-ensemble.safetensors",
        size_bytes=619_918_824,
        sha256="e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7",
        preprocessing="pad-gray-v1",
        architecture="owlv2",
        input_size=960,
    ),
    ModelSpec(
        key="yolox-tiny",
        role=ModelRole.DETECTOR,
        name="YOLOX-Tiny",
        description="Smallest and fastest; misses more small objects.",
        license="Apache-2.0",
        url=f"{_YOLOX}/yolox_tiny.onnx",
        filename="yolox-tiny.onnx",
        size_bytes=20_219_662,
        sha256="427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
        preprocessing="letterbox-bgr-v1",
        input_size=416,
    ),
    ModelSpec(
        key="yolox-s",
        role=ModelRole.DETECTOR,
        name="YOLOX-S",
        description="Fast, but only knows 80 categories.",
        license="Apache-2.0",
        url=f"{_YOLOX}/yolox_s.onnx",
        filename="yolox-s.onnx",
        size_bytes=35_858_002,
        sha256="c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        preprocessing="letterbox-bgr-v1",
        input_size=640,
    ),
    ModelSpec(
        key="yolox-m",
        role=ModelRole.DETECTOR,
        name="YOLOX-M",
        description="More accurate; best with GPU or Core ML acceleration.",
        license="Apache-2.0",
        url=f"{_YOLOX}/yolox_m.onnx",
        filename="yolox-m.onnx",
        size_bytes=101_259_744,
        sha256="21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f",
        preprocessing="letterbox-bgr-v1",
        input_size=640,
    ),
)

CATALOG = {spec.key: spec for spec in _SPECS}


def detector_labels(key: str) -> tuple[str, ...]:
    """Every name the detector can produce."""
    spec = CATALOG.get(key)
    return ITEM_LABELS if spec and spec.architecture == "owlv2" else COCO_LABELS


def get_spec(key: str, role: ModelRole) -> ModelSpec:
    spec = CATALOG.get(key)
    if spec is None or spec.role is not role:
        raise NotFoundError(f"Unknown {role.value} model '{key}'")
    return spec
