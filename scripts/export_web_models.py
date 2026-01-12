"""Export both models for the browser, at 90 MB each instead of 600.

The server and the website use the same weights. Here they are stored as 8-bit integers
with one scale per output, and the graph begins by turning them back into half-precision
floats. ONNX Runtime does that once, while loading, so the GPU only ever sees an ordinary
model. That beat the usual quantized operators on every count: in Chrome on an M1 the
detector takes 0.46 s instead of 0.85 to 2.9 s, and it found all 25 objects in my test
pictures instead of 22.

The text halves are left out: names are a fixed list, so their embeddings are computed
once, now, and stored inside the models.

    backend/.venv/bin/pip install onnx onnxscript
    backend/.venv/bin/python scripts/export_web_models.py
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.transformers.float16 import convert_float_to_float16
from torch import Tensor, nn
from torch.nn import functional as F

from vme.config import Settings
from vme.vision.catalog import CATALOG
from vme.vision.openclip import OpenClipEmbedder
from vme.vision.owlv2 import Owlv2Detector
from vme.vision.vocabulary import DEPICTIONS, VOCABULARY

OUTPUT = Path(__file__).parents[1] / "frontend" / "web-models"
SIDE = 640
CANDIDATES = 60
# Smaller tensors are not worth the extra nodes.
LEAST_VALUES = 100_000


class DetectorForWeb(nn.Module):
    """Pixels in, the most promising objects out, already compared with every name."""

    def __init__(self, detector: Owlv2Detector) -> None:
        super().__init__()
        self.model = detector._images
        # Resampled once here, so the full-size position table is not shipped as well.
        self.model._layout(SIDE // 16)
        self.register_buffer("names", detector._names.float())

    def forward(self, pixels: Tensor) -> tuple[Tensor, ...]:
        boxes, objectness, embedded, shift, scale = (part[0] for part in self.model(pixels))
        top = objectness.topk(CANDIDATES).indices
        cosine = embedded[top] @ self.names.T
        named = torch.sigmoid((cosine + shift[top]) * scale[top]).amax(dim=-1)
        return boxes[top], objectness[top], named, cosine, embedded[top]


class EmbedderForWeb(nn.Module):
    def __init__(self, embedder: OpenClipEmbedder, names: np.ndarray) -> None:
        super().__init__()
        self.model = embedder._model
        self.register_buffer("names", torch.from_numpy(names))

    def forward(self, pixels: Tensor) -> Tensor:
        return F.normalize(self.model.encode_image(pixels), dim=-1) @ self.names.T


def export(
    module: nn.Module, example: Tensor, name: str, outputs: list[str], *, batched: bool
) -> None:
    target = OUTPUT / f"{name}.onnx"
    with tempfile.TemporaryDirectory(dir=OUTPUT) as folder:
        full = Path(folder) / "full.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                module.eval(),
                (example,),
                str(full),
                input_names=["pixels"],
                output_names=outputs,
                opset_version=18,
                dynamic_shapes={"pixels": {0: torch.export.Dim("batch")}} if batched else None,
                dynamo=True,
                external_data=False,
            )
        # Folding constants first turns weights that are split or transposed while running
        # into ordinary ones.
        folded = Path(folder) / "folded.onnx"
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(folded)
        ort.InferenceSession(str(full), options, providers=["CPUExecutionProvider"])
        full.unlink()
        model = convert_float_to_float16(
            onnx.load(str(folded)), keep_io_types=True, op_block_list=["TopK", "Resize"]
        )
    onnx.save(store_as_integers(model), str(target))
    print(f"{target.name}: {target.stat().st_size} bytes")


def store_as_integers(model: onnx.ModelProto) -> onnx.ModelProto:
    """Replace large weights by integers, a scale, and the nodes that multiply them."""
    stored, unpacking = [], []
    for tensor in model.graph.initializer:
        values = numpy_helper.to_array(tensor)
        if values.dtype != np.float16 or values.size < LEAST_VALUES or values.ndim < 2:
            stored.append(tensor)
            continue
        values = values.astype(np.float32)
        # One scale per output: columns of a matrix, filters of a convolution.
        axes = 0 if values.ndim == 2 else tuple(range(1, values.ndim))
        scale = np.maximum(np.abs(values).max(axes, keepdims=True) / 127, 1e-12)
        integers = np.round(values / scale).astype(np.int8)
        name = tensor.name
        stored.append(numpy_helper.from_array(integers, f"{name}_int8"))
        stored.append(numpy_helper.from_array(scale.astype(np.float32), f"{name}_scale"))
        unpacking += [
            helper.make_node("Cast", [f"{name}_int8"], [f"{name}_float"], to=TensorProto.FLOAT),
            helper.make_node("Mul", [f"{name}_float", f"{name}_scale"], [f"{name}_full"]),
            helper.make_node("Cast", [f"{name}_full"], [name], to=TensorProto.FLOAT16),
        ]
    nodes = list(model.graph.node)
    del model.graph.initializer[:], model.graph.node[:]
    model.graph.initializer.extend(stored)
    model.graph.node.extend(unpacking + nodes)
    return model


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    models = Settings().paths.models
    spec = CATALOG["owlv2-base"]
    detector = Owlv2Detector(models / spec.filename, spec.input_size, "cpu")
    export(
        DetectorForWeb(detector),
        torch.zeros(1, 3, SIDE, SIDE),
        "detector",
        ["boxes", "objectness", "named", "cosine", "embedded"],
        batched=False,
    )
    del detector

    embedder = OpenClipEmbedder("ViT-B-32", models / CATALOG["clip-vit-b-32"].filename, "cpu")
    names = embedder.embed_texts([entry.prompt for entry in VOCABULARY])
    export(
        EmbedderForWeb(embedder, names),
        torch.zeros(2, 3, 224, 224),
        "embedder",
        ["cosine"],
        batched=True,
    )
    vocabulary = {
        "labels": [entry.label for entry in VOCABULARY],
        "categories": [entry.category for entry in VOCABULARY],
        "depictions": sorted(DEPICTIONS),
    }
    (OUTPUT.parent / "src" / "web" / "vocabulary.json").write_text(json.dumps(vocabulary))


if __name__ == "__main__":
    main()
