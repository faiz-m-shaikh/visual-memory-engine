# What this project uses

Everything below can be used, changed, and shared under its license.

| | Author | License |
|---|---|---|
| [OWLv2 Base](https://huggingface.co/google/owlv2-base-patch16-ensemble), detector weights | Google | Apache-2.0 |
| [CLIP ViT-B/32 LAION-2B](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K), embedding weights | LAION | MIT |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), optional detector weights (downloaded, not included) | Megvii | Apache-2.0 |
| [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) | Microsoft | MIT |
| [Hanken Grotesk](https://github.com/marcologous/hanken-grotesk), typeface | Alfredo Marco Pradil | SIL OFL 1.1 |
| [Lucide](https://lucide.dev), icons | Lucide contributors | ISC |
| 3D models, light and surfaces in the sample videos | [Poly Haven](https://polyhaven.com) contributors | CC0 |

The full license texts are in [frontend/public/licenses.txt](frontend/public/licenses.txt),
which is published with the website.

`frontend/web-models` holds converted copies of the first two: the image half only, stored
as 8-bit integers, with the embeddings of the word list built in. `scripts/export_web_models.py`
makes them.

The sample videos are 3D scenes rendered in
[Blender](https://www.blender.org) from Poly Haven's CC0 models; see `scripts/samples`.
