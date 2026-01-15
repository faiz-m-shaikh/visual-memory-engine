# Visual Memory Engine

Visual Memory Engine finds and labels every object in a video, tracks it from frame to frame, and recognizes it again when it shows up in a different video. It also works on a live camera, with both models running in the browser.

**[Try it here](https://faiz-m-shaikh.github.io/visual-memory-engine/)** or check out the [How it works](https://faiz-m-shaikh.github.io/visual-memory-engine/#/how) page, which has a demo for each step.

![Objects being detected and tracked in two of the sample videos](docs/screenshots/demo.webp)

## Why I built it

I haven't gotten the chance to take a computer vision class in college, and it's something I've been curious about for a while, so with some free time over winter break, I figured the best way to learn it was to build something with it.

The idea came from having a lot of photos and videos, where finding one specific thing in them is a pain unless I happened to name the file well. So I wanted to see if I could make something that watches a video, keeps track of every object in it, and still knows it's the same object when it shows up in a different video.

I didn't train the two neural networks here, since OWLv2 comes from Google and the CLIP weights come from LAION, and everything I used is linked [at the bottom](#sources). What I worked on is everything around them, from scoring and tracking the detections to matching objects between videos and getting it all to run in a browser.

## What it does

- **Detects objects in videos and photos.** Every object gets outlined and labeled, and it keeps the same color in every video it shows up in.
- **Works live.** Point your camera at something and it tells you what it sees and whether it has seen it before. You can click to take a photo or hold to record.
- **Searches for items.** Search for something like "camera" and it takes you to the exact frame, along with the label confidence, bounding box, and how similar it is to every other time it was seen.
- **Keeps a library** of your videos and all the objects found in them.

I also made sure it never tries to match people between videos, only objects.

I want to be careful with people's data, so on the website, the videos and photos you add are processed in your browser and aren't sent anywhere. They stay saved in that browser until you delete them or use **Reset to samples** in the Library, so it's worth doing that on a shared computer.

Clicking on an object shows where else it was recognized, and how similar it looked.

![A vase that was recognized in two different videos](docs/screenshots/recognized.jpg)

The library keeps everything in one place.

![The library page with the sample videos and photo](docs/screenshots/library.jpg)

## How it works

1. **Detection.** OWLv2 [1, 2] is an open-vocabulary detector, which means it isn't limited to a fixed list of categories. I rank its boxes by combining how likely each one is to be an object with how well it matches a word.
2. **Classification.** Each object is compared to a list of 425 everyday words using both OWLv2 and CLIP [3, 4]. Adding their similarity scores together turned out to be more accurate than using either one alone.
3. **Tracking.** The models run about three times per second, and Lucas-Kanade optical flow [5] with a forward-backward check [6] moves the boxes along in between.
4. **Re-identification.** Every view of an object is turned into a 512-dimensional embedding. If two objects from different videos are similar enough and their labels make sense together, they count as the same object.

The [How it works](https://faiz-m-shaikh.github.io/visual-memory-engine/#/how) page lets you play around with each of these steps.

![The detection and classification demos](docs/screenshots/detection.jpg)

![A grid comparing objects between videos](docs/screenshots/matching.jpg)

## Results

To get actual numbers, I used a set of 40 scenes rendered in Blender, with 30 household objects placed randomly under different lighting. Since the scenes are rendered, the exact position of every object is known and nothing had to be labeled by hand. I tuned on half of the scenes and objects, and these results are from the other half.

| Detection and labeling | Recall | Precision | Label accuracy |
|---|---:|---:|---:|
| **OWLv2 + CLIP at 960 px** (Python app) | **94%** | 92% | 86% |
| OWLv2 + CLIP at 640 px (live camera) | 86% | 86% | 89% |
| OWLv2 + CLIP at 640 px, 8-bit weights (website) | 87% | 86% | 89% |
| YOLOX-S [7], a regular 80-category detector | 24% | 83% | 80% |

| Matching the same object between scenes | Recall | Precision |
|---|---:|---:|
| **OWLv2 embeddings** (what I used) | **85%** | 96% |
| CLIP embeddings | 59% | 100% |

On the sample videos, the tracked boxes have a mean IoU of 0.93 with the real ones across every frame, even though the models only look at about one frame in seven.

The sample videos are just there so you have something to look at right away. I edited their labels by hand to be more specific (like "copper pot" instead of "pot"), fixed a few, and removed some extra detections, so your own videos will look a bit rougher, but the numbers above all use the unedited output. While building it I also tested it on videos from my own phone, and tested the photo search on 1,200 images from COCO (those results are [further down](#photo-search)).

## Running it in the browser

The website runs both models in the browser with WebGPU and ONNX Runtime, with no backend behind it. The hard part was the size, since the original models are about 1.2 GB. I dropped the text encoders, because the word list never changes and those embeddings can be computed ahead of time. Then I stored the weights as 8-bit integers that get converted back to 16-bit floats once while the page loads them.

| Detector on one 640 px frame, Chrome on an M1 | Size | Time |
|---|---:|---:|
| 4-bit quantized operators | 64 MB | 0.84 s |
| 8-bit quantized operators | 100 MB | 2.9 s |
| 16-bit floats | 180 MB | 0.46 s |
| **8-bit weights, 16-bit math** (what I used) | **91 MB** | **0.46 s** |

The sample videos come with their results already computed, so the models (179 MB for both) are only loaded for new videos or the live camera, and are cached after that. For the live camera, the models run in a web worker on the latest frame while a small motion estimate keeps the boxes moving in between.

So far I've tested it in Chrome on a Mac, and it also works without a GPU, just a lot slower.

## Where this could go

The thing I keep thinking about is AR glasses. The live camera already does the basic loop they'd need: take in a video feed, keep track of what's in view, and know which things it has seen before. With glasses you wouldn't have to film anything on purpose, because the feed is just whatever you're looking at. You could ask where you left your keys and get pointed to the spot where you last saw them.

There's a lot to figure out before that could work, like getting the models small enough to run on something you wear all day and saving where things are in a room instead of in a video frame. It's something I'd like to explore more.

## Running it yourself

You'll need Python 3.11 or newer, Node 20.19+ or 22.12+, and about 4 GB of free space. A GPU helps but isn't required.

```bash
git clone https://github.com/faiz-m-shaikh/visual-memory-engine
cd visual-memory-engine
./scripts/start.sh
```

Then open <http://127.0.0.1:8765>. The script installs everything it needs, builds the interface, and starts the app. It works on macOS and Linux, though I've only run it on an M1 MacBook.

If you only want the website version, you don't need Python:

```bash
cd frontend
npm ci
npm run dev:web
```

To publish your own copy, push to `main` and choose **GitHub Actions** under **Settings > Pages**. The workflow in `.github/workflows/website.yml` does the rest.

### Models

The Python app downloads its models the first time you open it, and works offline after that.

| Model | Role | Size | License |
|---|---|---:|---|
| OpenCLIP ViT-B/32 (default) | Embeddings | 605 MB | MIT |
| OpenCLIP ViT-B/16 | Embeddings | 599 MB | MIT |
| OWLv2 Base (default) | Detection, 425 names | 620 MB | Apache-2.0 |
| YOLOX-Tiny, S, M | Detection, 80 names | 20, 36, 101 MB | Apache-2.0 |

OWLv2 takes about 0.7 s per frame on my M1. If you have a huge photo library and care more about speed, you can switch to YOLOX in the settings.

It supports JPEG, PNG, GIF, WebP, AVIF, BMP, TIFF, HEIC, MP4, MOV, WebM, MKV, and AVI. You can change the data folder, port, and device with `VME_DATA_DIR`, `VME_PORT`, and `VME_DEVICE`, either as environment variables or in `backend/.env`.

## The Python version

The website covers the main features. The Python app adds text and image search over a whole photo library, folder imports, collections, and duplicate detection.

```mermaid
flowchart LR
    UI[React interface] -->|localhost| API[FastAPI]
    API --> Import[Importer]
    API --> Search[Search service]
    Import --> DB[(SQLite)]
    DB --> Worker[Indexing worker]
    Worker <-->|pipe| Models[Inference process<br/>OpenCLIP + OWLv2]
    Search <-->|pipe| Models
    Worker --> DB
    Worker --> Index[(FAISS indexes)]
    Search --> Index
    Search --> DB
```

The models run in their own process, partly because PyTorch and FAISS don't get along in the same process on macOS, and partly so that processing videos never slows down the rest of the app. SQLite holds all of the data, including the embeddings, and the FAISS indexes can always be rebuilt from it.

Searching works by combining a few signals. Say you search for "a red backpack". The query is compared to the embedding of each whole photo, to the embeddings of the objects in it, and to the detected labels, and then those are added up:

```
score = 0.4 · whole photo + 0.4 · best matching object + 0.2 · detected label
```

Comparing against individual objects makes a big difference, because a backpack in the corner barely changes the embedding of the whole photo.

These are the main data structures and algorithms behind it:

| Used for | Approach | Why |
|---|---|---|
| Nearest neighbors | Exact scan, then HNSW above 100,000 vectors | Exact search takes a few milliseconds up to that size |
| Filtered search | Scan the matching vectors when under 10% pass | HNSW loses recall under selective filters |
| Deletion | Position-to-id maps, tombstones, and periodic rebuilds | FAISS cannot remove vectors from an HNSW graph |
| Object lookup | Inverted index on `(label, confidence, media)` | Answers object filters from the index alone |
| Top results | Bounded heap | O(n log k), without sorting every candidate |
| Near-duplicates | 64-bit perceptual hashes in bands, then union-find | Two hashes within *d* bits must share one of *d + 1* bands |
| Repeated searches | LRU cache with versioned invalidation | Results computed before a change are never cached after it |

### Photo search

I tested the search on 1,200 photos and 500 captions from COCO. This was with YOLOX-S as the detector, and all of the results are in [docs/benchmarks](docs/benchmarks/README.md).

| Ranking | Caption recall@1 | Caption recall@10 | Object precision@10 |
|---|---:|---:|---:|
| Whole picture only | 0.584 | 0.914 | 0.732 |
| With object crops | 0.602 | 0.918 | 0.843 |
| With crops and detections (default) | 0.594 | 0.930 | 0.936 |

One thing I learned here is that you can get pretty far without an approximate index. Exact search only took 1.3 ms for 20,000 vectors, so I don't switch to HNSW until 100,000.

```bash
cd backend
.venv/bin/vme download-models
.venv/bin/python benchmarks/fetch_coco.py        # about 450 MB
.venv/bin/python benchmarks/bench_pipeline.py    # throughput, search time, memory
.venv/bin/python benchmarks/evaluate_ranking.py  # retrieval quality
.venv/bin/python benchmarks/bench_index.py --library
.venv/bin/python benchmarks/bench_duplicates.py
.venv/bin/python benchmarks/report.py            # writes benchmarks/reports/README.md
```

## Development

To rerun the object benchmark you'll need Blender 4.5 and ffmpeg:

```bash
python3 scripts/samples/fetch_assets.py assets                    # CC0 models, about 300 MB
blender -b -P scripts/samples/film.py -- assets rendered benchmark desk-1 desk-2 living-room \
  hallway workshop                                        # about 1.5 hours on an M1
scripts/samples/develop.sh rendered
backend/.venv/bin/python scripts/samples/evaluate.py rendered
```

Tests and checks:

```bash
cd backend
.venv/bin/pytest -n 4         # deterministic stand-ins for the models
.venv/bin/pytest -m models    # the real weights
.venv/bin/ruff check . && .venv/bin/mypy

cd ../frontend
npm test && npm run lint
npm run build        # for the Python server
npm run build:web    # the website, in dist-web
```

```
backend/src/vme/
  media/      file formats, hashing, video sampling, import
  vision/     model catalog, downloads, OpenCLIP, OWLv2, YOLOX, inference process
  indexing/   vector index, consistency, background worker
  search/     query parsing, filters, ranking, duplicates, cache
  library/    memory, browsing, objects, collections, activity
  live.py     the live camera
  api/        routes and typed contracts
frontend/src/
  features/   one folder per screen
  api/        the calls every screen uses
  web/        the same calls, answered in the browser
scripts/
  samples/    the sample scenes and the evaluation
```

**Stack:** Python, FastAPI, SQLAlchemy, SQLite, FAISS, PyTorch, OpenCLIP, ONNX Runtime, and OpenCV; React, TypeScript, Vite, Tailwind CSS, and TanStack Query.

## Limitations

- Labels come from a fixed list of 425 words, so similar things can get mixed up.
- Two objects that look identical, like two of the same mug, can't be told apart between videos.
- Fast camera movement blurs small objects, so slower videos work better.
- The website looks at up to 90 frames per video, so the Python version is better for long ones.

## Sources

1. M. Minderer, A. Gritsenko, N. Houlsby. [Scaling Open-Vocabulary Object Detection](https://arxiv.org/abs/2306.09683). NeurIPS 2023.
2. M. Minderer et al. [Simple Open-Vocabulary Object Detection with Vision Transformers](https://arxiv.org/abs/2205.06230). ECCV 2022.
3. A. Radford et al. [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020). ICML 2021.
4. M. Cherti et al. [Reproducible Scaling Laws for Contrastive Language-Image Learning](https://arxiv.org/abs/2212.07143). CVPR 2023.
5. B. D. Lucas, T. Kanade. [An Iterative Image Registration Technique with an Application to Stereo Vision](https://www.ijcai.org/Proceedings/81-2/Papers/017.pdf). IJCAI 1981.
6. Z. Kalal, K. Mikolajczyk, J. Matas. [Forward-Backward Error: Automatic Detection of Tracking Failures](https://doi.org/10.1109/ICPR.2010.675). ICPR 2010.
7. Z. Ge et al. [YOLOX: Exceeding YOLO Series in 2021](https://arxiv.org/abs/2107.08430). 2021.

OWLv2 is released under Apache 2.0 and the CLIP weights under MIT. The sample videos are 3D scenes rendered in [Blender](https://www.blender.org) using free models from [Poly Haven](https://polyhaven.com), which are public domain (CC0). [THIRD_PARTY.md](THIRD_PARTY.md) has the full list of what's included and the licenses.
