"""Measure every stage of the pipeline against the exact ground truth of rendered scenes.

    backend/.venv/bin/python scripts/samples/evaluate.py <rendered folder>

Writes the numbers to docs/benchmarks/synthetic.json, and the examples that the website
explains itself with to frontend/public/assets/samples/inside.json.

The rendered folder comes from `film.py`: the example videos, and 40 pictures of random
household objects scattered on a table.

Looking at the first results led to changes: the box correction for small inputs, the
word list, and what recognition compares. Those were made on pictures with even numbers and
every other object. The results are for the odd pictures and the remaining objects.
"""

import json
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from rooms import FPS, SIZE

from vme.config import Settings
from vme.indexing.tracking import Sighting, Track, follow_objects
from vme.media.images import sharpness
from vme.media.video import sample_frames
from vme.vision.catalog import CATALOG
from vme.vision.naming import Namer, ranked_names
from vme.vision.openclip import OpenClipEmbedder
from vme.vision.owlv2 import Owlv2Detector, decode, prepare
from vme.vision.regions import crop_region, iou, select_regions
from vme.vision.types import DetectedObject, Vectors
from vme.vision.vocabulary import VOCABULARY
from vme.vision.yolox import YoloxDetector

ROOT = Path(__file__).parents[2]
SAMPLES = ROOT / "frontend" / "public" / "assets" / "samples"
WEB_MODEL = ROOT / "frontend" / "web-models" / "detector.onnx"
MIN_CONFIDENCE = 0.35
MATCH = 0.5
# For examples, enough to say which object a box is about. The camera's true box includes its
# long strap, the detector's often does not.
SAME_OBJECT = 0.3
# Objects showing fewer pixels than this are not held against anyone.
MIN_PIXELS = 400
INTERVAL_MS = 300
FILMS = {
    "desk-1": "Desk",
    "desk-2": "Desk, later",
    "living-room": "Living room",
    "kitchen": "Kitchen",
    "workshop": "Workshop",
}
# Models of several separate things, which have no fixed identity to follow.
SETS = ("binder_notebook", "brass_candleholders", "wine_bottles_01", "spray_paint_bottles")
SAME_LOOK = 0.82

Picture = np.ndarray
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Truth:
    model: str
    names: tuple[str, ...]
    box: Box


@dataclass
class Look:
    """One picture with its ground truth and what the full pipeline saw in it."""

    truths: list[Truth]
    found: list[DetectedObject]
    # CLIP's view of each found object.
    views: dict[int, Vectors]
    detector_scores: list[Vectors]


class Models:
    """The models in this process; there is no index here for them to clash with."""

    def __init__(self) -> None:
        folder = Settings().paths.models
        self.owl = Owlv2Detector(folder / CATALOG["owlv2-base"].filename, 960, "auto")
        self.yolox = YoloxDetector(folder / CATALOG["yolox-s"].filename, 640, "auto")
        self.clip = OpenClipEmbedder("ViT-B-32", folder / CATALOG["clip-vit-b-32"].filename, "auto")
        self.web = ort.InferenceSession(str(WEB_MODEL), providers=["CPUExecutionProvider"])
        self.embedder = CATALOG["clip-vit-b-32"].identity
        self.namer = Namer(self)  # type: ignore[arg-type]
        self.words = np.concatenate(
            [
                self.clip.embed_texts([entry.prompt for entry in VOCABULARY[i : i + 64]])
                for i in range(0, len(VOCABULARY), 64)
            ]
        )

    def embed_texts(self, texts: Sequence[str]) -> Vectors:
        return self.clip.embed_texts(texts)

    def look(self, picture: Picture, detections: list[DetectedObject]) -> Look:
        height, width = picture.shape[:2]
        chosen = select_regions(detections, width, height, 20)
        views: dict[int, Vectors] = {}
        if chosen:
            crops = [crop_region(picture, detections[i]) for i in chosen]
            views = dict(zip(chosen, self.clip.embed_images(crops), strict=True))
        # `refine` returns copies, so remember which scores came from the detector alone.
        before = {found.box: found.name_scores for found in detections}
        found, kept = self.namer.refine(detections, views)
        scores = [before[one.box] for one in found]
        return Look([], found, kept, [s for s in scores if s is not None])

    def detect_web(self, picture: Picture) -> list[DetectedObject]:
        pixels, extent = prepare(picture, 640)
        return decode(*self.web.run(None, {"pixels": pixels[None]}), extent, MIN_CONFIDENCE)


def read_picture(path: Path) -> Picture:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def read_labels(path: Path) -> np.ndarray:
    """The number of the object behind every pixel. OpenCV is often built without EXR."""
    command = ["ffmpeg", "-loglevel", "error", "-i", str(path)]
    command += ["-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    width, height = SIZE
    planes = np.frombuffer(raw, np.float32).reshape(3, height, width)
    return np.rint(planes[0]).astype(int)


def read_truth(folder: Path, frame: int) -> list[Truth]:
    things = json.loads((folder / "things.json").read_text())
    labels = read_labels(folder / f"label-{frame:04}.exr")
    height, width = labels.shape
    truths = []
    masks = [
        (thing, mask)
        for number, thing in things.items()
        for mask in split(labels == int(number), thing["model"])
    ]
    for thing, mask in masks:
        ys, xs = np.nonzero(mask)
        if len(xs) >= MIN_PIXELS:
            box = (
                xs.min() / width,
                ys.min() / height,
                (xs.max() + 1) / width,
                (ys.max() + 1) / height,
            )
            truths.append(Truth(thing["model"], tuple(thing["names"]), box))
    return truths


def split(mask: np.ndarray, model: str) -> list[np.ndarray]:
    """The separate things in a model that comes as a set."""
    if model not in SETS:
        return [mask]
    # Bridge the gaps that something thin in front leaves.
    joined = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    count, pieces = cv2.connectedComponents(joined)
    return [mask & (pieces == piece) for piece in range(1, count)]


def match(truths: Sequence[Truth], boxes: Sequence[Box], least: float = MATCH) -> dict[int, int]:
    """Pairs of (true object, found object), best overlap first."""
    pairs = sorted(
        (
            (iou(truth.box, box), t, f)
            for t, truth in enumerate(truths)
            for f, box in enumerate(boxes)
        ),
        reverse=True,
    )
    matched: dict[int, int] = {}
    for overlap, t, f in pairs:
        if overlap >= least and t not in matched and f not in matched.values():
            matched[t] = f
    return matched


def share(hits: Sequence[bool]) -> float:
    return round(float(np.mean(hits)), 3) if len(hits) else 0.0


# --- detection and naming ---------------------------------------------------------


def measure_detectors(
    models: Models, pictures: list[tuple[Picture, list[Truth]]]
) -> tuple[dict, list[Look]]:
    variants = {
        "OWLv2 + CLIP, 960 px": lambda p: models.owl.detect([p], MIN_CONFIDENCE)[0],
        "OWLv2 + CLIP, 640 px (live)": lambda p: models.owl.detect([p], MIN_CONFIDENCE, True)[0],
        "OWLv2 + CLIP, 640 px, 8-bit (website)": models.detect_web,
        "YOLOX-S": lambda p: models.yolox.detect([p], MIN_CONFIDENCE)[0],
    }
    results: dict = {}
    looks: list[Look] = []
    for name, detect in variants.items():
        found_flags: list[bool] = []
        named_flags: list[bool] = []
        overlaps: list[float] = []
        extra = total = 0
        for picture, truths in pictures:
            look = models.look(picture, detect(picture))
            look.truths = truths
            if not results:
                looks.append(look)
            pairs = match(truths, [one.box for one in look.found])
            found_flags += [t in pairs for t in range(len(truths))]
            named_flags += [look.found[f].label in truths[t].names for t, f in pairs.items()]
            overlaps += [iou(truths[t].box, look.found[f].box) for t, f in pairs.items()]
            extra += len(look.found) - len(pairs)
            total += len(look.found)
        results[name] = {
            "recall": share(found_flags),
            "precision": round(1 - extra / max(total, 1), 3),
            "named": share(named_flags),
            "overlap": round(float(np.mean(overlaps)), 3),
            "objects": len(found_flags),
        }
        print(name, results[name], flush=True)
    return results, looks


def measure_naming(models: Models, looks: list[Look]) -> dict:
    """The same found objects, named by one model, the other, and both."""
    first: dict[str, list[bool]] = {"OWLv2 alone": [], "CLIP alone": [], "Both": []}
    top3: dict[str, list[bool]] = {name: [] for name in first}
    for look in looks:
        for t, f in match(look.truths, [one.box for one in look.found]).items():
            if f not in look.views:
                continue
            detector = look.detector_scores[f]
            clip = models.words @ look.views[f]
            for name, scores in zip(first, (detector, clip, detector + clip), strict=True):
                guesses = [label for label, _ in ranked_names(scores, 3)]
                first[name].append(guesses[0] in look.truths[t].names)
                top3[name].append(any(g in look.truths[t].names for g in guesses))
    return {name: {"first": share(first[name]), "top3": share(top3[name])} for name in first}


# --- recognition ------------------------------------------------------------------


def measure_recognition(looks: list[Look]) -> dict:
    """Is it the same object? Every pair of looks from different pictures."""
    seen = [
        (index, look.truths[t], look.found[f], look.views[f])
        for index, look in enumerate(looks)
        for t, f in match(look.truths, [one.box for one in look.found]).items()
        if f in look.views and look.truths[t].model != "wooden_table_02"
    ]
    models = sorted({truth.model for _, truth, _, _ in seen})
    seen = [one for one in seen if one[1].model in models[1::2]]
    detector = np.stack([found.embedding for _, _, found, _ in seen])
    clip = np.stack([view for *_, view in seen])
    names = [{label for label, _ in ranked_names(found.name_scores, 3)} for _, _, found, _ in seen]
    pairs = [
        (a, b)
        for a in range(len(seen))
        for b in range(a + 1, len(seen))
        if seen[a][0] != seen[b][0]
    ]
    truth = np.array([seen[a][1].model == seen[b][1].model for a, b in pairs])
    named = np.array([bool(names[a] & names[b]) for a, b in pairs])
    signals = {
        "Detector": np.array([float(detector[a] @ detector[b]) for a, b in pairs]),
        "CLIP": np.array([float(clip[a] @ clip[b]) for a, b in pairs]),
    }
    return {
        "objects": len(models[1::2]),
        "pairs": {"same": int(truth.sum()), "different": int((~truth).sum())},
        "signals": {
            name: {
                "auc": auc(scores, truth),
                "same_linked": share(((scores >= SAME_LOOK) & named)[truth]),
                "links_right": round(float(truth[(scores >= SAME_LOOK) & named].mean()), 3),
            }
            for name, scores in signals.items()
        },
        "threshold": SAME_LOOK,
    }


def auc(scores: np.ndarray, truth: np.ndarray) -> float:
    """Chance that a pair of the same thing scores above a pair of different ones."""
    ranks = np.empty(len(scores))
    ranks[np.argsort(scores)] = np.arange(1, len(scores) + 1)
    positives = int(truth.sum())
    wins = ranks[truth].sum() - positives * (positives + 1) / 2
    return round(float(wins / (positives * (len(scores) - positives))), 4)


# --- tracking ---------------------------------------------------------------------


@dataclass
class Film:
    name: str
    truth: list[list[Truth]]
    tracks: list[Track]


def follow(models: Models, folder: Path, name: str) -> Film:
    path = SAMPLES / f"{FILMS[name]}.mp4"
    frames = []
    number = 0
    for sample in sample_frames(path, INTERVAL_MS, 400):
        look = models.look(sample.rgb, models.owl.detect([sample.rgb], MIN_CONFIDENCE)[0])
        clarity = sharpness(sample.rgb)
        sightings = []
        for found in look.found:
            number += 1
            sightings.append(Sighting(number, sample.timestamp_ms, found, clarity))
        frames.append((sample.timestamp_ms, sightings))
    count = len(list((folder / name).glob("label-*.exr")))
    truth = [read_truth(folder / name, frame) for frame in range(count)]
    return Film(name, truth, follow_objects(path, frames, INTERVAL_MS))


def measure_tracking(films: list[Film]) -> tuple[dict, list[dict]]:
    """How well boxes fit in every frame, though only one in seven was looked at."""
    overlaps: dict[str, list[float]] = {"hold": [], "line": [], "flow": []}
    series: list[dict] = []
    covered: list[bool] = []
    doubles = 0
    for film in films:
        owners = [owner_of(track, film.truth) for track in film.tracks]
        truths = {t.model for frame in film.truth for t in frame if t.model not in SETS}
        covered += [model in owners for model in truths]
        doubles += sum(max(owners.count(model) - 1, 0) for model in truths)
        for frame, truth in enumerate(film.truth):
            ms = frame * 1000 / FPS
            row: dict[str, list[float]] = {mode: [] for mode in overlaps}
            for one in truth:
                if one.model in SETS:
                    continue
                for track, owner in zip(film.tracks, owners, strict=True):
                    boxes = positions(track, ms)
                    if owner == one.model and boxes:
                        for mode, box in boxes.items():
                            row[mode].append(iou(box, one.box))
                        break
            for mode, values in row.items():
                overlaps[mode] += values
            if film.name == films[0].name and row["flow"]:
                means = {mode: round(float(np.mean(v)), 3) for mode, v in row.items()}
                series.append({"ms": round(ms), **means})
    labels = {
        "hold": "Keep the last box",
        "line": "Straight line between looks",
        "flow": "Optical flow",
    }
    summary = {
        "overlap": {labels[m]: round(float(np.mean(v)), 3) for m, v in overlaps.items()},
        # A box this good looks right to a viewer.
        "good": {labels[m]: share([x >= 0.75 for x in v]) for m, v in overlaps.items()},
        "things_followed": share(covered),
        "things": len(covered),
        "listed_twice": doubles,
    }
    return summary, series


def owner_of(track: Track, truth: list[list[Truth]], least: float = MATCH) -> str | None:
    """The true object a track mostly sat on."""
    votes: dict[str, int] = {}
    for sighting in track.sightings:
        frame = min(round(sighting.timestamp_ms * FPS / 1000), len(truth) - 1)
        best = max(truth[frame], key=lambda t: iou(t.box, sighting.found.box), default=None)
        if best and iou(best.box, sighting.found.box) >= least:
            votes[best.model] = votes.get(best.model, 0) + 1
    winner = max(votes, key=lambda model: votes[model], default=None)
    return winner if winner and votes[winner] * 2 > len(track.sightings) else None


def positions(track: Track, ms: float) -> dict[str, Box] | None:
    """Where three ways of filling the gaps between looks put the box."""
    looks = [(s.timestamp_ms, s.found.box) for s in track.sightings]
    if not looks[0][0] <= ms <= looks[-1][0]:
        return None
    flow = next((between(segment, ms) for segment in track.segments if inside(segment, ms)), None)
    if flow is None:
        return None
    line = between([(t, *box) for t, box in looks], ms)
    hold = next(box for t, box in reversed(looks) if t <= ms)
    return {"hold": hold, "line": line, "flow": flow}


def inside(path: Sequence[Sequence[float]], ms: float) -> bool:
    return path[0][0] <= ms <= path[-1][0]


def between(path: Sequence[Sequence[float]], ms: float) -> Box:
    times = [point[0] for point in path]
    x1, y1, x2, y2 = (float(np.interp(ms, times, [p[i] for p in path])) for i in range(1, 5))
    return x1, y1, x2, y2


# --- examples for the website -------------------------------------------------------


def explain(models: Models, folder: Path, films: list[Film], series: list[dict]) -> dict:
    frame = 54
    picture = read_picture(folder / "desk-1" / f"{frame:04}.png")
    truths = read_truth(folder / "desk-1", frame)
    cv2.imwrite(
        str(SAMPLES / "inside.jpg"),
        cv2.cvtColor(picture, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 86],
    )
    raw = models.owl.detect([picture], 0.12)[0]
    pairs = {f: t for t, f in match(truths, [one.box for one in raw]).items()}
    candidates = [
        {
            "box": rounded(one.box),
            "confidence": round(one.confidence, 3),
            "right": index in pairs,
        }
        for index, one in enumerate(raw)
    ]
    look = models.look(picture, models.owl.detect([picture], MIN_CONFIDENCE)[0])
    naming = []
    for t, f in match(truths, [one.box for one in look.found]).items():
        if f not in look.views:
            continue
        detector = look.detector_scores[f]
        clip = models.words @ look.views[f]
        naming.append(
            {
                "box": rounded(look.found[f].box),
                "accepted": truths[t].names,
                "opinions": {
                    name: [[label, round(p, 3)] for label, p in ranked_names(scores, 4)]
                    for name, scores in (
                        ("detector", detector),
                        ("clip", clip),
                        ("both", detector + clip),
                    )
                },
            }
        )
    return {
        "frame": {"width": picture.shape[1], "height": picture.shape[0]},
        "truths": [{"name": one.names[0], "box": rounded(one.box)} for one in truths],
        "candidates": candidates,
        "naming": naming,
        "following": series,
        "recognizing": compare_visits(models, folder, films),
    }


def compare_visits(models: Models, folder: Path, films: list[Film]) -> dict:
    """Likeness between what was on the desk and what was seen afterwards."""
    picture = read_picture(folder / "hallway" / "0000.png")
    truths = read_truth(folder / "hallway", 0)
    look = models.look(picture, models.owl.detect([picture], MIN_CONFIDENCE)[0])
    by_name = {film.name: film for film in films}

    def things_of(film: Film) -> list[tuple[str, str, list[Vectors]]]:
        listed = {}
        for track in film.tracks:
            owner = owner_of(track, film.truth, SAME_OBJECT)
            named = any(track.names[0][0] in t.names for frame in film.truth for t in frame)
            if owner and named and owner not in (*SETS, "wooden_table_02", *listed):
                looks = [s.found.embedding for s in track.sightings]
                listed[owner] = (owner, track.names[0][0], looks)
        return list(listed.values())

    before = things_of(by_name["desk-1"])
    after = [(*one, "Desk, later") for one in things_of(by_name["desk-2"])]
    found = [one for one in look.found if any(one.label in truth.names for truth in truths)]
    for t, f in match(truths, [one.box for one in found], SAME_OBJECT).items():
        if truths[t].model not in SETS:
            one = (truths[t].model, found[f].label, [found[f].embedding])
            after.append((*one, "Hallway"))
    return {
        "threshold": SAME_LOOK,
        "rows": [name for _, name, _ in before],
        "columns": [{"name": name, "video": video} for _, name, _, video in after],
        "cells": [
            [
                {
                    "likeness": round(float((np.stack(a) @ np.stack(b).T).max()), 3),
                    "same": model_a == model_b,
                }
                for model_b, _, b, _ in after
            ]
            for model_a, _, a in before
        ],
    }


def rounded(box: Sequence[float]) -> list[float]:
    return [round(float(v), 4) for v in box]


def main() -> None:
    folder = Path(sys.argv[1])
    started = time.time()
    models = Models()
    rooms = sorted(folder.glob("random-*"), key=lambda p: int(p.name.split("-")[1]))
    pictures = [(read_picture(p / "0000.png"), read_truth(p, 0)) for p in rooms]
    unseen = pictures[1::2]
    detection, looks = measure_detectors(models, unseen)
    naming = measure_naming(models, looks)
    everything = []
    for picture, truths in pictures:
        look = models.look(picture, models.owl.detect([picture], MIN_CONFIDENCE)[0])
        look.truths = truths
        everything.append(look)
    recognition = measure_recognition(everything)
    films = [follow(models, folder, name) for name in FILMS]
    tracking, series = measure_tracking(films)
    results = {
        "pictures": len(unseen),
        "detection": detection,
        "naming": naming,
        "recognition": recognition,
        "tracking": tracking,
    }
    for name in ("naming", "recognition", "tracking"):
        print(name, json.dumps(results[name], indent=1))
    (ROOT / "docs" / "benchmarks" / "synthetic.json").write_text(json.dumps(results, indent=1))
    inside = {**explain(models, folder, films, series), "results": results}
    (SAMPLES / "inside.json").write_text(json.dumps(inside, separators=(",", ":")))
    print(f"Done in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
