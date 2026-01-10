"""Analyze the sample films with the full pipeline and save the result for the website.

    backend/.venv/bin/python scripts/export_samples.py

The website starts from this file, so that there is something to explore before any model
has been downloaded.
"""

import base64
import json
import shutil
import tempfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from vme.config import Settings
from vme.db.models import Detection, Frame, Item, Media
from vme.media.images import load_rgb
from vme.vision.regions import iou

if TYPE_CHECKING:
    from vme.services import Services

SAMPLES = Path(__file__).parents[1] / "frontend" / "public" / "assets" / "samples"
# In order of time, and how long before the visit to the website each was made.
FILMS = [
    ("Workshop.mp4", 9 * 24 * 60),
    ("Kitchen.mp4", 7 * 24 * 60),
    ("Living room.mp4", 5 * 24 * 60),
    ("Desk.mp4", 3 * 24 * 60),
    ("Hallway.jpg", 26 * 60),
    ("Desk, later.mp4", 3 * 60),
]
VIEWS = 8
FRAME_WIDTH = 960
# The labels I put on the examples by hand, so that four wine bottles can be told apart. None
# is for pieces of things, and several names are for several things with one label, in the
# order they were found. The interface shows what the detector said next to these, and the
# numbers in docs/benchmarks/synthetic.json do not depend on them.
NAMES: dict[tuple[str, str], str | tuple[str | None, ...] | None] = {
    ("Workshop.mp4", "kettle"): "oil can",
    ("Workshop.mp4", "glue"): ("blue spray paint", "black spray paint"),
    ("Workshop.mp4", "saw"): "hand plane",
    ("Workshop.mp4", "screwdriver"): "pliers",
    ("Workshop.mp4", "desk"): "workbench",
    ("Workshop.mp4", "power drill"): "cordless drill",
    ("Workshop.mp4", "toolbox"): "red tool chest",
    ("Workshop.mp4", "pen holder"): None,
    ("Workshop.mp4", "paint set"): None,
    ("Workshop.mp4", "ladle"): None,
    ("Kitchen.mp4", "fruit bowl"): "wooden bowl",
    ("Kitchen.mp4", "bread"): "croissant",
    ("Kitchen.mp4", "pot"): "copper pot",
    ("Kitchen.mp4", "kettle"): "vintage kettle",
    ("Kitchen.mp4", "cabinet"): "kitchen sideboard",
    ("Kitchen.mp4", "wine bottle"): (
        "white wine bottle",
        "red wine bottle",
        "black label wine bottle",
        "sparkling wine bottle",
    ),
    ("Kitchen.mp4", "oven"): None,
    ("Kitchen.mp4", "drawer"): None,
    ("Living room.mp4", "clock"): "mantel clock",
    ("Living room.mp4", "desk"): "slatted sideboard",
    ("Living room.mp4", "statue"): "marble bust",
    ("Living room.mp4", "painting"): "landscape painting",
    ("Living room.mp4", "vase"): "bottle vase",
    ("Living room.mp4", "candle holder"): (
        None,
        "three-arm candelabra",
        "tall candelabra",
        "brass candlestick",
    ),
    ("Living room.mp4", "candle"): None,
    ("Living room.mp4", "window blind"): None,
    ("Living room.mp4", "bench"): None,
    ("Desk.mp4", "camera"): "film camera",
    ("Desk.mp4", "sunglasses"): "round sunglasses",
    ("Desk.mp4", "desk lamp"): "industrial desk lamp",
    ("Desk.mp4", "desk"): "wooden desk",
    ("Desk.mp4", "notebook"): "leather notebook",
    ("Desk.mp4", "picture frame"): "framed photograph",
    ("Desk.mp4", "potted plant"): "potted succulent",
    ("Desk.mp4", "vase"): "white ceramic vase",
    ("Desk.mp4", "photo album"): None,
    ("Desk.mp4", "belt"): None,
    ("Hallway.jpg", "pitcher"): "floral pitcher",
    ("Hallway.jpg", "side table"): "oak side table",
    ("Desk, later.mp4", "thermos"): "green thermos",
    ("Desk, later.mp4", "desk mat"): None,
    ("Desk, later.mp4", "tablet case"): None,
}


def main() -> None:
    # Not at the top: the inference process imports this module and must not load FAISS.
    from vme.services import Services

    models = Settings().paths.models
    now = datetime.now(UTC).timestamp()
    shutil.rmtree(SAMPLES / "frames", ignore_errors=True)
    with tempfile.TemporaryDirectory() as folder:
        settings = Settings(data_dir=Path(folder), models_dir=models)
        services = Services(settings)
        services.indexes.open()
        order = []
        for name, minutes in FILMS:
            incoming = settings.paths.incoming / name
            shutil.copy(SAMPLES / name, incoming)
            made = datetime.fromtimestamp(now - minutes * 60, UTC)
            result = services.importer.import_upload(incoming, name, made)
            order.append(result.media_id)
            services.worker.run_until_idle()
        label(services)
        exported = export(services, order)
        services.close()
    target = SAMPLES / "samples.json"
    target.write_text(json.dumps(exported, separators=(",", ":")))
    print(f"{target.stat().st_size / 1e3:.0f} kB")


def label(services: "Services") -> None:
    memory = services.memory
    for entry in memory.things():
        # Two white vases, in different rooms, which look alike even to people.
        for item in entry.sightings:
            if (item.media.filename, item.label) == ("Living room.mp4", "vase"):
                memory.separate(item.id)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    items = [(item, entry.thing.id) for entry in memory.things() for item in entry.sightings]
    for item, thing_id in sorted(items, key=lambda pair: pair[0].id):
        key = (item.media.filename, item.label)
        if key not in NAMES:
            continue
        name = NAMES[key]
        if isinstance(name, tuple):
            name = name[counts[key]] if counts[key] < len(name) else None
        counts[key] += 1
        if name is None:
            memory.dismiss(item.id)
        else:
            memory.rename(thing_id, name)


def save_frames(services: "Services", frames: dict[int, int], covers: set[int]) -> None:
    folder = SAMPLES / "frames"
    folder.mkdir(exist_ok=True)
    for frame_id in covers | {min(frames)}:
        path, _ = services.library.frame_image(frame_id)
        image = Image.open(path)
        image.thumbnail((FRAME_WIDTH, FRAME_WIDTH))
        image.convert("RGB").save(folder / f"{frame_id}.jpg", quality=82)


def export(services: "Services", order: list[int]) -> dict:
    recordings, items = [], []
    with services.database.read() as session:
        for (name, minutes), media_id in zip(FILMS, order, strict=True):
            media = session.get_one(Media, media_id)
            frames = dict(
                session.execute(
                    select(Frame.id, Frame.timestamp_ms).where(Frame.media_id == media_id)
                ).all()
            )
            kept = session.scalars(
                select(Item).where(Item.media_id == media_id, Item.dismissed.is_(False))
            ).all()
            covers = {item.cover_frame_id for item in kept if item.cover_frame_id}
            save_frames(services, frames, covers)
            recordings.append(
                {
                    "id": media_id,
                    "kind": media.kind.value,
                    "name": name,
                    "minutesAgo": minutes,
                    "width": media.width,
                    "height": media.height,
                    "durationMs": media.duration_ms,
                    "frames": [{"id": i, "ms": frames[i]} for i in sorted(covers | {min(frames)})],
                }
            )
            print(f"\n{name}")
            for item in kept:
                views = fast_looks(services, session, item.id)
                print(f"  {item.label} {item.certainty:.2f} {item.alternatives[:3]}")
                items.append(
                    {
                        "id": item.id,
                        "recordingId": media_id,
                        "thingId": item.thing_id,
                        "name": item.thing.name if item.thing else None,
                        "label": item.label,
                        "certainty": round(item.certainty, 3),
                        "confidence": round(item.confidence, 3),
                        "looks": services.memory.evidence(item.id).looks,
                        "alternatives": item.alternatives,
                        "firstMs": item.first_ms,
                        "lastMs": item.last_ms,
                        "segments": item.segments,
                        "coverFrameId": item.cover_frame_id,
                        "coverBox": [round(v, 4) for v in item.cover_box],
                        "views": _pack(views),
                    }
                )
    return {"recordings": recordings, "items": items}


def fast_looks(services: "Services", session: Session, item_id: int) -> list[np.ndarray]:
    """How the item looks at the smaller size the website works with, for a fair match."""
    detections = session.scalars(
        select(Detection).where(Detection.item_id == item_id).order_by(Detection.id)
    ).all()
    chosen = np.linspace(0, len(detections) - 1, min(len(detections), VIEWS)).round()
    looks = []
    for index in sorted({int(i) for i in chosen}):
        known = detections[index]
        path, _ = services.library.frame_image(known.frame_id)
        (found,) = services.vision.detect([load_rgb(path)], 0.2, live=True)
        box = (known.x1, known.y1, known.x2, known.y2)
        best = max(found, key=lambda one: iou(one.box, box), default=None)
        if best and best.embedding is not None and iou(best.box, box) > 0.4:
            looks.append(best.embedding)
    return looks


def _pack(views: list[np.ndarray]) -> str:
    """Unit vectors as signed bytes, which is plenty for comparing them."""
    if not views:
        return ""
    return base64.b64encode((np.stack(views) * 127 * 4).clip(-127, 127).astype(np.int8)).decode()


if __name__ == "__main__":
    main()
