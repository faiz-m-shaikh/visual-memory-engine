"""Download the CC0 models, surfaces and light used by the sample films from polyhaven.com.

python3 scripts/samples/fetch_assets.py <folder>
"""

import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rooms import BENCHMARK, POOL, ROOMS, find_room

HEADERS = {"User-Agent": "visual-memory-engine-samples"}
LIGHT = "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/photo_studio_loft_hall_2k.hdr"
SURFACE_MAPS = {"Diffuse": "color", "Rough": "rough", "nor_gl": "normal"}


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def files_of(asset: str) -> dict:
    return json.loads(get(f"https://api.polyhaven.com/files/{asset}"))


def save(path: Path, url: str) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(url))


def fetch_model(folder: Path, model: str) -> None:
    gltf = files_of(model)["gltf"]["2k"]["gltf"]
    save(folder / model / f"{model}.gltf", gltf["url"])
    for name, part in gltf["include"].items():
        save(folder / model / name, part["url"])


def fetch_surface(folder: Path, surface: str) -> None:
    files = files_of(surface)
    for theirs, ours in SURFACE_MAPS.items():
        save(folder / surface / f"{ours}.jpg", files[theirs]["2k"]["jpg"]["url"])


def main() -> None:
    folder = Path(sys.argv[1])
    models = {thing.model for thing in POOL}
    surfaces = {find_room(name).wall for name in BENCHMARK}
    for room in ROOMS.values():
        models |= {t.model for t in (room.surface, *room.things, *room.beside)}
        models |= {model for model, _, _ in room.on_wall}
        surfaces |= {room.wall, room.floor}
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(fetch_model, folder, model) for model in models]
        jobs += [pool.submit(fetch_surface, folder, surface) for surface in surfaces]
        jobs.append(pool.submit(save, folder / "light.hdr", LIGHT))
        for job in jobs:
            job.result()
    print(f"{len(models)} models and {len(surfaces)} surfaces in {folder}")


if __name__ == "__main__":
    main()
