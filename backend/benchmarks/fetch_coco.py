"""Download a permissively licensed subset of COCO val2017 for evaluation.

    python benchmarks/fetch_coco.py --limit 1200

Only images under CC BY, CC BY-SA or without known copyright restrictions are
used. Captions, object annotations and per-image attribution are saved alongside.
"""

import argparse
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
LICENSES = {4: "CC BY 2.0", 5: "CC BY-SA 2.0", 7: "No known copyright restrictions"}
DEFAULT_OUTPUT = Path(__file__).parent / "datasets" / "coco"


def load_annotations(output: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    folder = output / "annotations"
    names = ("instances_val2017.json", "captions_val2017.json")
    if not all((folder / name).exists() for name in names):
        print("Downloading annotations (about 240 MB)...")
        response = httpx.get(ANNOTATIONS_URL, timeout=600, follow_redirects=True)
        response.raise_for_status()
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            for name in names:
                (folder / name).write_bytes(archive.read(f"annotations/{name}"))
    instances, captions = (json.loads((folder / name).read_text()) for name in names)
    return instances, captions


def build_subset(
    instances: dict[str, Any], captions: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    categories = {c["id"]: c["name"] for c in instances["categories"]}
    chosen = [image for image in instances["images"] if image["license"] in LICENSES]
    chosen = sorted(chosen, key=lambda image: image["id"])[:limit]
    records = {
        image["id"]: {
            "file": image["file_name"],
            "url": image["coco_url"],
            "source": image["flickr_url"],
            "license": LICENSES[image["license"]],
            "width": image["width"],
            "height": image["height"],
            "captions": [],
            "objects": [],
        }
        for image in chosen
    }
    for caption in captions["annotations"]:
        if record := records.get(caption["image_id"]):
            record["captions"].append(caption["caption"].strip())
    for instance in instances["annotations"]:
        record = records.get(instance["image_id"])
        if record and not instance["iscrowd"]:
            record["objects"].append(
                {"label": categories[instance["category_id"]], "bbox": instance["bbox"]}
            )
    return list(records.values())


def download_images(records: list[dict[str, Any]], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60, transport=httpx.HTTPTransport(retries=3)) as client:

        def fetch(record: dict[str, Any]) -> None:
            target = folder / record["file"]
            if not target.exists():
                response = client.get(record["url"])
                response.raise_for_status()
                target.write_bytes(response.content)

        with ThreadPoolExecutor(max_workers=16) as pool:
            for done, _ in enumerate(pool.map(fetch, records), start=1):
                if done % 200 == 0 or done == len(records):
                    print(f"{done}/{len(records)} images", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=1200)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    instances, captions = load_annotations(args.output)
    records = build_subset(instances, captions, args.limit)
    download_images(records, args.output / "images")
    (args.output / "subset.json").write_text(json.dumps(records))
    attribution = "\n".join(f"{r['file']}\t{r['license']}\t{r['source']}" for r in records)
    (args.output / "ATTRIBUTION.tsv").write_text(attribution + "\n")
    print(f"Wrote {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()
