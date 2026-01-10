"""Ingestion throughput and search latency through the real application services.

    python benchmarks/bench_pipeline.py --images 400

Indexes the COCO subset (see fetch_coco.py) into a fresh library, which the ranking
evaluation then reuses. Needs the model weights: run `vme download-models` first.
"""

import argparse
import shutil
import time
from pathlib import Path
from typing import Any

from common import DATASET, LIBRARY, latencies_ms, resident_mb, save

QUERIES = (
    "a red backpack",
    "laptops on a desk",
    "a bicycle leaning against a wall",
    "people outdoors",
    "a coffee mug",
    "a dog sitting on a couch",
    "snow covered mountains",
    "a plate of food",
)


def link_subset(source: Path, limit: int) -> Path:
    folder = LIBRARY.parent / "library-input"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for path in sorted(source.glob("*.jpg"))[:limit]:
        shutil.copy2(path, folder / path.name)
    return folder


def main() -> None:
    # Imported here because the inference process re-imports this module.
    from vme.config import Settings
    from vme.search.filters import SearchFilters
    from vme.services import Services

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=1200)
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    args = parser.parse_args()

    images = link_subset(DATASET / "images", args.images)
    shutil.rmtree(LIBRARY, ignore_errors=True)
    settings = Settings(
        data_dir=LIBRARY,
        models_dir=Settings().paths.models,
        import_roots=[images],
        device=args.device,
    )
    services = Services(settings)
    services.indexes.open()
    if not services.vision.is_ready():
        raise SystemExit("Model weights are missing. Run `vme download-models` first.")

    results: dict[str, Any] = {"device": args.device}
    try:
        started = time.perf_counter()
        services.vision.embed_texts(["warm up"])
        results["model_load_s"] = round(time.perf_counter() - started, 1)
        results["runtime"] = services.vision.runtime  # type: ignore[attr-defined]

        started = time.perf_counter()
        services.importer.start_scan(str(images))
        services.importer.wait_for_scan()
        scan_s = time.perf_counter() - started
        started = time.perf_counter()
        services.worker.run_until_idle()
        index_s = time.perf_counter() - started
        count = services.activity.totals().indexed_images
        results["ingestion"] = {
            "images": count,
            "scan_images_per_s": round(count / scan_s, 1),
            "index_images_per_s": round(count / index_s, 1),
            "index_s": round(index_s, 1),
            "ms_per_image": services.activity.stage_timings(),
            "detections": services.activity.totals().detections,
        }
        results["index_rebuild_s"] = round(services.indexes.rebuild(), 3)
        results["memory_mb"] = resident_mb()

        def search(i: int, filters: SearchFilters = SearchFilters()) -> None:
            services.search.invalidate()
            services.search.by_text(QUERIES[i % len(QUERIES)], filters, 48)

        def search_new_text(i: int) -> None:
            services.search.by_text(f"{QUERIES[i % len(QUERIES)]} number {i}", SearchFilters(), 48)

        with_filter = SearchFilters(objects=["person"])
        results["search"] = {
            "new_query": latencies_ms(search_new_text, 60),
            "known_query_text": latencies_ms(search, 60),
            "with_object_filter": latencies_ms(lambda i: search(i, with_filter), 60),
            "cached_result": latencies_ms(
                lambda _: services.search.by_text(QUERIES[0], SearchFilters(), 48), 60
            ),
        }
        print(results)
    finally:
        services.close()
    save("pipeline" if args.device == "auto" else "pipeline-cpu", results)


if __name__ == "__main__":
    main()
