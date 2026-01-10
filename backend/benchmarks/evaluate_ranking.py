"""Does combining signals retrieve better than embeddings alone?

    python benchmarks/evaluate_ranking.py

Runs the shipped search service over the library built by bench_pipeline.py on two
tasks whose answers COCO provides:

* Captions: find the one photo a person described. The default weights were chosen
  with each photo's first caption; this uses the third, written by someone else.
* Objects: search for a category name; photos annotated with it are relevant. These
  queries also informed the weights, so treat them as a comparison between settings
  rather than an estimate for unseen data.
"""

import argparse
import json
from collections import defaultdict
from typing import Any

import numpy as np

from common import DATASET, LIBRARY, save

SETTINGS = {
    "Whole picture only": (1.0, 0.0, 0.0),
    "+ regions": (0.5, 0.5, 0.0),
    "+ regions + objects (default)": (0.4, 0.4, 0.2),
    "Objects weighted higher": (0.3, 0.3, 0.4),
}
LIMIT = 300
MIN_RELEVANT = 5


def main() -> None:
    # Imported here because the inference process re-imports this module.
    from vme.config import RankingWeights, Settings
    from vme.search.filters import SearchFilters
    from vme.services import Services

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captions", type=int, default=500)
    args = parser.parse_args()
    if not (LIBRARY / "library.db").exists():
        raise SystemExit("Run bench_pipeline.py first to build the library.")

    services = Services(Settings(data_dir=LIBRARY, models_dir=Settings().paths.models))
    services.indexes.open()
    records = json.loads((DATASET / "subset.json").read_text())
    ids = {
        card.media.filename: card.media.id
        for offset in range(0, 5000, 200)
        for card in services.library.page(SearchFilters(), offset=offset, limit=200).items
    }
    records = [record for record in records if record["file"] in ids]
    captions = [(r["captions"][2], ids[r["file"]]) for r in records[: args.captions]]
    relevant: dict[str, set[int]] = defaultdict(set)
    for record in records:
        for item in record["objects"]:
            relevant[item["label"]].add(ids[record["file"]])
    relevant = {label: found for label, found in relevant.items() if len(found) >= MIN_RELEVANT}

    def ranked_ids(query: str) -> list[int]:
        return [r.media_id for r in services.search.by_text(query, SearchFilters(), LIMIT).results]

    rows: list[dict[str, Any]] = []
    try:
        for name, (semantic, region, objects) in SETTINGS.items():
            preferences = services.preferences.get()
            preferences.ranking = RankingWeights(semantic=semantic, region=region, objects=objects)
            services.update_preferences(preferences)

            ranks = [
                results.index(target) + 1 if target in results else None
                for results, target in ((ranked_ids(text), target) for text, target in captions)
            ]
            precision = [
                np.mean([media_id in found for media_id in ranked_ids(label)[:10]])
                * 10
                / min(10, len(found))
                for label, found in relevant.items()
            ]
            rows.append(
                {
                    "ranking": name,
                    "weights": [semantic, region, objects],
                    "caption_recall_at_1": _share(ranks, 1),
                    "caption_recall_at_10": _share(ranks, 10),
                    "caption_mrr": round(float(np.mean([1 / r if r else 0 for r in ranks])), 3),
                    "object_precision_at_10": round(float(np.mean(precision)), 3),
                }
            )
            print(rows[-1], flush=True)
    finally:
        services.close()
    save(
        "ranking",
        {
            "photos": len(records),
            "captions": len(captions),
            "object_queries": len(relevant),
            "rows": rows,
        },
    )


def _share(ranks: list[int | None], within: int) -> float:
    return round(float(np.mean([rank is not None and rank <= within for rank in ranks])), 3)


if __name__ == "__main__":
    main()
