"""Turn saved benchmark results into a Markdown report with charts.

    python benchmarks/report.py --output ../docs/benchmarks

Only reports what has been measured: sections without results are left out.
"""

import argparse
from pathlib import Path
from typing import Any

import matplotlib

from common import REPORTS, load

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE = "#257de0", "#f47230"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "savefig.dpi": 160,
    }
)


def style(axes: Axes) -> None:
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(length=0)


def line(
    axes: Axes, xs: list[float], ys: list[float], color: str, label: str, at_start: bool = False
) -> None:
    """A series named at whichever end keeps the names clear of the lines."""
    axes.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor="white")
    position, offset = ((xs[0], ys[0]), (0, 9)) if at_start else ((xs[-1], ys[-1]), (9, -3))
    axes.annotate(label, position, xytext=offset, textcoords="offset points", color=INK)


def compact(value: float, _position: int = 0) -> str:
    return f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"


def finish(figure: Any, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def default_ef(row: dict[str, Any], ef: int = 128) -> dict[str, Any]:
    return next(r for r in row["hnsw"]["by_ef"] if r["ef_search"] == ef)


def plot_scaling(results: dict[str, Any], path: Path) -> None:
    rows = results["scaling"]
    sizes = [row["vectors"] for row in rows]
    figure, (latency, trade) = plt.subplots(1, 2, figsize=(10, 3.9))

    line(latency, sizes, [r["exact"]["p50_ms"] for r in rows], BLUE, "Exact")
    line(latency, sizes, [default_ef(r)["p50_ms"] for r in rows], ORANGE, "HNSW")
    latency.set_xscale("log")
    latency.set_yscale("log")
    latency.set_xticks(sizes)
    latency.set_yticks([0.1, 0.3, 1, 3, 10])
    latency.minorticks_off()
    latency.margins(x=0.14)
    latency.xaxis.set_major_formatter(FuncFormatter(compact))
    latency.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    latency.set_title("Median search time, ms (log scales)")
    latency.set_xlabel("Vectors in the index")
    style(latency)

    largest = rows[-1]
    points = largest["hnsw"]["by_ef"]
    trade.plot(
        [p["p50_ms"] for p in points],
        [p["recall_at_10"] for p in points],
        color=ORANGE,
        linewidth=2,
        marker="o",
        markersize=7,
        markeredgecolor="white",
    )
    for p in points:
        trade.annotate(
            f"ef {p['ef_search']}",
            (p["p50_ms"], p["recall_at_10"]),
            xytext=(7, -12),
            textcoords="offset points",
            color=INK,
            fontsize=9,
        )
    trade.set_ylim(top=1.01)
    trade.margins(x=0.14, y=0.15)
    trade.set_title(f"HNSW recall@10 by search time, {compact(largest['vectors'])} vectors")
    trade.set_xlabel("Median search time, ms")
    style(trade)
    finish(figure, path)


def plot_filtered(results: dict[str, Any], path: Path) -> None:
    rows = results["filtered"]
    shares = [f"{row['share']:.1%}".replace(".0%", "%") for row in rows]
    positions = list(range(len(rows)))
    figure, (recall, latency) = plt.subplots(1, 2, figsize=(10, 3.7))
    for axes, key, title in (
        (recall, "recall_at_10", "Recall@10 under a filter"),
        (latency, "p50_ms", "Median search time under a filter, ms"),
    ):
        graph = [r["graph"][key] for r in rows]
        scan = [r["scan"][key] for r in rows]
        line(axes, positions, scan, BLUE, "Scan the matches", at_start=True)
        line(axes, positions, graph, ORANGE, "Filter inside HNSW", at_start=True)
        axes.set_xticks(positions, shares)
        axes.set_xlabel("Share of vectors that pass the filter")
        axes.set_title(title)
        axes.margins(y=0.2)
        axes.set_ylim(bottom=0)
        style(axes)
    finish(figure, path)


def plot_stages(results: dict[str, Any], path: Path) -> None:
    names = {
        "prepare": "Read, thumbnail, hash",
        "embed": "Embed frame",
        "detect": "Detect objects",
        "regions": "Embed objects",
    }
    timings = results["ingestion"]["ms_per_image"]
    figure, axes = plt.subplots(figsize=(7, 2.5))
    labels = [names[key] for key in names if key in timings]
    values = [timings[key] for key in names if key in timings]
    bars = axes.barh(labels, values, color=BLUE, height=0.55)
    axes.bar_label(bars, labels=[f"{v:.0f} ms" for v in values], padding=5, color=INK)
    axes.invert_yaxis()
    axes.spines[:].set_visible(False)
    axes.set_xticks([])
    axes.tick_params(length=0, labelcolor=INK)
    axes.margins(x=0.12)
    axes.set_title("Indexing time per image")
    finish(figure, path)


def index_section(results: dict[str, Any], output: Path) -> list[str]:
    plot_scaling(results, output / "index-scaling.png")
    plot_filtered(results, output / "filtered-search.png")
    text = [
        "## Exact search and HNSW",
        "",
        "Synthetic clustered vectors, 512 dimensions, one query at a time. HNSW uses the",
        "application's defaults (M 32, efConstruction 200, efSearch 128).",
        "",
        "![Search time and recall](index-scaling.png)",
        "",
        "| Vectors | Exact p50 | HNSW p50 | HNSW recall@10 | HNSW build | Extra memory for links |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results["scaling"]:
        chosen = default_ef(row)
        text.append(
            f"| {row['vectors']:,} | {row['exact']['p50_ms']:.2f} ms | {chosen['p50_ms']:.2f} ms "
            f"| {chosen['recall_at_10']:.3f} | {row['hnsw']['build_s']:.1f} s "
            f"| {row['hnsw_link_mb']:.0f} MB |"
        )
    if real := results.get("library"):
        chosen = default_ef(real)
        text += [
            "",
            f"On {real['vectors']:,} real embeddings from the evaluation photos, exact search",
            f"took {real['exact']['p50_ms']:.2f} ms and HNSW {chosen['p50_ms']:.2f} ms, with a",
            f"recall@10 of {chosen['recall_at_10']:.4f}.",
        ]
    text += [
        "",
        "### With a filter",
        "",
        f"{results['filtered_vectors']:,} vectors, of which a random share passes the filter.",
        "",
        "![Filtered search](filtered-search.png)",
        "",
        "| Passing | HNSW recall@10 | HNSW p50 | Scan recall@10 | Scan p50 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in results["filtered"]:
        graph, scan = row["graph"], row["scan"]
        text.append(
            f"| {row['share']:.1%} | {graph['recall_at_10']:.3f} | {graph['p50_ms']:.2f} ms "
            f"| {scan['recall_at_10']:.3f} | {scan['p50_ms']:.2f} ms |"
        )
    return text


def pipeline_section(results: dict[str, Any], output: Path) -> list[str]:
    plot_stages(results, output / "pipeline-stages.png")
    ingestion, search, memory = results["ingestion"], results["search"], results["memory_mb"]
    runtime = results["runtime"]
    rows = [
        ("New query text", "new_query"),
        ("Query text seen before (vector cached)", "known_query_text"),
        ("The same, filtered to one object", "with_object_filter"),
        ("Identical search (result cached)", "cached_result"),
    ]
    return [
        "## Indexing and end-to-end search",
        "",
        f"{ingestion['images']:,} photos through the whole pipeline, embedder on "
        f"`{runtime['embedder']}` and detector on `{runtime['detector']}`: "
        f"{ingestion['index_images_per_s']} images per second. Reading files into the library "
        f"beforehand ran at {ingestion['scan_images_per_s']:,.0f} per second.",
        "",
        "![Time per stage](pipeline-stages.png)",
        "",
        f"Memory afterwards: {memory['server']} MB for the server and {memory['inference']} MB "
        f"for the inference process. Loading the models took {results['model_load_s']} s.",
        "",
        "| Search over that library | p50 | p95 |",
        "|---|---:|---:|",
        *(
            f"| {name} | {search[key]['p50_ms']:.2f} ms | {search[key]['p95_ms']:.2f} ms |"
            for name, key in rows
        ),
    ]


def ranking_section(results: dict[str, Any], _output: Path) -> list[str]:
    return [
        "## Ranking quality",
        "",
        f"{results['captions']} captions searched among {results['photos']:,} photos, where only "
        f"the described photo counts as correct, and {results['object_queries']} category names "
        "judged against COCO's annotations.",
        "",
        "| Ranking | Caption recall@1 | Caption recall@10 | Caption MRR | Object precision@10 |",
        "|---|---:|---:|---:|---:|",
        *(
            f"| {r['ranking']} | {r['caption_recall_at_1']:.3f} | {r['caption_recall_at_10']:.3f} "
            f"| {r['caption_mrr']:.3f} | {r['object_precision_at_10']:.3f} |"
            for r in results["rows"]
        ),
    ]


def duplicates_section(results: dict[str, Any], _output: Path) -> list[str]:
    return [
        "## Near-duplicate grouping",
        "",
        f"Perceptual hashes within {results['max_distance']} bits. Both methods find identical "
        "groups; the comparison is vectorized with NumPy in both.",
        "",
        "| Hashes | Banded lookup | Comparing all pairs |",
        "|---:|---:|---:|",
        *(
            f"| {r['hashes']:,} | {r['banded_s'] * 1000:,.0f} ms "
            f"| {r['all_pairs_s'] * 1000:,.0f} ms |"
            for r in results["rows"]
        ),
    ]


SECTIONS = {
    "index": index_section,
    "pipeline": pipeline_section,
    "ranking": ranking_section,
    "duplicates": duplicates_section,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORTS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    measured = {name: data for name in SECTIONS if (data := load(name))}
    if not measured:
        raise SystemExit("No results yet. Run one of the benchmarks first.")
    machine = next(iter(measured.values()))["machine"]
    dates = sorted({data["measured_at"][:10] for data in measured.values()})
    lines = [
        "# Benchmark results",
        "",
        f"Measured on {' and '.join(dates)}: {machine['cpu']}, {machine['cores']} cores, "
        f"{machine['memory_gb']} GB memory, {machine['os']}, Python {machine['python']}.",
        "",
        "Generated by `backend/benchmarks/report.py` from the results of the scripts beside it.",
        "The machine was in ordinary use, so expect some variation between runs.",
    ]
    for name, data in measured.items():
        lines += ["", *SECTIONS[name](data["results"], args.output)]
    report = args.output / "README.md"
    report.write_text("\n".join(lines) + "\n")
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
