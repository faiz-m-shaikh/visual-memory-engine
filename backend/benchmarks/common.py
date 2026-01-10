"""Shared helpers: timing, machine description and result files."""

import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil

HERE = Path(__file__).parent
DATASET = HERE / "datasets" / "coco"
LIBRARY = HERE / "datasets" / "library"
REPORTS = HERE / "reports"


def latencies_ms(work: Callable[[int], object], count: int, warmup: int = 5) -> dict[str, float]:
    """Time `work(i)` for each i, one at a time, after a short warm-up."""
    for i in range(warmup):
        work(i % count)
    samples = []
    for i in range(count):
        started = time.perf_counter()
        work(i)
        samples.append((time.perf_counter() - started) * 1000)
    return {
        "p50_ms": round(float(np.percentile(samples, 50)), 3),
        "p95_ms": round(float(np.percentile(samples, 95)), 3),
        "mean_ms": round(float(np.mean(samples)), 3),
    }


def resident_mb(include_children: bool = True) -> dict[str, float]:
    process = psutil.Process()
    usage = {"server": process.memory_info().rss / 1e6}
    if include_children:
        usage["inference"] = sum(c.memory_info().rss for c in process.children(True)) / 1e6
    return {name: round(value) for name, value in usage.items()}


def save(name: str, results: dict[str, Any]) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": machine(),
        "results": results,
    }
    path = REPORTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {path}")


def load(name: str) -> dict[str, Any] | None:
    path = REPORTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def machine() -> dict[str, Any]:
    return {
        "cpu": _cpu_name(),
        "cores": os.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 2**30),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        # Other work on the machine slows everything down; this shows if there was any.
        "load_average": round(psutil.getloadavg()[0], 1),
    }


def _cpu_name() -> str:
    if sys.platform == "darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor()
