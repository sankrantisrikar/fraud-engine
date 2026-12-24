"""Shared by the experiments: seeds, intervals over seeds, and the record of where they ran."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
WORKERS = 3
SEEDS = range(1, 21)


def mean_with_interval(values) -> dict:
    """Mean over seeds and the half-width of its 95% t-interval."""
    values = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return {"mean": values.mean(), "half_width": half}


def paired(values, reference) -> dict:
    """Difference per seed. The same seed means the same payments, so most of the noise cancels."""
    gap = np.asarray(values, dtype=float) - np.asarray(reference, dtype=float)
    same = not np.any(gap)
    return mean_with_interval(gap) | {"p": 1.0 if same else float(stats.ttest_1samp(gap, 0).pvalue)}


def shell(*command: str) -> str:
    try:
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return ""


def plain(value):
    """NumPy values to JSON values, rounded so that a rerun elsewhere gives nearly the same file."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [plain(item) for item in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return float(f"{value:.5g}") if np.isfinite(value) else None
    return value


def save(name: str, started: float, load_at_start: tuple, results: dict) -> None:
    changed = shell("git", "status", "--porcelain", "--", "fraud", "bench")
    about = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": shell("git", "rev-parse", "--short", "HEAD") + (" plus uncommitted changes" if changed else ""),
        "machine": f"{shell('sysctl', '-n', 'machdep.cpu.brand_string') or platform.processor()}, "
                   f"{os.cpu_count()} cores, {platform.system()} {platform.release()}",
        "python": platform.python_version(), "numpy": version("numpy"), "scikit_learn": version("scikit-learn"),
        "seeds": [SEEDS[0], SEEDS[-1]], "workers": WORKERS, "seconds": round(time.time() - started),
        "load_average_before_and_after": [round(load_at_start[0], 1), round(os.getloadavg()[0], 1)],
    }
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps({"about": about, **plain(results)}, indent=1) + "\n")
    print(f"results/{name}.json written in {about['seconds']} s", flush=True)
