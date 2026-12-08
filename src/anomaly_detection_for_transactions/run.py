"""Paths and settings shared by the stage scripts."""

from __future__ import annotations

import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "creditcard.arff"
SMOKE = os.environ.get("ADT_SMOKE") == "1"
WORK = ROOT / "data" / ("smoke" if SMOKE else "processed")
RESULTS = ROOT / "results" / "runs" / "smoke" if SMOKE else ROOT / "results"
THREADS = int(os.environ.get("ADT_THREADS", "4"))

SHIFT_HOURS = 4.0
CAPACITIES = [10, 25, 50, 100]
MAIN_CAPACITY = 50


def setup() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)


def write_json(name: str, obj: dict) -> None:
    setup()
    (RESULTS / name).write_text(json.dumps(obj, indent=2) + "\n")


def read_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def environment() -> dict:
    pkgs = ["scikit-learn", "lightgbm", "pyod", "numpy", "pandas"]
    return {"python": platform.python_version(), "machine": platform.machine(), "threads": THREADS,
            "smoke": SMOKE, "packages": {p: version(p) for p in pkgs}}
