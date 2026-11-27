"""Experiment registry -- append-only CSV log of every run: what config, what
data manifest (hashed), what git commit, what metrics. Deliberately not a
database/MLflow dependency -- a course project needs traceability, not
infrastructure.
"""
from __future__ import annotations

import csv
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

REGISTRY_PATH = Path(__file__).resolve().parents[2] / "data" / "manifests" / "experiment_registry.csv"

FIELDS = ["run_id", "config_path", "manifest_sha256", "git_commit", "model_name", "split", "metric_name", "metric_value"]


@dataclass
class ExperimentRow:
    run_id: str
    config_path: str
    manifest_sha256: str
    git_commit: str
    model_name: str
    split: str
    metric_name: str
    metric_value: float


def current_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def append_rows(rows: list[ExperimentRow], path: Path = REGISTRY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
