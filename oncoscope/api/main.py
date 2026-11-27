"""Minimal FastAPI app: health, model-registry, dataset-summary endpoints.

No training or inference happens here -- this is backend scaffolding for M1.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI

app = FastAPI(title="OncoScope 3D API", version="0.1.0")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-registry")
def model_registry() -> dict:
    """Lists the project's anchor references -- not trained models (none exist yet)."""
    return {
        "baseline_reference": (
            "Myronenko 2018 (arXiv:1810.11654) -- SegResNet backbone via MONAI bundle; "
            "VAE regularization NOT reproduced by that checkpoint, see docs/research/"
        ),
        "missing_modality_reference": "M3AE, AAAI 2023 (arXiv:2303.05302)",
        "pet_ct_reference": "autoPET challenge results, Nature Machine Intelligence 2024 (10.1038/s42256-024-00912-9)",
        "trained_models": [],
        "note": "No OncoScope model has been trained yet (M1 scope excludes training).",
    }


@app.get("/dataset-summary")
def dataset_summary() -> dict:
    summary_path = MANIFEST_DIR / "msd_task01_summary.json"
    if not summary_path.exists():
        return {"status": "not_available", "detail": f"{summary_path} does not exist yet"}
    return json.loads(summary_path.read_text())
