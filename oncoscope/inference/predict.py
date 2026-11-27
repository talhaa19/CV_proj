"""Inference entry point -- NOT executed in M1. No trained weights exist yet
for any OncoScope model (see /model-registry in oncoscope/api/main.py, which
reports trained_models: []).
"""
from __future__ import annotations

from pathlib import Path


def run_inference(checkpoint_path: Path, manifest_path: Path, output_dir: Path) -> None:
    raise NotImplementedError("No trained checkpoint exists yet -- nothing to run inference with.")
