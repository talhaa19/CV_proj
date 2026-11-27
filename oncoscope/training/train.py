"""Training loop, parameterized by a YAML config -- NOT executed in M1.

Mirrors the MONAI SupervisedTrainer pattern used by the reference bundle
(docs/research/myronenko_2018_segresnet_vae.md) so switching between the
reference SegResNet and the faithful SegResNetVAE is a config change, not a
rewrite. Intended to run on Colab GPU; local runs are CPU smoke tests only.
"""
from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def run_training(config_path: Path) -> None:
    raise NotImplementedError(
        "Training is out of scope for M1 by explicit instruction. This "
        "function is a placeholder for the training-loop structure described "
        "in notebooks/colab_setup.ipynb; wire it up only once training is "
        "separately authorized."
    )
