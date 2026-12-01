"""Registry for the trained "improved" (missing-modality distillation
student) checkpoint, so submitting an improved/comparative inference job
automatically starts working the moment a real trained checkpoint is
imported -- without any other code change. Until then,
is_improved_checkpoint_available() is False and the API's improved/
comparative branches keep returning their existing structured failure
(oncoscope.api.main._run_job).

No improved checkpoint has been trained as of this commit (that requires
the Colab GPU cycle, notebooks/OncoScope3D_Final_GPU_Training.ipynb) --
this module only defines where one WOULD live and how it gets imported
once one exists. See tests/test_model_registry.py for the import
mechanism's own correctness, verified with a fake-but-structurally-valid
checkpoint, not a real trained one.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch

from oncoscope.models.baseline.segresnet_reference import build_reference_segresnet

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def improved_checkpoint_dir() -> Path:
    override = os.environ.get("ONCOSCOPE_IMPROVED_CHECKPOINT_DIR")
    return Path(override) if override else PROJECT_ROOT / "data" / "checkpoints" / "improved_student"


def improved_checkpoint_path() -> Path:
    return improved_checkpoint_dir() / "model.pt"


def improved_checkpoint_metadata_path() -> Path:
    return improved_checkpoint_dir() / "metadata.json"


def is_improved_checkpoint_available() -> bool:
    return improved_checkpoint_path().exists()


class IncompatibleCheckpointError(ValueError):
    pass


@dataclass
class ImportResult:
    checkpoint_path: Path
    metadata_path: Path
    metadata: dict


def import_improved_checkpoint(source_state_dict_path: Path, metadata: dict | None = None) -> ImportResult:
    """Validates `source_state_dict_path` strictly loads into the same
    architecture the baseline/teacher use (build_reference_segresnet --
    the distillation student shares this exact architecture, see
    oncoscope/models/improved/distillation.py), then copies it into the
    canonical improved-checkpoint location. Never accepts a checkpoint
    that doesn't strictly match -- a silently-partial load would make
    "improved" mode return wrong predictions instead of failing loudly.

    `metadata` (e.g. the GPU notebook's provenance.json contents --
    training config, patch size, seed, parent split hash) is stored
    alongside for provenance; this is what lets /api/v1/system/model-
    registry report real training details instead of just "a file
    exists"."""
    state_dict = torch.load(source_state_dict_path, map_location="cpu", weights_only=True)
    probe = build_reference_segresnet()
    result = probe.load_state_dict(state_dict, strict=True)  # raises RuntimeError on any mismatch; strict=True never silently drops keys
    if result.missing_keys or result.unexpected_keys:
        raise IncompatibleCheckpointError(f"missing={result.missing_keys} unexpected={result.unexpected_keys}")

    target_dir = improved_checkpoint_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = improved_checkpoint_path()
    torch.save(state_dict, target_path)

    full_metadata = {
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "source_path": str(source_state_dict_path),
        **(metadata or {}),
    }
    metadata_path = improved_checkpoint_metadata_path()
    metadata_path.write_text(json.dumps(full_metadata, indent=2))
    return ImportResult(checkpoint_path=target_path, metadata_path=metadata_path, metadata=full_metadata)


def load_improved_model() -> torch.nn.Module:
    if not is_improved_checkpoint_available():
        raise FileNotFoundError(f"no improved checkpoint at {improved_checkpoint_path()}")
    model = build_reference_segresnet()
    state_dict = torch.load(improved_checkpoint_path(), map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model
