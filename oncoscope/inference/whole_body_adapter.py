"""Architectural seam for whole-body PET/CT inference (CLAUDE.md scope item:
whole-body tumor detection). No autoPET data or checkpoint has been acquired
this session -- see docs/research/autopet_acquisition_plan.md for the exact
manual acquisition procedure. This module defines the adapter interface so
the API layer and future code have a real contract to call into, without
pretending inference is available.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class WholeBodyUnavailableError(RuntimeError):
    """Raised by every WholeBodyAdapter method until real PET/CT data and a
    compatible checkpoint are acquired. Never caught and silently replaced
    with a fabricated result."""


@dataclass
class WholeBodyAdapter:
    checkpoint_path: Path | None = None
    suv_normalization_params: dict | None = None

    def is_available(self) -> bool:
        return self.checkpoint_path is not None and self.checkpoint_path.exists()

    def run_inference(self, pet_path: Path, ct_path: Path):
        if not self.is_available():
            raise WholeBodyUnavailableError(
                "No whole-body PET/CT checkpoint acquired. Per "
                "docs/research/autopet_acquisition_plan.md: no preprocessed-NIfTI "
                "direct download exists for autoPET (DICOM + manual TCIA Data "
                "Retriever conversion only), and no publicly-acquirable subset "
                "can serve as provably-unseen data for the official baseline."
            )
        raise NotImplementedError("real PET/CT preprocessing + SUV normalization not implemented -- no data to develop/test against yet")
