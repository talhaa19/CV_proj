"""Balanced modality-combination sampling for AdaMM student training.

Real bug found and fixed (2026-12-05, independent audit, confirmed):
scripts/run_adamm_main_training.py previously hardcoded a single, fixed
missing-modality combination for every training step across all epochs
(and mislabeled it "missing-FLAIR" in a comment while actually zeroing
the T1 channel) -- see docs/handoff/ADAMM_TRAINING_AUDIT.md section 4.
Real coverage was 1 of the 15 non-empty modality combinations; the other
14 Adapter Bank entries never received gradient.

This module provides a small, deterministic, round-robin sampler over
all 15 combination ids (1..15, matching
oncoscope.models.adamm.backbone.modality_mask_to_combination_id's own
bitmask convention -- bit i set means modality i, in
oncoscope.preprocessing.adamm_transforms.PRETREAT_MODALITY_ORDER's order,
is PRESENT), plus the exact inverse of that function (id -> presence
mask) and a running per-combination usage counter so actual optimizer
updates per adapter can be reported, not assumed balanced.
"""
from __future__ import annotations

from oncoscope.models.adamm.backbone import N_MODALITIES, N_COMBINATIONS


def combination_id_to_mask(combination_id: int, n_modalities: int = N_MODALITIES) -> list[bool]:
    """Exact inverse of modality_mask_to_combination_id: bit i of
    combination_id set => modality i is present."""
    if not (1 <= combination_id <= 2 ** n_modalities - 1):
        raise ValueError(f"combination_id must be in [1, {2 ** n_modalities - 1}], got {combination_id}")
    return [bool(combination_id & (1 << i)) for i in range(n_modalities)]


class BalancedCombinationSampler:
    """Deterministic round-robin over combination ids 1..N_COMBINATIONS
    (inclusive, i.e. including the all-present "complete" combination,
    id = 2**n_modalities - 1). Over any run of N_COMBINATIONS consecutive
    calls, every combination is used exactly once -- so over a full
    training run of many steps, usage counts differ by at most 1 across
    all 15 combinations, not just "eventually roughly balanced"."""

    def __init__(self, n_modalities: int = N_MODALITIES, start_id: int = 1):
        self.n_modalities = n_modalities
        self.n_combinations = 2 ** n_modalities - 1
        if not (1 <= start_id <= self.n_combinations):
            raise ValueError(f"start_id must be in [1, {self.n_combinations}], got {start_id}")
        self._start_id = start_id
        self._next_id = start_id
        self.usage_counts: dict[int, int] = {i: 0 for i in range(1, self.n_combinations + 1)}

    def reset(self) -> None:
        """Rewinds the round-robin position back to start_id WITHOUT clearing
        usage_counts (2026-12-05/06, corrected-training directive, item 4):
        lets a caller re-run the exact same deterministic combination-id
        sequence from the beginning -- used by
        oncoscope.models.adamm.training._validate so the SAME validation
        patient (by position) is always evaluated under the SAME
        missing-modality combination every epoch, instead of the
        combination silently drifting depending on how many prior calls
        happened across earlier epochs. usage_counts is left intact so it
        still reports real cumulative optimizer-update coverage across the
        whole run when this sampler is also used for training steps
        (though in practice validation uses its OWN separate sampler
        instance, never shared with the training sampler -- see
        scripts/run_adamm_main_training.py's `_StudentCollate()` per
        loader)."""
        self._next_id = self._start_id

    def next_combination_id(self) -> int:
        combination_id = self._next_id
        self.usage_counts[combination_id] += 1
        self._next_id = combination_id + 1 if combination_id < self.n_combinations else 1
        return combination_id

    def next_mask(self) -> list[bool]:
        return combination_id_to_mask(self.next_combination_id(), self.n_modalities)
