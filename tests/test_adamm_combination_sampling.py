"""Regression tests for the balanced modality-combination sampler
(independent audit, 2026-12-05, item 1) -- confirms all 15 non-empty
combinations are actually used, in a deterministic, balanced order, and
that the id<->mask mapping is a real inverse of
oncoscope.models.adamm.backbone.modality_mask_to_combination_id."""
from __future__ import annotations

import pytest

from oncoscope.models.adamm.backbone import N_COMBINATIONS, N_MODALITIES, modality_mask_to_combination_id
from oncoscope.models.adamm.combination_sampling import BalancedCombinationSampler, combination_id_to_mask


def test_all_15_combination_ids_are_valid_and_distinct():
    ids = set(range(1, N_COMBINATIONS + 1))
    assert len(ids) == 15


@pytest.mark.parametrize("combination_id", list(range(1, N_COMBINATIONS + 1)))
def test_combination_id_to_mask_is_the_real_inverse_of_mask_to_id(combination_id):
    mask = combination_id_to_mask(combination_id)
    assert len(mask) == N_MODALITIES
    assert modality_mask_to_combination_id(mask) == combination_id


def test_combination_id_to_mask_rejects_zero_and_out_of_range():
    with pytest.raises(ValueError):
        combination_id_to_mask(0)
    with pytest.raises(ValueError):
        combination_id_to_mask(N_COMBINATIONS + 1)


def test_sampler_covers_all_15_combinations_exactly_once_per_cycle():
    sampler = BalancedCombinationSampler()
    seen = [sampler.next_combination_id() for _ in range(N_COMBINATIONS)]
    assert sorted(seen) == list(range(1, N_COMBINATIONS + 1))


def test_sampler_usage_counts_stay_balanced_across_many_cycles():
    sampler = BalancedCombinationSampler()
    n_steps = N_COMBINATIONS * 9 + 2  # not an exact multiple -- the realistic 137-steps/epoch case
    for _ in range(n_steps):
        sampler.next_combination_id()
    counts = sampler.usage_counts
    assert sum(counts.values()) == n_steps
    assert max(counts.values()) - min(counts.values()) <= 1


def test_sampler_is_deterministic_across_separate_instances():
    a = BalancedCombinationSampler()
    b = BalancedCombinationSampler()
    seq_a = [a.next_combination_id() for _ in range(30)]
    seq_b = [b.next_combination_id() for _ in range(30)]
    assert seq_a == seq_b


def test_sampler_includes_the_complete_modality_combination():
    sampler = BalancedCombinationSampler()
    seen = {sampler.next_combination_id() for _ in range(N_COMBINATIONS)}
    assert (2 ** N_MODALITIES - 1) in seen  # all bits set = all modalities present = "complete"
