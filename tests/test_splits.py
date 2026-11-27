"""Tests for deterministic, stratified, non-overlapping patient-level splits.
Synthetic patient IDs only -- this tests the SPLITTING LOGIC, not any real
cohort.
"""
from __future__ import annotations

from oncoscope.data_acquisition.splits import manifest_hash, stratified_patient_split, verify_no_overlap


def _synthetic_strata(n_per_stratum: int = 20):
    strata = {}
    for stratum in ["low", "medium", "high"]:
        for i in range(n_per_stratum):
            strata[f"{stratum}_patient_{i:03d}"] = stratum
    return strata


def test_split_covers_every_patient_exactly_once():
    strata = _synthetic_strata()
    split = stratified_patient_split(strata)
    all_assigned = split["train"] + split["val"] + split["test"]
    assert sorted(all_assigned) == sorted(strata.keys())
    assert len(all_assigned) == len(set(all_assigned))


def test_split_is_deterministic_across_runs():
    strata = _synthetic_strata()
    assert stratified_patient_split(strata, seed=7) == stratified_patient_split(strata, seed=7)


def test_different_seeds_can_produce_different_splits():
    strata = _synthetic_strata()
    assert stratified_patient_split(strata, seed=1) != stratified_patient_split(strata, seed=2)


def test_verify_no_overlap_passes_on_a_clean_split():
    verify_no_overlap(stratified_patient_split(_synthetic_strata()))  # should not raise


def test_verify_no_overlap_catches_an_injected_overlap():
    strata = _synthetic_strata()
    split = stratified_patient_split(strata)
    split["val"] = split["val"] + [split["train"][0]]  # deliberately inject an overlap
    try:
        verify_no_overlap(split)
        assert False, "expected ValueError for injected overlap"
    except ValueError:
        pass


def test_split_is_roughly_stratified_proportionally():
    strata = _synthetic_strata(n_per_stratum=20)
    split = stratified_patient_split(strata, train_frac=0.7, val_frac=0.15, test_frac=0.15)
    train_strata = [strata[pid] for pid in split["train"]]
    for stratum in ["low", "medium", "high"]:
        assert train_strata.count(stratum) == 14  # 0.7 * 20


def test_manifest_hash_is_stable_for_identical_split():
    split = stratified_patient_split(_synthetic_strata(), seed=5)
    assert manifest_hash(split) == manifest_hash(split)


def test_manifest_hash_changes_if_split_changes():
    strata = _synthetic_strata()
    split_a = stratified_patient_split(strata, seed=1)
    split_b = stratified_patient_split(strata, seed=2)
    assert manifest_hash(split_a) != manifest_hash(split_b)
