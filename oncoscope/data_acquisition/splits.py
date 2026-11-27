"""Deterministic, stratified patient-level train/val/test splitting.

Operates on patient IDs plus a stratification value per patient (e.g. tumor
volume tertile) -- never on slices or scans, so no single patient can ever
appear in more than one split by construction.
"""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict


def stratified_patient_split(
    patient_strata: dict[str, str],
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, list[str]]:
    """patient_strata: {patient_id: stratum_label}. Splits each stratum
    proportionally so the overall ratio holds even though strata sizes
    differ; shuffling is seeded for determinism."""
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train/val/test fractions must sum to 1.0")

    by_stratum: dict[str, list[str]] = defaultdict(list)
    for pid, stratum in patient_strata.items():
        by_stratum[stratum].append(pid)

    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []

    for stratum, ids in sorted(by_stratum.items()):
        rng = random.Random(seed)
        shuffled = sorted(ids)  # sort first so the shuffle is deterministic regardless of input order
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = round(n * train_frac)
        n_val = round(n * val_frac)
        train_ids.extend(shuffled[:n_train])
        val_ids.extend(shuffled[n_train : n_train + n_val])
        test_ids.extend(shuffled[n_train + n_val :])

    return {"train": sorted(train_ids), "val": sorted(val_ids), "test": sorted(test_ids)}


def verify_no_overlap(split: dict[str, list[str]]) -> None:
    train, val, test = set(split["train"]), set(split["val"]), set(split["test"])
    overlaps = {"train_val": train & val, "train_test": train & test, "val_test": val & test}
    bad = {k: v for k, v in overlaps.items() if v}
    if bad:
        raise ValueError(f"patient overlap between splits: {bad}")


def manifest_hash(split: dict[str, list[str]]) -> str:
    serialized = "|".join(f"{k}:{','.join(v)}" for k, v in sorted(split.items()))
    return hashlib.sha256(serialized.encode()).hexdigest()
