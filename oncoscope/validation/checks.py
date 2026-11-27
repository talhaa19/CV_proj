"""Dataset integrity checks for OncoScope manifests.

Operates on real NIfTI files via nibabel. Every function returns a
CheckResult rather than raising, so a validation run collects every failure
instead of stopping at the first. These checks test DATA, not models — they
have no notion of "research results" and must never be reported as such.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np


@dataclass
class CheckResult:
    check: str
    patient_id: str
    passed: bool
    detail: str = ""


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file_hash(path: Path, expected_sha256: str) -> CheckResult:
    actual = sha256_file(path)
    return CheckResult(
        "sha256_integrity", Path(path).name, actual == expected_sha256,
        f"expected={expected_sha256} actual={actual}",
    )


def duplicate_patient_ids(patient_ids: list[str]) -> CheckResult:
    seen: set[str] = set()
    dups: set[str] = set()
    for pid in patient_ids:
        if pid in seen:
            dups.add(pid)
        seen.add(pid)
    return CheckResult("duplicate_patient_ids", "ALL", not dups, f"duplicates={sorted(dups)}")


def _load(path: Path):
    img = nib.load(str(path))
    return img, img.get_fdata()


def image_mask_alignment(patient_id: str, image_path: Path, mask_path: Path, atol: float = 1e-3) -> CheckResult:
    img, _ = _load(image_path)
    mask, _ = _load(mask_path)
    shape_ok = img.shape[:3] == mask.shape[:3]
    affine_ok = np.allclose(img.affine, mask.affine, atol=atol)
    ok = shape_ok and affine_ok
    return CheckResult(
        "image_mask_alignment", patient_id, ok,
        f"shape_ok={shape_ok} affine_ok={affine_ok} img_shape={img.shape} mask_shape={mask.shape}",
    )


def cross_modality_affine_consistency(patient_id: str, modality_paths: dict[str, Path], atol: float = 1e-3) -> CheckResult:
    affines = {name: nib.load(str(p)).affine for name, p in modality_paths.items()}
    names = list(affines)
    ref = affines[names[0]]
    mismatched = [n for n in names[1:] if not np.allclose(affines[n], ref, atol=atol)]
    return CheckResult(
        "cross_modality_affine_consistency", patient_id, not mismatched,
        f"mismatched_modalities={mismatched}",
    )


def spacing_dimension_check(patient_id: str, path: Path, expected_spacing_range: tuple[float, float] = (0.1, 10.0)) -> CheckResult:
    img = nib.load(str(path))
    spacing = img.header.get_zooms()[:3]
    ok = all(expected_spacing_range[0] <= s <= expected_spacing_range[1] for s in spacing)
    return CheckResult("spacing_in_range", patient_id, ok, f"spacing={spacing}")


def missing_modality_flags(patient_id: str, modality_paths: dict[str, "Path | None"]) -> CheckResult:
    missing = [name for name, p in modality_paths.items() if p is None or not Path(p).exists()]
    # Missing modalities are an expected, tracked SIGNAL for the robustness objective,
    # not a data-quality bug -- this check always "passes"; detail carries the flags.
    return CheckResult("missing_modality_flags", patient_id, True, f"missing={missing}")


def label_integrity(patient_id: str, mask_path: Path, allowed_labels: set[int]) -> CheckResult:
    _, data = _load(mask_path)
    present = set(int(v) for v in np.unique(data))
    invalid = present - allowed_labels
    return CheckResult(
        "label_integrity", patient_id, not invalid,
        f"present={sorted(present)} invalid={sorted(invalid)} allowed={sorted(allowed_labels)}",
    )


def nonfinite_check(patient_id: str, path: Path) -> CheckResult:
    _, data = _load(path)
    n_bad = int((~np.isfinite(data)).sum())
    return CheckResult("nonfinite_values", patient_id, n_bad == 0, f"nonfinite_voxel_count={n_bad}")


def duplicate_content_detection(hashes_by_patient: dict[str, str]) -> CheckResult:
    seen: dict[str, str] = {}
    dups: list[tuple[str, str]] = []
    for pid, h in hashes_by_patient.items():
        if h in seen:
            dups.append((pid, seen[h]))
        else:
            seen[h] = pid
    return CheckResult("duplicate_content", "ALL", not dups, f"duplicate_pairs={dups}")


def tumor_volume_stats(patient_id: str, mask_path: Path, tumor_labels: set[int], voxel_volume_mm3: float) -> dict:
    _, data = _load(mask_path)
    tumor_voxels = int(np.isin(data, list(tumor_labels)).sum())
    return {
        "patient_id": patient_id,
        "tumor_voxel_count": tumor_voxels,
        "tumor_volume_mm3": tumor_voxels * voxel_volume_mm3,
    }
