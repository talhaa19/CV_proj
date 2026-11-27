"""Generates clearly-synthetic NIfTI fixtures for testing oncoscope.validation.

These are NOT medical data and must never be used as research evidence --
see CLAUDE.md. Values are small arbitrary arrays, not derived from any real
scan, and every filename is prefixed "synthetic_" so it can never be mistaken
for a real patient record.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

FIXTURE_DIR = Path(__file__).parent


def _save(data: np.ndarray, affine: np.ndarray, path: Path) -> None:
    nib.save(nib.Nifti1Image(data.astype(np.float32), affine), str(path))


def make_good_pair(out_dir: Path = FIXTURE_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    shape = (8, 8, 8)
    rng = np.random.default_rng(0)

    modality_paths = {}
    for name in ["FLAIR", "T1w", "T1gd", "T2w"]:
        data = rng.uniform(0, 1, size=shape)
        p = out_dir / f"synthetic_patient001_{name}.nii.gz"
        _save(data, affine, p)
        modality_paths[name] = p

    label = rng.integers(0, 4, size=shape)  # valid MSD-style labels 0..3
    mask_path = out_dir / "synthetic_patient001_mask.nii.gz"
    _save(label, affine, mask_path)

    return {"modality_paths": modality_paths, "mask_path": mask_path, "affine": affine, "shape": shape}


def make_bad_affine_pair(out_dir: Path = FIXTURE_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    shape = (8, 8, 8)
    rng = np.random.default_rng(1)
    image_affine = np.diag([1.0, 1.0, 1.0, 1.0])
    mask_affine = np.diag([2.0, 1.0, 1.0, 1.0])  # deliberately mismatched

    image_path = out_dir / "synthetic_patient002_T1w.nii.gz"
    _save(rng.uniform(0, 1, size=shape), image_affine, image_path)
    mask_path = out_dir / "synthetic_patient002_mask.nii.gz"
    _save(rng.integers(0, 4, size=shape), mask_affine, mask_path)
    return {"image_path": image_path, "mask_path": mask_path}


def make_invalid_label_mask(out_dir: Path = FIXTURE_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    shape = (8, 8, 8)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    data = np.zeros(shape)
    data[0, 0, 0] = 99  # deliberately invalid label value
    path = out_dir / "synthetic_patient003_badlabel_mask.nii.gz"
    _save(data, affine, path)
    return path


def make_nonfinite_image(out_dir: Path = FIXTURE_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    shape = (8, 8, 8)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    data = np.zeros(shape)
    data[0, 0, 0] = np.nan
    data[0, 0, 1] = np.inf
    path = out_dir / "synthetic_patient004_nonfinite.nii.gz"
    _save(data, affine, path)
    return path
