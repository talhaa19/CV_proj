"""Validation-calibrated spatial refinement of AdaMM segmentations.

Post-processing only. It never retrains or changes model weights, never adds
a tumor voxel and never relabels one: every step either keeps a predicted
voxel with its class or sets it to background.

Two optional steps, applied in this order:

1. Anatomical foreground masking. Pretreat-MetsToBrain-Masks volumes are
   skull-stripped, so voxels where every available modality is exactly zero
   lie outside the brain. Predictions there are removed. Holes inside the
   foreground are filled first, so a zero-valued voxel inside the brain is
   never treated as outside it.
2. Class-aware connected-component filtering. Whole-tumor components (the
   union of NET, ED and ET, 26-connectivity) are measured in mm^3 from the
   voxel spacing. A component that contains NET or ET voxels, i.e. a
   possible lesion core, is removed only when it is smaller than
   `core_min_volume_mm3`; a component made only of ED voxels is removed when
   it is smaller than `edema_min_volume_mm3`. Whole components are removed,
   so the classes inside a kept component never change and no hole is
   punched into a lesion. 26-connectivity keeps a diagonally touching
   fragment attached to its lesion, which removes less than 6-connectivity
   would.

The thresholds are chosen on validation patients only
(scripts/run_spatial_refinement_evaluation.py) and then frozen.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import ndimage

CLASS_NAMES = ("NET", "ED", "ET")  # channel order of AdaMMInferenceResult.binary_masks
_CORE_CHANNELS = [0, 2]  # NET and ET
_FULL_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


@dataclass(frozen=True)
class RefinementConfig:
    name: str
    foreground_mask: bool = True
    core_min_volume_mm3: float = 0.0
    edema_min_volume_mm3: float = 0.0

    def __post_init__(self) -> None:
        for value in (self.core_min_volume_mm3, self.edema_min_volume_mm3):
            if not math.isfinite(value) or value < 0:
                raise ValueError("volume thresholds must be finite and >= 0 mm^3")

    @property
    def filters_components(self) -> bool:
        return self.core_min_volume_mm3 > 0 or self.edema_min_volume_mm3 > 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RefinementReport:
    config: dict
    voxel_volume_mm3: float
    voxels_before: dict
    voxels_after: dict
    removed_outside_foreground_voxels: dict
    n_components_considered: int  # 26-connected whole-tumor components after foreground masking
    removed_components: list = field(default_factory=list)
    latency_seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def anatomical_foreground(modalities: Iterable[np.ndarray]) -> np.ndarray:
    """Union of nonzero voxels over the available modalities, with interior
    holes filled. Pass only the modalities that were actually supplied: a
    missing modality is zero-filled before inference and carries no anatomy."""
    arrays = [np.asarray(m) for m in modalities]
    if not arrays:
        raise ValueError("at least one modality is required to estimate the foreground")
    shape = arrays[0].shape
    foreground = np.zeros(shape, dtype=bool)
    for array in arrays:
        if array.shape != shape:
            raise ValueError(f"modality shapes differ: {array.shape} vs {shape}")
        foreground |= array != 0
    return ndimage.binary_fill_holes(foreground)


def _validate_masks(masks: np.ndarray) -> None:
    if masks.ndim != 4 or masks.shape[0] != len(CLASS_NAMES):
        raise ValueError(f"expected (3, H, W, D) NET/ED/ET masks, got shape {masks.shape}")
    if not np.isin(masks, (0, 1)).all():
        raise ValueError("masks must be binary (0/1)")
    if (masks.sum(axis=0, dtype=np.uint8) > 1).any():
        raise ValueError("NET/ED/ET masks overlap; refinement expects mutually exclusive classes")


def refine_segmentation(
    binary_masks: np.ndarray,
    foreground: np.ndarray | None,
    voxel_volume_mm3: float,
    config: RefinementConfig,
) -> tuple[np.ndarray, RefinementReport]:
    """Returns (refined masks, report). `binary_masks` is (3, H, W, D) binary
    and mutually exclusive, as produced by run_adamm_inference; it is never
    modified. `foreground` may be None only when the configuration does not
    use foreground masking."""
    start = time.perf_counter()
    masks = np.asarray(binary_masks)
    _validate_masks(masks)
    if not math.isfinite(voxel_volume_mm3) or voxel_volume_mm3 <= 0:
        raise ValueError(f"voxel volume must be positive, got {voxel_volume_mm3}")

    refined = masks.astype(np.uint8, copy=True)
    voxels_before = {name: int(refined[i].sum()) for i, name in enumerate(CLASS_NAMES)}
    removed_outside = {name: 0 for name in CLASS_NAMES}

    if config.foreground_mask:
        if foreground is None:
            raise ValueError(f"configuration {config.name!r} needs the anatomical foreground")
        inside = np.asarray(foreground, dtype=bool)
        if inside.shape != refined.shape[1:]:
            raise ValueError(f"foreground shape {inside.shape} does not match masks {refined.shape[1:]}")
        if not inside.any():
            raise ValueError("the anatomical foreground is empty; check the input volumes")
        outside = ~inside
        for i, name in enumerate(CLASS_NAMES):
            removed_outside[name] = int(np.count_nonzero(refined[i][outside]))
        refined[:, outside] = 0

    labels, n_components = ndimage.label(refined.any(axis=0), structure=_FULL_CONNECTIVITY)
    removed_components: list[dict] = []
    if config.filters_components and n_components:
        flat = labels.ravel()
        sizes = np.bincount(flat, minlength=n_components + 1)
        has_core = np.bincount(flat, weights=refined[_CORE_CHANNELS].any(axis=0).ravel(), minlength=n_components + 1) > 0
        volumes = sizes * voxel_volume_mm3
        drop = np.where(has_core, volumes < config.core_min_volume_mm3, volumes < config.edema_min_volume_mm3)
        drop[0] = False  # label 0 is background
        if drop.any():
            class_voxels = [np.bincount(flat, weights=refined[i].ravel(), minlength=n_components + 1) for i in range(len(CLASS_NAMES))]
            for index in np.flatnonzero(drop):
                removed_components.append({
                    "kind": "core" if has_core[index] else "edema_only",
                    "voxel_count": int(sizes[index]),
                    "volume_mm3": float(volumes[index]),
                    "class_voxels": {name: int(class_voxels[i][index]) for i, name in enumerate(CLASS_NAMES)},
                })
            refined[:, drop[labels]] = 0

    report = RefinementReport(
        config=config.to_dict(),
        voxel_volume_mm3=float(voxel_volume_mm3),
        voxels_before=voxels_before,
        voxels_after={name: int(refined[i].sum()) for i, name in enumerate(CLASS_NAMES)},
        removed_outside_foreground_voxels=removed_outside,
        n_components_considered=int(n_components),
        removed_components=removed_components,
        latency_seconds=time.perf_counter() - start,
    )
    return refined, report


def masks_to_label_map(masks: np.ndarray) -> np.ndarray:
    """(3, H, W, D) mutually exclusive masks -> (H, W, D) labels 0..3 (1=NET, 2=ED, 3=ET)."""
    masks = np.asarray(masks)
    _validate_masks(masks)
    return (masks[0] * 1 + masks[1] * 2 + masks[2] * 3).astype(np.uint8)


def label_map_to_masks(label_map: np.ndarray) -> np.ndarray:
    label_map = np.asarray(label_map)
    if not np.isin(label_map, (0, 1, 2, 3)).all():
        raise ValueError("label map values must be 0..3")
    return np.stack([(label_map == value).astype(np.uint8) for value in (1, 2, 3)], axis=0)


SELECTED_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "spatial_refinement_selected.json"


def load_selected_config(path: Path = SELECTED_CONFIG_PATH) -> tuple[RefinementConfig, dict]:
    """The configuration frozen by the validation phase, plus the record that
    froze it (protocol hash, validation summary, test verdict when present)."""
    record = json.loads(Path(path).read_text())
    return RefinementConfig(**record["selected"]["config"]), record
