"""Real tumor measurements computed from an actual binary segmentation mask:
volumes, connected-component lesion counts, centroids, bounding boxes.
No measurement here is fabricated -- every number is derived from the mask
array passed in.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class LesionMeasurement:
    component_index: int
    voxel_count: int
    volume_mm3: float
    centroid: tuple[float, float, float]
    bbox_min: tuple[int, int, int]
    bbox_max: tuple[int, int, int]


def total_volume_mm3(mask: np.ndarray, voxel_volume_mm3: float) -> float:
    return float(mask.sum()) * voxel_volume_mm3


def connected_components(mask: np.ndarray, voxel_volume_mm3: float) -> list[LesionMeasurement]:
    labeled, n = ndimage.label(mask > 0)
    results = []
    for i in range(1, n + 1):
        coords = np.argwhere(labeled == i)
        voxel_count = len(coords)
        centroid = tuple(coords.mean(axis=0).tolist())
        bbox_min = tuple(coords.min(axis=0).tolist())
        bbox_max = tuple(coords.max(axis=0).tolist())
        results.append(
            LesionMeasurement(
                component_index=i,
                voxel_count=voxel_count,
                volume_mm3=voxel_count * voxel_volume_mm3,
                centroid=centroid,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
            )
        )
    return results


def physical_dimensions_mm(bbox_min: tuple[int, int, int], bbox_max: tuple[int, int, int], spacing: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple((bbox_max[i] - bbox_min[i] + 1) * spacing[i] for i in range(3))


def spacing_from_affine(affine: np.ndarray) -> tuple[float, float, float]:
    """Per-axis voxel spacing in mm: the norm of each column of the
    affine's 3x3 linear part, not just its diagonal. For a diagonal
    (axis-aligned) affine these are the same number -- `abs(affine[i,i])`
    IS the column norm when the other two entries in that column are zero
    -- so this is a strict correctness upgrade with no behavior change on
    the axis-aligned data this project has used so far, and the correct
    answer the moment a rotated/oblique affine shows up (the diagonal-only
    read silently reports the wrong spacing there instead of erroring)."""
    return tuple(float(np.linalg.norm(affine[:3, i])) for i in range(3))


def is_axis_aligned(affine: np.ndarray, atol: float = 1e-3) -> bool:
    """True if the affine's 3x3 linear part is diagonal (up to atol) --
    i.e. each array axis maps straight onto one physical (R/A/S) axis with
    no rotation or shear. The axial/sagittal/coronal plane<->array-axis
    convention this API uses (oncoscope.api.main.get_slice's `axis = {...}`
    mapping) is only valid when this holds; a genuinely oblique affine
    needs real multi-planar reformation (resampling onto R/A/S-aligned
    axes first), which this project does not implement, so callers must
    check this and reject rather than silently mislabel a slice."""
    linear = np.asarray(affine)[:3, :3]
    off_diagonal = linear - np.diag(np.diag(linear))
    return bool(np.allclose(off_diagonal, 0.0, atol=atol))
