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
