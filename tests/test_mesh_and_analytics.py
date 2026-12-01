"""Tests for real mesh generation (marching cubes) and tumor-measurement
analytics -- no model inference involved, pure geometry on synthetic masks
with known analytical properties."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from oncoscope.evaluation.tumor_analytics import connected_components, physical_dimensions_mm, total_volume_mm3
from oncoscope.visualization.mesh import EmptySegmentationError, extract_mesh, write_glb


def test_total_volume_known_cube():
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[5:15, 5:15, 5:15] = 1  # 10^3 = 1000 voxels
    assert total_volume_mm3(mask, voxel_volume_mm3=2.0) == 2000.0


def test_connected_components_counts_separate_lesions():
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[1:3, 1:3, 1:3] = 1
    mask[15:18, 15:18, 15:18] = 1
    lesions = connected_components(mask, voxel_volume_mm3=1.0)
    assert len(lesions) == 2
    voxel_counts = sorted(l.voxel_count for l in lesions)
    assert voxel_counts == [8, 27]


def test_physical_dimensions_respects_spacing():
    dims = physical_dimensions_mm((0, 0, 0), (9, 9, 9), spacing=(2.0, 2.0, 2.0))
    assert dims == (20.0, 20.0, 20.0)


def test_mesh_from_known_cube_has_plausible_vertex_count():
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[5:15, 5:15, 5:15] = 1
    mesh = extract_mesh(mask, spacing=(1.0, 1.0, 1.0))
    assert mesh.vertex_count > 0
    assert mesh.face_count > 0
    # vertices should be bounded within (and near) the cube's physical extent
    assert mesh.vertices.min() >= 4.0
    assert mesh.vertices.max() <= 16.0


def test_empty_mask_raises_not_fake_geometry():
    with pytest.raises(EmptySegmentationError):
        extract_mesh(np.zeros((10, 10, 10)))


def test_glb_roundtrip_writes_valid_header(tmp_path):
    mask = np.zeros((16, 16, 16), dtype=np.uint8)
    mask[4:12, 4:12, 4:12] = 1
    mesh = extract_mesh(mask)
    out = write_glb(mesh, tmp_path / "mesh.glb")
    assert out.exists()
    header = out.read_bytes()[:4]
    assert header == b"glTF"
