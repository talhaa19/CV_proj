"""Tests for real mesh generation (marching cubes) and tumor-measurement
analytics -- no model inference involved, pure geometry on synthetic masks
with known analytical properties."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from oncoscope.evaluation.tumor_analytics import connected_components, is_axis_aligned, physical_dimensions_mm, spacing_from_affine, total_volume_mm3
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


def test_glb_roundtrip_handles_large_mesh_needing_32bit_indices(tmp_path):
    """Regression test for a real bug (2026-12-05 manual acceptance testing):
    write_glb used the invalid numpy dtype string "<I4" (numpy has no
    uppercase-I typecode) for the >65535-vertex branch, raising
    TypeError and turning into an HTTP 500 on any mesh large enough to
    need 32-bit indices -- e.g. a sizeable ED lesion region. No existing
    test exercised this branch since all other fixtures stay under the
    65535-vertex threshold."""
    from oncoscope.visualization.mesh import MeshResult

    vertices = np.zeros((4, 3), dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    mesh = MeshResult(vertices=vertices, faces=faces, vertex_count=70000, face_count=len(faces))
    out = write_glb(mesh, tmp_path / "large_mesh.glb")
    assert out.exists()
    assert out.read_bytes()[:4] == b"glTF"


def test_spacing_from_affine_matches_diagonal_for_axis_aligned_case():
    affine = np.diag([1.5, 2.0, 3.0, 1.0]).astype(float)
    assert spacing_from_affine(affine) == pytest.approx((1.5, 2.0, 3.0))
    assert is_axis_aligned(affine)


def test_spacing_from_affine_uses_column_norm_not_just_diagonal_for_oblique_case():
    """Regression test for a real bug: measurements/mesh generation used to
    read only abs(affine[i,i]) for spacing, which is wrong the moment the
    affine has any rotation. Column 0 here is (3, 4, 0) -- diagonal entry
    is 3, but the correct physical spacing for that axis is the vector's
    length, 5 (3-4-5 right triangle, easy to verify by hand)."""
    affine = np.eye(4)
    affine[:3, 0] = [3.0, 4.0, 0.0]
    affine[:3, 1] = [0.0, 1.0, 0.0]
    affine[:3, 2] = [0.0, 0.0, 1.0]
    spacing = spacing_from_affine(affine)
    assert spacing == pytest.approx((5.0, 1.0, 1.0))
    # the old, wrong computation would have reported (3.0, 1.0, 1.0) here
    assert spacing[0] != pytest.approx(float(abs(affine[0, 0])))


def test_is_axis_aligned_rejects_rotated_affine():
    affine = np.eye(4)
    affine[:3, 0] = [3.0, 4.0, 0.0]
    affine[:3, 1] = [-4.0, 3.0, 0.0]
    assert not is_axis_aligned(affine)


def test_is_axis_aligned_tolerates_tiny_floating_noise():
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    affine[0, 1] = 1e-8  # far below atol -- real NIfTI affines carry float rounding noise
    assert is_axis_aligned(affine)
