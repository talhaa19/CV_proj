"""Real tumor-surface mesh extraction from predicted (or ground-truth)
segmentation masks via Marching Cubes, with correct voxel-spacing scaling
so the mesh is in physical (mm) coordinates matching the source scan's
affine. No decorative/fake geometry -- empty masks produce an explicit
"no surface" result, never a placeholder shape.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from skimage.measure import marching_cubes


@dataclass
class MeshResult:
    vertices: np.ndarray  # (N, 3) float32, physical mm coordinates
    faces: np.ndarray  # (M, 3) int32
    vertex_count: int
    face_count: int


class EmptySegmentationError(ValueError):
    pass


def extract_mesh(mask: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0), level: float = 0.5) -> MeshResult:
    if mask.sum() == 0:
        raise EmptySegmentationError("mask has no foreground voxels -- nothing to mesh")
    verts, faces, _normals, _values = marching_cubes(mask.astype(np.float32), level=level, spacing=spacing)
    return MeshResult(vertices=verts.astype(np.float32), faces=faces.astype(np.int32), vertex_count=len(verts), face_count=len(faces))


def write_glb(mesh: MeshResult, output_path: Path) -> Path:
    """Minimal, dependency-free glTF 2.0 binary (.glb) writer for a single
    triangle mesh -- avoids pulling in a full trimesh/pygltflib dependency
    for one export format."""
    import json
    import struct

    output_path.parent.mkdir(parents=True, exist_ok=True)

    positions = mesh.vertices.astype("<f4").tobytes()
    indices = mesh.faces.astype("<I4" if mesh.vertex_count > 65535 else "<u2")
    index_component_type = 5125 if mesh.vertex_count > 65535 else 5123
    indices_bytes = indices.tobytes()

    # pad indices buffer to 4-byte alignment for the following accessor
    pad = (-len(indices_bytes)) % 4
    indices_bytes_padded = indices_bytes + b"\x00" * pad

    buffer_bytes = positions + indices_bytes_padded
    pos_byte_length = len(positions)
    idx_byte_length = len(indices_bytes)

    gltf = {
        "asset": {"version": "2.0", "generator": "OncoScope3D mesh.py"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": mesh.vertex_count,
                "type": "VEC3",
                "min": mesh.vertices.min(axis=0).tolist(),
                "max": mesh.vertices.max(axis=0).tolist(),
            },
            {
                "bufferView": 1,
                "componentType": index_component_type,
                "count": mesh.face_count * 3,
                "type": "SCALAR",
            },
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos_byte_length, "target": 34962},
            {"buffer": 0, "byteOffset": pos_byte_length, "byteLength": idx_byte_length, "target": 34963},
        ],
        "buffers": [{"byteLength": len(buffer_bytes)}],
    }

    json_bytes = json.dumps(gltf).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_bytes += b" " * json_pad

    bin_pad = (-len(buffer_bytes)) % 4
    buffer_bytes_padded = buffer_bytes + b"\x00" * bin_pad

    with open(output_path, "wb") as f:
        total_length = 12 + 8 + len(json_bytes) + 8 + len(buffer_bytes_padded)
        f.write(b"glTF")
        f.write(struct.pack("<I", 2))
        f.write(struct.pack("<I", total_length))
        f.write(struct.pack("<I", len(json_bytes)))
        f.write(b"JSON")
        f.write(json_bytes)
        f.write(struct.pack("<I", len(buffer_bytes_padded)))
        f.write(b"BIN\x00")
        f.write(buffer_bytes_padded)

    return output_path
