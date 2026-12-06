"""Build the landing-page brain surface from the patient's own MRI.

Source: BraTS-MET-00090-000 from Pretreat-MetsToBrain-Masks (CC BY 4.0). These
are the same validation case and the same files that deployed AdaMM job
09a55765 analysed. Each file's sha256 is checked against
public/visual-kit/adamm/provenance.json before use.

Outputs, all in frontend/public/visual-kit/adamm/brain/:
  anatomy-surface.glb  brain surface reconstructed from the T1Gd MRI. This is
                       anatomy for presentation, not a model output.
  ed-prediction.glb    byte-identical copy of the AdaMM ED mesh for the same
                       job, checked against the backend's own extract_mesh().
  provenance.json      source hashes, parameters, counts and output hashes.

The script only reads from the dataset, the backend database and the
artifacts folder. It never runs inference and never writes there.

Run from the repository root:
    .venv\\Scripts\\python.exe frontend\\scripts\\generate-brain-surface.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from skimage.filters import threshold_multiotsu
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CASE = "BraTS-MET-00090-000"
JOB = "09a55765-1cbc-433f-916f-0b89545d5cb8"
SOURCE_DIR = ROOT / "data/raw/pretreat_metstobrain_masks/Pretreat-MetsToBrain-Masks" / CASE
ADAMM_PROVENANCE = ROOT / "frontend/public/visual-kit/adamm/provenance.json"
ED_ARTIFACT = ROOT / "artifacts/adamm_cpu/visualization_assets/ED_mesh.glb"
OUT = ROOT / "frontend/public/visual-kit/adamm/brain"

SUFFIX = {"T1": "t1n", "T1Gd": "t1c", "T2": "t2w", "FLAIR": "t2f"}
SURFACE_MODALITY = "T1Gd"  # the only 3D isotropic acquisition for this case
NORMALISE_PERCENTILES = (0.5, 99.5)
BIAS_SIGMA_MM = 12.0
SMOOTH_SIGMA_MM = 0.75
LEVEL_GM_TO_WM_FRACTION = 0.15
TAUBIN_ITERATIONS = 14
TARGET_VERTICES = 40000
AO_SCALES_MM = ((2.0, 0.5), (5.0, 0.35), (10.0, 0.15))
AO_MIN = 0.36


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# --------------------------------------------------------------------------- volume


def verified_sources() -> tuple[dict[str, Path], dict]:
    provenance = json.loads(ADAMM_PROVENANCE.read_text(encoding="utf-8"))
    assert provenance["case_id"] == CASE and provenance["job_id"] == JOB
    paths = {}
    for modality, suffix in SUFFIX.items():
        path = SOURCE_DIR / f"{CASE}-{suffix}.nii.gz"
        digest = sha256(path)
        if digest != provenance["source_sha256"][modality]:
            raise SystemExit(f"{path.name}: sha256 {digest} does not match the AdaMM job's {modality} input")
        paths[modality] = path
    return paths, provenance


def anatomical_field(volume: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, dict]:
    """Return a smoothed tissue-intensity field, its iso level, and the filled solid.

    The level sits slightly above the grey-matter mean, between grey and white
    matter. That keeps the cortex closed while still following the sulci.
    """
    foreground = volume > 0  # BraTS volumes are skull-stripped; background is exactly 0
    lo, hi = np.percentile(volume[foreground], NORMALISE_PERCENTILES)
    norm = np.clip((volume - lo) / (hi - lo), 0, 1)
    norm[~foreground] = 0

    # Four intensity classes: CSF, grey matter, white matter, and contrast
    # enhancement (dural sinuses, falx, tentorium, vessels). Treating the
    # enhancing class as non-tissue opens the interhemispheric fissure and
    # separates cerebrum from cerebellum.
    c1, _c2, c3 = threshold_multiotsu(norm[foreground], classes=4)
    enhancing = foreground & (norm > c3)
    parenchyma = foreground & (norm > c1) & ~enhancing

    # Remove slow coil-sensitivity shading: divide by the local parenchyma mean.
    num = ndi.gaussian_filter(np.where(parenchyma, norm, 0).astype(np.float32), BIAS_SIGMA_MM)
    den = ndi.gaussian_filter(parenchyma.astype(np.float32), BIAS_SIGMA_MM)
    bias = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 1.0)
    bias /= np.median(bias[parenchyma])
    corrected = np.where(foreground, norm / np.maximum(bias, 0.2), 0)

    tissue_values = corrected[foreground & ~enhancing]
    k1, k2, _k3 = threshold_multiotsu(tissue_values, classes=4)
    csf_mean = float(tissue_values[tissue_values <= k1].mean())
    gm_mean = float(tissue_values[(tissue_values > k1) & (tissue_values <= k2)].mean())
    wm_mean = float(tissue_values[tissue_values > k2].mean())
    level = gm_mean + LEVEL_GM_TO_WM_FRACTION * (wm_mean - gm_mean)

    field = ndi.gaussian_filter(np.where(foreground & ~enhancing, corrected, 0).astype(np.float32), SMOOTH_SIGMA_MM)
    tissue = field > level
    labels, _ = ndi.label(tissue)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    tissue = labels == sizes.argmax()
    solid = ndi.binary_fill_holes(tissue)
    # Enclosed cavities would otherwise become hidden inner surfaces.
    field = np.where(solid & ~tissue, np.maximum(field, level + 0.1), field)
    field[~ndi.binary_dilation(solid, iterations=2)] = 0

    stats = {
        "normalise_percentiles": list(NORMALISE_PERCENTILES),
        "enhancing_threshold_normalised": round(float(c3), 4),
        "bias_sigma_mm": BIAS_SIGMA_MM,
        "class_means_bias_corrected": {"csf": round(csf_mean, 4), "grey_matter": round(gm_mean, 4), "white_matter": round(wm_mean, 4)},
        "smooth_sigma_mm": SMOOTH_SIGMA_MM,
        "iso_level": round(float(level), 4),
        "iso_level_rule": f"grey-matter mean + {LEVEL_GM_TO_WM_FRACTION} x (white-matter mean - grey-matter mean)",
        "solid_voxels": int(solid.sum()),
    }
    return field, float(level), solid, stats


# --------------------------------------------------------------------------- mesh helpers


def edge_list(faces: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges.sort(axis=1)
    keys, counts = np.unique(edges[:, 0].astype(np.int64) * n + edges[:, 1], return_counts=True)
    return np.stack([keys // n, keys % n], axis=1), counts


def adjacency(edges: np.ndarray, n: int) -> sparse.csr_matrix:
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    return sparse.csr_matrix((np.ones(len(rows), np.int32), (rows, cols)), shape=(n, n))


def vertex_face_index(faces: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    flat = faces.ravel()
    order = np.argsort(flat, kind="stable")
    ptr = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(flat, minlength=n), out=ptr[1:])
    return ptr, order // 3


def scatter_rows(index: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n, values.shape[1]))
    for column in range(values.shape[1]):
        out[:, column] = np.bincount(index, weights=values[:, column], minlength=n)
    return out


def face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = vertices[faces[:, 0]]
    return np.cross(vertices[faces[:, 1]] - v0, vertices[faces[:, 2]] - v0)


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    fn = face_normals(vertices, faces)  # length = 2 x area, so this is area-weighted
    normals = sum(scatter_rows(faces[:, c], fn, len(vertices)) for c in range(3))
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def largest_component(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges, _ = edge_list(faces, len(vertices))
    _, labels = connected_components(adjacency(edges, len(vertices)), directed=False)
    keep_vertex = labels == np.bincount(labels).argmax()
    return compact(vertices, faces[keep_vertex[faces[:, 0]]])


def compact(vertices: np.ndarray, faces: np.ndarray, *extra: np.ndarray):
    used = np.zeros(len(vertices), bool)
    used[faces.ravel()] = True
    remap = np.cumsum(used) - 1
    result = (vertices[used], remap[faces]) + tuple(array[used] for array in extra)
    return result


def taubin(vertices: np.ndarray, faces: np.ndarray, iterations: int, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Volume-preserving smoothing: removes marching-cubes terracing without shrinking."""
    edges, _ = edge_list(faces, len(vertices))
    a = adjacency(edges, len(vertices)).astype(np.float64)
    degree = np.asarray(a.sum(axis=1)).ravel()
    w = sparse.diags(1.0 / np.maximum(degree, 1)) @ a
    v = vertices.copy()
    for _ in range(iterations):
        v = v + lam * (w @ v - v)
        v = v + mu * (w @ v - v)
    return v


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


# --------------------------------------------------------------------------- decimation


def vertex_quadrics(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    fn = face_normals(vertices, faces)
    double_area = np.linalg.norm(fn, axis=1)
    unit = np.divide(fn, double_area[:, None], out=np.zeros_like(fn), where=double_area[:, None] > 1e-12)
    plane = np.concatenate([unit, -np.einsum("ij,ij->i", unit, vertices[faces[:, 0]])[:, None]], axis=1)
    k = (plane[:, :, None] * plane[:, None, :] * (0.5 * double_area)[:, None, None]).reshape(len(faces), 16)
    return sum(scatter_rows(faces[:, c], k, len(vertices)) for c in range(3)).reshape(-1, 4, 4)


def quadric_cost(q: np.ndarray, points: np.ndarray) -> np.ndarray:
    h = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    return np.maximum(np.einsum("ki,kij,kj->k", h, q, h), 0.0)


def collapse_targets(q: np.ndarray, vertices: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qe = q[edges[:, 0]] + q[edges[:, 1]]
    a, b = qe[:, :3, :3], qe[:, :3, 3]
    va, vb = vertices[edges[:, 0]], vertices[edges[:, 1]]
    mid = 0.5 * (va + vb)
    trace = np.einsum("kii->k", a)
    well_posed = np.abs(np.linalg.det(a)) > 1e-4 * (trace / 3.0) ** 3
    target = mid.copy()
    if well_posed.any():
        target[well_posed] = np.linalg.solve(a[well_posed], -b[well_posed][..., None])[..., 0]
    length = np.linalg.norm(va - vb, axis=1)
    fallback = ~well_posed | (np.linalg.norm(target - mid, axis=1) > length)
    if fallback.any():
        options = np.stack([va[fallback], vb[fallback], mid[fallback]], axis=1)
        costs = np.stack([quadric_cost(qe[fallback], options[:, i]) for i in range(3)], axis=1)
        target[fallback] = options[np.arange(len(options)), costs.argmin(axis=1)]
    return target, quadric_cost(qe, target)


def collapse_keeps_shape(vertices, faces, fn, vf_ptr, vf_face, edges, targets, min_cos=0.2, min_quality=0.05):
    """Reject collapses that flip a neighbouring face or create a sliver."""
    ok = np.ones(len(edges), bool)
    for side in (0, 1):
        w = edges[:, side]
        count = vf_ptr[w + 1] - vf_ptr[w]
        edge_id = np.repeat(np.arange(len(edges)), count)
        offset = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        face_id = vf_face[np.repeat(vf_ptr[w], count) + offset]
        tri = faces[face_id]
        has_u = tri == edges[edge_id, 0][:, None]
        has_v = tri == edges[edge_id, 1][:, None]
        disappearing = has_u.any(axis=1) & has_v.any(axis=1)
        p = np.where((has_u | has_v)[..., None], targets[edge_id][:, None, :], vertices[tri])
        new = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        new_len = np.linalg.norm(new, axis=1)
        old = fn[face_id]
        cos = np.einsum("ij,ij->i", new, old) / np.maximum(new_len * np.linalg.norm(old, axis=1), 1e-20)
        sq = sum(((p[:, (i + 1) % 3] - p[:, i]) ** 2).sum(axis=1) for i in range(3))
        quality = 2.0 * np.sqrt(3.0) * new_len / np.maximum(sq, 1e-20)
        bad = ~disappearing & ((cos < min_cos) | (quality < min_quality))
        ok &= np.bincount(edge_id[bad], minlength=len(edges)) == 0
    return ok


def decimate(vertices: np.ndarray, faces: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Garland-Heckbert quadric edge collapse, applied in independent batches.

    Each pass scores every interior edge that passes the link condition,
    then collapses the cheapest edges whose 1-rings do not overlap. Because
    those 1-rings are disjoint, every per-edge check stays valid when the
    whole batch is applied at once. Quadrics accumulate across passes, so
    error is always measured against the original surface.
    """
    v = vertices.astype(np.float64).copy()
    f = faces.astype(np.int64).copy()
    q = vertex_quadrics(v, f)
    passes = 0
    while len(v) > target:
        n = len(v)
        edges, counts = edge_list(f, n)
        a = adjacency(edges, n)
        boundary = np.zeros(n, bool)
        boundary[edges[counts != 2].ravel()] = True
        common = np.asarray((a @ a)[edges[:, 0], edges[:, 1]]).ravel()
        candidate = (counts == 2) & ~boundary[edges[:, 0]] & ~boundary[edges[:, 1]] & (common == 2)
        edges = edges[candidate]
        targets, cost = collapse_targets(q, v, edges)
        # A pass can accept at most about n/12 collapses (each locks two
        # 1-rings), so the cheapest 200k candidates are always enough.
        order = np.argsort(cost, kind="stable")[:200000]
        edges, targets = edges[order], targets[order]
        vf_ptr, vf_face = vertex_face_index(f, n)
        fn = face_normals(v, f)
        keep = np.concatenate([
            collapse_keeps_shape(v, f, fn, vf_ptr, vf_face, edges[i:i + 50000], targets[i:i + 50000])
            for i in range(0, len(edges), 50000)
        ])
        edges, targets = edges[keep], targets[keep]

        locked = np.zeros(n, bool)
        chosen = []
        budget = n - target
        ptr, nbr = a.indptr, a.indices
        for i, (u, w) in enumerate(edges.tolist()):
            if locked[u] or locked[w]:
                continue
            chosen.append(i)
            locked[nbr[ptr[u]:ptr[u + 1]]] = True
            locked[nbr[ptr[w]:ptr[w + 1]]] = True
            locked[u] = locked[w] = True
            if len(chosen) >= budget:
                break
        if not chosen:
            break
        chosen = np.asarray(chosen)
        u, w = edges[chosen, 0], edges[chosen, 1]
        v[u] = targets[chosen]
        q[u] += q[w]
        remap = np.arange(n)
        remap[w] = u
        f = remap[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
        f = f[np.sort(first)]
        v, f, q = compact(v, f, q)
        passes += 1
    return v, f, passes


# --------------------------------------------------------------------------- shading + export


def ambient_occlusion(vertices: np.ndarray, normals: np.ndarray, solid: np.ndarray) -> tuple[np.ndarray, dict]:
    """Volumetric obscurance: how much brain tissue surrounds each vertex.

    Vertices deep in a sulcus are surrounded by tissue and come out darker;
    gyral crowns come out lighter. It is computed from the same filled solid
    the surface was cut from, so it adds shading and no structure.
    """
    occupancy = np.zeros(len(vertices))
    for sigma, weight in AO_SCALES_MM:
        blurred = ndi.gaussian_filter(solid.astype(np.float32), sigma)
        probe = vertices + normals * (0.5 * sigma)
        occupancy += weight * ndi.map_coordinates(blurred, probe.T, order=1, mode="nearest")
    lo, hi = np.percentile(occupancy, [5, 98])
    t = np.clip((occupancy - lo) / (hi - lo), 0, 1)
    ao = 1.0 - (1.0 - AO_MIN) * t ** 1.2
    return ao, {"scales_mm_and_weights": [list(s) for s in AO_SCALES_MM], "normalise_percentiles": [5, 98], "minimum": AO_MIN}


def write_surface_glb(path: Path, vertices: np.ndarray, normals: np.ndarray, ao: np.ndarray, faces: np.ndarray, extras: dict) -> None:
    """glTF 2.0 binary with POSITION (float), NORMAL (int8 normalised,
    KHR_mesh_quantization), COLOR_0 (baked shading) and uint16 indices."""
    assert len(vertices) <= 65535, "uint16 indices need at most 65535 vertices"
    positions = vertices.astype("<f4")
    packed_normals = np.zeros((len(normals), 4), np.int8)
    packed_normals[:, :3] = np.clip(np.round(normals * 127), -127, 127)
    shade = np.clip(np.round(ao * 255), 0, 255).astype(np.uint8)
    colors = np.stack([shade, shade, shade, np.full_like(shade, 255)], axis=1)
    indices = faces.astype("<u2")

    chunks, views = [], []
    offset = 0
    for data, stride, target in ((positions, None, 34962), (packed_normals, 4, 34962), (colors, 4, 34962), (indices, None, 34963)):
        raw = data.tobytes()
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target}
        if stride:
            view["byteStride"] = stride
        views.append(view)
        raw += b"\x00" * ((-len(raw)) % 4)
        chunks.append(raw)
        offset += len(raw)
    binary = b"".join(chunks)

    gltf = {
        "asset": {"version": "2.0", "generator": "OncoScope3D generate-brain-surface.py"},
        "extensionsUsed": ["KHR_mesh_quantization"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "anatomical_surface"}],
        "meshes": [{"name": "anatomical_surface", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2}, "indices": 3, "material": 0}], "extras": extras}],
        "materials": [{"name": "anatomy", "pbrMetallicRoughness": {"baseColorFactor": [0.86, 0.85, 0.8, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.62}}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3", "min": positions.min(axis=0).tolist(), "max": positions.max(axis=0).tolist()},
            {"bufferView": 1, "componentType": 5120, "normalized": True, "count": len(positions), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5121, "normalized": True, "count": len(positions), "type": "VEC4"},
            {"bufferView": 3, "componentType": 5123, "count": int(indices.size), "type": "SCALAR"},
        ],
    }
    header = json.dumps(gltf, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 4)
    total = 12 + 8 + len(header) + 8 + len(binary)
    path.write_bytes(
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(header), 0x4E4F534A) + header
        + struct.pack("<II", len(binary), 0x004E4942) + binary
    )


def verified_prediction_mesh(provenance: dict) -> dict:
    """Copy the AdaMM ED mesh unchanged after proving it is the backend's mesh.

    The backend's mesh endpoint is extract_mesh() + write_glb() on the job's
    persisted mask. Re-running exactly that on the mask must reproduce the
    artifact byte for byte, or the script stops.
    """
    from oncoscope.storage import db as dbmod
    from oncoscope.visualization.mesh import extract_mesh, write_glb
    from oncoscope.evaluation.tumor_analytics import spacing_from_affine

    session = dbmod.get_session()
    try:
        job = session.get(dbmod.InferenceJob, JOB)
        assert job is not None and job.mode == "adamm" and job.result is not None
        mask_path = dbmod.storage_root() / job.result.mask_relative_path
    finally:
        session.close()
    image = nib.load(str(mask_path))
    mask = np.asarray(image.dataobj)
    assert mask.shape[:3] == tuple(provenance["shape"][:3]) and np.allclose(image.affine, provenance["affine"])
    counts = {region: int(np.count_nonzero(mask[..., channel])) for region, channel in (("NET", 0), ("ED", 1), ("ET", 2))}
    assert counts == provenance["voxel_counts"], (counts, provenance["voxel_counts"])

    with tempfile.TemporaryDirectory() as tmp:
        rebuilt = Path(tmp) / "ED.glb"
        write_glb(extract_mesh(mask[..., 1], spacing=spacing_from_affine(image.affine)), rebuilt)
        rebuilt_sha = sha256(rebuilt)
    artifact_sha = sha256(ED_ARTIFACT)
    if rebuilt_sha != artifact_sha:
        raise SystemExit(f"ED artifact {artifact_sha} differs from the backend mesh rebuilt from the job mask ({rebuilt_sha})")
    destination = OUT / "ed-prediction.glb"
    shutil.copyfile(ED_ARTIFACT, destination)
    return {
        "model_variant": "adamm",
        "job_id": JOB,
        "study_id": provenance["study_id"],
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "mask_sha256_of_nifti_export": provenance["mask_sha256"],
        "voxel_counts": counts,
        "meshes": {"ED": {"url": "/visual-kit/adamm/brain/ed-prediction.glb", "sha256": artifact_sha, "bytes": destination.stat().st_size}},
        "empty_regions": [region for region, count in counts.items() if count == 0],
        "verification": "Rebuilt with oncoscope.visualization.mesh.extract_mesh + write_glb from the job's persisted mask; byte-identical to the artifact.",
        "geometry": "Unmodified backend mesh: marching cubes on the binary ED channel, vertices = voxel index x spacing. No smoothing, decimation or enlargement.",
        "limitation": provenance["limitation"],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sources, provenance = verified_sources()
    log(f"sources verified against job {JOB}")
    image = nib.load(str(sources[SURFACE_MODALITY]))
    affine = image.affine
    assert np.allclose(affine, provenance["affine"]), "source affine differs from the prediction's affine"
    spacing = tuple(float(np.linalg.norm(affine[:3, i])) for i in range(3))
    field, level, solid, field_stats = anatomical_field(np.asarray(image.dataobj, dtype=np.float32))
    log(f"iso level {level:.4f}; solid voxels {field_stats['solid_voxels']}")

    vertices, faces, _, _ = marching_cubes(field, level=level, spacing=spacing, allow_degenerate=False)
    raw_counts = (len(vertices), len(faces))
    vertices, faces = largest_component(vertices.astype(np.float64), faces.astype(np.int64))
    if signed_volume(vertices, faces) < 0:
        faces = faces[:, [0, 2, 1]]
    log(f"marching cubes {raw_counts[0]} vertices; largest component {len(vertices)}")
    vertices = taubin(vertices, faces, TAUBIN_ITERATIONS)
    vertices, faces, passes = decimate(vertices, faces, TARGET_VERTICES)
    log(f"decimated to {len(vertices)} vertices / {len(faces)} faces in {passes} passes")
    edges, counts = edge_list(faces, len(vertices))
    assert signed_volume(vertices, faces) > 0
    normals = vertex_normals(vertices, faces)
    ao, ao_stats = ambient_occlusion(vertices / np.asarray(spacing), normals, solid)

    frame = "voxel index x voxel spacing (mm), the frame the backend uses for every scientific mesh; physical RAS = affine . [x, y, z, 1]"
    surface_path = OUT / "anatomy-surface.glb"
    write_surface_glb(surface_path, vertices, normals, ao, faces, {"case_id": CASE, "source_modality": SURFACE_MODALITY, "frame": frame, "kind": "anatomy, not a prediction"})
    log(f"wrote {surface_path.name}: {surface_path.stat().st_size} bytes")

    prediction = verified_prediction_mesh(provenance)
    log(f"ED mesh verified; empty regions {prediction['empty_regions']}")

    record = {
        "case_id": CASE,
        "dataset": provenance["dataset"],
        "dataset_doi": provenance["dataset_doi"],
        "license": provenance["license"],
        "attribution": "Pretreat-MetsToBrain-Masks (The Cancer Imaging Archive), DOI 10.7937/6be1-r748, CC BY 4.0. Surface derived by OncoScope 3D; not endorsed by the dataset authors.",
        "frame": frame,
        "affine": affine.tolist(),
        "spacing_mm": list(spacing),
        "display_orientation": "Array axes are RAS (nibabel aff2axcodes). The viewer maps x->x, z->up, y->-z, a proper rotation with no mirroring.",
        "anatomy": {
            "kind": "anatomy",
            "statement": "Brain surface reconstructed from the patient's T1Gd MRI. Presentation geometry, not a model output, segmentation or tumour boundary.",
            "url": "/visual-kit/adamm/brain/anatomy-surface.glb",
            "sha256": sha256(surface_path),
            "bytes": surface_path.stat().st_size,
            "source_modality": SURFACE_MODALITY,
            "source_file": sources[SURFACE_MODALITY].name,
            "source_sha256": provenance["source_sha256"][SURFACE_MODALITY],
            "why_this_modality": "T1Gd is the only 3D isotropic acquisition for this case; T1, T2 and FLAIR were acquired as thick 2D slices and are blocky across slices.",
            "method": {
                "foreground": "non-zero voxels of the skull-stripped volume",
                **field_stats,
                "isosurface": "skimage.measure.marching_cubes on the smoothed field; largest connected component kept; enclosed cavities filled so no hidden inner surfaces remain",
                "smoothing": f"Taubin lambda/mu (0.5 / -0.53), {TAUBIN_ITERATIONS} iterations",
                "decimation": f"Garland-Heckbert quadric edge collapse in independent batches, target {TARGET_VERTICES} vertices, flip and sliver checks, {passes} passes",
                "normals": "area-weighted vertex normals, int8 normalised (KHR_mesh_quantization)",
                "baked_shading": {"attribute": "COLOR_0", "method": "volumetric obscurance from the filled solid; shading only, not tissue class", **ao_stats},
            },
            "counts": {
                "marching_cubes_vertices": raw_counts[0],
                "marching_cubes_faces": raw_counts[1],
                "vertices": int(len(vertices)),
                "faces": int(len(faces)),
                "non_manifold_edges": int((counts > 2).sum()),
                "boundary_edges": int((counts == 1).sum()),
            },
        },
        "prediction": prediction,
    }
    (OUT / "provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    log("wrote provenance.json")


if __name__ == "__main__":
    main()
