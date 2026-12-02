"""Presentation-only hero export. Reads the previously verified validation pair.

1024px is bilinear display interpolation, not new medical resolution. Common
field-of-view crop and nonzero-source coverage are identical across all sheets.
Original source/masks, measured assets and their provenance stay unchanged.
"""
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / 'frontend/public/visual-kit/real'
OUT = REAL / 'hero'
meta = json.loads((REAL / 'provenance.json').read_text())
source = ROOT / 'data/raw/msd_task01/Task01_BrainTumour/imagesTr/BRATS_004.nii.gz'
prediction = ROOT / 'frontend/artifacts/enhancement/demo-mask.nii.gz'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(source) == meta['image_sha256']
assert sha(prediction) == meta['mask_sha256']
assert meta['split'] == 'validation' and meta['identity_verified']
scan, seg = nib.load(source), nib.load(prediction)
assert seg.shape == (*scan.shape[:3], 3) and np.allclose(scan.affine, seg.affine)
orientation = nib.orientations.ornt_transform(
    nib.orientations.io_orientation(scan.affine), nib.orientations.axcodes2ornt(('R', 'A', 'S')))
data = nib.orientations.apply_orientation(np.asarray(scan.dataobj, dtype=np.float32), orientation)[..., 0]
mask = nib.orientations.apply_orientation(np.asarray(seg.dataobj), orientation)
assert np.isin(mask, [0, 1]).all() and np.isfinite(data).all()
lo, hi = np.percentile(data[data != 0], [1, 99])
normalized = np.clip((data-lo)/max(hi-lo, 1e-6), 0, 1)
indices = meta['layer_indices']
# One common field of view, retaining all nonzero anatomy in these source planes.
support = np.any(data[:, :, indices] != 0, axis=2)
xy = np.argwhere(support)
lower = np.maximum(0, xy.min(axis=0)-5)
upper = np.minimum(data.shape[:2], xy.max(axis=0)+6)
OUT.mkdir(exist_ok=True)
for i, z in enumerate(indices):
    gray = np.flip(normalized[:, :, z].T, axis=0)
    raw = np.flip(data[:, :, z].T, axis=0)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    for channel, color in [(1, (85, 165, 142)), (0, (217, 163, 101)), (2, (169, 134, 182))]:
        selected = np.flip(mask[:, :, z, channel].T, axis=0) > 0
        rgb[selected] = .60*rgb[selected] + .40*np.array(color)/255
    alpha = (raw != 0).astype(np.uint8)*255
    rgba = np.dstack((np.rint(rgb*255).astype(np.uint8), alpha))
    # Flipped display y indices, with a common crop for every axial slice.
    image = Image.fromarray(rgba).crop((int(lower[0]), int(data.shape[1]-upper[1]),
                                        int(upper[0]), int(data.shape[1]-lower[1])))
    physical = np.array(image.size)*np.array(meta['spacing_mm'][:2])
    size = np.rint(1024*physical/physical.max()).astype(int)
    # Pillow interpolates RGBA in premultiplied space; no sharpening/generation.
    image = image.resize(tuple(size), Image.Resampling.BILINEAR)
    tile = Image.new('RGBA', (1024, 1024))
    tile.paste(image, ((1024-image.width)//2, (1024-image.height)//2))
    tile.save(OUT / f'layer-{i:02}.png')
manifest = {
    'patient': meta['patient'], 'split': meta['split'],
    'image_sha256': meta['image_sha256'], 'mask_sha256': meta['mask_sha256'],
    'layer_indices': indices, 'common_native_crop_xy': [lower.tolist(), upper.tolist()],
    'display_texture_size': [1024, 1024], 'interpolation': 'bilinear; no added anatomical detail',
    'overlay': 'unchanged predicted binary regions, 40 percent color blend over original grayscale',
    'alpha': 'nonzero original MRI support; interpolated edge coverage',
    'styling': 'glass planes and exploded spacing are decorative, not measured medical data',
    'files': {p.name: sha(p) for p in sorted(OUT.glob('layer-*.png'))},
}
(OUT / 'provenance.json').write_text(json.dumps(manifest, indent=2)+'\n')
print(json.dumps(manifest, indent=2))
