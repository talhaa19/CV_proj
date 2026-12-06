# Landing brain surface

The landing page shows one patient's brain as a 3D surface, together with the
AdaMM edema prediction for the same scan. This file records where the geometry
comes from, how it was made, what it does not show and how fast it renders.
Hashes and every processing parameter are in
`public/visual-kit/adamm/brain/provenance.json`.

## What is on screen

| Mode | Shows | Origin |
|---|---|---|
| Anatomy | Brain surface | Reconstructed from the patient's T1Gd MRI by `scripts/generate-brain-surface.py`. Anatomy, not a model output. |
| Segmentation | AdaMM ED (edema) prediction | Deployed AdaMM job `09a55765`, the backend's mesh, unmodified. |
| Combined | Both; anatomy translucent, opacity slider 0.1–0.9 | As above. |

NET and ET are empty for this job. They have no mesh, the legend says "none
predicted", and nothing is drawn in their place.

The surface is not a segmentation, a tumour boundary or a measurement. The ED
mesh is a research prediction with false positives (see Limitations), not
clinical evidence.

## Source and attribution

- Case BraTS-MET-00090-000, validation split of Pretreat-MetsToBrain-Masks
  (The Cancer Imaging Archive),
  [DOI 10.7937/6be1-r748](https://doi.org/10.7937/6be1-r748), CC BY 4.0. The
  surface was derived by OncoScope 3D and is not endorsed by the dataset
  authors.
- Input: `BraTS-MET-00090-000-t1c.nii.gz` (T1Gd), sha256 `5a16cb64…50c6cf`,
  240 × 240 × 155 voxels at 1 mm. The script checks every file's hash against
  `adamm/provenance.json` before reading it.
- T1Gd because it is the case's only 3D isotropic acquisition. T1, T2 and FLAIR
  were acquired as thick 2D slices and give a stepped surface across slices.
- ED mesh: job `09a55765-1cbc-433f-916f-0b89545d5cb8`, study `e192d7c6…`,
  checkpoint `2af90deb…`. The script rebuilds the mesh with the backend's own
  `extract_mesh` and `write_glb` from the job's stored mask and stops unless
  the result is byte-identical to the job's artifact. Only then is the artifact
  copied.

## Method

`scripts/generate-brain-surface.py` runs once, offline. It never runs inference
or training and never writes to the dataset, database or artifacts folder.

1. **Foreground.** Non-zero voxels; the volume is skull-stripped.
2. **Normalise** to the 0.5–99.5 percentile range of the foreground.
3. **Exclude enhancement.** A four-class Otsu split marks the brightest class
   (normalised value above 0.6387: dural sinuses, falx, tentorium, vessels) as
   non-tissue. This opens the interhemispheric fissure and separates the
   cerebrum from the cerebellum.
4. **Bias correction.** Divide by the local parenchyma mean (Gaussian,
   σ 12 mm) to remove slow coil shading.
5. **Iso level.** A second four-class Otsu split of the corrected tissue gives
   class means of 0.0928 (CSF), 0.2436 (grey matter) and 0.3820 (white matter).
   The level is grey + 0.15 × (white − grey) = 0.2644, just above the
   grey-matter mean, which keeps the cortex closed while still following the
   sulci.
6. **Isosurface.** Gaussian smoothing (σ 0.75 mm), then scikit-image marching
   cubes at that level: 225,207 vertices and 451,546 faces. Only the largest
   connected component is kept, and enclosed cavities are filled so no hidden
   inner surfaces remain (1,207,631 solid voxels).
7. **Smoothing.** Taubin λ/μ = 0.5/−0.53, 14 iterations. This removes the
   voxel staircase without the shrinkage of plain Laplacian smoothing.
8. **Simplification.** Garland–Heckbert quadric edge collapse in independent
   batches, with flip and sliver checks: 12 passes down to 40,000 vertices and
   81,172 faces. The result has no boundary edges and no non-manifold edges.
9. **Normals.** Area-weighted vertex normals, stored as normalised int8
   (`KHR_mesh_quantization`).
10. **Baked shading.** Volumetric obscurance from the filled solid at 2, 5 and
    10 mm (weights 0.5, 0.35, 0.15), normalised to the 5th–98th percentile with
    a floor of 0.36, stored in `COLOR_0`. Vertices deep in sulci come out
    darker. This is shading only and encodes no tissue class.

Output: `anatomy-surface.glb`, 1,288,620 bytes, sha256 `edbd582f…3c16dd1`.

## Frame and alignment

Both meshes use the backend's mesh frame: voxel index × voxel spacing, in mm.
Physical RAS coordinates are `affine · [x, y, z, 1]`, with the affine in
`provenance.json`. Both come from the same voxel grid, so they align without
registration. The viewer maps x→x, z→up and y→−z (−90° about x), a rotation
with no mirroring.

The backend writes ED faces wound inward: all 82 connected components have
negative signed volume. The viewer therefore draws their back faces, which
lights them from outside. The geometry is unchanged.

## Limitations

- The isosurface runs through the cortical grey matter, between the pial and
  white-matter boundaries, not along the pial surface. Gyri look slimmer and
  sulci wider than on a pial reconstruction. It is not a thickness or volume
  measurement.
- Smoothing and simplification move the surface. It is presentation geometry
  and must not be measured.
- Contrast-enhancing voxels, including any enhancing lesion, are excluded
  before the isosurface is taken, and enclosed gaps are then filled. The
  surface carries no lesion information.
- The ED prediction includes false positives. Three small components (90, 206
  and 727 vertices) lie up to 11 mm outside the brain surface.
- One case and one job. Nothing here shows model accuracy, and none of it is
  diagnostic.
- The software-renderer guard depends on the browser flagging its fallback.
  Chromium flags its automatic SwiftShader fallback, but not SwiftShader chosen
  on the command line.

## Rendering

`src/visual-kit/webgl/brain-scene.ts` (Three.js 0.181) and
`src/visual-kit/react/BrainHero.tsx`.

- **Look.** Ivory `MeshStandardMaterial` over the baked shading, a sage-emerald
  ED, neutral tone mapping, a room environment map, lights that follow the
  camera, and a contact shadow baked once from below. No bloom, particles or
  in-scene labels.
- **Motion.** One revolution every 22 s. Interaction pauses it, and 1.6 s after
  the last input it eases back to full speed. The loop stops while the canvas
  is off-screen, the tab is hidden or the context is lost.
- **Controls.** Drag or the arrow keys orbit. Ctrl + wheel, the + and − keys
  or the toolbar zoom, and Home or the reset button restores the view. A plain
  wheel scrolls the page. On touch, a sideways swipe turns the brain, a
  vertical swipe scrolls the page and a pinch zooms. The toolbar also pauses
  and resumes rotation.
- **Reduced motion.** With `prefers-reduced-motion: reduce` the brain starts
  still; the Resume button starts it.
- **Framing.** The camera distance is solved exactly for the perspective
  projection over 24 yaw angles, so the brain fills up to 95% of the limiting
  dimension and is never clipped during a turn. Segmentation and Combined also
  fit the ED vertices that lie outside the surface, and the camera eases to the
  new distance.
- **Loading.** The hero is a lazy chunk. The anatomy GLB loads with it. The ED
  GLB loads once, the first time Segmentation or Combined is chosen. A static
  render of the anatomy surface shows until the first frame. While the chunk
  downloads, a placeholder in the main bundle (`brain-hero-parts.tsx`) draws the
  same frame: render, disabled mode buttons and caption. The page below the
  hero therefore does not move when the chunk arrives. Without the buttons and
  caption it moved down by about 91 px.
- **Fallbacks.** Without WebGL, on a software renderer and after context loss,
  the static render stays in place (`brain-render.webp`, captured from this
  renderer by `tools/capture-brain-render.mjs`). Software WebGL is refused by
  default (`failIfMajorPerformanceCaveat`): SwiftShader drew this mesh at
  about 2 fps on the i5-3470 and loaded the CPU. "Retry 3D" accepts it anyway.
  A restored context remounts the scene.
- **Cost control.** The pixel ratio is capped at 1.5. When more than 12% of
  frames miss their deadline in two 90-frame samples, it steps down through
  1.5, 1.25, 1, 0.85 and 0.75, never below max(0.75, devicePixelRatio / 2).
  The anatomy is drawn to the depth buffer first, so each pixel is shaded once;
  this matters most for the translucent anatomy in Combined. Geometry,
  materials, textures, the environment map and the renderer are disposed on
  unmount.

## Performance

Measured on the target machine: Intel Core i5-3470, 16 GB, Intel HD Graphics
2500. Headless Chromium used the GPU through ANGLE D3D11
(`--use-angle=d3d11 --enable-gpu --ignore-gpu-blocklist`), device scale factor
1, MSAA on. After 11 s of settling, each mode was timed over 300 frames.

| Viewport | Canvas (CSS px) | Anatomy | Combined | Pixel ratio reached | Seconds per turn |
|---|---|---|---|---|---|
| 1920 × 1080 | 606 × 594 | 58.2 fps | 60 fps | 0.85 | 22.4 |
| 1440 × 900 | 669 × 593 | 60 fps | 59.2 fps | 1 | 21.9 |
| 1280 × 720 | 595 × 474 | 60 fps | 60 fps | 1 | 21.9 |

Before the 40,000-vertex mesh, the depth pre-pass, single-sided ED and the
adaptive pixel ratio, a 60,000-vertex version ran at 48–50 fps in Anatomy and
30–36 fps in Combined at 1920 × 1080 and 1440 × 900. On this GPU the cost is
dominated by multisampling and fragment overdraw rather than vertex count.

## Reproducing

From the repository root, with the backend's database and artifacts present
(the script reads the job's mask through the backend's storage module):

```powershell
.venv\Scripts\python.exe frontend\scripts\generate-brain-surface.py
```

Then from `frontend`, with `npm run dev` running:

```powershell
node tools/capture-brain-render.mjs
node tools/verify-hero.mjs
npx playwright test tests/brain-hero.spec.ts
```

`capture-brain-render.mjs` refreshes the static render. `verify-hero.mjs` checks
framing through a full turn at 1920 × 1080, 1440 × 900, 1280 × 720 and
390 × 844, checks the page for horizontal overflow, and writes screenshots and
`brain-hero-verification.json` to `artifacts/brain-hero/`. It loads the real
app and stops with a message if the backend asks for an access key. The
Playwright file covers rotation speed, pausing off-screen, every control, the
three modes, provenance hashes, context loss, missing WebGL, reduced motion and
touch. It blocks `/api`, so it needs only Vite. Both run Chromium on the GPU;
on a software renderer the rotation-speed test is skipped.
