# OncoScope 3D — Visual integration kit

Use this pack with the existing React/Vite frontend. Do not replace the app or change backend/training files. The visual direction matches the existing sage/off-white/ink palette. No authentication or external services are needed.

## Contents and provenance

| Asset | Intended use | Source / limitation |
|---|---|---|
| `assets/png/hero-volume.png` | Hero art / static WebGL fallback | AI-generated abstract glass layers, **not MRI, not an anatomical representation, not a prediction**. Caption as conceptual artwork. |
| `assets/png/hero-volume-fallback.webp` | Optimized static fallback | Same conceptual image. |
| `assets/png/workstation-preview.png` | Existing product preview | Cropped from the user-supplied running workstation screenshot; mask-only state, not an anatomy overlay. Replace with a fresh screenshot after viewer integration. |
| `assets/png/observed-mesh-preview.png` | Reference crop | Cropped from the same screenshot, not a GLB file or independently verified inference. |
| `assets/svg/*.svg` and matching PNGs | Scientific storytelling | Original editable vector schematics, not measured results or scans. |
| `assets/textures/layer-*.png` | Abstract WebGL demo | Procedural contour textures, **not MRI**. |
| `webgl/slice-stack.mjs` | Interactive textured-plane stack | Native WebGL, no dependencies; drag/keyboard rotation, separation, zoom, reset, static fallback. Not ray casting. |
| `react/SliceStackHero.tsx` | React wrapper | Pass textures and fallback URLs; includes controls and CSS. |
| `react/TumorMesh.tsx` | Real tumor mesh renderer | Three.js adapter for actual backend GLB; requires existing compatible Three.js dependencies. No dummy mesh. |
| `react/OverlayReveal.tsx` | Source/prediction image comparison | Requires two genuine aligned source/overlay images. |
| `tools/export_real_mri_assets.py` | Export real data locally | Requires NumPy, Pillow, nibabel. Does not train or run inference. See below. |
| `preview.html` | Asset and renderer preview | Run a local HTTP server. |

No original NIfTI, actual GLB, or backend deployment weights were accessible when this pack was made. The genuine MRI and prediction assets must be produced on the project machine. The screenshot is evidence of the supplied UI appearance only. Preserve the source dataset license and citations; verify permission for public-facing use before publication. Do not use held-out test cases as promotional assets.

## Preview

From this directory run `python -m http.server 8765 --bind 127.0.0.1` and open http://127.0.0.1:8765/preview.html. Drag the canvas, press arrow keys, use the separation slider, reset. Ctrl+wheel zooms. If WebGL fails, static artwork is shown. Do not open directly with file:// (ES modules need HTTP).

## Integration

1. Copy `assets/` into a dedicated `frontend/public/visual-kit/` folder. Copy `react/` and `webgl/` as siblings within `frontend/src/visual-kit/`. Keep the .d.mts declaration with the module.
2. Import `SliceStackHero` and pass `textures` as seven ordered `/visual-kit/textures/layer-00.png` etc. URLs and `fallback="/visual-kit/png/hero-volume-fallback.webp"`. Keep a visible caption: “Conceptual slice-stack illustration — not medical imagery.” Use genuine texture paths and a matching real static fallback once exported. The demo layer spacing is illustrative, not physical scale; label exploded spacing accordingly.
3. Replace the reserved hero and workstation images. Use SVGs inline or as responsive img elements (accessible alt text); avoid duplicate headings if the SVG already contains a heading. Keep the original branding and existing layout.
4. Use `TumorMesh` with the real backend GLB URL for a completed authorized job, including variant where supported. No fake mesh. Test on the installed Three.js version. For empty regions/unsupported geometry use the existing UI states. Preserve real mesh geometry; don't infer anatomical registration from the GLB alone.
5. Use `OverlayReveal` only with the source and overlay exported from the same NIfTI slice, not resized backend mask PNGs. Full interactive volume navigation remains in the existing viewer/NiiVue integration; this kit is not a replacement for the clinical-style workstation.
6. Register experiment results through the existing backend workflow. Do not use the conceptual diagrams as experiment evidence.

## Produce actual MRI textures on the project machine

Use an existing authorized frozen validation patient (for example BRATS_004). Find the actual source 4D NIfTI, the frozen split JSON and the genuine segmentation NIfTI downloaded for that exact study through the backend. Verify the job's patient/source hash before pairing; the script checks grid geometry but affine equality alone cannot establish identity.

Example PowerShell, from the repo root after copying the tool into a frontend-owned tools folder (replace the prediction path with the actual downloaded file):

```powershell
.venv\Scripts\python.exe frontend\tools\export_real_mri_assets.py --patient BRATS_004 --image data\raw\msd_task01\Task01_BrainTumour\imagesTr\BRATS_004.nii.gz --mask PATH_TO_ACTUAL_JOB_MASK.nii.gz --split-manifest data\manifests\msd_task01_splits.json --out frontend\public\visual-kit\real
```

If no mask is available, omit `--mask` to export genuine grayscale source imagery without predictions. This script expects the backend's four-dimensional TC/WT/ET binary export, not a ground-truth scalar label map. It rejects nonmatching grids and unsupported oblique geometry. It generates aligned modality PNGs, an optional prediction overlay, seven slice textures, and a provenance manifest. For a real hero fallback, use a screenshot of the genuine rendered stack; never use the abstract glass illustration as a labeled patient view.

## Verification boundaries

The JS module passed Node syntax validation and the Python exporter passed compilation. SVGs were rasterized successfully. Actual GPU/WebGL interaction, TSX integration against the project's installed dependencies, and real NIfTI export must be tested on the user's machine. No medical model inference was performed in generating this pack. The local container Chromium graphics initialization failed, so browser GPU verification is not claimed.
