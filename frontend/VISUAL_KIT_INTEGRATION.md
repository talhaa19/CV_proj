# Visual kit integration

This enhancement builds on the existing frontend and preserves the Python backend and research infrastructure.

## Verified medical assets

The supplied kit's abstract glass PNG and procedural textures are conceptual, so they are not used as patient imagery. The dependency-free WebGL renderer and editable SVG schematics are integrated. The source/prediction reveal adapts the supplied React component. The actual-GLB adapter informed the enhanced Three.js mesh viewer.

`tools/prepare_demo.py` calls the supplied `tools/export_real_mri_assets.py`. It checks the frozen validation split and proves that the original BRATS_004 file's SHA-256 matches the file actually uploaded for study `5d06395b-bccd-4422-ad26-889ee064c175`. The prediction is downloaded from that study's completed job `e4d271fb-de3e-417a-8c3c-f95a22d7539c`.

The exporter checks native grid dimensions, affine geometry and binary TC/WT/ET channels. Generated assets are under `public/visual-kit/real/`; `provenance.json` records image, mask, split and texture hashes. No held-out test images or labels are accessed, no inference is invented and no training occurs during asset export. Dataset: MSD Task01 BrainTumour, CC BY-SA 4.0, [Medical Segmentation Decathlon](http://medicaldecathlon.com/). Preserve the repository's upstream provenance and checkpoint-overlap disclosures.

## Rendering

- Hero: a Three.js brain surface reconstructed from the T1Gd MRI of the case that deployed AdaMM job 09a55765 analysed, with that job's unmodified ED mesh in Anatomy, Segmentation and Combined modes. It turns once every 22 s, pauses for interaction and eases back, and has pause, zoom, reset, keyboard and touch controls. The earlier exploded slice stack is retired. Method, provenance and measurements are in `BRAIN_SURFACE_MESH.md`.
- Fallbacks: a static render of the same mesh, captured from the live renderer, shows while loading, without WebGL, on software WebGL and after context loss; restoration remounts the renderer. Reduced motion starts the brain still.
- Anatomy: NiiVue parses original local MRI and exported binary region frames. A known original-source hash must match before any overlay is attached. Unknown historical sources require explicit operator identity confirmation. Dimensions and affine must also match. Three linked anatomical planes share a single WebGL2 context, with a genuine CPU-rendered source-slice fallback.
- Meshes: real backend GLB files retain their coordinates and measured geometry. Camera fitting, orbit/pan/zoom, independent region visibility/opacity, wireframe, fit controls and actual vertex/face counts are provided. Geometry is not smoothed or deformed. Multiple regions share a common native mesh coordinate frame. No unrelated brain mesh is added; the landing's brain surface comes from the same patient's MRI.
- Expensive rendering is lazy-loaded, pixel ratios are capped, idle scenes render on demand, offscreen rendering is suppressed and GPU resources are disposed on unmount.

## Interface changes

The landing now includes actual aligned modality images, a real prediction reveal, pipeline and methodology schematics, and a workstation showcase. The dashboard has a compact MRI-led entry section and direct resume action. Studies offer direct workstation links, and the sidebar exposes a real recent analysis. Uploads validate NIfTI dimensions and channel counts and display actual previews before submission. The system page uses capability/model/provenance components with compact expandable hashes and source links. Research charts use supplied condition/arm metrics; detailed patient rows are expandable, searchable, region-scoped and exportable as browser-generated CSV. Supplied epoch histories are detected without inventing pending curves.

## Verification milestone

Final checks: strict type checking, lint, 13 unit tests and the production build passed. All 18 browser scenarios passed across the final full run and a focused responsive screenshot rerun after a Windows file-write error. Installed Chrome and Edge passed smoke checks. Actual CPU inference, medical exports, source identity, anatomy alignment, touch interaction, context restoration and CPU fallback were verified. See `FRONTEND_VERIFICATION.md`, `artifacts/verification-summary.json` and `artifacts/enhancement/` for evidence.
