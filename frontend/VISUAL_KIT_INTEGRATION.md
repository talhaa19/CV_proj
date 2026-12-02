# Visual kit integration

This enhancement builds on the existing frontend and preserves the Python backend and research infrastructure.

## Verified medical assets

The supplied kit's abstract glass PNG and procedural textures are conceptual, so they are not used as patient imagery. The dependency-free WebGL renderer and editable SVG schematics are integrated. The source/prediction reveal adapts the supplied React component. The actual-GLB adapter informed the enhanced Three.js mesh viewer.

`tools/prepare_demo.py` calls the supplied `tools/export_real_mri_assets.py`. It checks the frozen validation split and proves that the original BRATS_004 file's SHA-256 matches the file actually uploaded for study `5d06395b-bccd-4422-ad26-889ee064c175`. The prediction is downloaded from that study's completed job `e4d271fb-de3e-417a-8c3c-f95a22d7539c`.

The exporter checks native grid dimensions, affine geometry and binary TC/WT/ET channels. Generated assets are under `public/visual-kit/real/`; `provenance.json` records image, mask, split and texture hashes. No held-out test images or labels are accessed, no inference is invented and no training occurs during asset export. Dataset: MSD Task01 BrainTumour, CC BY-SA 4.0, [Medical Segmentation Decathlon](http://medicaldecathlon.com/). Preserve the repository's upstream provenance and checkpoint-overlap disclosures.

## Rendering

- Hero: actual seven ordered axial MRI textures with genuine prediction overlays, rendered by the supplied native WebGL module. Rotation, zoom keyboard shortcuts, separation and reset work. Exploded spacing is explicitly illustrative; this is not ray casting.
- Fallbacks: genuine exported MRI or a screenshot of the actual renderer; reduced motion avoids allocating the hero WebGL context. Context loss uses fallback and restoration recreates resources.
- Anatomy: NiiVue parses original local MRI and exported binary region frames. A known original-source hash must match before any overlay is attached. Unknown historical sources require explicit operator identity confirmation. Dimensions and affine must also match. Three linked anatomical planes share a single WebGL2 context, with a genuine CPU-rendered source-slice fallback.
- Meshes: real backend GLB files retain their coordinates and measured geometry. Camera fitting, orbit/pan/zoom, independent region visibility/opacity, wireframe, fit controls and actual vertex/face counts are provided. Geometry is not smoothed or deformed. Multiple regions share a common native mesh coordinate frame. No unrelated brain mesh is added.
- Expensive rendering is lazy-loaded, pixel ratios are capped, idle scenes render on demand, offscreen rendering is suppressed and GPU resources are disposed on unmount.

## Interface changes

The landing now includes actual aligned modality images, a real prediction reveal, pipeline and methodology schematics, and a workstation showcase. The dashboard has a compact MRI-led entry section and direct resume action. Studies offer direct workstation links, and the sidebar exposes a real recent analysis. Uploads validate NIfTI dimensions and channel counts and display actual previews before submission. The system page uses capability/model/provenance components with compact expandable hashes and source links. Research charts use supplied condition/arm metrics; detailed patient rows are expandable, searchable, region-scoped and exportable as browser-generated CSV. Supplied epoch histories are detected without inventing pending curves.

## Verification milestone

Initial enhancement checks: strict type checking, lint, 12 unit tests, production build and seven new visualization browser tests passed. Installed Chrome and Edge both passed smoke checks. The full regression, fresh screenshots and final report are completed as part of the final verification pass; see `FRONTEND_VERIFICATION.md` and `artifacts/enhancement/` for the resulting evidence.
