# Frontend visual engineering verification

Date: 2026-12-02 (Asia/Karachi). Existing backend reference: f18c52022aa4e8ff4d195ad59944cbb6a5aead77. Initial frontend reference: d21cccd. The enhancement is integrated into the same React/Vite frontend; no duplicate application or backend was created.

Later focused hero correction: see `HERO_VISUAL_CORRECTION.md` for thin glass-plane rendering, five genuine representative slices, corrected alpha/filtering, restrained motion and visually reviewed Chrome screenshots at 1920/1440/1280 plus mobile. Four focused browser checks and 13 unit regressions pass; the historical full integration results below are retained separately.

## Implemented enhancement

- Preserved the original brand composition, editorial landing typography, sage/off-white/deep-green palette, routes and genuine study/job API integration.
- Replaced empty hero and workstation spaces with the supplied interactive WebGL renderer, actual MRI textures and a fresh high-resolution application screenshot.
- Added four aligned MRI modalities from one frozen validation patient and an interactive same-grid source/prediction reveal.
- Integrated the supplied editable scientific SVGs as conceptual methodology, workflow, region, modality and orientation schematics.
- Made actual MRI anatomy the primary workstation view when a source is attached, with three linked anatomical planes, region frames, overlay opacity, crosshairs, window/level, zoom, explicit drag modes, keyboard navigation and expansion.
- Initialized views at the largest actual connected component, added Focus Tumor and clickable lesion navigation, and replaced UUID-led headings with real study names.
- Refined the actual backend GLB viewer with common-coordinate region visibility/opacity, camera fitting, orbit/pan/zoom, wireframe, measured mesh statistics, expansion and downloads. No scientific vertices or topology are smoothed/deformed.
- Added known-source SHA-256 verification, explicit ownership confirmation for unverifiable historical files, independent grid checks, source detachment and bounded in-memory retention. No complete source volume is persisted in browser storage.
- Refined the dashboard, direct study reopening, Recent Analysis navigation, real upload previews/header validation, example-study navigation and readable System capabilities/models/provenance.
- Replaced wide default research tables with actual condition/region/arm metric charts and expandable searchable patient rows, sticky identifying columns and browser-generated CSV. Actual supplied epoch histories can render as curves; all original experiment fields remain available.

## Kit and medical provenance

The supplied ZIP SHA-256 is E7CF85029AC4F61FFECC148C07A21404345234B53287FE1D4F49102D82515162. Its README and CODEX_PROMPT were read and retained in docs/visual-kit/. The abstract glass PNG and procedural demo textures are conceptual and are not presented as patient imagery.

The supplied exporter was run using BRATS_004 from the frozen validation split. Its actual original MRI hash was compared with the actual stored study upload before pairing the prediction. No held-out test images or labels were read for visualization.

- Original MRI SHA-256: 9cd5f587a60833ed752824d7c5bcbdca33eeaca2ec68851f9934744848bdae91.
- Demonstration study: 5d06395b-bccd-4422-ad26-889ee064c175.
- Genuine prediction job: e4d271fb-de3e-417a-8c3c-f95a22d7539c.
- Native segmentation export SHA-256: 10d4776f270050565a2b77433ad6982c0dfa54624b54db12a705d679a3a64b15.
- Axial demonstration slice: 94; seven layer indices: 85, 88, 91, 94, 97, 100, 103; native spacing 1 mm per axis.
- Mask channels: TC=0, WT=1, ET=2, separate overlapping binary regions.

Exact image/mask/split/texture hashes and identity proof are in public/visual-kit/real/provenance.json. The original dataset's CC BY-SA 4.0 attribution is retained. The hero is a textured-plane stack with explicitly illustrative exploded spacing, not full volumetric ray casting. The PNG fallback is a capture of the actual medical renderer. The workstation preview captures the actual application and authorized source attachment; it is not a mockup.

## TypeScript checks

Strict TypeScript checks pass. Runtime validation covers important generic API dictionaries. Geometry tests cover affine signs, spacing, origins, grid equivalence and dominant-component selection.

## Lint

ESLint and hook checks pass. Supplied runtime JavaScript is retained as an adapted vendored module and is excluded from TypeScript-style lint rules. Its interactions are exercised in the browser.

## Unit regression

13 unit tests pass: API availability/errors/malformed values, undefined versus zero, affine geometry, real largest-component focus, dynamic arm/metric/history discovery, binary source hashing and bounded source retention. These fixtures are isolated from the application.

## Production build

Production build passes. Recorded output: initial application JS approximately 385.59 kB / 122.76 kB gzip; lazy native hero approximately 7.14 kB / 3.33 kB gzip; lazy viewer approximately 633.49 kB / 167.48 kB gzip; separately lazy NiiVue approximately 884.60 kB / 328.11 kB gzip. Vite retains its large-chunk advisory for medical libraries and compression codecs. No inference or medical volume is preloaded by the landing page. Fonts and all visual assets are served locally.

## Browser and interaction verification

The suite covers 18 scenarios: backend input rejection; isolated geometry/empty-region/missing-checkpoint states; empty/pending/failed states; genuine source reattachment and downloads; actual NIfTI previews and channel rejection; source detachment; WebGL drag/keyboard/separation/reset; aligned reveal/modality controls; context loss/restoration; reduced-motion and missing-WebGL/CPU anatomy fallback; real mobile touch/camera interaction; source hash mismatch; tumor focus and linked anatomy; actual mesh region/opacity/wireframe/camera controls; research CSV/filtering; direct reopening; installed Chrome/Edge smoke checks; the live inference journey; and responsive principal-page capture.

The historical-source confirmation assertion was corrected to follow the gate's removal after acceptance and then verify actual anatomy. No application assertion was weakened to conceal a failed medical operation. Error/absence fixtures exist only inside explicitly isolated Playwright interceptions.

Installed channel evidence is in artifacts/enhancement/browser-channels.json. Chrome 158.0.8127.37 and Edge 158.0.4370.45 passed actual local smoke checks. Headless WebGL uses SwiftShader, so this is rendering/interaction evidence, not a hardware-GPU performance benchmark. The final full run passed 17 of 18 tests in 283.09 seconds. The screenshot test hit a Windows UNKNOWN file-open error while saving landing-1440.png; its focused rerun passed in 1.4 minutes with all four viewports and routes checked. All 18 scenarios therefore passed across those runs. Raw full-run results are retained in artifacts/enhancement/full-browser-report.json and consolidated counts in artifacts/verification-summary.json.

## Actual backend workflow

The real browser journey creates a study, uploads authorized BRATS_004, validates modalities, submits the acquired baseline, polls actual coarse progress, displays grayscale anatomy and aligned real prediction, retrieves measurements, renders genuine GLB, downloads NIfTI/JSON/GLB and reopens the persisted study after reload. The original source is correctly discarded on reload.

The exact latest job, CPU inference duration, device, region volumes, missing modalities, export signatures and browser errors are recorded in artifacts/live-job.json and artifacts/live-integration.json. The final real job was e3d9979f-049f-484d-b5d6-93af90d1f312, with 39.7201 seconds CPU inference. This enhancement also verified an earlier real baseline run at 36.9317 seconds. These checks do not generate new scientific accuracy claims. WT, TC and ET volumes overlap and must not be summed.

## Responsive and visual review

Principal pages were exercised at 1920×1080, 1440×900, 1280×720 and 390×844. Assertions reject page-level horizontal overflow; tables and scientific schematics use deliberate internal scrolling. Mobile anatomy uses single-plane tabs, and full-size viewport expansion remains available. Pointer/keyboard and native mobile-touch interaction, reduced motion, no-WebGL fallback, resizing and route transitions are exercised.

Visual review corrected initial hero scale, local anatomy sizing, mesh shading/fit, stale upload previews, malformed separator characters and long technical-value layouts. Assets and reports are excluded from the Vite watcher where appropriate to prevent test-generated reloads from clearing memory-held sources.

## Before and after artifacts

- artifacts/before/: original frontend screenshots retained for comparison.
- artifacts/landing-{1920,1440,1280,390}.png and matching dashboard, new-analysis, study-library, imaging-workstation, comparison, research, experiments and system screenshots: current principal pages.
- artifacts/enhancement/interactive-viewer.png and interactive-3d.png: actual linked anatomy and backend mesh interactions.
- artifacts/enhancement/workstation-product-preview.png: fresh 1920×1080 product capture.
- artifacts/enhancement/hero-fallback.png and webgl-unavailable.png: genuine renderer/static fallback evidence.
- artifacts/source-mri-verified.png, live-workstation.png and 3d-viewer-1440.png: real medical workflow/reconstruction evidence.
- artifacts/enhancement/asset-capture.json: capture provenance and browser errors.

## Remaining backend-dependent limitations

See FRONTEND_BACKEND_GAPS.md. Arbitrary historical source retrieval and authoritative original-file hashes are unavailable. Unknown-source ownership confirmation is explicitly weaker than backend cryptographic verification. Comparative slice/measurement/GLB variants exist, but variant-specific NIfTI/JSON exports do not. Whole-body PET/CT remains unavailable. Improved/comparative live inference and true three-arm GPU evidence cannot be claimed without actual imported checkpoints and registered experiment results. No running-inference cancellation is invented.

The separate-file interface validates 3D channels, but the completed live inference journey uses the genuine combined 4D source. Unsupported geometry/empty-region display is tested with isolated browser fixtures; the live demonstration patient is axis-aligned and has nonempty regions. Confidence intervals and curves are displayed only when actual result fields exist, never synthesized for the current pending student.

## Startup and Git delivery

```powershell
cd D:\Projects\TZ_CV_Proj\frontend
npm ci
.\start.ps1
```

Open http://127.0.0.1:5173. The existing local launch workflow and live proxy/backend connection were exercised. GitHub main was created from the verified frontend foundation without rewriting master. Tested frontend milestones were pushed to origin/main as explicitly authorized. No backend source, training code, checkpoint, dataset, frozen split or research experiment was modified. Current commit/synchronization details are supplied in the final response.
