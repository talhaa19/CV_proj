# Frontend delivery and verification

Date: 2026-12-02 (Asia/Karachi). Repository: `D:\Projects\TZ_CV_Proj`. Backend reference: `f18c52022aa4e8ff4d195ad59944cbb6a5aead77`.

## Delivered pages

Landing, dashboard, new analysis, study library, study detail, imaging workstation, comparative workspace, research laboratory, experiment history and system information. No authentication or account setup. Primary landing actions enter the workspace directly.

The landing uses editorial display typography, a custom vector brand composition and the supplied medical-site references. Two PNG areas are intentionally empty. See `public/assets/PNG_ASSET_GUIDE.md`. The workstation uses compact OHIF-informed tool organization, a native-mask grid, a measurements inspector and real GLB rendering. Mobile uses viewport tabs.

References inspected: [OHIF repository](https://github.com/OHIF/Viewers), its segmentation screenshot and `extensions/default/src/ViewerLayout/index.tsx`; [OHIF documentation](https://docs.ohif.org/); [NiiVue documentation](https://niivue.com/docs/); [shadcn sidebar/table blocks](https://ui.shadcn.com/blocks). No OHIF application or large dashboard template was cloned. Radix provides the accessible confirmation dialog; the local stylesheet is the token and layout implementation.

## TypeScript

`npm run typecheck` passes with strict TypeScript. Typed API responses and runtime checks cover core generic dictionaries: studies, jobs, dashboard, slices, measurements, capabilities and experiment lists. Unknown research fields are preserved through recursive rendering.

## Lint

`npm run lint` passes. Hook rules and dependency checks are enabled. License-generation helper uses only explicit Node imports.

## Unit tests

`npm test`: **5 passed**. Covers availability gating, zero versus undefined/infinite metrics, structured HTTP errors, malformed JSON values and invalid dashboard dictionary fields. Vitest is scoped to `src/**/*.test.ts`; browser tests run separately.

## Production build

`npm run build` passes. The initial application JS is about 373 kB uncompressed / 118 kB gzip. The lazy workstation contains a large medical imaging/WebGL chunk, about 1.51 MB / 491 kB gzip; NiiVue also creates lazy compression-codec chunks. Vite reports its size advisory. The landing/dashboard do not preload those medical libraries or medical datasets. Fonts are self-hosted.

## Browser tests

The final Playwright suite contains nine checks:

1. Actual backend invalid upload and incomplete-modality rejection, with removal of only the temporary test study.
2. Isolated HTTP 422 geometry and HTTP 404 empty-region presentation.
3. Isolated absent-checkpoint gating.
4. Isolated empty library and pending research states.
5. Isolated failed-inference error detail.
6. Real historical MRI reattachment, geometry-checked anatomy, modality and region controls, overlay opacity and browser NIfTI download.
7. Real landing → workspace → study → upload → validate → CPU inference → polling → workstation → genuine exports → reload/reopen workflow.
8. Principal-page screenshots and document overflow checks at all four requested viewport sizes.
9. Invalid job ID, actual unavailable model controls/PET-CT notice, invalid file selection and disconnected backend presentation.

Mock responses exist only in Playwright route interception for explicitly isolated error tests. The production app has no mock backend or default fixture data. Chromium uses SwiftShader for deterministic headless WebGL; this is rendering evidence, not a hardware GPU performance claim.

Final suite result is recorded in `artifacts/verification-summary.json`.

## Actual inference and HTTP evidence

The latest verified study used the repository's existing authorized **BRATS_004** MRI, without downloading a dataset or training a model. The acquired pretrained MONAI SegResNet ran on CPU.

- Job: `e4d271fb-de3e-417a-8c3c-f95a22d7539c`.
- Backend-reported inference duration: **49.2626 seconds** (the complete browser workflow also includes uploads, validation, analytics and rendering).
- Missing modalities: none.
- Actual region volumes: WT 104,028 mm³ / 104.028 mL; TC 42,150 mm³ / 42.150 mL; ET 12,774 mm³ / 12.774 mL. These regions overlap and must not be summed.
- Browser page errors during the live workflow: **none**.
- NIfTI export: HTTP success and gzip signature checked.
- JSON export: HTTP success and genuine result/measurements inspected.
- GLB export: HTTP success, `glTF` signature checked and actual mesh rendered using GLTFLoader.
- Reopening after reload shows persisted masks and results while correctly discarding the browser-only source MRI attachment.

`artifacts/live-integration.json` contains the exact result and measurements; `artifacts/live-job.json` identifies the job. `artifacts/current-openapi.json` was retrieved from the running backend. `artifacts/api-contracts.json` records live dashboard, readiness, capabilities, device, registry, dataset, provenance, robustness and experiment-list responses.

These are integration tests, not new research accuracy results. The existing pretrained-checkpoint patient-overlap uncertainty remains disclosed.

## Responsive and visual review

Verified: **1920 × 1080, 1440 × 900, 1280 × 720, 390 × 844**. The nine main routes were opened at each size, with document-width assertions and full-page screenshots. Tables scroll internally. The mobile viewer displays one selected viewport, with a full-width inspector below. Keyboard slice navigation, labeled controls, focus styling, Radix confirmation semantics and reduced-motion styles are implemented.

Visual inspection covered landing desktop/mobile, dashboard mobile, research desktop, native-mask workstation, genuine colored GLB, and local MRI with verified overlay. Review corrected mobile headline spacing, mesh normals/shading and the NiiVue canvas container height. The Vite watcher excludes generated artifacts/reports to prevent development reloads from clearing in-memory medical sources during tests.

## Screenshots

`artifacts/` contains 39 delivery screenshots:

- `landing-{1920,1440,1280,390}.png`
- `dashboard-{1920,1440,1280,390}.png`
- `new-analysis-{1920,1440,1280,390}.png`
- `study-library-{1920,1440,1280,390}.png`
- `imaging-workstation-{1920,1440,1280,390}.png`
- `comparison-{1920,1440,1280,390}.png`
- `research-{1920,1440,1280,390}.png`
- `experiments-{1920,1440,1280,390}.png`
- `system-{1920,1440,1280,390}.png`
- `3d-viewer-1440.png`, `live-workstation.png`, `source-mri-verified.png`.

The comparison screenshot is an honest single-model unavailable state because no trained improved checkpoint is imported. It does not pretend that comparative inference ran. Final artifact metadata is in `artifacts/verification-summary.json`.

## Remaining limitations

See `FRONTEND_BACKEND_GAPS.md` for endpoint-specific behavior and required backend contracts. Historical source retrieval, all-variant NIfTI/JSON exports, running cancellation and whole-body inference are unavailable in the existing API. Improved/comparative inference and genuine GPU evaluation cannot be live-tested without a trained imported checkpoint and registered results. Oblique geometry and empty-region presentation were exercised with isolated browser fixtures; the live patient is axis-aligned with nonempty regions.

The real four-channel combined-file upload was verified. The separate-file assignment/upload UI is implemented against the same exact modality labels, but a complete separate-file live inference was not repeated. The backend's incomplete-modality and invalid-file HTTP rejection paths were exercised directly.

No Python source, backend tests, datasets, model configurations, checkpoints, frozen manifests or existing research results were modified. Real application database/filesystem state gained only the explicitly authorized verification studies/jobs. The temporary invalid-input contract-test studies were removed.

## Future checkpoint and result import

TanStack Query refreshes capability, model-registry and experiment-list responses every 30 seconds and on focus. Improved and comparative modes become selectable when the backend capability reports `available`. New registered experiment JSON renders its actual arms, conditions, patient/cohort counts, split labels, histories, metrics and confidence intervals without a hardcoded model/condition count. Training, availability, evaluation and evidence of improvement remain separate claims.

## Startup and changed files

```powershell
cd D:\Projects\TZ_CV_Proj\frontend
npm ci
.\start.ps1
```

Then open `http://127.0.0.1:5173`. Startup script PowerShell syntax was verified; the backend and Vite were also started and exercised directly during verification.

All delivery files are under `frontend/`: React/TypeScript source, CSS, package/lockfile, Vite/Vitest/Playwright/ESLint configuration, tests, startup script, PNG guide, license-generation script, third-party notices, README, gap report, this verification report and evidence artifacts. No source push or deployment was performed. The frontend-only commit hash is supplied in the final chat response; `git show --stat HEAD` lists the exact committed file inventory.
