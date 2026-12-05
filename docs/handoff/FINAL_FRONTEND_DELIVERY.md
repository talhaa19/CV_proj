# Final deployed AdaMM frontend delivery

Final submission audit and additional control/screenshot evidence:
[FINAL_SUBMISSION_VERIFICATION.md](FINAL_SUBMISSION_VERIFICATION.md).

Verified December 5, 2026 (Asia/Karachi), `D:\Projects\TZ_CV_Proj`, branch `main`.
This supersedes the checkpoint-dependent limitations in the earlier
`FINAL_FRONTEND_VERIFICATION.md` and `frontend/FINAL_FRONTEND_POLISH.md`.

## Backend and scientific evidence inspected

Read `b9cc61d` and the subsequent `f23afb4` independent-audit corrections (comparison
fixture isolation, JSON export variant, corrected-student probe removal).
The running backend reports `adamm_inference=available` and
`adamm_inference_state=evaluated`. No backend/model/training code was changed
by this frontend delivery, and the backend was not started, stopped or restarted
by Codex. Concurrent Claude backend commits and artifacts were preserved.

Authoritative frontend evidence is the live registered experiment:

- Experiment id: `f62af23e-4c43-4927-9660-6632832e024e`.
- API: `GET /api/v1/research/experiments/{id}/results`.
- Comprehensive artifact: `artifacts/adamm_cpu/final_experiment_artifact.json`.
- Eight frozen validation patients, 15 nonempty modality combinations,
  120 student patient-condition observations. No held-out test patients used.
- Deployment student SHA-256:
  `2af90debcf4c2287085e47991c3851fca84d5904cd2872f63e92fcc63fe6d7df`.

The registered artifact, not a standalone test-overwritten comparison file,
drives the charts. The frontend independently checks comparison patient ids,
cohort counts and equality with teacher/student complete-input aggregates
before drawing a comparison. A mismatch produces an explicit unavailable state.

## Delivered research views

- Genuine teacher and corrected-student histories: numeric CSV fields are
  parsed; any discarded prefix before the final contiguous epoch-0 restart is
  excluded. The displayed main runs contain 11 teacher epochs (0–10) and
  16 corrected-student epochs (0–15). The corrected artifact already excludes
  its student probe; the teacher probe is filtered on display. Source histories
  are never rewritten. Loss charts use independent axes and disclose that the
  objectives differ. Student validation Dice is selectable separately.
- A compact, scrollable 15-condition table with NET/ED/ET Dice, IoU, HD95 in mm,
  precision, sensitivity/recall, false-positive and false-negative volumes.
  Each metric shows its finite-patient denominator. NaN stays undefined,
  infinity stays nonfinite, and zero is not replaced by a missing value.
- Fixed-axis teacher-versus-student Dice chart using the verified identical
  eight-patient complete-input cohort. Actual means:

| Region | Teacher | Student |
| --- | ---: | ---: |
| NET | 0.007568 | 0.000000 |
| ED | 0.364071 | 0.268651 |
| ET | 0.232030 | 0.212076 |

NET Dice has four finite observations per model out of the eight patients;
absent-in-both Dice is undefined and excluded. No confidence interval,
significance, controlled ablation, clinical utility or student improvement
claim is made. The teacher scores higher in all three reported means.

- Prominent disclosure of low Dice, failed NET segmentation, substantial
  errors, 64³ CPU training patches, the 3-hour authorized student budget,
  reduced epoch counts and the small validation evaluation cohort. Training
  patch-validation/selection scores are distinguished from full-volume results.
- Per-patient observations, adapter update counts, gating configuration,
  checkpoint hashes and metric conventions remain available for inspection.
  Both the primary laboratory and opened comprehensive experiment use this
  same rendering path. Historical MSD evidence stays separately labeled.

## Source MRI, workstation and genuine assets

The viewer resolves the job's study and retrieves source MRI using opaque ids:
`GET /api/v1/studies/{study_id}/files/{file_id}/source`. It verifies the file
against the recorded SHA-256 before attaching it. NiiVue independently checks
dimensions and affine compatibility with the actual exported segmentation.
Requests can be cancelled; files remain in bounded in-memory caches. Missing
modalities cannot be selected as retrieved anatomy. Manual attachment and
truthful source-unavailable fallbacks remain usable for historical studies.

AdaMM viewers request NET/ED/ET with `variant=adamm`, select a genuine nonempty
region initially, and retain native backend GLB geometry. Empty regions show an
explicit valid-empty state and disable futile mesh export; no regions or meshes
are fabricated. The mesh legend distinguishes disjoint AdaMM classes from the
historical overlapping convention.

`frontend/public/visual-kit/adamm/provenance.json` records the original deployed
job `09a55765-1cbc-433f-916f-0b89545d5cb8`, study
`e192d7c6-f983-4562-9498-eb02285f5a54`, validation patient
`BraTS-MET-00090-000`, source/mask hashes, affine, shape, slice indices and
limitations. The case has NET=0, ED=28335, ET=0 predicted voxels. The prediction
has false positives; the mesh is deliberately not beautified into a tumor-like
shape. The actual workstation capture shows this job and its real measurements.

`frontend/scripts/export-deployed-adamm-assets.py` generated raster presentation
assets from that existing job via the real source/NIfTI endpoints without any
new inference. It verifies source hashes, grid equality, disjoint mask channels
and exact agreement with API voxel counts. It is pinned to the verified release
checkpoint; it refuses to silently relabel an old job with future model weights.

The landing hero, source/prediction reveal and workstation capture now use these
genuine AdaMM assets through `hero-assets.json`. The hero labels actual model
output and nonempty classes. The reveal preserves the full prediction frame so
false positives are not cropped away. Existing modality-only expert-reference
imagery remains truthfully labeled with its own slice/provenance. No raw MRI,
checkpoint or generated delivery archive was added by the frontend commit.

## Real browser inference and exports

The browser uploaded the actual first two predetermined validation cases,
created `pipeline=adamm` studies, validated them, and submitted `mode=adamm`.
These are genuine new CPU inference jobs, not intercepted API fixtures:

| Input | Patient | Job | Backend inference time | NET / ED / ET voxels |
| --- | --- | --- | ---: | --- |
| Complete | BraTS-MET-00090-000 | `d1b8248b-57c4-4cc6-b444-984bdb80e828` | 68.3444 s | 0 / 28335 / 0 |
| Missing T1Gd | BraTS-MET-00100-000 | `b7ec1401-12f4-41f5-ac5d-b29fcc87dcd2` | 39.0490 s | 0 / 32381 / 0 |

Both completed, displayed genuine source anatomy and aligned segmentation, and
passed real browser downloads of NIfTI, JSON and GLB. NIfTI gzip bytes and GLB
`glTF` headers were checked. JSON had `job.model_variant=adamm`, correct
NET/ED/ET counts and `measurements.variant=adamm`. Actual measurement volumes and
lesion counts were checked. Zero NET/ET mesh requests returned the expected
404 "nothing to mesh" response; these are valid empty outputs, not failed jobs.

These two observed timings are demonstration runs, not a new benchmark or a
replacement for the registered eight-patient latency results. New completed
studies were retained for reopening. Detailed evidence is saved at
`frontend/artifacts/deployed-delivery/browser-inference-verification.json`.

## Verification and screenshots

- TypeScript: passed directly and in the production build.
- Lint: passed.
- Unit tests: 20 passed across three files, including real-artifact history,
  cohort/comparison integrity and numeric/nonfinite semantics.
- Targeted browser scenarios passed: registered comprehensive evidence and
  retrieved-source workstation; real complete/missing inference plus exports;
  responsive delivered pages; retained hero interaction/framing regression.
- Landing, new-analysis, studies, research and workstation were checked at
  1920×1080, 1440×900, 1280×720 and 390×844. No page exceptions or horizontal
  page overflow in the sweeps. Tables/charts use bounded internal scrolling.
- Manual in-app-browser inspection confirmed real anatomy, SHA-256/geometry
  verification, ED 28.34 mL / 139 connected regions, a real ED mesh, and the
  valid empty NET state with disabled GLB export.
- Production build passed. Existing large medical-viewer/codec chunk advisory
  remains; routes are lazy-loaded. No full legacy E2E-suite claim is made.

Representative screenshots in `frontend/artifacts/deployed-delivery/`:
`landing-1440.png`, `research-1440.png`, `workstation-1440.png`,
`workstation-390.png`, `complete-result.png`, `missing-T1Gd-result.png`,
`new-analysis-1280.png`, `studies-1440.png`. Other viewport captures remain local.

## Startup and Git handoff

The persistent backend remains on `http://127.0.0.1:8000`. Preview is
`http://127.0.0.1:5173`. Frontend startup:

```powershell
Set-Location D:\Projects\TZ_CV_Proj\frontend
npm run dev -- --port 5173 --strictPort
```

Use the existing persistent backend rather than restarting it. A clean frontend
install uses `npm ci`; verification commands are `npm run typecheck`,
`npm run lint`, `npm run test`, `npm run build` and the targeted specs above.
The real-inference browser test deliberately creates two new jobs; rerun it only
when another real demonstration is needed.

Only frontend files, presentation assets, relevant verification evidence and
this handoff are staged. Claude's backend/model changes and raw training outputs
are preserved. The final frontend commit is identifiable with
`git log -1 -- docs/handoff/FINAL_FRONTEND_DELIVERY.md`; it follows the latest
backend audit corrections and is pushed to `origin/main` without force.
