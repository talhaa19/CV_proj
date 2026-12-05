# Final frontend verification — OncoScope 3D

Latest submission audit, refreshed inference and navigation/control evidence:
[FINAL_SUBMISSION_VERIFICATION.md](FINAL_SUBMISSION_VERIFICATION.md).

The deployed-model delivery and real complete/missing-modality verification are
now documented in [FINAL_FRONTEND_DELIVERY.md](FINAL_FRONTEND_DELIVERY.md).
The pre-checkpoint limitations below are retained as a dated historical record.

Verified December 5, 2026, Asia/Karachi. Frontend work in
`D:\Projects\TZ_CV_Proj`, branch `main`, against backend commit
`1c490462f86708891f2501e418a9b470c247f918`. Concurrent backend/training changes
were preserved and excluded from frontend commits. No training process was
stopped, restarted or modified. No model inference was launched by this work.
Claude concurrently committed and pushed `237819b` and `7e55748` (corrected
training entry point and launch documentation); this frontend milestone builds
on those commits without changing their files.

## Completed pages and functionality

- Landing: existing editorial design and thin WebGL planes retained; real
  Pretreat validation MRI and explicitly expert-annotation overlays replace
  the old primary imagery. Drag, reset, bounded idle yaw, texture filtering,
  reduced-motion and unavailable-WebGL fallbacks retained and verified.
  The existing workstation capture is explicitly historical MSD/SegResNet.
- Overview: actual study/activity data, direct reopening and live AdaMM readiness.
- New analysis: T1, T1Gd, T2, FLAIR slots; drag/drop and browsing; size/type/3D
  header checks, previews, present/missing indicators, dimensions/affine checks
  for newly selected volumes, upload progress, errors and explicit preparation.
  Creates `pipeline: adamm`; only submits `mode: adamm`. All-missing input blocked.
  Partial uploads persist; saved studies can be reopened to add missing inputs.
  Successful uploads are not repeated on an in-session retry.
- Study library/details: existing page-scoped search, status filter, pagination,
  reopening, direct workstation access, confirmed deletion and saved AdaMM
  submission preserved. The real-upload verification deleted only its own
  disposable study afterward; existing studies were retained.
- Workstation: variant-dependent region controls, measurements, slices, native
  geometry meshes and GLB downloads. AdaMM uses NET/ED/ET and `variant=adamm`;
  legacy uses WT/TC/ET. Empty regions disable futile GLB export and show an
  explanation. No overlapping legacy volumes are added as an AdaMM total.
  Existing NiiVue anatomy controls, source SHA-256 checks, affine alignment,
  crosshairs, slice synchronization, window/level, pan/zoom, reset, lesion focus,
  mesh region visibility/opacity, camera framing and expanded views retained.
  Historical unavailable anatomy is explicitly mask-only. No fabricated anatomy.
- Research/experiments: paper, dataset, split, SVG teacher/student/BBDM/GARM/LGRM
  schematic and interactive 15-combination routing matrix. Corrected AdaMM
  experiment selection excludes names/paths marked legacy, archived or defective.
  Registered artifacts feed supplied teacher/student histories, region/condition
  charts and patient tables. NET/ED/ET, lesion-prefixed metrics and undefined
  values stay distinct. Published results are never substituted for our results.
  Historical MSD research remains inside an explicitly labeled disclosure.
- System: live primary-method registry, capability matrix, CPU/device,
  availability, structured provenance, expandable/copyable hashes, wrapped paths,
  and explicitly historical model/dataset records.

## Actual API integrations

`/api/v1` is the default base, configurable through `VITE_API_BASE`.

| Workflow | Real endpoint |
| --- | --- |
| Overview | GET `/dashboard` |
| Create/list/reopen/delete | POST/GET `/studies`, GET/DELETE `/studies/{id}` |
| Upload/validate | POST `/studies/{id}/upload?modality=...`, POST `/studies/{id}/validate` |
| AdaMM job | POST `/studies/{id}/jobs` with `{"mode":"adamm"}` |
| Job/result/cancel | GET `/jobs/{id}`, GET `/jobs/{id}/result`, POST `/jobs/{id}/cancel` |
| Slices/measurements/mesh | GET `/jobs/{id}/slices/{plane}/{index}`, `/measurements`, `/mesh/{region}` with the correct variant |
| Exports | GET `/jobs/{id}/export/nifti`, `/export/json`, `/mesh/{region}?format=glb&variant=...` |
| Readiness/provenance | GET `/system/capabilities`, `/model-registry`, `/health`, `/ready`, `/device`, `/dataset-summary` |
| Research | GET `/research/experiments`, `/experiments/{id}/results`, `/robustness-results`, `/model-provenance` |

Readiness queries refresh every 30 seconds; queued/running jobs every 3 seconds
and stop polling at terminal states. React Query caches results and passes
abort signals. Viewers and research are lazy-loaded; source volumes stay in
bounded browser memory. Mesh rendering is demand-driven with resource disposal.

## Model-readiness behavior and backend dependencies

Live API verification reports AdaMM **unavailable: training in progress or
checkpoint not yet exported**. This ambiguous backend status is preserved; the
frontend does not infer a successful training or evaluation state. Run actions
enable automatically once `adamm_inference` equals `available`, with a second
live readiness check before submission. Upload preparation remains usable.

Concrete source-confirmed backend limitations, left for Claude:

1. `/validate` still sets incomplete studies to `invalid`, and job submission
   requires `validated`. Thus **real missing-modality HTTP inference is blocked**
   even though the architecture supports it. The UI allows partial preparation,
   reports the rejection and never lies about validation. Once the validator
   accepts a combination, this frontend submits it without requiring all four
   locally. The current validation limitation is explicitly disclosed.
2. `/jobs/{id}/result` omits `model_variant`, `net_voxels` and `ed_voxels` and
   always exposes legacy count keys. Frontend accepts `model_variant` when
   supplied and otherwise uses persisted `job.mode`; AdaMM quantitative UI uses
   the correctly named `/measurements?variant=adamm` fields, not legacy counts.
   Backend JSON export includes legacy aliases; the AdaMM viewer discloses this.
3. `/system/dataset-summary`, `/research/robustness-results` and
   `/research/model-provenance` currently serve historical MSD artifacts.
   Pretreat counts are independently verified from the local manifest and
   clearly dated. No primary evaluation is fabricated from historical endpoints.
4. Register genuine AdaMM JSON artifacts through the existing experiment API.
   Use an explicit AdaMM experiment name and a corrected run description; include
   dataset/cohort, split, checkpoint SHA-256, configuration and units. Numeric
   `epoch` arrays render as training curves; NET/ED/ET metric rows or
   `student_by_condition` / `teacher_by_condition` dictionaries render as evidence.
   Corrected histories are not currently exposed by a dedicated live endpoint.
   The UI discovers registered experiments automatically, not disk training logs.
5. Same-patient AdaMM teacher/student comparison is unsupported. Existing
   comparative jobs compare legacy models only. No AdaMM comparison control or
   fabricated report export is offered. PET/CT remains unavailable.
6. Historical source retrieval is absent. The user can attach a verified original
   volume; a source with a mismatched hash or affine cannot receive an overlay.

## Visualization asset provenance and future predictions

`frontend/public/visual-kit/pretreat/provenance.json` records patient
`BraTS-MET-00090-000`, the first validation patient in patient-id sort order.
Axial voxel 121 has maximum expert annotation area; five hero planes use voxels
109, 115, 121, 127 and 133. No held-out test patient was selected. Source MRI
hashes, expert mask hash, shapes and affines are verified by
`frontend/scripts/generate-pretreat-assets.py`. Rendered presentation PNGs only;
no raw volumes, weights or training artifacts are committed.

To replace the hero with genuine AdaMM predictions, provide the five same-case
plane PNGs, fallback and provenance under `/visual-kit/`, then update
`frontend/public/visual-kit/hero-assets.json`: `kind: prediction`,
`model_variant: adamm`, real 64-character `checkpoint_sha256`, `case_id`,
`provenance_url`, `fallback`, `textures`. The runtime validates the manifest and
changes its labeling automatically. Prediction identity and generation must be
verified by Claude; supplying a manifest is not itself proof of inference.
The annotation comparison section remains explicitly ground truth.

## Browser verification

Real Chromium, one worker, no repeated full-volume inference. Pages checked:
landing, overview, new analysis, library, research, experiments and system at
**1920×1080, 1440×900, 1280×720, 390×844**. The historical workstation was also
checked at all four sizes. No horizontal page overflow or page exceptions in
the main-page sweep. Manual in-app-browser inspection verified navigation,
readiness, primary research labels, pending evidence and FLAIR adapter route 8.

Targeted browser coverage:

- Genuine validation-case FLAIR upload → partial save/rejection → reopen saved
  study → add T1/T1Gd/T2 → complete validation. No job/inference submitted.
- Isolated API readiness transition enables the button on a polling update;
  exact `pipeline: adamm` and `mode: adamm` assertions. This simulates future
  availability, **not a real checkpoint/inference result**.
- Isolated completed AdaMM response requests `variant=adamm`, NET/ED/ET,
  zero-region handling and unavailable comparison; not scientific evidence.
- Isolated genuine-shaped experiment artifact verifies both supplied training
  curves and NET patient-table semantics; fixture values are not app data.
- WebGL unavailable and reduced-motion static fallbacks. A stale fallback label
  discovered by this test was fixed and its rerun passed.
- Existing hero entry separation, drag/keyboard interaction, bounded idle yaw,
  reset and framing passed the retained hero-correction regression.
- Existing historical workstation: mask-only truth, lesion focus, real GLB,
  NIfTI/JSON endpoints (HTTP 200), expanded 3D and responsive layouts.

Screenshots: `frontend/artifacts/final-adamm/`. Representative captures:

- `landing-1440.png`, `overview-1440.png`
- `upload-390.png`, `real-uploads-validated.png`
- `studies-1440.png`, `research-1440.png`, `experiments-1440.png`
- `system-390.png`, `workstation-1440.png`

Other viewport captures remain in that local directory. The file named
`isolated-chart-fixture-NOT-results.png` is test-fixture evidence only and is
not a research result or submission performance figure.

## Build and test results

- `npm run typecheck`: passed; also enforced by `npm run build`.
- `npm run lint`: passed.
- `npm run test`: **16 passed** in two files.
- `tests/adamm-readiness.spec.ts`: six initial scenarios passed; registered
  chart scenario added and passed separately. Final saved-study/reopen and
  viewport changes were rerun successfully. Seven distinct scenarios total.
- `tests/hero-correction.spec.ts`: **1 passed**.
- `npm run build`: passed. Existing lazy medical-volume/codec chunks trigger
  Vite's >500 kB warning; no build failure. No full legacy E2E suite claim:
  older suites reference the retired 4D upload UI and removed MSD raw volumes.

## Startup and remaining demonstration

From `D:\Projects\TZ_CV_Proj`, two terminals:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m uvicorn oncoscope.api.main:app --host 127.0.0.1 --port 8000
```

```powershell
Set-Location D:\Projects\TZ_CV_Proj\frontend
npm run dev -- --port 5173 --strictPort
```

Existing convenience entry: `powershell -ExecutionPolicy Bypass -File .\frontend\start.ps1`.
It reuses an existing backend. Preview: `http://127.0.0.1:5173`.

After Claude registers and evaluates the corrected checkpoint: reopen a prepared
AdaMM study, submit one authorized real case, verify native-grid segmentation,
NET/ED/ET measurements, genuine GLBs, exports, checkpoint identity and registered
evaluation. Then update this verification with actual job id, latency and
result provenance. **Full live AdaMM demonstration remains backend-dependent
and is not claimed complete here.**

## Git handoff

Frontend implementation commit is recorded below after verification. A separate
documentation commit follows it. Only intended frontend files and this handoff
are staged. Backend edits, training histories, datasets, model checkpoints,
databases and credentials are excluded. Pushes use ordinary `main` updates.

Final frontend implementation commit:
`5dd30c0f8da523186003580888804413129bec3a`
(`feat(frontend): complete AdaMM workspace integration and verification`).
Pushed successfully to `origin/main`, preserving Claude's two concurrent
training commits. This handoff is the subsequent documentation-only milestone;
its identity can be retrieved with `git log -1 -- docs/handoff/FINAL_FRONTEND_VERIFICATION.md`.
Frontend HTTP 200 and unavailable-AdaMM capability were rechecked after the
implementation push. Nine representative screenshots are versioned; remaining
local screenshots and the explicitly named chart fixture screenshot are ignored.
