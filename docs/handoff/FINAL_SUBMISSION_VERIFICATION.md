# Final submission frontend verification

Latest focused usability follow-up:
[FINAL_ACCEPTANCE_POLISH.md](FINAL_ACCEPTANCE_POLISH.md).

Verified December 5, 2026 (Asia/Karachi), against backend commit `f23afb4`.
Frontend implementation builds on `f6751bb`. The final submission commit can
be identified with `git log -1 -- docs/handoff/FINAL_SUBMISSION_VERIFICATION.md`.

## Scientific integration

The live registered comprehensive experiment remains
`f62af23e-4c43-4927-9660-6632832e024e`, served by
`/api/v1/research/experiments/{id}/results`. The source is
`artifacts/adamm_cpu/final_experiment_artifact.json`, not a test fixture or
standalone selection JSON. Backend `b9cc61d` and its `f23afb4` corrections,
original-source retrieval, JSON export variant handling, the live capability
response and genuine visualization provenance were inspected.

- Corrected student: **16 epochs, 0–15**, excluding the discarded probe.
- Teacher: **11 main-run epochs, 0–10**, excluding its discarded prefix.
- Student evaluation: **15 nonempty modality combinations**, eight frozen
  validation patients, **120 patient-condition observations**.
- Teacher/student charts require the same verified eight-patient cohort and
  agreement with the artifact's complete-input aggregates. Mismatched cohort
  or fixture data is rejected rather than plotted.
- Undefined and nonfinite observations retain their scientific meaning;
  finite-patient denominators are displayed. Genuine zeros remain zero.
- AdaMM visualization, measurement and mesh requests use **NET / ED / ET**
  and `variant=adamm`. Legacy TC/WT response aliases are ignored by those views.
- Historical MSD studies, models and metrics remain explicitly labeled and
  separate from current AdaMM evidence.

Complete-input mean Dice (teacher / student): NET **0.007568 / 0.000000**,
ED **0.364071 / 0.268651**, ET **0.232030 / 0.212076**. NET has four finite
observations out of eight per model. The interface explicitly discloses low
Dice, failed NET segmentation, false positives, reduced CPU training at 64³
patches, the three-hour student budget and the small validation cohort.
There is no claim of improvement, controlled ablation, held-out test evidence
or clinical validation.

Deployment student SHA-256:
`2af90debcf4c2287085e47991c3851fca84d5904cd2872f63e92fcc63fe6d7df`.

## Imaging and presentation

Original uploaded MRI is retrieved using opaque study/file ids and checked
against its recorded SHA-256. NiiVue verifies native dimensions and affine
against the genuine segmentation before displaying aligned overlays.
Interactive reconstruction uses the backend's unmodified GLB geometry.
Empty NET/ET outputs are valid outcomes: no invented regions, no substitute
meshes, and no enabled GLB/focus action for an empty region.

Hero textures, the prediction reveal and workstation preview use genuine
AdaMM assets documented in
`frontend/public/visual-kit/adamm/provenance.json`. Existing expert-reference
anatomy retains its own annotation provenance and is not relabeled as model
output. Visibility and compact layouts from the deployed implementation are
preserved. Actual fragmented false-positive predictions are not beautified.

Three focused frontend corrections were made during this submission audit:

1. Returning to a cached MRI modality previously cleared the recovered source
   after its cache effect ran, leaving mask-only views. The reset now runs
   before applying the cached file; switching through all four modalities is
   covered by a real browser regression.
2. The System capability matrix now displays the backend's `evaluated` state
   instead of classifying that metadata string as unavailable.
3. The single-prediction AdaMM comparison fallback directs users to the actual
   cohort comparison rather than implying a checkpoint is still pending.

Retrieved MRI is now explicitly labeled as the original uploaded MRI; manual
attachments retain their own label. No backend, model or training files were
modified, and the persistent backend was not restarted.

## Browser control audit

`frontend/tests/submission-controls.spec.ts` checks the actual running UI:

- Landing technology/research anchors and workspace launch; all six sidebar
  navigation destinations; desktop collapse and mobile open/close behavior.
- Study search, status/methodology filters, pagination, details and associated
  analyses. The existing study's delete confirmation is opened and cancelled;
  no existing research data is deleted.
- Every supplied combination metric and training-history selector option;
  methodology/historical disclosure controls; actual registered experiment
  opening; system checkpoint hash expand/collapse and clipboard copying.
- Four source MRI modalities, including cache returns; MRI drag modes,
  window/level/zoom and opacity; anatomy expansion and keyboard navigation;
  source detach and three-plane mask sliders/keyboard navigation.
- Actual ED mesh visibility, opacity, wireframe, fit/reset and expansion;
  empty NET/ET focus/export disabled states; honest single-job comparison
  fallback.

The saved `control-inventory.json` records rendered navigation links,
buttons, selectors, inputs, disclosures and disabled states. External
third-party documentation links were inspected as destinations; this is not
a claim of testing those websites. Destructive confirmations, retraining and
unavailable legacy/PET actions were not executed. Error and unavailable states
remain explicit, rather than presenting nonfunctional controls as successful.

## Real inference, exports and final checks

The refreshed browser run uploaded genuine validation-case files and created
new `pipeline=adamm`, `mode=adamm` analyses without API interception:

| Input | Patient | Job | Observed CPU inference | NET / ED / ET voxels |
| --- | --- | --- | ---: | --- |
| Complete | BraTS-MET-00090-000 | `46ee6cee-1615-4553-bcaa-9f0ae755c24e` | 52.1685 s | 0 / 28335 / 0 |
| Missing T1Gd | BraTS-MET-00100-000 | `0294f5eb-ae2f-4281-a1cd-ede12b6feafa` | 33.6784 s | 0 / 32381 / 0 |

Both completed and displayed verified source/segmentation geometry. ED volumes
were 28335 and 32381 mm³, with 139 and 137 connected regions respectively.
NET/ET were genuinely empty. Browser downloads verified actual JSON variant
and voxel counts, NIfTI gzip bytes, and the GLB `glTF` header. Empty-region mesh
requests returned the expected 404 "nothing to mesh". These observed timings
are demonstration runs, not a controlled benchmark or an improvement claim.

- `npm run typecheck`: passed.
- `npm run lint`: passed.
- `npm run test`: **20 passed**, three files.
- `npm run build`: passed; existing large viewer/codec chunk advisory only.
- `npx playwright test tests/deployed-delivery.spec.ts tests/hero-correction.spec.ts --reporter=list`:
  **5 passed**, 4.9 minutes, including the two real inference/export cases.
- `npx playwright test tests/submission-controls.spec.ts --reporter=list`:
  **2 passed**, 2.6 minutes. Navigation/mobile screenshots and the complete
  genuine workstation interaction sequence passed with no page exceptions.
  Combined with the deployed-delivery/hero run: **7 targeted browser scenarios**.
- Core delivered layouts passed at 1920×1080, 1440×900, 1280×720 and 390×844,
  without root horizontal overflow or page exceptions. Additional navigation
  pages have desktop/mobile captures in the submission control audit.

This is targeted verification, not a claim that the historical legacy E2E
suite or third-party websites were rerun. Existing studies and raw training
artifacts are preserved.

See [the deployed delivery report](FINAL_FRONTEND_DELIVERY.md) for the earlier
complete/missing demonstration, detailed artifact conventions and source/mesh
provenance. Final screenshots and control inventory are in
`frontend/artifacts/submission-final/`; actual inference/download evidence is
in `frontend/artifacts/deployed-delivery/browser-inference-verification.json`.

## Screenshot index

Desktop and mobile captures cover landing, overview, upload, study library,
research, experiments, system and workstation. Additional desktop captures
cover study details, opened experiment, expanded 3D, single-job comparison,
and the real complete/missing analysis results. The screenshot directories
contain genuine browser renders, not mockups.

| Page | Desktop screenshot | Mobile screenshot |
| --- | --- | --- |
| Landing | [Desktop](../../frontend/artifacts/deployed-delivery/landing-1440.png) | [Mobile](../../frontend/artifacts/submission-final/landing-390.png) |
| Overview | [Desktop](../../frontend/artifacts/submission-final/overview-1440.png) | [Mobile](../../frontend/artifacts/submission-final/overview-390.png) |
| New analysis | [Desktop](../../frontend/artifacts/submission-final/new-analysis-1440.png) | [Mobile](../../frontend/artifacts/submission-final/new-analysis-390.png) |
| Studies | [Desktop](../../frontend/artifacts/submission-final/studies-1440.png) | [Mobile](../../frontend/artifacts/submission-final/studies-390.png) |
| Research | [Desktop](../../frontend/artifacts/submission-final/research-1440.png) | [Mobile](../../frontend/artifacts/submission-final/research-390.png) |
| Experiments | [Desktop](../../frontend/artifacts/submission-final/experiment-results-1440.png) | [Mobile](../../frontend/artifacts/submission-final/experiments-390.png) |
| System | [Desktop](../../frontend/artifacts/submission-final/system-1440.png) | [Mobile](../../frontend/artifacts/submission-final/system-390.png) |
| Workstation | [Desktop](../../frontend/artifacts/submission-final/workstation-1440.png) | [Mobile](../../frontend/artifacts/deployed-delivery/workstation-390.png) |

Additional screenshots: [complete result](../../frontend/artifacts/deployed-delivery/complete-result.png),
[missing-T1Gd result](../../frontend/artifacts/deployed-delivery/missing-T1Gd-result.png),
[study details](../../frontend/artifacts/submission-final/study-details-1440.png),
[expanded 3D](../../frontend/artifacts/submission-final/expanded-3d-1440.png),
[single-job comparison fallback](../../frontend/artifacts/submission-final/comparison-1440.png).

Preview: `http://127.0.0.1:5173`; existing backend:
`http://127.0.0.1:8000`. No backend or training startup is required.
