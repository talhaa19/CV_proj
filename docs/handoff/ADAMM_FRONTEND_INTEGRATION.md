# AdaMM Frontend Integration Handoff (for Codex)

Status as of 2026-12-05: AdaMM (the instructor-approved primary methodology,
superseding the project's earlier MSD/SegResNet work) is implemented and
under real training. This document describes what's genuinely available
now, what's expected once training completes, and the exact API shapes --
no frontend source was modified to produce this document.

## What changed vs the existing (MSD-era) integration

The existing endpoints described in `docs/handoff/02_API_CONTRACT.md` and
`03_FRONTEND_INTEGRATION.md` (studies, uploads, jobs, slices, measurements,
mesh, exports) are **unchanged in shape** -- AdaMM reuses the same
study/job/viewer workflow, not a parallel API surface. What's different:

1. `GET /api/v1/system/model-registry` now reports AdaMM as
   `primary_methodology` (paper, architecture, dataset, training status) --
   the MSD-era SegResNet/M3AE references moved to `legacy_reference_models`,
   explicitly labeled historical, not current findings. **Any UI that
   displays "current model/research" should read `primary_methodology`,
   not `trained_models`/`legacy_reference_models`.**
2. `GET /api/v1/system/capabilities` has a new `adamm_inference` key
   (`"available"` once a real trained checkpoint is exported and
   registered, else an explicit `"unavailable: ..."` reason -- never a
   fake `"available"`). The existing `brain_mri_baseline_inference` /
   `brain_mri_improved_inference` keys are now suffixed `(legacy)` when
   available, to make clear in the UI that those are the prior cycle's
   models, not AdaMM.

## AdaMM-specific data conventions (differ from the legacy MSD pipeline)

- **Modality order**: `["T1", "T1Gd", "T2", "FLAIR"]` (not MSD's
  `["FLAIR", "T1w", "T1gd", "T2w"]`). Upload/modality-assignment UI for an
  AdaMM study should label modalities this way.
- **Segmentation regions**: `NET` (necrotic tumor core), `ED` (edema), `ET`
  (enhancing tumor) -- three **disjoint** classes (every tumor voxel
  belongs to at most one), unlike the legacy pipeline's overlapping
  composite `WT`/`TC`/`ET` regions. A tumor-measurement UI built for the
  legacy convention will need a parallel disjoint-region rendering mode
  (or a derived-composite view: `WT = NET ∪ ED ∪ ET`, `TC = NET ∪ ET`, if
  the existing WT/TC/ET visual language should be kept) -- **not yet
  implemented backend-side**; flagging here rather than silently assuming
  either choice.
- **Dataset**: Pretreat-MetsToBrain-Masks (brain **metastasis** cases, TCIA
  DOI 10.7937/6be1-r748) -- clinically distinct from the legacy pipeline's
  BraTS-derived glioma data (MSD Task01_BrainTumour). Any UI copy
  referencing "glioma" or the MSD dataset for AdaMM results needs updating
  to "brain metastasis" / "Pretreat-MetsToBrain-Masks".

## Update: job submission for `mode="adamm"` is now wired

`POST /api/v1/studies/{id}/jobs` with `{"mode": "adamm"}` is implemented
and tested (2 focused tests, `tests/test_api_v1.py::test_adamm_job_mode_*`).
It fails explicitly (`status="failed"`, a readable `error_detail`
mentioning "AdaMM") if no trained checkpoint is registered yet -- check
`GET /api/v1/system/capabilities`'s `adamm_inference` field at runtime
before assuming it will succeed, same as any other mode. A completed
AdaMM job's `InferenceResultRow` has `model_variant="adamm"` and populates
`net_voxels`/`ed_voxels`/`et_voxels` (not `tc_voxels`/`wt_voxels`) --
**check `model_variant` before deciding which voxel-count fields to read**.

`POST /api/v1/studies/{id}/validate` now also recognizes AdaMM's own
modality names (a real bug found and fixed while wiring this: it
previously only recognized the legacy FLAIR/T1w/T1gd/T2w names, so an
AdaMM-labeled upload would have been reported as "all modalities
missing" even with all four files present). It infers which convention a
study's uploaded files belong to from the names actually used -- there is
still no explicit `pipeline` field on `Study` to disambiguate up front
(a study using only "FLAIR", for instance, validates against the legacy
convention by design, since that name is shared between both and the
tie-break favors the already-established behavior).

## Update (2026-12-05, "PREPARE FINAL DELIVERY"): explicit pipeline selection + two more real bugs fixed

`Study` now has an optional `pipeline` field (`"legacy" | "adamm" | null`),
settable at study creation: `POST /api/v1/studies {"name": ..., "pipeline": "adamm"}`.
**This is the fix for the ambiguity flagged in the previous update above** --
a study that will only ever get a "FLAIR" upload (valid in both naming
conventions) used to tie and silently default to the legacy convention.
Set `pipeline` explicitly at creation time (the UI already knows which
upload flow the user picked) and `/validate` uses it directly, no
inference. Leaving it unset keeps the old inference-with-tie-break
behavior, unchanged, for any existing/older studies.

Two more real, confirmed bugs found and fixed while wiring this:

1. **`POST /api/v1/studies/{id}/upload` rejected AdaMM modality names
   outright** -- the endpoint's own modality whitelist only recognized the
   legacy MSD names (FLAIR/T1w/T1gd/T2w), so uploading a file with
   `modality=T1` or `modality=T1Gd` returned a 400 **before** `/validate`'s
   already-fixed dual-convention logic ever got a chance to run. The AdaMM
   upload workflow was blocked end-to-end despite the previous fix. Fixed:
   the whitelist now accepts both conventions' names plus `"4D"`.
2. **Viewer endpoints (`/slices`, `/measurements`, `/mesh`) only accepted
   `variant="improved"` or `"baseline"`** -- mechanically an AdaMM job's
   mask lives at the same DB field an "improved" job's does, so it would
   have "worked" if a frontend caller lied and passed `variant=improved`
   for an AdaMM job, but that's exactly the kind of leaky naming the
   pipeline-selection item above is about. `variant="adamm"` is now
   accepted as a real, honest alias -- **use `variant=adamm` for AdaMM
   jobs on these three endpoints**, not `variant=improved`.

## What's still NOT wired (disclosed, not hidden)
- **Comparative view combining legacy-baseline vs AdaMM** is not specified
  yet -- the existing `mode="comparative"` job type compares the legacy
  baseline vs the legacy improved model, not AdaMM. A three-way or
  AdaMM-vs-legacy comparison would need its own job mode, not yet added.
- **Whole-body PET/CT remains unavailable** (unchanged from the legacy
  cycle) -- AdaMM as implemented is brain-MRI-only, matching the paper's
  own scope.

## Checkpoint/training status (live)

See `docs/handoff/ADAMM_EXECUTION_PROGRESS.md` for the authoritative,
continuously-updated status of the real training run (PID, log path,
budget, current phase). Do not hardcode "training complete" anywhere in
the frontend -- poll `GET /api/v1/system/capabilities` or
`GET /api/v1/system/model-registry` for the live status instead.

## Output-semantics correction (2026-12-05, independent audit, item 8)

`binary_masks`' NET/ED/ET channels (from `/predict`-style AdaMM responses)
used to be independently thresholded per channel, which could mark the
same voxel active in more than one of NET/ED/ET despite those being
largely disjoint anatomical regions in this convention (see
`oncoscope/models/adamm/lgrm.py`'s own HONEST NOTE — NOT the nested
WT/TC/ET convention used elsewhere in this project, where overlap between
channels IS expected). This is now fixed server-side
(`_decode_mutually_exclusive_masks` in `adamm_predict.py`): each voxel is
assigned to at most one of NET/ED/ET. **No API shape or field change** —
`probabilities`/`binary_masks` have the same shape as before — but any
frontend code that previously summed per-channel voxel counts and expected
them to NOT necessarily add up to the total lesion voxel count should be
aware overlaps are no longer possible; a voxel is in exactly zero or one
channel now, never two or three.

## Real visualization assets

Genuine MRI visualization assets from the real Pretreat-MetsToBrain-Masks
dataset (slice renders, overlays) for frontend demo/example use have **not
yet been generated** as of this document's writing -- planned once a real
trained checkpoint exists and the end-to-end HTTP workflow is verified
against it (see `docs/handoff/ADAMM_EXECUTION_PROGRESS.md`'s remaining-work
section). This document will be updated with exact asset paths once that
happens, rather than this section being silently left stale.

## Backend corrections for Codex's frontend (2026-12-05, "FINAL ADAMM BACKEND
## INTEGRATION CLOSURE" directive)

Codex's own `docs/handoff/FINAL_FRONTEND_VERIFICATION.md` (verified against
backend commit `1c49046`) listed 6 concrete backend gaps blocking real
frontend workflows. All 6 are now fixed server-side -- see
`docs/handoff/ADAMM_EXECUTION_PROGRESS.md`'s "FINAL ADAMM BACKEND
INTEGRATION CLOSURE" checkpoint for the full list. Summary of what changed
from the frontend's point of view, no frontend code touched:

- `POST /api/v1/studies/{id}/validate` now actually validates+accepts an
  AdaMM study with ANY nonempty T1/T1Gd/T2/FLAIR combination (previously
  required all four) -- real missing-modality submission is unblocked.
- `GET /api/v1/jobs/{id}/result` and `/export/json` now include
  `model_variant` and genuine `NET`/`ED`/`ET` voxel counts for AdaMM jobs.
- New `GET /api/v1/studies/{id}/files/{file_id}/source` for genuine
  original-volume retrieval; `GET /api/v1/studies/{id}` now also returns
  each file's `sha256`, giving `frontend/src/anatomy.tsx`'s existing
  source-identity check a real expected value instead of always falling
  back to "backend hash unavailable."
- `GET /api/v1/system/capabilities`'s `adamm_inference` field still returns
  the exact literal `"available"` string `frontend/src/new-analysis.tsx`
  gates auto-enablement on -- unchanged on purpose. A new
  `adamm_inference_state` field (`unavailable`/`available`/`trained`/
  `evaluated`) is additive, for any future, more granular display.
- `GET /api/v1/system/dataset-summary`, `/api/v1/research/robustness-results`,
  and `/api/v1/research/model-provenance` keep every field they returned
  before (so `dataset.data?.patient_count` etc. in
  `frontend/src/research.tsx` is unaffected) and additively expose real
  Pretreat/AdaMM dataset, split, and checkpoint provenance alongside the
  historical MSD content.
- Once the corrected training run's checkpoint is evaluated, the registered
  experiment's `results_json_path` artifact will be the comprehensive
  structure described in `ADAMM_EXECUTION_PROGRESS.md` item 6 (real training
  histories, per-patient rows, per-condition aggregates, checkpoint hashes,
  gating config) -- shaped to be consumable by the existing generic
  `Evidence`/`TrainingHistory`/`DataView` components in
  `frontend/src/research.tsx`, per Codex's own guidance on what those
  components expect (numeric `epoch` arrays, `student_by_condition`/
  `teacher_by_condition` dicts).
