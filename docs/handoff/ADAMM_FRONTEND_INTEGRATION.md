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

## What's NOT yet wired (disclosed, not hidden)

- **Job submission for `mode="adamm"`** is not yet implemented in
  `oncoscope/api/main.py`'s job-processing pipeline as of this document's
  writing (training was still running; this is the next backend step once
  it completes and the checkpoint is registered). Do not build frontend UI
  that assumes this mode is already submittable -- check
  `GET /api/v1/system/capabilities`'s `adamm_inference` field at runtime
  rather than hardcoding availability.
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

## Real visualization assets

Genuine MRI visualization assets from the real Pretreat-MetsToBrain-Masks
dataset (slice renders, overlays) for frontend demo/example use have **not
yet been generated** as of this document's writing -- planned once a real
trained checkpoint exists and the end-to-end HTTP workflow is verified
against it (see `docs/handoff/ADAMM_EXECUTION_PROGRESS.md`'s remaining-work
section). This document will be updated with exact asset paths once that
happens, rather than this section being silently left stale.
