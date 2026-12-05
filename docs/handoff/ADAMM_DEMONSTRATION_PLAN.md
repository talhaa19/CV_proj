# AdaMM Demonstration Plan (2026-12-05)

Reproducible demonstration workflow for the AdaMM primary methodology,
once the real training run (see `docs/handoff/ADAMM_EXECUTION_PROGRESS.md`)
finishes and `scripts/run_adamm_final_delivery.py` has exported/registered
a deployment checkpoint. This document is written now, ahead of that
completion, so the demo is ready to run immediately rather than designed
under time pressure afterward.

## Workflow

`MRI upload -> Modality validation -> AdaMM inference -> Anatomical slices
-> Segmentation overlays -> Tumor measurements -> Interactive 3D mesh ->
Result export`, using the already-implemented, already-tested API surface:

1. `POST /api/v1/studies {"name": ..., "pipeline": "adamm"}` -- explicit
   pipeline selection (see `ADAMM_FRONTEND_INTEGRATION.md`'s 2026-12-05
   update), not left to inference from file names.
2. `POST /api/v1/studies/{id}/upload?modality=T1|T1Gd|T2|FLAIR` x4.
3. `POST /api/v1/studies/{id}/validate` -- expect `status: "validated"`,
   `resolved_pipeline: "adamm"`.
4. `POST /api/v1/studies/{id}/jobs {"mode": "adamm"}`.
5. Poll `GET /api/v1/jobs/{job_id}` until `status in ("completed","failed")`.
6. `GET /api/v1/jobs/{job_id}/slices/{plane}/{index}?region=NET|ED|ET&variant=adamm`
7. `GET /api/v1/jobs/{job_id}/measurements?variant=adamm`
8. `GET /api/v1/jobs/{job_id}/mesh/{region}?variant=adamm`
9. `GET /api/v1/jobs/{job_id}/export/nifti` and `.../export/json`

`scripts/run_adamm_final_delivery.py`'s step 10 already exercises this
exact sequence as a real (not mocked) HTTP integration test once run.

## Example patient selection criteria (documented up front, not post-hoc)

Per the directive's explicit instruction ("select examples according to
documented criteria, not favorable-looking predictions alone"):

- **Source**: validation-split patients only (`split["val"]`, 24
  patients) -- never the 39 held-out test patients, per this project's
  non-negotiable test-split rule (`CLAUDE.md`).
- **Selection**: the **first 3 patient IDs in `split["val"]`'s own
  deterministic order** (the order already fixed at manifest-generation
  time, split hash `42d73885a9984c93ff0afc11ab02b1b6ee58f6928ae98b0a8f95afb9383aa8c8`
  -- see `data/manifests/pretreat_metstobrain_masks_splits.json`), **not**
  chosen by looking at which predictions happen to look best. This is
  disclosed as a simple, auditable rule precisely so the choice can't be
  (or be suspected of being) cherry-picked after seeing results.
- Each selected patient's real result (good, mediocre, or poor) is
  reported as-is in the final demo, not swapped out for a better-looking
  case if the first three turn out underwhelming -- consistent with
  `docs/handoff/ADAMM_TRAINING_AUDIT.md`'s disclosed finding that only
  1/15 modality combinations were actually trained with real gradient
  signal, so at least some combinations should be expected to perform
  poorly, and that is itself part of what the demo and submission need to
  show honestly.

## What generating "final genuine segmentation overlays" depends on

Per the directive: real overlays are only generated **after** compatible
trained weights exist (`data/checkpoints/adamm_deployment/student.pt`,
written by `scripts/run_adamm_final_delivery.py` step 6/7 or directly by
`oncoscope.models.adamm.deployment`). No placeholder, synthetic, or
"preview" overlay images exist anywhere in this repository for AdaMM --
there is nothing to swap out or mislabel later; the first overlay
generated will already be the real one.

## Frontend (Codex) readiness

`docs/handoff/ADAMM_FRONTEND_INTEGRATION.md` already documents the exact
API contracts (modality order, NET/ED/ET convention, `pipeline` field,
`variant=adamm` alias) needed to build this workflow's UI without waiting
for training to finish -- the UI can be built and tested against
`mode="baseline"`/`"improved"` jobs today and switched to `mode="adamm"`
once `GET /api/v1/system/capabilities`'s `adamm_inference` key reports
`"available"`.
