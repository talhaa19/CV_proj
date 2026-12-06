# Remaining Blockers (M2-B / M2-C)

## External, cannot be resolved from this machine/session

1. **GPU training** (faithful SegResNetVAE, real distillation training, any
   fine-tuning -- including Arms B/C in `notebooks/OncoScope3D_Final_GPU_Training.ipynb`).
   No local GPU. Requires actually running that notebook (or
   `notebooks/M2A_Baseline_GPU_Pilot.ipynb`) on a Colab GPU runtime -- fully
   prepared and CPU-correctness-tested (see `docs/handoff/05_VERIFICATION_REPORT.md`
   Task 6/11), never executed on a GPU. Every throughput/VRAM/convergence
   number this implies is explicitly unverified until that happens.
2. **autoPET whole-body data**. No preprocessed-NIfTI direct download exists;
   requires the NBIA Data Retriever + manual TCIA conversion documented in
   `docs/research/autopet_acquisition_plan.md`. Not authorized this cycle
   (would be a new large acquisition).
3. **BraTS2018/MSD patient-ID overlap resolution** for the acquired checkpoint.
   No public crosswalk between the two release's patient IDs was found. This
   is a documentation/disclosure gap, not something more engineering time
   here would fix -- it would need the original BraTS2018 patient list,
   which is not publicly cross-referenced to MSD Task01 IDs as far as this
   session's investigation found.

## Resolved this cycle (M2-C) -- previously listed here as internal gaps

4. ~~Lesion measurements computed on-demand only.~~ Now persisted to the
   `lesions` table at job-completion time (`oncoscope/api/main.py::_run_job`),
   verified by `tests/test_api_v1.py::test_lesions_are_persisted_after_a_completed_job`.
5. ~~No `experiments` endpoint.~~ `POST/GET /api/v1/research/experiments` and
   `GET /api/v1/research/experiments/{id}/results` implemented and tested.
10. ~~Improved/comparative modes always fail, with no path to ever succeed.~~
    `oncoscope/inference/model_registry.py` + `scripts/import_gpu_results.py`:
    once a real trained checkpoint is imported, both modes switch on
    automatically, no further code change -- verified end-to-end with a
    fake-but-structurally-valid checkpoint in
    `tests/test_model_registry.py::test_submit_job_improved_mode_switches_from_failure_to_success_after_import`
    (before-import: structured failure; after-import: same request succeeds).
11. ~~Spacing/affine handling untested for oblique geometry (flagged as a gap
    in M2-B's own verification report).~~ Found to be an actual bug, not
    just an untested path: `get_measurements`/`get_mesh` read only the
    affine's diagonal for voxel spacing, silently wrong for any rotated
    affine. Fixed (`oncoscope.evaluation.tumor_analytics.spacing_from_affine`,
    column-norm) and all three geometry endpoints (`get_slice`,
    `get_measurements`, `get_mesh`) now explicitly reject (422) a genuinely
    oblique affine instead of silently mislabeling geometry. This project's
    own data remains axis-aligned, so existing behavior is unchanged; the
    guard exists for whatever study is uploaded next.

## Internal, deferred for time/scope reasons (not external blockers)

6. No websocket/SSE push for job-status updates -- frontend must poll.
7. `cancel` only works pre-execution (`queued` jobs); a `running` job's
   blocking inference call has no cooperative cancellation point. Looked at
   again this cycle: MONAI's `SlidingWindowInferer` (the actual blocking
   call) has no callback/cancellation hook to attach to -- true mid-inference
   preemption would need either a hand-rolled sliding-window loop (give up
   the MONAI implementation's correctness) or running inference in a
   separate, killable process (a bigger architectural change than this
   cycle's scope). Still genuinely blocked, for a specific, now-confirmed
   reason rather than "not gotten to."
8. Connected-component false-positive filtering (a candidate improvement
   from the directive's Task 3 menu) was only implemented as a measurement
   primitive (`oncoscope/evaluation/tumor_analytics.py::connected_components`);
   whether it's warranted as an active filtering *improvement* depends on
   whether Task 3's measured results show a false-positive problem worth
   fixing -- see `07_EXPERIMENTAL_RESULTS.md` for what was actually measured
   before deciding this.
   **Update, 2026-12-06 (AdaMM):** the false-positive problem was measured
   for AdaMM, and an active filter was built and evaluated under a
   pre-registered protocol (`docs/research/spatial_refinement_contribution.md`).
   Held-out verdict: not supported, because under the selected
   configuration the number of detected lesions fell from 56 to 45 of 178.
   **Update, 2026-12-06 (protocol v2):** the confirmatory test of
   foreground masking alone has run on the 26 test patients v1 had not
   used, under a protocol committed beforehand (`698efbe`): no lesion lost,
   false-positive volume −0.75 mL per case (95% CI −1.08 to −0.51), class-mean
   Dice +0.0007 (0.0004 to 0.0010); verdict supported, effect small. The
   test split is now used up. Still open: whether the application's
   `refined` variant should switch from v1's configuration to foreground
   masking alone (a group decision; it needs a new
   `configs/spatial_refinement_selected.json`).
9. No real training run for the distillation scaffold. The M2-C cycle added
   the full training loop, FLAIR-weighted modality dropout + noise
   augmentation (both tied to specific M2-B measured findings), and the
   complete Colab notebook (Arms A/B/C) -- all CPU-correctness-tested, zero
   GPU time spent, per this cycle's explicit training-free-locally scope.
   Blocker #1 above is what unblocks this.
12. `comparative` mode persists one mask (the improved model's) plus a
    `comparison_json` summary (baseline-vs-improved voxel counts/latency)
    on the single existing `InferenceResultRow`, rather than two full
    persisted masks -- a deliberately bounded schema change (one additive
    nullable column, not a redesign). A frontend wanting the baseline mask
    visualized too would need to submit a second `mode=baseline` job against
    the same study and diff the two results client-side.

None of the remaining items block the backend from running the real
baseline (or, once a checkpoint is imported, improved/comparative) workflow
end-to-end -- see `05_VERIFICATION_REPORT.md`.
