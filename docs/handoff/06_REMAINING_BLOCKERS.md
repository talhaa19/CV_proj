# Remaining Blockers (M2-B)

## External, cannot be resolved from this machine/session

1. **GPU training** (faithful SegResNetVAE, real distillation training, any
   fine-tuning). No local GPU. Requires running `notebooks/M2A_Baseline_GPU_Pilot.ipynb`
   on Colab -- prepared at M2-A, not executed. Out of scope for this CPU-first cycle
   by the user's own explicit instruction.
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

## Internal, deferred for time/scope reasons (not external blockers)

4. Lesion measurements are computed on-demand, not persisted to the `lesions`
   DB table at job-completion time (table exists, unused by the API yet).
5. `experiments` DB table has no populating/listing endpoint yet.
6. No websocket/SSE push for job-status updates -- frontend must poll.
7. `cancel` only works pre-execution (`queued` jobs); a `running` job's
   blocking inference call has no cooperative cancellation point.
8. Connected-component false-positive filtering (a candidate improvement
   from the directive's Task 3 menu) was only implemented as a measurement
   primitive (`oncoscope/evaluation/tumor_analytics.py::connected_components`);
   whether it's warranted as an active filtering *improvement* depends on
   whether Task 3's measured results show a false-positive problem worth
   fixing -- see `07_EXPERIMENTAL_RESULTS.md` for what was actually measured
   before deciding this.
9. No real training run for the distillation scaffold (by design --
   training-free improvements only were authorized this cycle; the scaffold
   itself is gradient-verified and ready for a bounded Colab run later).

None of items 4-9 block the backend from running the real baseline workflow
end-to-end (see `05_VERIFICATION_REPORT.md`).
