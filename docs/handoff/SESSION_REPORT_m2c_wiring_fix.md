# M2-C Addendum: Step 15 wiring closed, one real bug found and fixed

Context: `docs/handoff/SESSION_REPORT_m2c_gpu_package.md` (the M2-C session that
built `OncoScope3D_Final_GPU_Package.zip`) delivered the GPU training notebook
with Step 15's three per-arm `model_fn` callables deliberately left unwired,
documented in `docs/handoff/OncoScope3D_GPU_Instructions.txt` as "ONE thing
you will need to finish by hand." The user's directive explicitly required
the package to "not require me to manually download additional MRI files or
edit source code" -- that disclosed gap was a real (small, well-documented,
but real) miss against that requirement. This addendum closes it.

## What was fixed

`scripts/generate_final_gpu_notebook.py`'s Step 15 cell template (and the
regenerated `notebooks/OncoScope3D_Final_GPU_Training.ipynb`) now defines
`arm_a_model_fn` / `arm_b_model_fn` / `arm_c_model_fn` directly: each loads
the val patient's real NIfTI via `missing_modality_paths` /
`load_label` (reused verbatim from `scripts/run_m2b_robustness_experiments.py`,
no second corruption/loading implementation), and runs it through
`run_inference(...)` -- `checkpoint_path=CHECKPOINT_PATH` for Arm A,
`model=student_b.model` / `model=student_c.model` for Arms B/C -- the same
sliding-window/geometry pipeline used throughout M2-B/M2-C. Voxel volume for
the metrics call uses `oncoscope.evaluation.tumor_analytics.spacing_from_affine`
(this session's own Task-9 correctness fix), not a second ad hoc computation.

## Real bug found while wiring this (not hypothetical)

`evaluate_arm(model_fn, patient_ids, label)`'s loop read `for pid in
val_patient_ids:` -- a notebook-global variable -- instead of its own
`patient_ids` parameter. This was harmless everywhere Step 15 itself calls
it (it always passed `val_patient_ids` as the argument, so the global and
the parameter were the same value), but Step 18 -- the *only* cell the
notebook's own markdown says touches the held-out TEST split -- calls
`evaluate_arm(arm_a_model_fn, test_patient_ids, 'baseline')`. Because of the
bug, that call would have silently re-evaluated on `val_patient_ids` instead,
while printing "Test-split evaluation written -- this is the only cell in
the notebook that touches `test`," which would have been false. This is
exactly the class of silent val/test leakage this project's frozen-split
discipline (`data/manifests/msd_task01_splits.json`, hash
`e0a597e6fb715d34ac3a288ebef16f48eb8bcaeaf7158f5f4b3dbcaa7997de7f`) exists to
prevent. Fixed: `for pid in patient_ids:`.

## Verification performed (CPU, this session, no GPU available)

- `notebooks/OncoScope3D_Final_GPU_Training.ipynb` regenerated from the fixed
  script; re-validated as nbformat-valid JSON, 41 cells.
- All new imports (`scripts.run_m2b_robustness_experiments`,
  `oncoscope.evaluation.tumor_analytics.spacing_from_affine`, etc.) resolve
  in `.venv`.
- **Real CPU dry-run of the corrected Arm-A wiring** (the only arm that
  doesn't need a GPU-trained student) against the actual acquired checkpoint
  and real patient `BRATS_004`, both conditions:
  - `complete`: WT Dice `0.9186`
  - `missing_FLAIR`: WT Dice `0.6417`
  These reproduce *exactly* the already-independently-verified M2-B
  robustness numbers for this patient (`artifacts/m2b/robustness_baseline_results.csv`),
  through the new wiring -- strong evidence the integration is correct, not
  just that it runs without crashing.
- `OncoScope3D_Final_GPU_Package.zip` rebuilt via `scripts/build_final_gpu_package.py`
  so the copy inside the zip matches (confirmed by reading that entry back
  out of the rebuilt zip and checking for the fix marker / absence of the old
  stub text). Same deterministic patient selection as before (val=72,
  test=73, train_included=123/339, strata 41/41/41) -- only the
  notebook/generator content changed.
  - New zip: `2,655,936,881` bytes, SHA-256
    `370607c5001b2cf02212c70ebc8a449297db3e5637c6a6ae8c40b9aa03eb6584`.
  - `docs/handoff/OncoScope3D_GPU_Instructions.txt` and the Desktop copies of
    the zip/notebook/instructions were all updated to match.
- Arms B and C's `model_fn` wiring (the `model=student_b.model` /
  `model=student_c.model` code paths) is **IMPLEMENTED BUT UNTESTED** --
  there is no trained student yet (needs the GPU run), so this could not be
  exercised end-to-end. The identical `run_inference(model=...)` code path
  is covered by `tests/test_inference_pipeline.py`'s model-vs-checkpoint
  equivalence test from the preceding M2-C session.
- Full regression suite re-run after this change: see the top-level session
  report for the exact count; nothing in `oncoscope/` itself changed here,
  only `scripts/generate_final_gpu_notebook.py` and the generated notebook.

## Status

VERIFIED: the wiring gap is closed, the notebook requires no manual code
editing to run top to bottom, and the fix is proven correct (not just
non-crashing) via the BRATS_004 reproduction above. BLOCKED/UNVERIFIED (as
before, unchanged by this fix): actual GPU throughput, training convergence,
and Arms B/C's real numbers all still require the user to run this on a
Colab GPU runtime.
