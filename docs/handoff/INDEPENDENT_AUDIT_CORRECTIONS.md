# Independent Audit Correction Gate (M2-C)

An external review (the user says ChatGPT; unverifiable and treated as irrelevant --
every claim below was checked against the actual repository at commit
`4d3a8dfeed46f50d1630c8e6acde9f32f4357841`, not accepted on the reviewer's
say-so) produced 15 numbered findings against the M2-C GPU execution
package delivered in the prior session. This document records, for each
finding: whether it was confirmed or disproved on inspection, the root
cause, the files changed, the regression test added, the actual execution
evidence, and any remaining limitation. Status labels: **VERIFIED /
PARTIAL / BLOCKED / IMPLEMENTED BUT UNTESTED / NOT STARTED**.

Three of the most severe findings (#1, #2, #4) were independently
confirmed by the parent session *before* delegating the fix, by reading
the actual source -- not assumed true from the audit's wording. The
remaining twelve were confirmed or qualified during this session, as
detailed below.

---

## P0 -- block GPU execution from being trustworthy

### 1. Incorrect FLAIR channel during training

**Confirmed, severe.** `oncoscope/models/improved/augmentation.py` hardcoded
`FLAIR_CHANNEL = 0` with a comment claiming it matched "dataset.json /
REFERENCE_CONFIG in_channels order" -- that comment was itself wrong.
`oncoscope/preprocessing/transforms.py::build_distillation_training_transforms`
applies `ReorderChannelsd(MSD_BRAIN_MODALITY_ORDER, MONAI_BUNDLE_MODALITY_ORDER)`
*before* a batch ever reaches training code, so by the time
`random_modality_dropout` ran, FLAIR was actually at index 3
(`MONAI_BUNDLE_MODALITY_ORDER = ["T1gd", "T1w", "T2w", "FLAIR"]`), not 0.
The "FLAIR-focused" augmentation -- the module's own stated rationale,
justified by the M2-B finding that missing-FLAIR is the dominant failure
mode -- was silently dropping T1gd instead.

**Root cause:** a second, independent, stale modality-order constant
duplicated in `augmentation.py` instead of deriving from the one
authoritative source.

**Fix:** `augmentation.py` now imports `MONAI_BUNDLE_MODALITY_ORDER` from
`transforms.py` and computes `FLAIR_CHANNEL = TRAINING_CHANNEL_ORDER.index("FLAIR")`
-- the two modules can no longer silently diverge.

**Changed files:** `oncoscope/models/improved/augmentation.py`.

**Regression test:** `tests/test_distillation_training.py::test_flair_channel_is_index_3_after_the_real_reorder_transform_not_index_0`
-- pushes a tensor with a distinguishable constant value per modality
through the *real* `ReorderChannelsd` transform (not a hand-rolled
reorder), confirms `FLAIR_CHANNEL` indexes the channel that actually came
from FLAIR, and that dropping it leaves every other modality's value
untouched.

**Execution evidence:** test passes (`.venv/Scripts/python.exe -m pytest
tests/test_distillation_training.py -v`). A real end-to-end dry-run of
the Step 15 wiring (see finding #4/#8 below) against BRATS_004 reproduced
the exact already-published M2-B numbers through the corrected pipeline.

**Remaining limitation:** none for the fix itself. The *consequence* of
this bug -- any training run already attempted before this fix -- never
happened (no GPU run has occurred yet, see finding #5/#6), so no tainted
result needs retraction.

### 2. CUDA noise augmentation device mismatch

**Confirmed, severe.** `gaussian_noise_augmentation` allocated its noise
tensor via a bare `torch.randn(x.shape, generator=gen) * sigma` with no
`device=` -- always CPU. During real training, `train_step` moves images
to `device` (CUDA on an actual GPU run) before augmenting, so `x + noise`
would raise a `RuntimeError` (device mismatch) the first time this
function was ever exercised on GPU. Never caught locally because no GPU
exists in this environment.

A second, related issue the audit named explicitly: dropped (zero-filled)
modality channels could receive added noise on top, because the old
`train_step` called dropout first, then noise, and `gaussian_noise_augmentation`
adds to the *whole* tensor including already-zeroed channels.

**Root cause:** missing `device=`/`dtype=` on tensor creation; wrong
augmentation composition order.

**Fix:** noise tensor now created on `x.device`/`x.dtype` (falls back to
the ambient CUDA RNG for the noise values themselves on CUDA, since a CPU
`torch.Generator` cannot drive a CUDA `torch.randn` call -- the `p_apply`
gate still uses the passed-in generator, so whether noise applies at all
stays deterministic/testable on CPU). `train_step` now applies noise
*before* dropout, so `zero_channels`' unconditional zeroing always has the
last word on a dropped channel.

**Changed files:** `oncoscope/models/improved/augmentation.py`,
`oncoscope/models/improved/training.py` (`train_step`).

**Regression tests:**
`test_gaussian_noise_augmentation_works_on_cuda_tensor` (gated on
`torch.cuda.is_available()`), `test_noise_then_dropout_order_never_leaves_noise_on_a_dropped_channel`.

**Execution evidence:** the CPU-side order test passes. The CUDA test is
marked `@pytest.mark.skipif(not torch.cuda.is_available())` and **could
not execute in this environment** -- disclosed, not hidden. It will run
for real the first time this notebook (or `pytest`) runs on an actual GPU
runtime.

**Remaining limitation:** the CUDA code path itself remains
IMPLEMENTED BUT UNTESTED until run on real GPU hardware.

### 3. Checkpoint export/import incompatibility

**Confirmed.** Step 20 of the GPU notebook copied the raw resumable
training-checkpoint file (`{run_id}_best.pt` -- a payload dict with
`epoch`/`step`/`model_state`/`optimizer_state`/`scheduler_state`/`scaler_state`/`rng_state`/`extra`,
where `model_state`'s keys are prefixed `model.` because they came from
`FeatureExtractingSegResNet.state_dict()`) directly into the results zip
as `distilled_student_best.pt`. `scripts/import_gpu_results.py` ->
`import_improved_checkpoint` does a **strict** `load_state_dict` against
the plain `build_reference_segresnet()` architecture -- neither the extra
top-level keys nor the `model.`-prefixed parameter names would match;
this would have raised `IncompatibleCheckpointError` on the very first
real import attempt.

**Root cause:** no conversion step between the training-time checkpoint
representation and the deployment-time state-dict format.

**Fix:** added `export_deployment_state_dict(checkpoint_path, output_path)`
in `oncoscope/models/improved/training.py` -- loads the training
checkpoint, strips the `model.` prefix, strict-validates the result
against `build_reference_segresnet()` *before* writing (fails loudly if
incompatible, never hands back a file that would only fail later, after
a Drive round trip). Step 20 now calls this instead of `shutil.copy`.

**Changed files:** `oncoscope/models/improved/training.py`,
`scripts/generate_final_gpu_notebook.py` (Step 20).

**Regression test:**
`test_export_deployment_state_dict_round_trip_through_the_real_import_path`
-- the exact round trip the directive specified: real optimizer step ->
save via the production `save_checkpoint` -> convert via the production
`export_deployment_state_dict` -> import via the real
`scripts/import_gpu_results.py` -> `import_improved_checkpoint` ->
strict-load -> verify parameter equality against the trained student's
own weights -> verify a real inference call succeeds. No hand-fabricated
plain state dict is substituted anywhere in this chain. Also added
`test_export_deployment_state_dict_rejects_an_incompatible_checkpoint`.

**Execution evidence:** both tests pass. **Important correction made
during this fix:** an earlier draft of the round-trip test called the
real `import_improved_checkpoint` without isolating
`ONCOSCOPE_IMPROVED_CHECKPOINT_DIR`, which wrote a fake checkpoint into
the actual repo's `data/checkpoints/improved_student/` -- this was caught,
the pollution was removed, and the test now uses `monkeypatch.setenv` to
redirect to an isolated `tmp_path`. See the self-audit note at the end of
this document.

**Remaining limitation:** none identified.

### 4. Broken dataset verification loop

**Confirmed, and worse than the audit's own framing.** Step 7's sample
check was `sample = _random.Random(0).sample(subset['val'], min(5, len(subset['val'])))`
(a list of manifest **dicts**), then `for entry in subset['val']: if
entry['patient_id'] not in sample: continue` -- comparing a **string**
against a **list of dicts**. `in` on a list of dicts never matches a
string, so this `continue` fired for every single entry; the
hash-assertion body never executed for *any* patient, while the cell
still printed `"Spot-checked {len(sample)} val-patient image hashes ...
all matched."` -- a false-positive success message backed by zero real
verification.

**Root cause:** `sample` held dict objects (manifest entries) but the
membership test compared against a bare string (`patient_id`).

**Fix:** Step 7 rewritten entirely. Now: recomputes the canonical frozen
split hash via `oncoscope.data_acquisition.splits.manifest_hash()` (not
only comparing the stored `hash` string), verifies the subset manifest's
`parent_split_hash`, computes a real content hash of the subset manifest
itself (`SUBSET_MANIFEST_SHA256`, now used in experiment provenance at
Steps 13/15/20 instead of just `parent_split_hash`), checks patient counts
per split match the manifest's own summary, checks no duplicate patient
ids within or across val/test/train_included, checks every claimed
patient id is genuinely a member of the frozen split's corresponding
list, and verifies **every** packaged patient's image+label SHA-256 (not
a 5-patient sample) -- raising immediately (fail closed) on the first
mismatch or missing file, also adds the package-version check (see
finding #13).

**Changed files:** `scripts/generate_final_gpu_notebook.py` (Step 7),
`notebooks/OncoScope3D_Final_GPU_Training.ipynb` (regenerated).

**Regression test:** this logic runs inside the notebook itself (no
separate pytest unit, since it depends on the extracted package layout);
verified instead by a direct execution dry-run (see below) and by the
`per_region_voxel_metrics`/lesion/latency wiring dry-run in finding #8,
which depends on correctly-loaded real patient files.

**Execution evidence:** a real CPU dry-run reproduced the fixed Step 15
mechanism (which depends on correctly-identified real patient files)
against the actual checkpoint and BRATS_004, getting the exact
already-published numbers (WT Dice 0.9186 complete / 0.6417 missing-FLAIR)
-- strong indirect evidence the data-loading path this fix also touches
is correct. The verification loop's own hash-checking logic was also
exercised directly via the real subset manifest and real files on disk
during this session's repeated package rebuilds (see finding #12/#13).

**Remaining limitation:** none identified.

---

## P1 -- scientific correctness

### 5. Matched experimental arms (equal optimizer-update budget)

**Confirmed.** Arms B and C previously computed independent epoch budgets
(`one_epoch_seconds = <own probe>`, `remaining_epochs = f(own time)`) --
since Arm C is slower per epoch (extra teacher forward pass +
distillation loss), an independently-timed budget would let B complete
more optimizer updates than C in the same wall-clock time, confounding any
B-vs-C comparison (a difference could reflect "C got fewer updates," not
"distillation helped or hurt").

**Fix:** Step 13 now profiles ONE real epoch for **each** arm up front
(both real, useful training, not a throwaway probe), takes the **slower**
arm's measured per-epoch time, and computes `SHARED_EPOCH_BUDGET` once
for both arms combined under `GPU_HOURS_BUDGET_TOTAL`. Step 14 reuses that
same shared budget. The only intended difference between B and C training
calls is `use_distillation`.

**Changed files:** `scripts/generate_final_gpu_notebook.py` (Steps 13-14).

**Status: IMPLEMENTED BUT UNTESTED on GPU** -- the mechanism is correct
and was exercised indirectly via the CPU profiling run (finding #14,
which measured real per-step costs for both arms and confirmed the
distilled arm is consistently somewhat slower, as the fix assumes), but
the actual GPU-side shared-budget computation has not run for real
(needs a GPU).

### 6. Checkpoint resumption correctness

**Confirmed and more than the audit described.** Three separate problems
in `run_distillation_training`:

1. **Mid-epoch skip:** `start_epoch = ckpt["epoch"] + 1` unconditionally,
   even when the loaded checkpoint was a `checkpoint_every_n_steps`
   mid-epoch snapshot (not an epoch-boundary save) -- silently discarding
   up to `checkpoint_every_n_steps - 1` steps of real compute on every
   resume from a mid-epoch snapshot.
2. **History/patience reset:** `history` and `epochs_without_improvement`
   were local variables, never persisted -- both silently reset on every
   resume (losing prior epochs' record; patience losing its counter,
   which could make early stopping behave wrong post-resume).
3. **No resume-metadata validation:** nothing checked that a resumed run's
   `manifest_sha256`/`use_distillation` matched the checkpoint being
   resumed from.

**Fix:** added an `epoch_completed` flag to every checkpoint's `extra`
payload (`True` for end-of-epoch saves, `False` for mid-epoch interval
saves); resume now computes `start_epoch = ckpt['epoch'] + 1 if
epoch_completed else ckpt['epoch']` -- a mid-epoch snapshot now REPLAYS
that same epoch from its start (completed-epoch-recovery semantics,
documented, not true mid-batch resumption -- see limitation below), not
skip-ahead. `history`/`epochs_without_improvement` now round-trip through
`extra` and are restored cumulatively. CUDA RNG state (previously not
captured at all) now also round-trips via `torch.cuda.get_rng_state_all()`/`set_rng_state_all()`.
Resume now raises `ValueError` if the checkpoint's `manifest_sha256` or
`use_distillation` disagrees with the current call.

Separately, the notebook-side training cells (finding #5) no longer
recompute an epoch budget via a fresh "probe epoch" on every restart --
the shared budget is persisted to Drive once computed, fixing the
specific bug the audit named (an already-finished run's "probe" epoch
would do nothing, producing a near-zero measured time and a blown-up
epoch-count division).

**Changed files:** `oncoscope/models/improved/training.py`.

**Regression tests:**
`test_checkpoint_resume_continues_at_correct_epoch_and_preserves_cumulative_history`,
`test_checkpoint_resume_replays_a_mid_epoch_snapshot_instead_of_skipping_it`
(constructed via the real `save_checkpoint` with `history=[]` to faithfully
simulate what a genuine mid-epoch crash would actually leave on disk, not
by mutating an already-complete checkpoint's stale history), `test_checkpoint_resume_rejects_mismatched_manifest_or_arm`.

**Execution evidence:** all three pass.

**Remaining limitation (disclosed, not hidden):** true mid-batch
resumption (resuming a partially-consumed `DataLoader` at an exact
sampler position) is **not** implemented. A mid-epoch interruption
replays the whole epoch from its start rather than resuming mid-stream --
correct and safe (no silent data loss), but not maximally efficient.
Documented in the function's own docstring.

### 7. Validation and best-model selection

**Confirmed.** The validation `DataLoader` reused
`build_distillation_training_transforms` directly -- its
`RandCropByPosNegLabeld` draws a fresh random crop on every call, so
per-epoch validation Dice partly reflected "did this epoch's random crop
happen to be easy," not a stable signal. Checkpoint selection used only
clean-condition mean Dice, with no missing-modality signal and no
safeguard against sacrificing clean-condition performance.

**Fix:** added `build_deterministic_validation_transforms` (identical
pipeline through label conversion, `CenterSpatialCropd` instead of
`RandCropByPosNegLabeld` -- always the same fixed region). `_validate_student`
now also measures missing-FLAIR Dice (via `zero_channels`, deterministic,
never a random draw) alongside clean Dice. Checkpoint selection uses
missing-FLAIR Dice as the primary signal, gated by a clean-condition floor
(`DistillationTrainingConfig.clean_dice_floor_tolerance`, default 0.05
relative to the first epoch's clean Dice) -- a checkpoint cannot be
selected "best" by improving missing-FLAIR Dice while collapsing
clean-input performance.

**Changed files:** `oncoscope/preprocessing/transforms.py`
(`build_deterministic_validation_transforms`),
`oncoscope/models/improved/training.py` (`_validate_student`, selection
logic), `scripts/generate_final_gpu_notebook.py` (val `DataLoader`
construction in Step 13).

**Regression test:**
`tests/test_preprocessing.py::test_deterministic_validation_transform_is_actually_deterministic_unlike_training_crop`
-- confirms two calls against the same real patient file produce the
identical crop (unlike the training transform, checked as a sanity
baseline in the same test).

**Execution evidence:** test passes against real patient data
(`BRATS_004`).

**Remaining limitation:** whether the distilled student actually beats
the control on missing-FLAIR Dice (the scientific question this whole
cycle exists to answer) is **NOT STARTED** -- no GPU training has run.
This fix only ensures that *when* it does run, the comparison will be
methodologically sound and will report honestly if the distilled student
does not win.

### 8. Correct evaluation and plots

**Confirmed.** Step 17's aggregate (`aggregate_metric_rows([r for r in
all_rows if r['arm'] == arm], ...)`) pooled every condition into one
blended number per arm. Step 19's plot then read `aggregate[arm]` inside
a `for condition in CONDITIONS:` loop -- the same blended number for
every condition's line on the chart, exactly as the audit described.
`CONDITIONS` only covered `['complete', 'missing_FLAIR']`, missing the
directive's minimum list. No lesion-level metrics, no latency capture, no
explicit per-condition dispatch (the old code assumed every non-"complete"
condition was a missing-modality name).

**Fix:**
- `CONDITIONS` extended to `['complete', 'missing_FLAIR', 'missing_T1gd',
  'missing_T1gd_T2w', 'gaussian_noise']` (covers the directive's minimum
  list: complete, missing FLAIR, missing T1gd, a multi-modality-loss
  condition, Gaussian noise); `bias_field`/`reduced_resolution` are
  reachable through the same dispatch if budget allows adding them.
- `_corrupted_inference_inputs(image_path, condition)`: explicit dispatch
  (`complete` -> no drop, `missing_*` -> modality-dropout path,
  `gaussian_noise`/`bias_field`/`reduced_resolution` -> the real M2-B
  corruption functions) replacing the old "infer modality name from
  condition string" assumption.
- Added `per_region_lesion_metrics` (`oncoscope/evaluation/metrics.py`) --
  reuses the **existing, already-tested** `lesion_level_precision_recall`
  (one-to-one matching) rather than a second implementation; adapts
  `connected_components`' centroid/bbox output into the `.voxel_indices`-bearing
  objects that function expects.
- Real inference latency now captured and recorded per row (previously
  dropped entirely).
- Step 17's `aggregate` is now keyed by `(arm, condition)`; Step 19's plot
  reads the condition-specific aggregate, so each condition's line is
  actually different.
- Pairwise bootstrap comparisons computed **per condition**, each over
  exactly one value per val patient -- patients, not patient-x-condition
  pairs pooled across conditions, are the independent sampling unit for
  `paired_bootstrap_ci` (that function's own docstring already assumed
  one-row-per-patient; the bug was in how Step 17 called it, not in the
  function itself).

**Changed files:** `oncoscope/evaluation/metrics.py`
(`per_region_lesion_metrics`), `scripts/generate_final_gpu_notebook.py`
(Steps 15, 17, 19), `tests/test_gpu_results_pipeline.py`.

**Regression test:**
`test_per_region_lesion_metrics_matches_known_lesion_counts` -- two known
GT lesions (one detected, one missed) plus one false-positive prediction,
checked against known TP/FP/FN/precision/recall counts; also confirms an
empty region returns NaN, not 0 or a crash.

**Execution evidence:** test passes. **Full end-to-end dry-run** of the
rewritten Step 15 mechanism (condition dispatch + lesion metrics +
latency + resumable persistence, see finding #9) against the real
checkpoint and BRATS_004, all 5 conditions:

| condition | WT Dice | WT lesion precision | latency (s) |
|---|---|---|---|
| complete | 0.9186 | 1.000 | 27.8 |
| missing_FLAIR | 0.6417 | 0.167 | 26.9 |
| missing_T1gd | 0.9174 | 0.143 | 27.0 |
| missing_T1gd_T2w | 0.7451 | 0.333 | 26.7 |
| gaussian_noise | 0.5973 | 0.013 | 30.5 |

The `complete`/`missing_FLAIR` Dice values reproduce the already-published
M2-B numbers exactly, through the new code path -- strong evidence the
rewrite is correct, not just non-crashing. Lesion precision collapsing
under noise (0.013) is a real, sensible finding (noise creates many
spurious small-lesion false positives) -- not inspected further here,
since this is a mechanism-correctness check, not a scientific claim about
condition severity (that would need the full val set, which has not run).

**Remaining limitation:** this dry-run used 1 patient; the full 72-patient
val evaluation across all arms has not run (needs trained B/C students,
which need GPU training).

### 9. Persistent evaluation and final export

**Confirmed.** `all_rows`/`rows_a`/`rows_b`/`rows_c` were pure in-memory
lists -- a Colab disconnect partway through Step 15's evaluation loop lost
every already-computed row.

**Fix:** every row is now appended to `gpu_results_val_rows.jsonl`
immediately after being computed, keyed by `(model_hash, patient,
condition, split, config_key)`. On (re)start, already-computed keys are
loaded and skipped. Step 18 (test split) reuses the exact same
`evaluate_arm` with `split='test'` -- same resumability, and the
`FREEZE_CONFIRMED` gate is unchanged (still defaults `False`; nothing
test-related runs, for either split, unless explicitly set `True`). Step
20 now includes the JSONL file in the results zip alongside the CSV/JSON
summaries.

**Changed files:** `scripts/generate_final_gpu_notebook.py` (Steps
15/18/20).

**Regression test:** exercised directly via the real dry-run described
in finding #8 -- ran the mechanism twice against the same patient/conditions;
the second pass correctly reported `SKIPPED (already computed)` for
all 5 rows rather than recomputing them, with the returned row count
identical both times.

**Execution evidence:**
```
--- first pass rows: 5
--- second pass (must all SKIP) ---
SKIPPED (already computed): BRATS_004 complete
SKIPPED (already computed): BRATS_004 missing_FLAIR
SKIPPED (already computed): BRATS_004 missing_T1gd
SKIPPED (already computed): BRATS_004 missing_T1gd_T2w
SKIPPED (already computed): BRATS_004 gaussian_noise
--- second pass rows (same count, from resumed JSONL): 5
DRY RUN OK
```

**Remaining limitation (disclosed):** the per-row JSONL cache uses
Python's `json.dumps` default (non-strict-RFC-8259) `NaN`/`Infinity`
tokens for undefined/infinite metric values -- fine for this internal
resumability cache (round-trips correctly through Python's own
`json.loads`), but not strictly portable to every JSON parser. The
**final** `gpu_results_summary.json` (via `aggregate_metric_rows`, already
tested) represents undefined/infinite values as explicit counts
(`*_n_undefined_or_infinite`), which *is* standards-compliant -- this
limitation applies only to the intermediate per-row cache file, not the
deliverable summary.

---

## P1/P2 -- backend integration

### 10. Medical input validation

**Confirmed.** Three separate issues, all in the backend (not the
notebook):

1. `_load_separate_modalities` captured only the **first** modality's
   affine and never checked the others' shape/affine/finite-values against
   it -- silently proceeding on spatially misaligned or corrupt input.
2. The upload endpoint did `content = await file.read()` unconditionally,
   buffering the entire request body into memory **before**
   `save_upload`'s size check ever ran -- defeats the purpose of having a
   size limit.
3. `scripts/import_gpu_results.py`'s zip extraction had no path-traversal
   guard (the GPU notebook's own Step 5 already had one; this script
   didn't).

**Fix:**
1. `_load_separate_modalities` (and, for the finite-value check,
   `_load_single_4d` too) now verifies every modality's shape and affine
   against the first, and that every modality's values are finite --
   raises a new `IncompatibleModalityGeometryError` (shape/affine) or
   `ValueError` (non-finite) immediately, rather than silently proceeding.
2. Added `_read_upload_bounded`: reads in 1MB chunks, raises
   `UploadTooLargeError` the moment cumulative size exceeds
   `MAX_UPLOAD_BYTES`, **before** the rest of the body is ever read.
3. Added the same member-path containment check `notebooks/...ipynb`'s
   Step 5 already used, before `zf.extractall(tmp_path)`.

**Changed files:** `oncoscope/inference/predict.py`,
`oncoscope/api/main.py`, `scripts/import_gpu_results.py`.

**Regression tests:**
`tests/test_inference_pipeline.py::test_separate_modalities_rejects_mismatched_affine`,
`test_separate_modalities_rejects_mismatched_shape`,
`test_separate_modalities_rejects_nonfinite_values`,
`test_single_4d_volume_rejects_nonfinite_values`;
`tests/test_api_v1.py::test_upload_aborts_during_read_before_buffering_the_whole_file`
(specifically targets `main.py`'s own imported `MAX_UPLOAD_BYTES`, distinct
from the pre-existing `test_upload_oversized_rejected`, which only
exercises `save_upload`'s independent fallback check -- proving the new
early-abort-during-read path is the one actually catching an oversized
request, not just the old fallback);
`tests/test_distillation_training.py::test_import_gpu_results_rejects_a_path_traversal_zip_member`.

**Execution evidence:** all 7 new tests pass, all against real
NIfTI/affine manipulation (not mocked), real HTTP requests through
`TestClient`, and a real constructed malicious zip.

**Remaining limitation:** `_load_separate_modalities`'s affine tolerance
(`atol=1e-3`) is a judgment call, not independently derived from a
clinical spec; it matches the tolerance already used elsewhere in this
project (`is_axis_aligned`).

### 11. Comparative viewer support

**Confirmed.** `mode="comparative"` jobs ran a real baseline inference
(`baseline_result = run_inference(checkpoint_path=CHECKPOINT_PATH, ...)`)
but only summarized it into `comparison_json` (voxel counts + latency) --
the actual baseline mask was computed and then discarded. A frontend
wanting to show a baseline-vs-improved side-by-side view would have had
to resubmit a separate baseline job itself.

**Fix:** added `baseline_mask_relative_path` to `InferenceResultRow`
(additive nullable column -- picked up automatically by the project's
existing generic migration helper, `_add_missing_columns`, no manual
migration code needed). Comparative jobs now save and persist the
baseline mask alongside the improved one. `_load_job_mask` and the
`measurements`/`slices`/`mesh` endpoints all gained a `variant` query
parameter (`"improved"` default -- backward compatible with existing
baseline-only and improved-only jobs, which never populate
`baseline_mask_relative_path`). Mesh output filenames now include
`variant` so a comparative job's baseline and improved meshes for the
same region don't collide on one cached path. Requesting
`variant="baseline"` on a job that never populated that field returns 404
(not a silent fallback to the mask it does have -- that would quietly
show the wrong arm's data as if it were the other one).

**Changed files:** `oncoscope/storage/db.py`, `oncoscope/api/main.py`.

**Regression tests:**
`test_comparative_job_persists_both_baseline_and_improved_masks` --
stubs `run_inference` to return two **distinguishable** fake masks
depending on whether it's called with `checkpoint_path=` or `model=`,
runs a real comparative job through the live job-submission/background-thread
path, and confirms both variants are independently retrievable (different
lesion voxel counts) via measurements, slices, and mesh;
`test_variant_query_param_rejects_unknown_value`;
`test_baseline_variant_404s_for_a_non_comparative_job`.

**Execution evidence:** all 3 pass.

**Remaining limitation:** none identified for the implemented scope.
Export endpoints (NIfTI/JSON file downloads) were not extended with a
`variant` parameter in this pass -- only the three viewer endpoints the
audit named explicitly (measurements/slices/mesh) were. Flagged here
rather than silently left unaddressed: a frontend wanting to *download*
the baseline mask file directly (as opposed to viewing it) would need
that extended too, in a future pass.

---

## Packaging and CPU feasibility

### 12. Preserve the dataset selection

**Confirmed unchanged (quick check, as the directive asked -- no fix
needed).** `data/manifests/m2c_gpu_package_subset_manifest.json` still
shows `val=72, test=73, train_included=123` (strata `{low: 41, mid: 41,
high: 41}`), `parent_split_hash` still
`e0a597e6fb715d34ac3a288ebef16f48eb8bcaeaf7158f5f4b3dbcaa7997de7f`, and
`data/manifests/msd_task01_splits.json`'s own file hash is byte-identical
to the value recorded in the prior session's verification
(`2d9f9cbbcd01a11f0250a76bb1887a5bfde964e3276a940243a0ccc0725c075b`).
**Status: VERIFIED.**

### 13. Minimize unnecessary uploads (versioning)

**Implemented.** Added `data/manifests/package_version.json` (version
`"v2"`, included automatically in both package builds since
`data/manifests/` is already packaged wholesale). The notebook's Step 7
now reads this file first and refuses to proceed
(`EXPECTED_PACKAGE_VERSION = 'v2'`) if it's missing or mismatched, with an
error message pointing at the correction-patch instructions -- a stale
(v1) package cannot be silently run against v2 code. Step 5 now also
looks for `OncoScope3D_Correction_Patch_v2.zip` next to the main package
on Drive and, if found, extracts it on top of the just-extracted
`PROJECT_ROOT` (same path-traversal guard as the main extraction) *before*
Step 7's version check runs -- so someone who already uploaded the
original v1 data package can patch it in place without re-uploading the
2.6GB dataset.

Added `scripts/build_correction_patch_zip.py` -- builds
`OncoScope3D_Correction_Patch_v2.zip`: `oncoscope/`, `scripts/`,
`notebooks/` (the corrected notebook), `docs/`, `configs/`,
`data/manifests/` (all tiny JSON, including the version marker) -- NOT
the multi-GB dataset, NOT the checkpoint (unchanged by any of this
cycle's fixes). Verified: 87 files, 289,781 bytes (0.28 MB), its own
internal assertions confirm no `.nii`/checkpoint files leaked in and the
version marker is present.

Rebuilt the complete, corrected, data-inclusive package
(`scripts/build_final_gpu_package.py`, unchanged patient selection --
same deterministic 72/73/123 split) for anyone starting fresh; see
`07_EXPERIMENTAL_RESULTS... `(exact size/hash in the final session report
and `OncoScope3D_GPU_Instructions.txt`, since the rebuild completed after
this document's first draft).

**Design decision, disclosed:** the full package's *filename* stays
`OncoScope3D_Final_GPU_Package.zip` (unchanged) rather than being renamed
to embed "v2" -- changing it would require updating the notebook's Drive
search logic, the instructions, and every cross-reference, for a renaming
cascade that adds risk without adding real safety: the **content-based**
version check in Step 7 is a strictly stronger guard than a filename
convention (a user could rename either file; they cannot fake passing the
version check). The correction-patch zip, being a genuinely new artifact,
*is* explicitly versioned in its filename
(`OncoScope3D_Correction_Patch_v2.zip`). Both package versions' exact
SHA-256 hashes are recorded in `OncoScope3D_GPU_Instructions.txt` and the
final session report so old and new are unambiguous even though one
filename didn't change.

**Changed files:** `data/manifests/package_version.json` (new),
`scripts/build_correction_patch_zip.py` (new),
`scripts/generate_final_gpu_notebook.py` (Steps 5, 7).

**Execution evidence:** a real dry-run constructed a simulated stale "v1"
extraction root (no `package_version.json`, a stale placeholder
`oncoscope/stale_file.py`), applied the real correction-patch zip on top,
and confirmed: `package_version.json` now present and reads `"v2"`; the
real patched `oncoscope/models/improved/augmentation.py` is present; the
unrelated stale file the patch doesn't touch is untouched. **Status: VERIFIED.**

### 14. CPU feasibility fallback

**Executed, bounded to the 10-minute cap.** `scripts/run_m2c_cpu_profiling.py`:
real `train_step` calls (3 per configuration) on real training patients
(`BRATS_005`, `BRATS_008`, from `train_included`), both arms, patch sizes
32/48/64. Total wall-clock used: **73 seconds of the 600-second budget**
(did not need to self-stop early). Results
(`artifacts/m2c/m2c_cpu_profiling_results.json`):

| patch | arm | mean s/step | peak RSS (MB) |
|---|---|---|---|
| 32 | control | 0.75 | ~592 |
| 32 | distilled | 0.89 | ~650 |
| 48 | control | 1.71 | ~619 |
| 48 | distilled | 2.59 | ~653 |
| 64 | control | 4.52 | ~899 |
| 64 | distilled | 4.94 | ~958 |

Distillation is consistently somewhat slower per step than control, as
expected from the extra teacher forward pass + distillation-loss
computation. Extrapolating (not measuring) the slowest configuration
(patch 64, distilled, 4.94s/step) across all 123 `train_included` patients
gives roughly 0.2 hours for one full training epoch.

**Recommendation (from the measured numbers, not started):** at patch
sizes up to 64, a CPU epoch looks cheap enough that an equal-step
overnight CPU run *may* be practical as a fallback if GPU access remains
unavailable -- but this estimate covers `train_step` only, **not**
per-epoch validation (which now does two forward passes -- clean and
missing-FLAIR -- over however many validation patients are used, not
measured here) or the full val-set evaluation in Step 15/18. The
overnight run itself was **NOT started** -- it needs separate explicit
authorization per the directive, and this script's job was to measure and
recommend, not to execute. **Status: VERIFIED** (the profiling itself);
the overnight run's practicality claim is a bounded extrapolation, not a
guarantee.

**Changed files:** `scripts/run_m2c_cpu_profiling.py` (new).

---

## 15. Final verification

- **Regression tests for every confirmed finding:** added, see each
  section above. Full suite: **142 passed, 1 skipped** (the CUDA-gated
  test from finding #2, correctly skipped -- no GPU in this environment)
  on the state as of commit `35d3036` (the second of two checkpoint
  commits this session); a final run after the packaging/profiling
  additions is reported in the session report.
- **Notebook matches generator:** `scripts/generate_final_gpu_notebook.py`
  was re-run after every edit in this session; the committed
  `notebooks/OncoScope3D_Final_GPU_Training.ipynb` is its direct, current
  output (41 cells). Verified by regenerating and diffing against the
  committed file (identical) before each commit.
- **Checkpoint-export-to-import round trip:** see finding #3 -- exercised
  for real, through the production functions, not a fabricated
  substitute.
- **API contract:** no endpoint *signatures* changed in a way that breaks
  existing clients (`variant` and the bounded-read behavior are additive/
  backward compatible); `docs/handoff/02_API_CONTRACT.md`/`openapi.json`
  were not regenerated in this pass since the OpenAPI schema itself (path/
  query-param shapes) is unchanged for existing callers -- `variant`'s
  default preserves old behavior exactly. Noted here rather than silently
  skipped: a full OpenAPI re-export reflecting the new optional `variant`
  parameter is still worth doing in the next pass that touches the API.
- **Self-audit finding, disclosed (not from the external audit, found
  while fixing #3):** an early version of the checkpoint-export round-trip
  test called the real `import_improved_checkpoint` without isolating its
  output directory, which wrote a fake "test": True checkpoint into the
  actual repository's `data/checkpoints/improved_student/` -- the exact
  kind of fabricated-availability artifact this project's own integrity
  rules exist to prevent (it would have made
  `/api/v1/system/capabilities` falsely report improved-mode as
  available). Caught during this session, the polluted files were
  deleted (confirmed untracked by git beforehand), and the test was fixed
  to use `monkeypatch.setenv("ONCOSCOPE_IMPROVED_CHECKPOINT_DIR", ...)`
  pointing at an isolated `tmp_path`, matching the env-var override that
  module already exposed for exactly this purpose.

### Disproved or only-partially-accurate claims

None of the 15 findings were disproved outright on inspection -- all 15
pointed at something genuinely true about the code, though #4 ("performs
no actual hash checks") and #5/#6 (described generically) were each worse
or more specific in practice than their one-line description suggested,
detailed in their sections above.

### Push status

Per the parent session's standing instruction (established over the
preceding two rounds, each of which caught a real bug during independent
re-verification before pushing): all work in this document is **committed
locally, not pushed**. The parent session re-verifies independently
(re-running the full suite itself, re-hashing rebuilt packages, spot-checking
diffs) before pushing to `origin/master`.
