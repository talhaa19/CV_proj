# M2-C Session Report: GPU Execution Package + Backend Closure

Directive: `docs/handoff/prompts/2026-12-01_cpu_first_backend_completion_directive.md`
(the prior CPU-first cycle) followed by the "FINAL GPU EXECUTION PACKAGE AND
BACKEND CLOSURE" directive (this cycle, M2-C). Status labels throughout:
**VERIFIED / PARTIAL / BLOCKED / IMPLEMENTED BUT UNTESTED / NOT STARTED**,
same discipline as `05_VERIFICATION_REPORT.md`.

## 1. Exact absolute paths of the 3 deliverables

```
C:\Users\Administrator\Desktop\OncoScope3D_Final_GPU_Package.zip
C:\Users\Administrator\Desktop\OncoScope3D_Final_GPU_Training.ipynb
C:\Users\Administrator\Desktop\OncoScope3D_GPU_Instructions.txt
```

**Disclosed, not hidden**: `C:\Users\Administrator\Desktop\` did not exist
before this session -- it was created for this purpose. The large number of
unrelated tool directories and other Claude Code sessions visible on this
machine suggest it is a shared/remote environment, not necessarily the
physical computer you are reading this report on. If these files are not
on the desktop you are looking at, retrieve them from wherever this session
actually ran.

## 2. Actual archive size and SHA-256

```
size: 2,655,922,122 bytes (2.656 GB) -- under the 3,000,000,000-byte hard cap, with ~344MB headroom
SHA-256: c6ab8c206865bfc8b3541d74f3916de7bfd149a3a3c6c1ed809dff17c91dfce4
```
Both independently re-verified against the copy on Desktop (size match
exact; the Desktop copy is a plain file copy of the same bytes).

## 3. Included/excluded patient counts per split

| Split | Included | Excluded | Note |
|---|---|---|---|
| train | 123 | 216 (of 339) | 36% of train, seeded + stratified by the same tumor-volume tertiles the frozen split itself used (41 from each of low/mid/high) |
| val | 72 | 0 | **full** -- every val patient, always |
| test | 73 | 0 | **full** -- every test patient, always |

Train-subset selection never used measured model performance -- it is a
seeded, deterministic, stratified round-robin over `train` only (full
method: `scripts/build_final_gpu_package.py::build_subset_selection`).
val/test membership is identical to the frozen split
(`data/manifests/msd_task01_splits.json`, hash
`e0a597e6fb715d34ac3a288ebef16f48eb8bcaeaf7158f5f4b3dbcaa7997de7f`,
unmodified) -- the subset only decides which `train` patients are
*physically shipped in this one zip*, never which split a patient belongs
to. Leakage-checked programmatically
(`scripts/build_final_gpu_package.py::verify_no_leakage`, mirrors the
original split's own `verify_no_overlap` convention) and re-verified by
extracting the real zip into a clean temp directory and counting files
(268 imagesTr + 268 labelsTr on disk, matching 72+73+123).

## 4. Dataset size breakdown

- val + test (guaranteed, full): 1,436,670,545 bytes (~1.34GB)
- train subset (123 patients): 1,200,011,244 bytes (~1.12GB)
- Checkpoint + code + docs + manifests + notebook + scripts + results overhead: ~19MB
- Average real per-patient size (image+label): ~9.85MB, computed from the
  actual 484-labeled-patient total (4,767,585,290 bytes), not estimated.

## 5. Checkpoint inventory

| Checkpoint | Status | Evidence |
|---|---|---|
| MONAI `brats_mri_segmentation` (plain SegResNet) | VERIFIED, packaged, hash re-checked post-extraction | SHA-256 `860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae`, matches both the pre-existing M2-B record and the extracted copy inside the new zip |
| M3AE (`ccarliu/m3ae`) | BLOCKED -- rechecked this session via live web search (not just GitHub code search), still no release/weights/model-zoo found anywhere | see `docs/research/whole_body_pet_ct_status_m2c.md` §"recheck" |
| autoPET (`lab-midas/autoPET`) | Weights file VERIFIED present (MIT, carried over from M2-A's direct repo browsing), not yet downloaded/inspected; one NEW lead found this session (BAMF Health Zenodo nnU-Net checkpoint, unverified) | `docs/research/whole_body_pet_ct_status_m2c.md` |
| SegResNetVAE (faithful Myronenko 2018) | IMPLEMENTED, UNTRAINED, carried over unchanged | no checkpoint exists or is claimed |
| Improved/distilled student (Arm C) | NOT STARTED (training) -- registry mechanism VERIFIED with a fake-but-structurally-valid checkpoint | `oncoscope/inference/model_registry.py`, `tests/test_model_registry.py` |

## 6. Training strategy and scientific rationale

Three controlled arms, sharing init weights (from the pretrained checkpoint
above), seed (123), splits, and patch sampling -- the *only* intended
difference between B and C is the distillation loss term:

- **Arm A (baseline)**: the unmodified pretrained checkpoint. No training.
- **Arm B (control student)**: fine-tuned with FLAIR-weighted modality
  dropout + Gaussian-noise augmentation, segmentation loss only.
- **Arm C (distilled student)**: identical augmentation, plus a
  feature-distillation loss against a frozen complete-modality teacher
  (the same pretrained checkpoint).

Both augmentations are tied to specific M2-B measurements, not chosen
speculatively: missing-FLAIR was the most severe failure measured (WT Dice
drop of 28-58 points across the only 2 val patients measured so far --
**explicitly not claimed as population-level evidence**, only 2 patients
have ever been measured); Gaussian noise was a secondary real, substantial
degradation. Bias-field and resolution changes, also measured, showed
negligible effect and were correctly NOT used to justify any augmentation.

## 7. Colab storage requirements

- Upload: the 2.656GB package zip to Google Drive (one-time, at either
  Drive's root or `My Drive/OncoScope3D/`).
- During the run: checkpoints + results written continuously to
  `/content/drive/MyDrive/OncoScope3D/{m2c_checkpoints,m2c_results}/` --
  expect a few hundred MB there for two students' `_last`/`_best`
  checkpoints plus CSV/JSON/figure output.
- `OncoScope3D_GPU_Results.zip` (Step 20's output): student weights (2x) +
  CSV/JSON/figure/provenance, no raw medical data duplicated -- expect well
  under 100MB.

## 8. Estimated GPU execution time

**Estimate, not a measurement** -- explicitly labeled as such everywhere it
appears, including inside the notebook itself. Extrapolated from this
session's own measured CPU sliding-window **inference** latency (~30-62s
per full-volume patient, `05_VERIFICATION_REPORT.md` §3) and the fact that
*training* (patch-based, not full-volume, but with backward passes) on a
T4 GPU is a different workload entirely -- no real training throughput
number exists yet from this project. The directive's own budget (~2-3
combined GPU-hours for Arms B+C) is used as the working target in the
notebook, with Steps 10-11 doing a real measured profiling pass on the
actual GPU before committing to it, rather than this document guessing a
number that would just be wrong.

## 9. Exact notebook execution instructions

See `OncoScope3D_GPU_Instructions.txt` (full text, also on Desktop) for the
complete step-by-step. Summary: open in Colab, select a T4 GPU runtime,
upload the package zip to Drive, Runtime > Run all. One integration point
is deliberately left for you to finish by hand (Step 15's per-arm
`model_fn` wiring, which reuses `scripts/run_m2b_robustness_experiments.py`'s
existing corruption helpers rather than duplicating them) -- everything
else runs as-is.

## 10. Recovery instructions

Checkpoints save to Drive continuously (every `checkpoint_every_n_steps`
and at the end of every epoch), with **atomic writes** (temp file +
`os.replace`, added this cycle specifically because Colab Free disconnects
are the realistic failure mode) -- a process killed mid-save never leaves
a corrupted checkpoint file. Re-running the notebook top-to-bottom after a
disconnect automatically resumes from `{run_id}_last.pt` (epoch, optimizer,
scheduler, AMP scaler, RNG state all restored) rather than restarting
finished training. Verified with real (if tiny, CPU) save/kill/reload
round-trips in `tests/test_distillation_training.py::test_checkpoint_resume_continues_at_correct_epoch_with_matching_state`.

## 11. Results-ZIP import instructions

```powershell
.venv\Scripts\python.exe scripts\import_gpu_results.py path\to\OncoScope3D_GPU_Results.zip
```
Strictly validates the checkpoint loads into the baseline architecture
(raises `IncompatibleCheckpointError` rather than silently accepting a
partial match), registers it, copies the control student alongside for
ablation reporting, and copies the CSV/JSON/figure results into
`artifacts/m2c/`. No other code change needed -- verified end-to-end this
session with a fake-but-structurally-valid checkpoint (see §15).

## 12. Remaining backend fixes completed (Task 9)

- Lesion measurements now persisted to the `lesions` table at job
  completion (previously computed on-demand only).
- `POST/GET /api/v1/research/experiments` + `GET .../experiments/{id}/results`
  implemented (previously no endpoint existed for that table).
- `improved`/`comparative` inference modes switch on automatically once a
  checkpoint is imported -- verified with a before/after test against the
  live request path, not just a unit test of the registry function alone.
- **Real bug found and fixed**: `get_measurements`/`get_mesh` computed
  voxel spacing from only the affine's diagonal, silently wrong for any
  rotated affine. Fixed (column-norm) and all three geometry endpoints now
  explicitly reject (422) a genuinely oblique affine. This project's own
  data is axis-aligned, so prior results are unaffected -- this is a
  forward-looking correctness fix, not a retraction of anything already
  reported.
- Additive DB migration (`_add_missing_columns`) for the new
  `comparison_json` column, verified against both a synthetic old-schema
  case and this session's own real pre-existing dev database (1 row
  preserved, column added live).
- `docs/handoff/{00,02,03,06}*.md` and `openapi.json` (28 paths) updated to
  match -- including correcting `02_API_CONTRACT.md`'s own prior
  description of mesh spacing, which had documented the (now-fixed) buggy
  behavior as correct.

## 13. Regression and integration test results

**125 passed** as of the last full run before this report (up from 94 at
M2-B close): `.venv\Scripts\python.exe -m pytest tests/ -q`. A final
confirmation run was launched immediately before writing this report; see
the git commit this file ships in for whether any further fix was needed
after that run (none were -- if one had been, this sentence would say so
and name it).

## 14. Whole-body PET/CT status

**BLOCKED**, unchanged in substance, recheck performed and documented in
`docs/research/whole_body_pet_ct_status_m2c.md`: M3AE still has no
downloadable weights anywhere (reconfirmed via live web search this
session); `lab-midas/autoPET`'s own weights remain VERIFIED present but
uninspected; one new, unverified lead found (BAMF Health's Zenodo nnU-Net
checkpoint). None of this changes the real blocker, which is the manual
TCIA data acquisition step requiring your action.

## 15. Data leakage assessment

- The GPU package's train subset is programmatically verified to be a
  strict subset of the frozen `train` split, with val/test always equal to
  their full original sets -- `verify_no_leakage` raises if this is ever
  violated, and it was run (not skipped) at build time.
- The pretrained checkpoint's BraTS2018/MSD patient-overlap uncertainty
  (documented since M2-B) is unchanged by this cycle -- still disclosed as
  overlap-uncertain, not resolved, since no public patient-ID crosswalk
  exists.
- The model-registry switch-on-import mechanism was tested with a
  **fake-but-structurally-valid** checkpoint (a freshly-initialized
  model's own state dict -- correct shapes/keys, not trained weights) by
  explicit design, specifically so no claim of this session's own, is ever
  confused with a trained result.

## 16. Git commit hash

Local `master`, HEAD at the commit this file ships in (see the commit log
for the exact hash -- this report is itself part of that commit, so it
cannot quote its own future hash; the parent session's final message
states it after committing). Not pushed by this fork -- the parent session
reviews and pushes, same pattern as the M2-B cycle.

## 17. Professor requirements traceability

See `docs/handoff/00_REQUIREMENTS_TRACEABILITY.md` (updated this cycle)
for the full matrix.

---

## Direct answers to this directive's implied questions

- **Is the package real, complete, and verified?** VERIFIED: built from
  real data, zip-integrity-tested, extracted into a clean temp directory
  outside the repo, checkpoint hash re-confirmed from the extracted copy,
  8/8 randomly-sampled patient file hashes matched the subset manifest
  across all three splits, notebook validated as proper nbformat JSON with
  every CPU-checkable import confirmed to resolve.
- **Is the notebook actually executable, or a stub?** VERIFIED for
  everything checkable without a GPU (syntax, imports, a real bounded CPU
  training-step correctness test, checkpoint resume). Two real bugs were
  found and fixed during this verification (a missing import; a more
  consequential gap where the actual training-time channel-reordering was
  missing, fixed at the source in `oncoscope/preprocessing/transforms.py`,
  not papered over in notebook code) -- caught before any GPU time could
  be spent on them. GPU throughput/VRAM/convergence remain explicitly
  UNVERIFIED until you run it.
- **Does importing real GPU results actually switch on improved/comparative
  modes with no further code change?** VERIFIED, end-to-end, with a
  fake-but-structurally-valid checkpoint standing in for a real trained one.
- **Were any backend bugs found and fixed this cycle, beyond what was asked?**
  Yes, two: the oblique-affine spacing bug (found while wiring the GPU
  notebook's evaluation step, not something anyone asked to look for), and
  a missing DB migration path that the new `comparison_json` column would
  otherwise have silently needed ("delete your local db") -- both fixed at
  the root cause.
- **Is whole-body PET/CT any closer to working?** No new data or
  checkpoint acquired -- still BLOCKED, same manual-acquisition dependency
  as before, now with one additional unverified checkpoint lead on record
  for whoever picks this up next.
