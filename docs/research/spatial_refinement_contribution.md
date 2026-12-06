# Validation-calibrated spatial refinement for false-positive reduction in AdaMM

Group G-18, OncoScope 3D. December 6, 2026.

This is the project's own technical addition on top of the implemented
AdaMM baseline. It is post-processing only: no training, no fine-tuning,
no change to any weight file, no new data. Every number below comes from
files written by `scripts/run_spatial_refinement_evaluation.py`; the full
tables are in [`artifacts/spatial_refinement/RESULTS.md`](../../artifacts/spatial_refinement/RESULTS.md)
and the per-case rows in `artifacts/spatial_refinement/{validation,test}_per_case.csv`.

Two pre-registered tests on held-out patients, with opposite verdicts.

**Protocol v1, the configuration selected on validation: not supported.**
It removes predictions outside the brain, core components under 50 mm³ and
edema-only components under 250 mm³. On 13 held-out test patients, with and
without T1Gd (26 paired cases):

- whole-tumor false-positive volume fell in every case: 26.9 → 25.0 mL per
  case, mean difference −1.95 mL (95% CI −2.39 to −1.60);
- class-mean Dice rose slightly: +0.0020 (0.0010 to 0.0031);
- but the number of ground-truth lesions detected fell from 56 to 45 (of
  178): ten lesions AdaMM had found lost all overlap, and one more was lost
  to a change in the one-to-one matching (section 5).

The rule fixed before testing counts any lost lesion as a failure, so this
is not an improvement. Foreground masking alone lost no lesion on
validation or test and reduced false positives a little (−0.67 mL per
case), but it was not the selected configuration, so v1 could only report
it as an observation.

**Protocol v2, foreground masking alone: supported, with a small effect.**
Pre-registered after v1 and run once on the 26 test patients v1 had not
used (52 paired cases): class-mean Dice +0.0007 (95% CI, patients
resampled, 0.0004 to 0.0010), whole-tumor false-positive volume −0.75 mL
per case (−1.08 to −0.51), and no lesion lost (100 of 326 matched with and
without it). Removing predictions outside the anatomical foreground is
safe for lesion detection and lowers false positives on unseen patients,
but the gain is small: Dice changes in the fourth decimal and
false-positive volume falls by about 2% (33.8 → 33.1 mL per case), because
most of AdaMM's false-positive volume lies inside the brain (section 5).

## 1. Problem: AdaMM's errors are dominated by scattered false positives

The deployed AdaMM student was trained on CPU with 64³ patches
(`docs/handoff/ADAMM_TRAINING_AUDIT.md`). The project's earlier 120-case
evaluation on the 8 validation patients
(`artifacts/adamm_cpu/evaluation_summary.json`) already showed where it
fails. With all four sequences, the mean edema false-positive volume was
35.4 mL per patient against 12.5 mL of missed edema, and the model produced
142.4 separate edema components per patient with a mean lesion-level
precision of 0.008. Without T1Gd the picture is the same: 39.7 mL of edema
false positives and 116 edema components per patient.

Almost none of these components touch a real lesion, and most are small
edema-only fragments: the selected filter below removes about 70% of them
(section 4). A training-free fix is therefore plausible for this failure
mode, and the measurements are the basis that
`docs/handoff/07_EXPERIMENTAL_RESULTS.md` asked for before switching on any
false-positive filter.

The earlier evaluation used `artifacts/adamm_cpu/deployment_export/student_deploy.pt`
(SHA-256 `735e807c…`); this experiment and the backend use
`data/checkpoints/adamm_deployment/student.pt` (`2af90deb…`). Both were
written by the same export function on December 5; loading them shows all
169 student tensors and all 9 lesion-head tensors are identical, so the
hashes differ only in the file container. Baseline A below is the same
model.

## 2. Method

Input: AdaMM's mutually exclusive NET/ED/ET masks, the MRI sequences the
model was given, and the voxel spacing. Output: the same masks with some
voxels set to background. The method never adds a voxel and never changes
a voxel's class, so mutual exclusivity is preserved by construction.
Implementation: [`oncoscope/postprocessing/spatial_refinement.py`](../../oncoscope/postprocessing/spatial_refinement.py).

1. **Anatomical foreground masking.** The foreground is the union of the
   nonzero voxels of the supplied sequences, with enclosed holes filled.
   The dataset ships skull-stripped volumes with a zero background (the
   nonzero support is 1.5–1.6 L in the patients checked, the size of a
   brain rather than a head), so this is the brain mask the data already
   defines; no extra segmentation model is involved. Predictions outside it
   are removed.
2. **Class-aware connected-component filtering.** Whole-tumor components
   (NET ∪ ED ∪ ET) are found with 26-connectivity and measured in mm³
   (voxel count × voxel volume from the spacing, or |det(affine)| in the
   API). A component that contains any NET or ET voxel is a *core*
   component and is removed only below `core_min_volume_mm3`; a component
   made only of edema is removed below `edema_min_volume_mm3`. Components
   are removed whole, so a kept lesion keeps every voxel and label.

Design choices, with the reason for each:

- *Separate thresholds.* Metastases can be very small, and a small
  metastasis usually shows as a small enhancing core. The observed false
  positives are mostly edema-only fragments. Two thresholds let the filter
  cut edema fragments harder than anything with a core.
- *Physical volume, not voxel counts.* Thresholds keep their meaning on
  scans with other spacings; uploads in the app are not guaranteed to be
  1 mm isotropic.
- *26-connectivity for filtering.* Diagonal neighbours join one component,
  which makes components larger and removal more conservative. The lesion
  metrics keep the earlier evaluation's 6-connectivity so their numbers
  stay comparable with the 120-case evaluation.
- *Whole-component removal only.* No erosion, no morphological opening, no
  relabelling: these would change the boundaries of kept lesions.

Tested properties (`tests/test_spatial_refinement.py`, 12 tests): empty
predictions stay empty; a small genuine core is kept while an isolated
edema fragment of similar size is removed; thresholds act on physical
volume; labels are preserved exactly and nothing is added; diagonal
fragments stay attached; the input array is never modified; foreground
masking and hole filling; invalid inputs are rejected; configuration A is
the identity; and the fast lesion matcher equals the project's reference
implementation.

## 3. Protocol, fixed before any result

[`configs/spatial_refinement_protocol.json`](../../configs/spatial_refinement_protocol.json)
was committed in `ed64a96` before any refinement result existed. The
evaluation script checks its canonical SHA-256 and refuses to run the test
phase if it changed after the selection was frozen, or if no frozen
selection exists.

- **Model.** The deployed student and lesion head (hashes verified on every
  run), inferred with the backend's own `run_adamm_inference` (64³ sliding
  window, overlap 0.25, Gaussian blending, LGRM presence gating at 0.5).
  Each patient and condition is inferred once; the mask is cached under
  `data/processed/spatial_refinement_cache/` and reused by every
  configuration, so A, B and C differ only in post-processing.
- **Conditions.** Complete input (T1, T1Gd, T2, FLAIR) and missing T1Gd
  (T1, T2, FLAIR). Enhancing tumor is defined on T1Gd, so its absence is
  the missing-sequence case that matters most for metastases.
- **Configurations.** A: AdaMM output unchanged. B: foreground masking
  only. C: foreground masking plus component filtering, on a 3 × 3 grid,
  core ∈ {0, 10, 50} mm³ × edema ∈ {50, 250, 1000} mm³ (11 configurations).
- **Validation (selection only).** The same 8 validation patients as the
  120-case evaluation × 2 conditions = 16 cases.
- **Selection rule.** (1) A candidate is feasible only if it keeps at least
  as many matched ground-truth lesions over the 16 cases as A. (2) Among
  feasible candidates, maximise the mean per-case class-mean Dice. (3) Ties
  within 0.001 Dice: lower mean whole-tumor false-positive volume.
  (4) Remaining ties: the less aggressive candidate.
- **Test.** 13 of the 39 held-out test patients,
  `random.Random(20261206).sample(sorted(split.test), 13)`, listed in the
  protocol before any result, × 2 conditions = 26 paired cases. No earlier
  step of the project evaluated these patients; they appear elsewhere only
  in the dataset download's MD5 logs. A, B and the selected configuration
  run on identical cases. Thresholds are not revisited after test results.
- **Verdict rule.** Selected configuration minus A over the 26 pairs, 95%
  paired bootstrap CIs (1000 resamples, seed 42). *Supported*: class-mean
  Dice CI above 0, whole-tumor false-positive volume CI below 0, and no
  case loses a matched lesion. *Descriptive only*: both means move the
  right way and no lesion is lost, but a CI includes 0. *Not supported*:
  anything else, including any lost lesion.

Metrics: the project's own `per_region_voxel_metrics` (Dice, IoU,
precision, sensitivity, HD95 in mm from the real spacing, false-positive
and false-negative volume) and lesion-level matching (one-to-one, at least
one shared voxel). Dice is undefined (MONAI returns NaN) whenever the
ground truth has no voxel of that class, even if the prediction has some,
so false positives in a class the patient does not have show up only in
false-positive volume. HD95 is undefined when both sides are empty and
infinite when one side is. Undefined values are counted and excluded from
means, never set to 0 or 1. The class-mean Dice of a case averages the
defined class Dice values.

## 4. Validation results (selection)

16 cases (8 patients × 2 conditions); means per case. "Components" counts
6-connected whole-tumor components, as the lesion metrics do. 40
ground-truth lesions in total; A matches 16 of them.

| Configuration | Class-mean Dice | WT FP (mL) | WT components | Matched lesions | Feasible |
|---|---|---|---|---|---|
| A (AdaMM) | 0.1358 | 35.83 | 127.8 | 16 | reference |
| B (foreground only) | 0.1364 | 35.07 | 109.3 | 16 | yes |
| C core 0/10/50, edema 50 | 0.1368 | 34.75 | 54.9–55.2 | 16 | yes |
| C core 0/10/50, edema 250 | 0.1378 | 33.59 | 37.1–37.4 | 16 | yes |
| C core 0/10/50, edema 1000 | 0.1408 | 30.49 | 22.6–22.9 | 15 | **no** |

The pre-registered rule selected **C_core50_edema250** (cores under 50 mm³
and edema-only components under 250 mm³ are removed). It was frozen at
2026-12-06 08:19:58 UTC in `configs/spatial_refinement_selected.json`
before the test phase started. What the grid shows:

- **The edema threshold does almost all the work.** The three core
  thresholds change the mean false-positive volume by at most 2.4 mm³ per
  case. The three `edema250` candidates tie on Dice within 0.00003, and
  `core50` won on rule 3 because its false-positive volume was lowest by
  that margin. On this data the choice between core thresholds was
  practically arbitrary; see Limitations for what the 50 mm³ core
  threshold risks.
- **The constraint bound.** The highest Dice came from removing edema-only
  components under 1000 mm³, but that removed the only component overlapping
  one real lesion. The lesion-preservation rule excluded it, as intended.
- **The selected configuration helped in every case, slightly.**
  False-positive volume fell in all 16 cases (total 573.3 → 537.5 mL,
  −6.3%), class-mean Dice rose or stayed equal in all 16 (four cases stay
  at 0 because no prediction touches any lesion), no matched lesion was
  lost, and components fell from 127.8 to 37.1 per case. Missed volume rose
  in 4 cases by 111 mm³ in total: small edema-only components that touched
  a real lesion were removed while the lesion stayed matched through
  another component.
- **Most false-positive volume is out of reach for size filtering.**
  Removing about 70% of the components removed only about 6% of the
  false-positive volume: the bulk sits in a few large false components that
  any volume threshold low enough to keep small metastases also keeps.

## 5. Held-out test results

13 patients × 2 conditions = 26 paired cases; A, B and the selected
configuration on identical cases. Means per case over both conditions;
per-condition tables are in `RESULTS.md`.

| Metric | A (AdaMM) | B (foreground only) | C_core50_edema250 (selected) |
|---|---|---|---|
| Class-mean Dice | 0.128 | 0.129 | 0.130 |
| WT Dice | 0.320 | 0.323 | 0.326 |
| WT IoU | 0.240 | 0.242 | 0.245 |
| WT precision | 0.310 | 0.314 | 0.320 |
| WT sensitivity | 0.520 | 0.520 | 0.513 |
| WT HD95 (mm) | 72.5 | 68.7 | 65.8 |
| WT false-positive volume (mL) | 26.92 | 26.25 | 24.98 |
| WT false-negative volume (mL) | 10.36 | 10.36 | 10.37 |
| WT components | 111.1 | 97.5 | 27.6 |
| Lesion sensitivity (mean per case) | 0.552 | 0.552 | 0.489 |
| Matched lesions (of 178) | 56 | 56 | 45 |
| Post-processing time per case (s) | 0 | 1.7 | 2.4 |

Paired differences, selected minus A, with 95% bootstrap CIs:

| Metric | Difference | 95% CI | Cases higher / lower |
|---|---|---|---|
| Class-mean Dice | +0.0020 | 0.0010 to 0.0031 | 21 / 2 |
| WT false-positive volume | −1.95 mL | −2.39 to −1.60 | 0 / 26 |
| WT HD95 | −6.7 mm | −11.0 to −3.0 | 4 / 20 |
| WT false-negative volume | +13.9 mm³ | 0.9 to 30.1 | 9 / 0 |
| Matched lesions per case | −0.42 | −0.88 to −0.08 | 0 / 5 |

**Pre-registered verdict: not supported.** The Dice and false-positive
intervals both exclude 0, so on those two metrics the change is real but
small. The verdict fails on lost lesions, which the rule was written to
treat as disqualifying.

**What was lost** (`artifacts/spatial_refinement/lost_lesions.json`). Ten
ground-truth lesions that AdaMM had touched lost all overlap; the eleventh
drop in the matched count is a change in the one-to-one matching in one
case. Every one of the ten was removed by the edema-only threshold, none by
the core threshold or by foreground masking. The lesions were not tiny,
128 to 1624 mm³, and 9 of the 10 have an enhancing core in the ground
truth. AdaMM had covered each of them only with an edema-only fragment of
2 to 201 mm³. The filter's premise, that a small edema-only fragment is a
false positive, does not hold for this model, because its true detections
of metastases are often exactly such fragments. Seven of the ten lesions
belong to one patient with many metastases, and 8 of the 11 matched-lesion
losses happened without T1Gd, where AdaMM predicts no enhancing tumor at
all.

**Why validation did not show it.** None of the 16 lesions AdaMM matched on
validation depended only on an edema-only fragment under 250 mm³, otherwise
the lesion constraint would have excluded the configuration. The test
subset holds 178 lesions against 40, including a patient with many small
metastases.

**Foreground masking alone (B), a pre-registered comparison arm.** On test:
class-mean Dice +0.0008 (0.0003 to 0.0014), false-positive volume
−0.67 mL (−1.01 to −0.37, lower in 25 of 26 cases), HD95 −3.9 mm (−7.3 to
−1.0), no lesion lost and no change in missed volume, the same pattern as
on validation. B meets every criterion of the verdict rule, but the rule
applies to the selected configuration and B was not selected. Choosing it
now would be choosing on test data, so this is reported as an observation,
not a validated improvement. Confirming it needs a new protocol tested on
patients not used here; 26 of the 39 test patients remain untouched.

**Post-hoc check** (not part of the verdict). Resampling the 13 patients
instead of the 26 cases gives a class-mean Dice difference of 0.0008 to
0.0037 and a false-positive difference of −2.45 to −1.55 mL: the Dice and
false-positive findings hold when the two cases of a patient are kept
together.

### Protocol v2: confirmatory test of foreground masking

Claiming B needed patients no step had used, a configuration fixed in
advance and a rule fixed before any result. Protocol v2
(`configs/spatial_refinement_protocol_v2.json`) was committed and pushed in
`698efbe` before any of its patients was read:

- Patients: the 26 test patients v1 did not use (the sorted test split minus
  v1's 13). Before writing, a search of the repository found their IDs only
  in the dataset manifest, the split file and two MD5 logs.
- Comparison: B against A, with and without T1Gd, 52 paired cases. Model,
  metrics, lesion matching and verdict categories are v1's; nothing is
  selected.
- Primary interval: patients resampled (10,000 resamples), because a
  patient's two conditions are not independent. v1's case-level bootstrap is
  reported as a secondary result.
- Safeguards: the `confirm` phase refuses to run unless the protocol and the
  analysis code are committed unchanged and on `origin/main`, checks the
  patient list against the split, and runs once. Before the run, the same
  code reproduced v1's validation metrics for A and B on the 8 validation
  patients with no differences.

**Result** ([`artifacts/spatial_refinement/confirmatory_v2/RESULTS.md`](../../artifacts/spatial_refinement/confirmatory_v2/RESULTS.md)):
run once on 2026-12-06 with protocol and analysis code at `698efbe`; all 52
cases completed. Pre-registered verdict: **supported**.

| B minus A, patients resampled | Mean | 95% CI |
|---|---|---|
| Class-mean Dice | +0.0007 | 0.0004 to 0.0010 |
| Whole-tumor false-positive volume | −0.75 mL | −1.08 to −0.51 |
| Whole-tumor Dice | +0.0025 | 0.0013 to 0.0040 |
| Whole-tumor HD95 | −1.4 mm | −2.7 to −0.5 |
| Predicted whole-tumor components per case | −18.6 | −24.8 to −13.2 |
| Missed whole-tumor volume | 0 | 0 to 0 |

The 100 of 326 lesions AdaMM matched stayed matched in every case.
False-positive volume fell in 50 of 52 cases; in the other two B removed
nothing. The effect is larger with all four sequences (Dice +0.0012,
false positives −1.23 mL) than without T1Gd (+0.0002, −0.26 mL). The
case-level bootstrap v1 used gives practically the same intervals.

What this supports: removing predictions outside the anatomical foreground
does not cost detections and lowers false positives on patients no step had
seen. What it does not support: any visible improvement in overlap. Dice
moves in the fourth decimal, and the false-positive volume inside the brain,
nearly all of it, is untouched. The application's refined variant still
applies v1's selected configuration (section 7); serving B instead is a
change to `configs/spatial_refinement_selected.json` that the group has to
decide.

## 6. Qualitative results

Four overlays from held-out test cases, chosen by a rule in the script
(per condition, the case with the largest false-positive reduction and the
case with the largest increase in missed volume), not picked by eye. FLAIR
background; ground truth, A and the selected configuration side by side;
removed voxels outlined in magenta.

- [`complete_largest_fp_reduction_BraTS-MET-00111-000.png`](../../artifacts/spatial_refinement/figures/complete_largest_fp_reduction_BraTS-MET-00111-000.png):
  a large false edema region on the lowest axial slice, where the image
  holds no brain, removed by foreground masking (false positives 13.8 →
  7.8 mL); the patient's small real lesion is kept.
- [`missing_T1Gd_largest_fp_reduction_BraTS-MET-00111-000.png`](../../artifacts/spatial_refinement/figures/missing_T1Gd_largest_fp_reduction_BraTS-MET-00111-000.png):
  scattered edema fragments across a lesion-free slice removed (11.7 →
  9.0 mL), the real lesion kept. This is the behaviour the method was
  designed for.
- [`complete_largest_fn_increase_BraTS-MET-00124-000.png`](../../artifacts/spatial_refinement/figures/complete_largest_fn_increase_BraTS-MET-00124-000.png)
  and [`missing_T1Gd_largest_fn_increase_BraTS-MET-00124-000.png`](../../artifacts/spatial_refinement/figures/missing_T1Gd_largest_fn_increase_BraTS-MET-00124-000.png):
  zoomed on the lost lesions. A real metastasis, edema around an enhancing
  core in the ground truth, is covered by AdaMM only as a thin edema
  sliver; the refinement deletes that sliver, and the lesion is no longer
  detected.

Protocol v2 adds one figure per condition, chosen by the same rule (B never
increased missed volume, so there is no missed-volume figure):
[`complete_largest_fp_reduction_BraTS-MET-00106-000.png`](../../artifacts/spatial_refinement/confirmatory_v2/figures/complete_largest_fp_reduction_BraTS-MET-00106-000.png)
and
[`missing_T1Gd_largest_fp_reduction_BraTS-MET-00126-000.png`](../../artifacts/spatial_refinement/confirmatory_v2/figures/missing_T1Gd_largest_fp_reduction_BraTS-MET-00126-000.png).

## 7. Integration in the application

The refined output is an optional variant, never a replacement:

- `POST /api/v1/jobs/{id}/refinement` applies the frozen configuration
  (`configs/spatial_refinement_selected.json`) to a completed AdaMM job,
  writes `job_<id>_refined_mask.nii.gz` next to the original mask and
  stores provenance on the result row: configuration, protocol hash, when
  the selection was frozen, the test verdict, SHA-256 of the source and
  refined masks, voxels before and after per class, components removed and
  latency. It is idempotent and returns 503 until a configuration has been
  calibrated.
- Every result endpoint takes `variant=adamm` or `variant=refined`, mapped
  to a mask file in one function, so overlays, measurements, meshes, NIfTI
  and JSON exports always describe the same mask. The AdaMM mask is never
  rewritten; omitting `variant` keeps the earlier behaviour.
- The foreground uses only the sequences that job's inference used.
- `scripts/verify_http_refinement.py` exercises the whole path over HTTP on
  real data (section 9).
- The frozen configuration is still v1's selection, whose test verdict was
  "not supported", and each refined result records that verdict. Protocol
  v2 supports foreground masking alone (B); pointing the application at B
  means writing a new `configs/spatial_refinement_selected.json` with v2's
  provenance, a decision for the group rather than a consequence of the
  test.

Frontend guidance for Codex: [`docs/handoff/CODEX_SPATIAL_REFINEMENT_API.md`](../handoff/CODEX_SPATIAL_REFINEMENT_API.md).

## 8. What is our own contribution

Removing small connected components and predictions outside the brain is
standard post-processing, not a new idea. nnU-Net (Isensee et al.,
preprint [arXiv:1809.10486](https://arxiv.org/abs/1809.10486); journal
version in *Nature Methods*, 2021) removes all but the largest connected
component of a class when cross-validation shows that this helps, and the
autoPET challenge report
summarised in this project's registry (`docs/research/autopet_2024.md`)
found performance associated with post-processing aimed at false
positives, such as connected-component filtering.

What this project adds is narrower and specific to AdaMM on brain
metastases:

1. A filter designed for metastases rather than single large gliomas:
   keeping only the largest component would delete every additional
   metastasis, so this method keeps all components above class-aware
   physical-volume thresholds, with a separate threshold for components
   that contain a core.
2. A pre-registered, validation-only calibration with an explicit
   lesion-preservation constraint, and a verdict rule fixed before any
   test result.
3. A controlled evaluation on AdaMM's own outputs, with and without T1Gd,
   on held-out patients no earlier step had used, reporting voxel-level,
   lesion-level and distance metrics, losses as well as gains.
4. Integration as a provenance-tracked, non-destructive variant in the
   application, with tests for baseline immutability and for every
   endpoint following the selected variant.

## 9. Verification

- **Unit tests** (`tests/test_spatial_refinement.py`, 12): the properties
  listed in section 2.
- **API tests** (`tests/test_api_v1.py`): on a synthetic 20³ volume (labelled
  synthetic, not evidence of accuracy), the refined variant removes exactly
  the 8 voxels outside the brain and the one 8 mm³ edema fragment, keeps
  the lesion's labels, and leaves the AdaMM mask file byte-identical;
  measurements, slices, meshes and both exports follow `variant`; the POST
  is idempotent; legacy jobs get 400, unknown jobs 404, unknown variants
  400, and an uncalibrated backend 503. A T1Gd uploaded after the job ran
  stays out of the foreground (checked by mutation: removing that filter
  makes the test fail).
- **HTTP check on real data** (`scripts/verify_http_refinement.py`,
  December 6, 2026). A scratch backend with its own database and storage
  was called the way the frontend calls it, for two validation patients:
  BraTS-MET-00090-000 with all four sequences and BraTS-MET-00100-000
  without T1Gd. Each case was uploaded and validated, then real AdaMM
  inference ran (60 s and 42 s from job submission to completion), followed
  by the refinement request. Every check passed in both cases:
  - the AdaMM mask the API serves is voxel-identical to the one the
    evaluation cached, so the backend serves the evaluated model;
  - after refinement, the AdaMM export (SHA-256) and measurements are
    unchanged;
  - the refined export matches its recorded SHA-256, is binary, has no class
    overlap and is a voxel subset of the AdaMM mask;
  - the evaluation module, run locally with the frozen configuration, gives
    a bit-identical mask;
  - measurements, JSON export, slice and meshes follow `variant`;
  - a second request returns the stored result;
  - without T1Gd the foreground used only FLAIR, T1 and T2.

  | Case | AdaMM ED voxels | Removed outside the brain | Components removed | Volume in removed components | Refined ED voxels | Refinement time |
  |---|---|---|---|---|---|---|
  | 00090, complete | 28,335 | 731 | 60 of 70 | 1,481 mm³ | 26,123 | 3.4 s |
  | 00100, without T1Gd | 32,381 | 3 | 59 of 72 | 2,166 mm³ | 30,212 | 2.2 s |

  AdaMM predicted only edema for both patients, so the NET and ET meshes
  return 404 (nothing to mesh) and the ED mesh 200.
- **A bug found by that check.** Its first run returned 500 on the
  refinement request in both cases. The refined mask was first written to a
  temporary file whose name was 42 characters longer than the final one.
  Under the scratch store's 121-character root, that path passed Windows'
  260-character limit (long paths are disabled on this machine), although
  the final file would have fit. The temporary name is now shorter than the
  final name. `tests/test_api_v1.py::test_refinement_mask_is_written_under_a_deep_storage_root`
  fails on the old code with the same error and passes on the fix. The
  project's default storage root is 39 characters long and would not have
  hit this; a deeper `ONCOSCOPE_STORAGE_ROOT` would have.
- **Full test suite** after the fix: 301 passed, 13 skipped, none failed.
  Twelve skipped tests need the legacy MSD Task01 raw data, which is not on
  this machine; one needs a CUDA GPU.

## 10. Limitations

- **It can only remove.** Refinement cannot find a lesion AdaMM missed or
  fix a boundary; AdaMM matched only 16 of the 40 validation lesions, and
  those 24 misses are untouched. Gains are bounded by AdaMM's own
  detections.
- **Most false-positive volume is out of reach.** It sits in a few large
  false components. A volume threshold high enough to remove them would
  also remove genuine metastases, which the lesion constraint forbids, so
  the achievable volume reduction is small (about 6% on validation).
- **Genuine detections are removed.** This is the result that decided the
  verdict. Component size is a poor proxy for false positives when the
  model under-segments real lesions: AdaMM often covers a real metastasis
  with only a small edema-only fragment, and the 250 mm³ edema threshold
  deleted 10 such detections on test. Without T1Gd AdaMM predicts no
  enhancing tumor, so every component counts as edema-only, which is where
  8 of the 11 losses happened. The 50 mm³ core threshold removed no
  matched lesion, but it won its tie-break on a 2.4 mm³ difference and
  would delete any real metastasis whose whole predicted component is
  smaller than a 4.6 mm sphere.
- **The validation cohort was too small to show the risk.** It held 40
  lesions, of which AdaMM matched 16. The lesion constraint passed on
  validation and failed on test.
- **Small cohorts, correlated pairs.** 16 validation cases and 26 test
  cases in v1. Each test patient contributes two cases (with and without
  T1Gd), but v1's pre-registered bootstrap resamples the 26 pairs as if
  independent, which makes the intervals somewhat too narrow. A post-hoc
  patient-level bootstrap gives wider intervals that still exclude 0 for
  Dice and false-positive volume (section 5). Protocol v2 resamples
  patients as its primary analysis.
- **v2's effect is small.** Foreground masking removes only what lies
  outside the anatomical foreground; it cannot touch false positives inside
  the brain, which hold almost all of AdaMM's false-positive volume. A
  supported verdict here means "safe and slightly better", not "visibly
  better".
- **The test split is now used up.** v1 and v2 together used all 39 test
  patients. Any further variant needs new data for an independent test.
- **Assumes skull-stripped input.** The foreground is the nonzero support
  of the input. On a scan that is not skull-stripped it becomes a head
  mask: still safe, since it only removes voxels outside the head, but
  much less useful. The app does not check for skull stripping.
- **Calibrated for one model and dataset.** The thresholds were chosen for
  this checkpoint on 1 mm isotropic metastasis scans. A retrained model
  needs a new protocol version and a new validation phase.
- **Lenient lesion matching.** A lesion counts as detected with one shared
  voxel, as in the project's earlier evaluation.

## 11. Reproducing

```powershell
.venv\Scripts\python.exe scripts\run_spatial_refinement_evaluation.py validate
.venv\Scripts\python.exe scripts\run_spatial_refinement_evaluation.py test
.venv\Scripts\python.exe scripts\run_spatial_refinement_evaluation.py figures
.venv\Scripts\python.exe scripts\run_spatial_refinement_evaluation.py report
.venv\Scripts\python.exe scripts\run_spatial_refinement_evaluation.py confirm
.venv\Scripts\python.exe -m pytest tests\test_spatial_refinement.py tests\test_spatial_refinement_protocol_v2.py tests\test_api_v1.py -q
```

`confirm` (protocol v2) has run and refuses to run again while
`artifacts/spatial_refinement/confirmatory_v2/summary.json` exists.

The HTTP check of section 9 is
`scripts\verify_http_refinement.py --base-url <url>`. Point it at a scratch
backend with its own `ONCOSCOPE_DB_PATH` and `ONCOSCOPE_STORAGE_ROOT`,
because it creates studies and jobs.

`validate` refuses to overwrite an existing frozen selection unless given
`--force`; doing so would make the test phase no longer independent, so a
re-run on a new model should use a new protocol version instead. Baseline
inference took 34–50 s per case (median 36 s) with 3 CPU threads; a case
then takes a few seconds per configuration for refinement and metrics, and
cached masks make later phases fast.

## 12. Authorship and AI assistance

The direction (a training-free false-positive reduction for AdaMM,
evaluated as A/B/C with validation-only calibration) was set by the group's
directive, and the group asked for protocol v2 after v1's result. The
implementation, protocol texts, evaluation script, backend
integration and this write-up were produced with Claude Code (Anthropic)
acting on that directive, and were checked by tests and by the measured
results reported here. The group should review the design choices and the
results, and must be able to explain them, before presenting this as its
contribution.
