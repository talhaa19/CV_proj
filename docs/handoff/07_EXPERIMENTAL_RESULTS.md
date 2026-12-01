# Experimental Results (M2-B Task 3)

Full data: [`artifacts/m2b/robustness_baseline_results.csv`](../../artifacts/m2b/robustness_baseline_results.csv)
/ `.json`. 12 real CPU inferences, pretrained plain-SegResNet checkpoint,
2 val-split patients (BRATS_004, BRATS_006 -- reduced from the originally
planned 3 due to a lost 24-minute run earlier in this session, see
`06_REMAINING_BLOCKERS.md`), 6 conditions each. **Overlap-uncertain** --
see `docs/research/checkpoint_acquisition_m2b.md`; these are baseline
failure-mode measurements, not independent generalization claims.

## WT (whole tumor) Dice by condition

| Condition | BRATS_004 | BRATS_006 |
|---|---|---|
| complete | 0.9186 | 0.7797 |
| missing FLAIR | 0.6417 | **0.1941** |
| missing T1gd+T2w | 0.7451 | 0.3216 |
| Gaussian noise (σ=25) | 0.5973 | 0.6471 |
| bias field (simulated) | 0.9207 | 0.8022 |
| reduced resolution (2x) | 0.9157 | 0.7753 |

## Findings

1. **Missing FLAIR is the most severe, most patient-dependent failure
   mode measured.** BRATS_004 drops 28 points (0.92→0.64); BRATS_006
   collapses 58 points (0.78→0.19). FLAIR is clinically the primary
   sequence for edema/whole-tumor visibility, so this direction is
   expected -- the *magnitude* and patient-to-patient variance were not
   known before measuring them here. This is the strongest evidence in
   this cycle's data for prioritizing missing-modality robustness (the
   assigned scope item), over e.g. bias-field correction.

2. **Multi-modality loss (T1gd+T2w) is also severe but not uniformly
   worse than single-modality loss** -- BRATS_006 missing-T1gd+T2w
   (0.32) is worse than its missing-FLAIR-only Dice would suggest if
   failures were purely additive, and the ET region's prediction
   collapses to all-zero for this condition on BRATS_006 (HD95 correctly
   reported as `inf`, precision as `nan` -- not dropped from the data;
   see the CSV row directly).

3. **Gaussian noise (σ=25) degrades both patients substantially**
   (0.92→0.60, 0.78→0.65) -- a real, measured artifact-sensitivity
   finding.

4. **The simulated multiplicative bias field had negligible effect**
   (0.92→0.92, 0.78→0.80) -- essentially within patient-to-patient
   Dice noise. This is a genuine **negative result**: per-channel
   z-score normalization (`NormalizeIntensity(nonzero=True,
   channel_wise=True)`, already in the existing preprocessing pipeline)
   appears to substantially absorb this particular simulated field.
   Reported honestly rather than omitted or reframed as a success.

5. **Reduced resolution (2x downsample/upsample) had only a small
   effect** (0.92→0.92, 0.78→0.78) on this dataset's already-1mm-isotropic
   volumes.

## Decision: no training-free improvement was implemented this cycle

Per the directive's own instruction ("select improvements based on actual
failure evidence" / "do not indiscriminately combine every candidate
technique"): the clearest, most severe, most scientifically interesting
failure mode measured here is **missing-FLAIR / missing-modality
robustness**, which the directive's own candidate list addresses via
*learned* techniques (modality-aware normalization, learned modality
completion) -- these require training, which is explicitly out of scope
for this training-free cycle. The remaining candidates that are genuinely
training-free (connected-component false-positive filtering, confidence-
based refinement) do not address what this data actually shows is the
dominant failure mode, and applying them without evidence they help would
contradict the directive's own instruction not to combine techniques
speculatively. `oncoscope/evaluation/tumor_analytics.py::connected_components`
exists as the measurement primitive a future cycle would need to evaluate
FP-filtering properly, but no filtering was turned on as a claimed
"improvement" without a measured basis for one.

The feature-distillation scaffold (Task 4) is the directly-applicable,
scope-assigned path for missing-modality robustness -- implemented and
gradient-verified this cycle, real training deferred to the Colab GPU
cycle per the user's own explicit scope limit for this session.
