# Milestone Tracker

| Milestone | Scope | Status | Report |
|---|---|---|---|
| M0 | Environment inspection, research/source verification, acquisition planning | Complete | (delivered in-session 2026-11-27, not yet saved as a file — ask if you want it added here) |
| M1 | Real data acquisition (budget-capped), integrity validation, splits, backend skeleton, Colab prep | In progress | `docs/milestones/M1_gate_report.md` (to be added on completion) |

## M1 progress log (updated as work lands, not just at closure)

- Research registry expanded: SegResNetVAE architecture audit against Myronenko 2018 (`docs/research/segresnet_vae_architecture_audit.md`) -- found MONAI's default `vae_estimate_std=False` does not match the paper's learned-variance KL term, fixed in `oncoscope/models/baseline/segresnet_vae_faithful.py`.
- Found `ConvertToMultiChannelBasedOnBratsClassesd` (used by the bundle's own `train.json`) does not exist in installed `monai==1.6.2` -- implemented the TC/WT/ET label conversion ourselves instead of assuming the documented pipeline still runs unmodified.
- Training pipeline implemented and smoke-tested: mixed precision, early stopping, checkpoint save/resume, GPU/throughput profiling, experiment-registry logging, tumor-aware patch sampling. Guarded so a real epoch budget requires `allow_full_run=True` explicitly -- cannot be triggered by running the Colab notebook top to bottom.
- autoPET acquisition deferred to M2 per explicit approval (2026-11-27) -- scope (whole-body PET/CT segmentation) is retained, only the M1 timing changed.
- MSD Task01_BrainTumour download in progress against the real object size confirmed in M0 (7,608,266,240 bytes) -- real-data validation/splits/figures land once it completes.

Rules carried forward from M0/CLAUDE.md: no fabricated evidence, no training until explicitly authorized, patient-level splits only, synthetic fixtures never counted as research results.
