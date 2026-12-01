# Model and Data Status (M2-B)

## Models

| Model | Status | Evidence |
|---|---|---|
| Plain SegResNet (pretrained reference) | **VERIFIED acquired and loadable** | `data/checkpoints/monai_brats_mri_segmentation/model.pt`, SHA-256 `860ccb3f...`, strict `load_state_dict` with zero missing/unexpected keys -- `tests/test_checkpoint_compat.py` |
| SegResNetVAE (faithful Myronenko 2018 reproduction) | **IMPLEMENTED, UNTRAINED** | `oncoscope/models/baseline/segresnet_vae_faithful.py`; architecture-audited at M2-A (7/7 tests, `tests/test_segresnet_vae_audit.py`); no checkpoint exists or is claimed |
| Teacher/student feature distillation | **IMPLEMENTED, gradient-VERIFIED, UNTRAINED** | `oncoscope/models/improved/distillation.py`, `tests/test_distillation.py` (4/4 passing) |
| Whole-body PET/CT adapter | **IMPLEMENTED (interface only), BLOCKED on data** | `oncoscope/inference/whole_body_adapter.py` |

## Checkpoint provenance and overlap risk

See `docs/research/checkpoint_acquisition_m2b.md` in full. Summary: Apache-2.0
licensed, modality/label order reconciled against this project's MSD
convention, architecture-compatible. **Training-data overlap with this
project's val/test patients is unresolved** -- the MONAI bundle was trained
on "BraTS 2018" and no public patient-ID crosswalk to MSD Task01 IDs was
found. All inference results using this checkpoint on val-split patients in
this project are labeled overlap-uncertain, not independent generalization
evidence, per CLAUDE.md's leakage-discipline rules.

## Dataset

Unchanged from M1 -- no new dataset acquisition happened or was authorized
this cycle. 484 MSD Task01_BrainTumour patients, frozen split (train=339,
val=72, test=73), hash `e0a597e6fb715d34ac3a288ebef16f48eb8bcaeaf7158f5f4b3dbcaa7997de7f`.
See `docs/milestones/MILESTONE_TRACKER.md` for the original M1 evidence.

## autoPET / whole-body

Unchanged from M2-A (`docs/research/autopet_acquisition_plan.md`): no
preprocessed-NIfTI direct download exists; manual TCIA Data Retriever +
DICOM conversion required; deferred, scope retained architecturally.
