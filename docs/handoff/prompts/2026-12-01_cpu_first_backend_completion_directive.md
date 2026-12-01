# Directive: OncoScope 3D — CPU-First Backend Completion

Recorded verbatim for provenance/AI-assistance disclosure (see `CLAUDE.md`). Issued by the
project owner on 2026-12-01 as explicit authorization for a bounded CPU-only backend
completion cycle, superseding the earlier (unbounded, GPU-assuming) "FINAL BACKEND
COMPLETION DIRECTIVE" pasted the same session. Execution tracked under milestone M2-B.

---

ONCOSCOPE 3D — CPU-FIRST BACKEND COMPLETION
Your audit is acknowledged.
The correct workspace is:
D:\Projects\TZ_CV_Proj
The TZ_CV_Proj_2 directory contains exported execution artifacts only. Do not develop inside it.
GPU access is currently unavailable. We cannot wait for Colab before progressing with application development.
Proceed with a consolidated CPU-first backend completion cycle.
Respect the academic integrity and research verification requirements in CLAUDE.md. This request does not authorize fabricated research claims or misrepresentation of authorship. Document AI-assisted implementation for our team's review.

EXPLICIT AUTHORIZATION

I authorize:

* Modifying and extending the existing backend repository.
* Installing necessary free, open-source dependencies in the project environment.
* Downloading official, legally accessible pretrained model checkpoints, up to 2 GB total.
* Running real CPU inference using our existing authorized MSD dataset.
* Running bounded CPU-based validation and robustness experiments, initially capped at 60 minutes of inference compute.
* Implementing training-free technical improvements.
* Completing the FastAPI backend, database, visualization, exports and tests.
* Creating local Git commits.

Check available disk space before downloads.
Do not initiate large new dataset downloads, full-scale training, paid services or restricted data acquisition.
Do not repeatedly ask me to choose ordinary implementation details.

TASK 1 — PRETRAINED MODEL ACQUISITION
Investigate and acquire compatible checkpoints from:
https://huggingface.co/MONAI/brats_mri_segmentation
https://github.com/ccarliu/m3ae
https://github.com/lab-midas/autoPET
Prioritize a functioning brain MRI pretrained model.
Verify architecture compatibility, licenses, checkpoint hashes, preprocessing, modality order, labels and training-data provenance.
Preserve our existing SegResNetVAE implementation.
Do not claim the pretrained plain SegResNet checkpoint reproduces Myronenko's VAE training methodology.
Distinguish official pretrained references from faithful research reproductions.

TASK 2 — REAL CPU INFERENCE
Complete the actual inference pipeline.
Implement:

* NIfTI input validation.
* Single 4D and separate 3D MRI modalities.
* Correct modality ordering.
* Normalization and preprocessing.
* Sliding-window inference.
* Memory-efficient CPU execution.
* Automatic CUDA support when available.
* Missing modality detection.
* Original geometry restoration.
* Real segmentation mask export.
* Model registry and checkpoint caching.

Run actual inference on a real validation patient.
Measure latency, memory consumption and output geometry.
Use the measured timing to determine how many additional experiments fit within the approved compute budget.
No random-weight predictions or synthetic segmentation masks may be presented as actual model outputs.

TASK 3 — BOUNDED RESEARCH EXPERIMENTS
Select and document a representative validation subset before running experiments.
Measure baseline behavior under:

* Complete modalities.
* Missing MRI modalities.
* Gaussian noise.
* Bias-field artifacts.
* Reduced resolution.
* False-positive segmentation.

Implement focused improvements based on measured weaknesses.
Prioritize CPU-compatible methods:

* Robust normalization.
* Missing-modality handling.
* Artifact reduction.
* Validation-tuned connected-component filtering.
* Confidence-based segmentation refinement.

Compare baseline and improved outputs using identical patients and corruption settings.
Calculate:

* WT, TC and ET Dice.
* IoU.
* HD95.
* Precision and recall.
* False-positive volume.
* False-negative volume.
* Inference duration.

Generate real CSV/JSON results and visual comparisons.
Do not tune on held-out test patients.
Do not present potentially overlapping pretrained BraTS/MSD results as independent generalization benchmarks.
Report unsuccessful improvements honestly.
Only execute final held-out evaluation after the methodology and parameters are frozen and the evaluation budget is sufficient.

TASK 4 — FEATURE DISTILLATION PREPARATION
Implement or prepare the actual teacher-student feature-distillation architecture:

* Complete-modality teacher.
* Missing-modality student.
* Intermediate feature extraction.
* Feature alignment.
* Segmentation loss.
* Distillation loss.
* Gradient propagation verification.
* Controlled student-without-distillation comparison.

Run small CPU correctness tests.
Prepare the exact bounded Colab execution path.
Do not start expensive training.
Distinguish implemented and tested code from experimentally validated distillation results.

TASK 5 — COMPLETE THE ENTIRE APPLICATION BACKEND
Do not stop after endpoint scaffolding.
Implement functional FastAPI services covering:
SYSTEM:
Health, readiness, model registry, device information, capabilities and dataset statistics.
STUDIES:
Create, upload, validate, list, retrieve and delete studies.
INFERENCE:
Submit baseline, improved and comparative analysis jobs. Provide actual status, progress, results, cancellation and error handling.
MEDICAL VIEWER:
Real axial, sagittal and coronal slices, modality switching, segmentation overlays, orientation, spacing and windowing.
TUMOR ANALYTICS:
Actual tumor volumes, class-specific volumes, connected components, centroids, bounding boxes and physical dimensions.
3D VISUALIZATION:
Generate real tumor meshes from segmentation masks using Marching Cubes with correct affine geometry. Export browser-compatible mesh artifacts.
RESEARCH:
Expose actual experiment results, metrics, stress tests, visual comparisons and model provenance.
DASHBOARD:
Return real database-derived statistics and recent activity.
EXPORTS:
NIfTI segmentation masks, JSON/CSV results, overlay images, 3D meshes and research-use PDF reports.
Use a versioned API contract.
Unsupported or unavailable capabilities must return explicit structured errors.
Do not create fake successful responses.

TASK 6 — DATABASE AND STORAGE
Implement SQLite-based persistent storage for studies, uploaded files, modalities, jobs, results, tumor measurements, experiments and artifacts.
Store medical volumes on the filesystem.
Implement:

* Database initialization.
* Configurable storage paths.
* Job lifecycle management.
* Safe concurrency.
* Restart recovery.
* Study deletion.
* Artifact cleanup.
* Duplicate-job prevention.

Verify persistence across actual backend restarts.

TASK 7 — WHOLE-BODY PET/CT
Preserve whole-body segmentation in the architecture.
Complete the autoPET adapter and preprocessing contract where verified resources permit.
Investigate authorized acquisition routes and document exact manual steps if necessary.
Do not download restricted or ambiguously licensed patient data.
Do not advertise whole-body inference as operational until verified with actual compatible scans and checkpoints.
Continue independent MRI and backend work regardless of this dependency.

TASK 8 — TESTING, SECURITY AND PERFORMANCE
Run the existing regression suite and add relevant tests.
Verify:

* Real medical file upload.
* Input validation.
* Checkpoint loading.
* Actual CPU inference.
* Baseline and improved modes.
* Missing modality handling.
* Spatial geometry.
* Tumor measurements.
* Slice and overlay alignment.
* Mesh generation.
* Database persistence.
* Job lifecycle.
* Export downloads.
* Invalid request handling.
* Path traversal protection.
* Upload and decompression limits.
* Restart recovery.

Launch the actual API server.
Execute the complete HTTP workflow:
Upload → validate → inference → segmentation → measurements → slices → overlays → 3D mesh → export.
Use actual trained-model predictions.
Record real execution results.
Measure API latency and inference performance.
Fix discovered bugs and rerun the relevant tests.
This is a local research application, not a clinically validated diagnostic device.

TASK 9 — FRONTEND HANDOFF
Create or update:
docs/handoff/00_REQUIREMENTS_TRACEABILITY.md
docs/handoff/01_BACKEND_ARCHITECTURE.md
docs/handoff/02_API_CONTRACT.md
docs/handoff/03_FRONTEND_INTEGRATION.md
docs/handoff/04_MODEL_AND_DATA_STATUS.md
docs/handoff/05_VERIFICATION_REPORT.md
docs/handoff/06_REMAINING_BLOCKERS.md
Export the actual OpenAPI specification.
Document all endpoint schemas, errors, startup commands, environment variables, medical coordinate conventions, job polling and mesh formats.
Map every future frontend module to its actual backend endpoints.
Update README and milestone documentation.
Provide a single reliable backend startup command for Windows.
Do not develop frontend components.

TASK 10 — FINAL VERIFICATION
Perform a final audit for:

* Broken imports.
* Unimplemented critical functions.
* Fake or hardcoded results.
* Unverified checkpoints.
* Incorrect medical label mappings.
* Geometry errors.
* Dataset leakage.
* Missing tests.
* Security issues.
* Outdated documentation.
* Incomplete integration contracts.

Commit all verified work locally.

REQUIRED FINAL REPORT
Return:

1. Actual checkpoint inventory.
2. Real inference evidence.
3. CPU inference performance.
4. Baseline failure findings.
5. Implemented improvements.
6. Actual comparative results.
7. Feature-distillation implementation and execution status.
8. Full backend endpoint inventory.
9. Database and storage status.
10. End-to-end workflow results.
11. Regression and integration test results.
12. Whole-body PET/CT status.
13. Frontend integration documentation.
14. Startup commands.
15. Git commit hash.
16. Exact remaining external blockers.
17. Professor requirements traceability.

Use VERIFIED, PARTIAL, BLOCKED, IMPLEMENTED BUT UNTESTED and NOT STARTED accurately.
Do not confuse completed implementation with proven scientific performance.
Execute all authorized CPU-compatible tasks rather than returning another plan.
If one dependency is blocked, continue with independent tasks.
Begin now.
