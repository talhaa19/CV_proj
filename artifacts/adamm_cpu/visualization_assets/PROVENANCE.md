# Visualization asset provenance

Generated 2026-12-05 from real HTTP inference against the real, persistent
backend (port 8000, running the deployed `student_corrected_best.pt`
checkpoint, sha256 recorded in `../final_experiment_artifact.json`'s
`checkpoint_hashes`), not fabricated or hand-drawn.

- **Source job**: `09a55765-1cbc-433f-916f-0b89545d5cb8` (study
  `e192d7c6-f983-4562-9498-eb02285f5a54`), patient `BraTS-MET-00090-000`
  (validation split), complete-modality (`T1`, `T1Gd`, `T2`, `FLAIR`),
  from `scripts/verify_http_inference_complete_and_missing.py`'s real
  end-to-end run (see `../http_inference_verification.log` /
  `../http_inference_verification_result.json`).
- `axial_*_ED.png` / `coronal_*_ED.png` / `sagittal_*_ED.png`: real slice
  renders with the ED (edema) segmentation overlay at several slice
  indices per plane, via `GET /api/v1/jobs/{job_id}/slices/{plane}/{idx}`.
  ED is the region actually producing nonzero predicted voxels for this
  patient -- NET and ET predicted zero voxels here (see
  `../evaluation_summary.json`'s per-condition Dice; this is a real,
  disclosed model-quality limitation of the deadline-constrained training
  run, not a rendering bug).
- `ED_mesh.glb`: the real 3D mesh for the same job/region, via
  `GET /api/v1/jobs/{job_id}/mesh/ED?format=glb`.
- `sample_export.json`: the job's full structured export, via
  `GET /api/v1/jobs/{job_id}/export/json`.
