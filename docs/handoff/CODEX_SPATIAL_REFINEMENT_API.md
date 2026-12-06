# For Codex: baseline and refined AdaMM predictions in the frontend

December 6, 2026. Backend only; no frontend files were changed.

## What it is

Spatial refinement is an optional post-processing step for a completed
AdaMM job: predictions outside the brain are removed, and small isolated
components below volume thresholds chosen on validation patients are
removed. It never adds or relabels a voxel. Method and measured results:
`docs/research/spatial_refinement_contribution.md` and
`artifacts/spatial_refinement/RESULTS.md`.

The original AdaMM output is never replaced. A job has the variant
`adamm` (the unchanged model output) and, after the request below, the
variant `refined`.

The frozen configuration is `C_core50_edema250`: predictions outside the
brain are removed, then components containing NET or ET are removed below
50 mm³ and edema-only components below 250 mm³
(`configs/spatial_refinement_selected.json`).

**Held-out verdict: not supported.** On 26 held-out test cases it lowered
false-positive volume in every case, but the number of detected lesions
fell from 56 to 45 (of 178); ten lesions AdaMM had found were deleted. The provenance field `test_verdict` carries
`"not supported"`. Present the refined view as an optional comparison,
never as the default or as an improvement, and state that it can hide real
lesions.

A second pre-registered test (protocol v2, 52 further held-out cases)
found that foreground masking alone, without the component filter, loses
no lesion and lowers false-positive volume slightly (−0.75 mL per case);
verdict supported, effect small
(`artifacts/spatial_refinement/confirmatory_v2/RESULTS.md`). The API does
not serve that configuration: the `refined` variant above is unchanged
until the group decides to switch, which means a new
`configs/spatial_refinement_selected.json` and nothing in the frontend
contract.

## Endpoints

All calls keep the `X-API-Key` header as today.

| Call | Purpose |
| --- | --- |
| `GET /api/v1/system/capabilities` | `spatial_refinement` is `"available"` once the configuration is calibrated, else `"unavailable: ..."`. |
| `POST /api/v1/jobs/{job_id}/refinement` | Creates the refined variant synchronously; the response's `latency_seconds` reports the measured time. Idempotent: later calls return the stored result with `created: false`. |
| `GET /api/v1/jobs/{job_id}/refinement` | Provenance of an existing refined variant; 404 if none yet. |
| `GET /api/v1/jobs/{job_id}/result` | Adds `available_variants` (`["adamm"]` or `["adamm", "refined"]`) and `refinement` (provenance or `null`). |

Every result endpoint takes the same `variant` query parameter, and the
backend maps it to one mask file in one place, so they always agree:

- `GET /jobs/{id}/slices/{plane}/{index}?region=ED&variant=refined`
- `GET /jobs/{id}/measurements?variant=refined`
- `GET /jobs/{id}/mesh/{region}?variant=refined` (cached per variant)
- `GET /jobs/{id}/export/nifti?variant=refined` (file `job_<id>_refined_mask.nii.gz`)
- `GET /jobs/{id}/export/json?variant=refined` (top-level `variant`, and
  `job.refinement` carries the provenance)

Omitting `variant` keeps today's behaviour. For AdaMM jobs pass
`variant=adamm` for the original and `variant=refined` for the refined
output. A `refined` request before the POST returns 404 with a message.

POST errors: 400 for a legacy (non-AdaMM) job, 404 when the job is missing
or not completed, 409 when the study's input MRI files are gone, 422 when
the inputs cannot be refined (for example an empty brain mask), 503 when
the configuration is not calibrated.

## Provenance fields (POST/GET refinement, `result.refinement`)

`config` (name and the two volume thresholds in mm³), `test_verdict`
(`supported`, `descriptive only`, `not supported`, or `null` before the
test phase), `voxels_before` / `voxels_after` per class,
`components_removed`, `removed_component_volume_mm3`,
`removed_outside_foreground_voxels`, `foreground_modalities`,
`latency_seconds`, `source_mask_sha256`, `refined_mask_sha256`,
`protocol_canonical_sha256`, `selection_frozen_at`, `created_at`.

## Suggested UI

- Keep `adamm` the default view. Offer a two-state control in the
  workstation, "AdaMM output" / "Spatially refined", that calls the POST
  once and then switches the `variant` used by overlays, measurements,
  meshes and exports together.
- Show the provenance next to the control: thresholds, components and
  volume removed, and the verdict.
- Word it by `test_verdict`. Only `supported` may be described as an
  improvement; `descriptive only` and `not supported` should read as an
  optional post-processing view, with a link to the results.
- Label exports with the variant they came from.
