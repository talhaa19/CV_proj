# Final frontend acceptance polish

December 5, 2026, Asia/Karachi. Focused follow-up to
[FINAL_SUBMISSION_VERIFICATION.md](FINAL_SUBMISSION_VERIFICATION.md).

## Changes

- JSON API requests translate HTML, plain-text, empty and malformed responses
  into readable errors instead of exposing `JSON.parse`/syntax exceptions.
  Mesh loading uses the same HTTP error handler and replaces GLTF parser
  exceptions with a retryable mesh-loading message. Measurement, mesh, source,
  slice, upload and download failures have appropriate retry controls.
- Before header inspection or upload, recognizable filename tokens must match
  their assigned slot: **T1=t1n, T1Gd=t1c, T2=t2w, FLAIR=t2f**. Matching is
  case-insensitive and token-based; conflicting recognizable names are rejected.
  Generic names remain usable and require manual identity verification.
  Existing geometry/header checks remain in place.
- Measurements explicitly distinguish loading, loaded values, valid zero/empty
  predictions and errors. Completed-job measurements are cached by job and
  variant during navigation rather than needlessly recomputed on reopening.
- Single-region mesh selection displays only the selected region. Empty NET/ET
  selections do not leave an ED mesh behind an empty-state message. Multi-region
  viewing is explicit: its checkbox or intentionally enabling another region
  opts in, with a clear list/state explanation when the selected region is empty.
  Turning multi-region mode off restores selected-region-only rendering.
- Mesh states distinguish loading, loaded, hidden, empty and retryable errors.
  GLB download is disabled for zero-voxel/zero-volume selected regions and while
  measurement availability is unresolved. Native prediction geometry is unchanged.
- System prioritizes the primary **200-patient Pretreat-MetsToBrain-Masks** cohort,
  AdaMM student and verified deployed checkpoint. Historical SegResNet registry
  and MSD provenance are closed disclosures by default.
- Research distinguishes **0.1882 training-time best patch-validation Dice**,
  **0.1805 separate complete-input checkpoint-candidate selection score**, and
  the final eight-patient, 15-condition evaluation. Both numbers are read from
  the actual registered artifact. The registration description is explicitly
  identified as a selection summary, not a final evaluation score.

No training, new inference, backend changes, experiment registration, geometry
alteration or new model results were performed by this frontend follow-up.
Independent backend working-tree changes and raw training files were preserved
and excluded from its frontend commit.

## Production API configuration

The actual production bundle was served locally on **port 4173** using
`npx vite preview`. Browser tests use that built bundle, not Vite's development
source server. Both a direct SPA route and the same-origin
`/api/v1/system/capabilities` returned HTTP 200; the latter returned JSON and
reported AdaMM available/evaluated. The index hash and observed HTTP evidence
are in `frontend/artifacts/acceptance-polish/production-api-verification.json`.

`VITE_API_BASE=/api/v1` is the default and is embedded at build time. Local
preview explicitly proxies `/api` to the existing port-8000 backend. A deployed
host must provide its own same-origin `/api` reverse proxy and SPA fallback;
Vite's development/preview proxy is not part of `dist`. A separate API origin
must be supplied at build time with appropriate backend CORS configuration.
No public deployment hostname was supplied or verified. No server-side API
configuration was changed. See `frontend/.env.example` and `frontend/README.md`.

## Verification

Verification of the final production bundle:

- TypeScript: passed directly and in `npm run build`.
- ESLint: passed.
- Unit regression: **29 passed**, four files, including non-JSON and malformed
  success-response errors and all four recognizable filename mappings.
- `ONCOSCOPE_TEST_BASE_URL=http://127.0.0.1:4173` with
  `tests/acceptance-polish.spec.ts`: **3 passed**, 2.4 minutes.
  This verifies filename rejection before parsing/upload, primary System
  provenance, score distinctions, retryable non-JSON errors, genuine recovery,
  empty-region isolation, intentional multi-region visibility and repeated
  complete/missing-study reopening.
- Both studies reopened twice. Each used exactly **one measurements request**
  across those navigation cycles. All four openings verified MRI SHA-256,
  alignment, native mesh loading and the unchanged genuine voxel counts.
- `tests/submission-controls.spec.ts` against the same final production bundle:
  **2 passed**, 2.5 minutes, covering desktop/mobile navigation, study controls,
  research selectors, System hash controls, all four source MRI modalities,
  MRI/mesh interactions, empty regions and the honest comparison fallback.
  Combined: **5 production-bundle browser scenarios passed**.
- Production build passed. The existing large viewer/codec chunk advisory
  remains; no unrelated bundling rewrite was introduced.

Failure-path tests
intercept only specific HTTP errors (HTML 502 and plain-text 503); successful
retry uses the real existing backend source, measurements and mesh bytes.
These controlled error examples are not scientific predictions or fabricated
experiment results.

Repeated reopening uses the existing genuine complete-modality job
`46ee6cee-1615-4553-bcaa-9f0ae755c24e` and missing-T1Gd job
`0294f5eb-ae2f-4281-a1cd-ede12b6feafa`. Their unchanged outputs are
NET/ED/ET = **0/28335/0** and **0/32381/0** voxels respectively.
No inference is launched by this regression.

Screenshots and machine-readable reopening evidence are in
`frontend/artifacts/acceptance-polish/`. Earlier genuine inference/download
evidence remains linked from the submission report.

| Evidence | Screenshot |
| --- | --- |
| Recognizable filename mismatch | [Upload](../../frontend/artifacts/acceptance-polish/filename-validation-1440.png) |
| Primary AdaMM System hierarchy | [Desktop](../../frontend/artifacts/acceptance-polish/system-1440.png), [mobile](../../frontend/artifacts/acceptance-polish/system-390.png) |
| Selection versus final evaluation | [Research](../../frontend/artifacts/acceptance-polish/research-1440.png) |
| Controlled retryable HTTP errors | [Error state](../../frontend/artifacts/acceptance-polish/retryable-errors-1440.png) |
| Real data recovered after retry | [Workstation](../../frontend/artifacts/acceptance-polish/recovered-workstation-1440.png) |
| Empty selected ET; no other mesh | [Single-region empty state](../../frontend/artifacts/acceptance-polish/empty-ET-1440.png) |
| Explicit multi-region intent | [Multiple-region state](../../frontend/artifacts/acceptance-polish/intentional-multiple-regions-1440.png) |
| Complete study reopened twice | [First](../../frontend/artifacts/acceptance-polish/complete-reopened-1.png), [second](../../frontend/artifacts/acceptance-polish/complete-reopened-2.png) |
| Missing-T1Gd study reopened twice | [First](../../frontend/artifacts/acceptance-polish/missing-reopened-1.png), [second](../../frontend/artifacts/acceptance-polish/missing-reopened-2.png) |

Machine-readable evidence: [reopening](../../frontend/artifacts/acceptance-polish/reopening-evidence.json),
[production API](../../frontend/artifacts/acceptance-polish/production-api-verification.json).
