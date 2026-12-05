# Focused frontend polish — December 5, 2026

Scope: requested presentation and integration refinements on top of `48c56ac`.
The frontend brand, existing viewer controls, endpoints and scientific region
semantics are retained. Backend and training files are excluded from this work.
No training, evaluation or inference was started or restarted.

## Visual and workspace changes

- MRI transfer contrast, opacity and display coverage increased inside the
  existing five zero-thickness glass planes. Idle motion, interaction, reset,
  framing, filtering, reduced-motion and WebGL fallback remain intact.
- Modality/annotation images use the same uniform 1.65 display magnification.
  Only surrounding canvas margins are cropped in these curated presentation
  previews; image aspect ratios, source assets and hashes are unchanged. The
  source and overlay share the same transform, while reveal clipping remains
  in the outer container coordinate system. This adds no anatomical resolution.
- Workspace padding and panel spacing reduced. Readiness is a compact line with
  expandable details. The new-analysis slots use a two-column layout with much
  smaller drop areas; all four slots and both primary actions fit desktop
  1440×900 and 1280×720 without scrolling.
- Methodology SVG replaced with a compact teacher/student schematic. Dashed
  BBDM guidance is training-only; shared LGRM guidance remains distinct. Paper,
  dataset and modality-combination reference material is expandable in Research.
- Current AdaMM, historical MSD and unclassified study labels/filters use
  persisted pipeline/job metadata, never study-name guesses. Filters apply to
  the loaded page, as the existing search does. Missing summary metadata is
  resolved through cached study-detail requests already used for reopening.
- Research prioritizes registered evaluation evidence. Evaluation-named
  artifacts are preferred for initial selection; actual rows still determine
  whether metrics are shown. Training curves remain accessible below metrics.
  Empty-state copy now supports CPU/AdaMM experiments rather than implying GPU
  import is required.
- Missing-input guidance no longer asserts that all four inputs are required.
  Before validation it describes the verification step; afterward it reports
  the actual validation status and accepted/missing modality names. The frontend
  does not bypass the backend validator or infer model performance.

## Verified prediction asset integration

The existing runtime `/visual-kit/hero-assets.json` may additionally include
`workstation_preview` and `comparison`. Both optional objects require:

- `kind`: `prediction`
- `model_variant`: `adamm`
- `checkpoint_sha256`: the actual 64-character SHA-256
- `case_id` and `job_id`: the real case and persisted inference job
- `provenance_url`: a local file under `/visual-kit/`

`workstation_preview` additionally requires `image` (actual workstation capture).
`comparison` requires `source` and `overlay` (matching-grid MRI/prediction PNGs).
All asset paths must be local `/visual-kit/` paths without traversal segments.
The same manifest still configures the existing hero textures and fallback.

Once Claude supplies verified assets and their provenance, adding these optional
objects switches the preview/annotation labels and image sources on reload
without another frontend change. The preview query is cached for one minute.
Incomplete/invalid metadata retains the historical workstation capture and
clearly labeled expert annotation. Metadata checks are not independent scientific
verification: Claude must verify the checkpoint, case, grid and prediction
origin before publishing that manifest. No real AdaMM prediction assets were
fabricated or added during this polish pass.

## Verification

- TypeScript check: passed (also enforced in the production build).
- ESLint: passed.
- Vitest: 16 tests passed.
- Production build: passed; existing large NiiVue/codec chunk advisory remains.
- Targeted browser checks: nine distinct scenarios passed across the new
  polish checks and retained AdaMM/hero regressions. These include desktop form
  bounds, study methodology filters, backend-driven partial-validation guidance,
  valid/invalid preview metadata, registered chart display, genuine validation
  MRI upload preparation/reopening, four-size page sweep, WebGL/reduced-motion
  fallback and hero interaction/framing.
- Main pages checked at 1920×1080, 1440×900, 1280×720 and 390×844: no page
  exceptions or horizontal page overflow in the sweep. Manual in-app-browser
  inspection confirmed the compact upload form and retained hero composition.
- Successful partial validation and prediction asset promotion were tested
  with isolated HTTP fixtures. They are UI contract checks, not scientific
  results or a claim that a trained checkpoint has been deployed.

Screenshots: `frontend/artifacts/frontend-polish/` — `landing-1440.png`,
`research-1440.png`, `studies-1440.png`, `upload-1280.png`, `upload-1440.png`,
`upload-390.png`. Existing final-verification screenshots were preserved.

Preview: `http://127.0.0.1:5173`. Existing startup commands and backend-dependent
demonstration requirements remain in `docs/handoff/FINAL_FRONTEND_VERIFICATION.md`.
