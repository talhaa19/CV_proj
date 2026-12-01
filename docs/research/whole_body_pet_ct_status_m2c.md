# Whole-body PET/CT status (M2-C consolidation)

Consolidates `docs/research/autopet_acquisition_plan.md` (M2, full detail --
read that for the exact manual TCIA steps, licensing table, and why the
"defaced" CC BY 4.0 access point is the right target) with this session's
recheck. Scope (whole-body PET/CT segmentation) remains assigned and
retained architecturally (`oncoscope/inference/whole_body_adapter.py`,
`POST /api/v1/whole-body/jobs` returns a structured 503) -- nothing here
changes that status. This session did not acquire any new PET/CT data or
checkpoint; whole-body inference is still **BLOCKED**.

## What was already VERIFIED (M2, unchanged by this recheck)

- `github.com/lab-midas/autoPET/nnUNet_baseline/weights.zip` confirmed
  present in the repo tree by direct browsing (MIT license). Not yet
  downloaded or inspected (file format/size/architecture compatibility
  unconfirmed -- that would be a real acquisition action, not a
  provenance check).
- No preprocessed-NIfTI direct download exists for the TCIA
  `FDG-PET-CT-Lesions` collection; the open ("Images - Defaced", CC BY 4.0)
  access point requires the NBIA Data Retriever + manual DICOM→NIfTI
  conversion (`lab-midas/TCIA_processing`). Exact steps: see
  `autopet_acquisition_plan.md`.
- Structural finding stands: the public autoPET release IS the official
  baseline's own training data, so no publicly-acquirable subset of it can
  serve as data that checkpoint has provably never seen -- any pilot built
  from it is overlap-certain, not an independent benchmark.

## What this session's recheck found (new since M2-A)

A live web search (not just a GitHub code search) for `ccarliu/m3ae` and
`lab-midas/autoPET` pretrained weights, to satisfy the directive's own
instruction to check "via author-linked external storage, repository
documentation, releases and official project sources, not merely a search
for weight files inside GitHub":

- **M3AE** (`ccarliu/m3ae`, the actual code repo the AAAI 2023 paper
  points to): still **BLOCKED**. No release, no linked weights, no model
  zoo found anywhere -- consistent with the earlier GitHub-search finding.
- **autoPET**: the `lab-midas/autoPET` weights (above) are unchanged, but
  the search surfaced a **separate, legitimate lead not previously on
  record**: BAMF Health published an nnU-Net v1 model for FDG-avid lesion
  segmentation trained on AutoPET23 data on Zenodo (v1.0.0, August 2023,
  ~1.2GB) -- a different team's checkpoint, not `lab-midas`'s own, and not
  yet inspected for license terms, architecture, or preprocessing
  compatibility with this project's pipeline. Also surfaced: a
  `MIC-DKFZ/autopet-3-submission` repo referencing pretrained initialization
  and final checkpoints (no confirmed public download link found in this
  pass) and a community nnU-Net fork (`jeffhsu3/nnUNet`) whose README
  points to a Zenodo-hosted AutoPET II pretrained model installable via
  `nnUNetv2_install_pretrained_model_from_zip`.
- None of these new leads were downloaded or verified this session --
  flagged for a future session to actually inspect (license, SHA-256,
  strict-load compatibility against whatever architecture wrapper would be
  built for it), same discipline as Task 1's MONAI checkpoint acquisition.

## Why this wasn't pursued further this cycle

Per the directive: "Continue independent MRI and backend work regardless
of this dependency" / "do not let this delay preparation of the brain MRI
GPU package." Downloading and integrating a whole-body checkpoint without
any PET/CT patient data on hand to run it against would produce an
architecture wrapper nobody could verify end-to-end -- the real blocker is
still the manual TCIA acquisition step in `autopet_acquisition_plan.md`,
which requires your action (installing the NBIA Data Retriever, selecting
"Images - Defaced", picking 5-10 patients), not more engineering time here.

## Exact next steps (unchanged structure, now with a second checkpoint option)

1. Follow `autopet_acquisition_plan.md`'s manual steps to acquire 5-10
   pilot patients (mixed positive/negative) via the NBIA Data Retriever.
2. Once real PET/CT data exists locally, inspect and download **either**
   `lab-midas/autoPET/nnUNet_baseline/weights.zip` (MIT, already confirmed
   present) **or** the BAMF Health Zenodo checkpoint found this session
   (license/compatibility unverified -- check first) -- whichever proves
   architecture-compatible with an nnU-Net-based adapter.
3. Implement the adapter half of `oncoscope/inference/whole_body_adapter.py`
   against that checkpoint, with the same strict-load verification
   discipline used for the brain-MRI checkpoint
   (`tests/test_checkpoint_compat.py`).
4. Only then mark whole-body inference as anything other than BLOCKED.
