# autoPET acquisition plan (M2 — deferred from M1 by explicit approval, 2026-11-27)

Whole-body PET/CT remains mandatory project scope. This document prepares the acquisition without executing it, and without touching any ambiguous controlled-access endpoint. Builds on the M0 investigation; nothing here has been downloaded.

## Official baseline weights — VERIFIED present

`github.com/lab-midas/autoPET/nnUNet_baseline/weights.zip` exists directly in the repo tree (confirmed by browsing the file listing, not assumed), alongside `predict.py`, `process.py`, `Dockerfile`. This matches the autoPET results paper's own "Code availability" statement: *"All code... including a trained baseline model, is publicly available via GitHub... under the MIT licence."* ([Gatidis et al. 2024, Nature Machine Intelligence](https://doi.org/10.1038/s42256-024-00912-9))

- **License**: MIT (whole repo, confirmed via the repo's own `LICENSE` file listing).
- **Checkpoint provenance**: nnU-Net 3D fullres, PET(SUV) + resampled CT dual-channel input, 1000 epochs, lr 1e-4, 5-fold cross-validation, trained on the public TCIA training release (same cohort described below). Exact per-fold patient lists are not published.
- Weight file size/format not yet inspected (would need to actually download it to confirm, which is an M2 acquisition action, not a provenance-verification one).

## Required PET/CT preprocessing — VERIFIED from the baseline's own description

- **PET**: converted to SUV (standardized uptake value), not raw activity concentration.
- **CT**: resampled to match the PET grid.
- **Conversion tooling**: [github.com/lab-midas/TCIA_processing](https://github.com/lab-midas/TCIA_processing) (MIT), `tcia_dicom_to_nifti.py` → NIfTI, `tcia_nifti_to_hdf5.py` → HDF5. **This is DICOM→NIfTI conversion code, not a pre-converted download** — tested package versions (dicom2nifti==2.3.3, nibabel==3.2.2, pydicom==2.3.0, h5py==3.6.0, SimpleITK==2.1.1.2, nilearn==0.9.1, numpy==1.22.3) are from 2022 and have not been checked against our current `monai`/`nibabel`/`SimpleITK` versions for conflicts.

## Availability of preprocessed NIfTI — verified NOT directly available

No official "already-converted-to-NIfTI" download exists. The TCIA collection page itself says: *"We provide... links to code for you to make a preprocessed version of the data"* — i.e., you receive DICOM and run the above scripts yourself. "Execution time: can take multiple hours" per that repo's own README (likely for the full collection; a small pilot should be much faster, but this has not been timed).

## Defaced dataset access — the real blocker, and why it's not being bypassed

TCIA's `FDG-PET-CT-Lesions` collection has **two separate access points** for the same 900 patients / 1,014 studies:
| Access point | License | Gate |
|---|---|---|
| Images (original) | NIH Controlled Data Access Policy | requires approved access |
| Images - Defaced (v2) | **CC BY 4.0** | the open one — this is what we want |

During M0/M1 prep, a public, unauthenticated NBIA REST API (`services.cancerimagingarchive.net/nbia-api/`) was confirmed reachable and returned real patient-level metadata (900 patients, sex, species) with no login. **Patient/series metadata through that API is fine.** What was *not* done: calling that same API's image-download endpoints (`getImage`), because it could not be confirmed from the API alone whether those endpoints serve the open defaced copy or the controlled original — and the two access points are listed as fully separate rows on the TCIA page, not a parameter toggle on one endpoint. Guessing by trying would risk pulling controlled-access content without the approval it requires. This is the "ambiguous controlled-data endpoint" this gate says not to access, and it still hasn't been.

### Exact manual steps for an authorized pilot (what requires your action)

1. Install the **NBIA Data Retriever** desktop application (official TCIA tool): https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images
2. Go to the collection's **SEARCH** page from https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/ and explicitly select the **"Images - Defaced"** row (CC BY 4.0) — not "Images" (controlled).
3. In the search UI, select a small number of patients (5-10 recommended for a pilot; mix positive and negative — see below) and add them to your cart.
4. Export the selection as a `.tcia` manifest file.
5. Open that manifest in the NBIA Data Retriever; it downloads the DICOM series for just your selected patients.
6. Run `tcia_dicom_to_nifti.py` (from `lab-midas/TCIA_processing`) against the downloaded DICOM folder to get NIfTI.
This is a GUI-driven, manual process — there is no scriptable equivalent confirmed safe for the defaced-specific access point, which is why it needs to be run by you rather than automated here.

## Positive and negative case availability — VERIFIED

The TCIA collection description states 501 studies with malignant lymphoma/melanoma/NSCLC (**positive**) and 513 studies with no PET-positive malignant lesions (**negative controls**) — both already present in the single collection, no separate acquisition needed for case-type balance. A pilot manifest should deliberately include some of each rather than defaulting to whatever the search UI lists first.

## Patient-level separation from checkpoint training data — a real, structural limitation

Unlike BraTS (where MSD/current-BraTS cohorts differ by year), autoPET's public TCIA release **is** the training set the nnU-Net/MONAI baselines were built on (5-fold CV over the whole public release). The actual held-out test set (150 studies from the official challenge) is **private and not publicly downloadable** — confirmed directly from the results paper's own data-availability statement: *"Test data cannot be shared publicly... Data can be requested by contacting the challenge organizing team."* **Conclusion: no publicly-acquirable autoPET subset can serve as data the baseline has provably never seen.** Any pilot drawn from the public release should be used for integration/sanity testing of our own pipeline, exactly as already established for the brain-MRI baseline checkpoint — never reported as independent generalization evidence against the nnU-Net/MONAI baselines.

## Status summary

| Item | Status |
|---|---|
| Baseline weights exist | VERIFIED |
| Weight license | VERIFIED (MIT) |
| Checkpoint training provenance | VERIFIED (method/data), PARTIAL (exact patient list, not published) |
| Required preprocessing | VERIFIED |
| Preprocessed NIfTI direct download | VERIFIED NOT available (DICOM + manual conversion only) |
| Defaced (open) access route | VERIFIED exists; VERIFIED NOT safely automatable from this session |
| Positive/negative case availability | VERIFIED |
| Patient-level separation from baseline training | VERIFIED NOT achievable (public release == baseline training data; true test set is private) |
| Actual acquisition | NOT STARTED — deferred to M2, needs your manual TCIA Data Retriever steps above |

This does not block the brain-MRI baseline, which proceeds independently.
