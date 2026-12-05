# Pretreat-MetsToBrain-Masks Acquisition — Status and Manual Steps

**Status: BLOCKED — requires your own manual action on a machine with a real desktop (not this session's environment).**

## What was verified directly (2026-12-05)

- Collection page: https://www.cancerimagingarchive.net/collection/pretreat-metstobrain-masks/
  - 200 subjects, MR + Segmentation, 1,000 images, **1.7GB**, **CC BY 4.0**, Version 1 (2023/12/19).
  - "DOWNLOAD (1.7GB) — Download requires IBM-Aspera-Connect plugin" is the only access point for the imaging data. A separate 43KB XLSX (clinical/demographic data, CC BY 4.0) downloads as a plain file — not blocked, but not needed for this project per the directive ("No unnecessary clinical metadata is required").
- Clicked through the actual download flow in a real browser session: it redirects to `faspex.cancerimagingarchive.net` (IBM Aspera Faspex web portal), authenticates automatically, and lands on a package page titled "FWD: Pretreat-MetsToBrain-Masks" (Status: Completed, Package data: 83.01 KB / 1000 files, **Files on server: No**).
  - The page's own JS tries to reach a local Aspera Connect daemon at `http://127.0.0.1:33024/` — this request fails (`ERR_BLOCKED_BY_CLIENT`) because no Aspera Connect desktop app is installed/running in this environment.
  - End state: **"Package content is not available. Try again later or wait for any transfers to finish."** No HTTP-only fallback button, no direct file URLs were exposed anywhere in the page or its network requests.
- Conclusion: this is a genuine, confirmed requirement for the IBM Aspera Connect desktop client (or the `ascli`/Aspera CLI with valid transfer credentials, which this session does not have a way to obtain non-interactively through the browser-only Faspex flow). Not something this session can complete on its own.

## Exact manual steps (for you to run on your own machine)

1. Install IBM Aspera Connect: https://www.ibm.com/aspera/connect/ (available for Windows/Mac/Linux).
2. Go to https://www.cancerimagingarchive.net/collection/pretreat-metstobrain-masks/ in a normal browser on that machine.
3. Click "DOWNLOAD (1.7GB)" under "Images and Segmentations". Your browser will prompt to open it with Aspera Connect (or redirect to the Faspex portal, which will hand off to the installed Aspera Connect app automatically once it's running).
4. Let the transfer complete locally (1.7GB — should be a few minutes on most connections). This downloads 200 patient folders, ~5 NIfTI files each (T1, T1Gd, T2, FLAIR + segmentation mask), 1,000 files total.
5. Also download the 43KB clinical-data XLSX if you want it for provenance (not required for training).
6. Bring the extracted folder back to this project's workspace at `D:\Projects\TZ_CV_Proj\data\raw\pretreat_metstobrain_masks\` (create this directory; it's already covered by `.gitignore`'s `data/raw/` rule, same as the MSD dataset).
7. Tell me (or the next session) once it's there — I'll run the full dataset-verification pass (§6 of the directive: patient IDs, modality completeness, affine/spacing consistency, label taxonomy mapping to WT/TC/ET, hashing, manifest generation) before anything trains on it.

## Why this session didn't try harder to route around it

- No direct HTTPS file URLs were ever exposed by the Faspex API in this session's network traffic — only a transfer-negotiation handshake meant for the local Aspera daemon.
- Scripting the Aspera transfer protocol (`ascp`) from this environment would require either installing Aspera Connect here (not available/appropriate in this shared, automated environment) or valid API transfer-spec credentials obtained through an authenticated interactive flow — neither is something to improvise around; TCIA's data-usage policy also expects the standard access path, not a workaround.
- This matches the directive's own anticipated fallback: "If an external manual dataset-download step is unavoidable, provide its exact instructions and complete all other unblocked preparation" — which is what the rest of this session's work does (see `docs/handoff/ADAMM_EXECUTION_PROGRESS.md`).

## What this means for the rest of the project right now

- **Update (2026-12-05, later the same day): the old MSD Task01_BrainTumour dataset and all MSD-derived zip packages have been removed**, on the user's explicit instruction, overriding the default "wait until the new dataset is validated" caution stated above. ~19.7GB recovered (`data/raw/msd_task01/`, the 4.7GB full-dataset GPU zip, and the M2-C GPU package deliverables on Desktop). Full inventory and what was deliberately preserved (manifests/provenance, historical figures, reusable code, the independent pretrained checkpoint) is in `docs/handoff/ADAMM_EXECUTION_PROGRESS.md`.
- **Practical consequence**: there is now no local brain MRI dataset at all until Pretreat-MetsToBrain-Masks is acquired. Any CPU correctness work until then uses purely synthetic tensors (already the pattern for all AdaMM architecture tests, which never depended on real data).
- Everything that doesn't require the actual pixel data (architecture re-implementation with synthetic-tensor correctness tests, documentation, research registry, traceability matrix) proceeds unblocked — see the execution progress doc for what's been done.
