# OncoScope 3D: live demo script (2 minutes 30 seconds)

Slide 12 hands over to this demo, and the talk returns to slide 13 afterwards.

**Primary setup.** The portable offline build on the presenting laptop, at `http://127.0.0.1:8765`. It runs the same code as the deployed site, with its own empty demo database, and needs no internet, Vercel or tunnel (`docs/deployment/PORTABLE_DEMO.md`).

**Backup.** The unedited screenshots in `04_Verification/app_tour/screens/`. Use the public site (`https://cv-proj-flame.vercel.app/`) only if the group's PC and the tunnel were confirmed working the same morning. It depends on that one computer, and no uptime is promised.

## Before the defense

**The day before:**

1. Extract `OncoScope3D_Portable_Demo.zip` to a short path, for example `C:\OncoScope3D_Demo`. The folder path must stay under 90 characters.
2. Run `SETUP.bat` once. It took 4 minutes on the development PC.

**30 minutes before:**

1. Run `START_DEMO.bat` and wait until the browser opens the home page with the model loaded.
2. **Pre-run the complete-input study**, so it can be shown without waiting:
   - New Analysis, study name `Demo 00090 complete`;
   - from `demo_samples\BraTS-MET-00090-000`, assign `-t1n` to T1, `-t1c` to T1Gd, `-t2w` to T2 and `-t2f` to FLAIR;
   - click Prepare & validate, then Run AdaMM analysis, and wait for "completed". It took 29.1 s on the development PC and takes about a minute on a laptop.
3. Open that study's viewer once and show the 3D reconstruction, so its mesh is built and cached before the talk.
4. Open `demo_samples\BraTS-MET-00100-000` in Explorer, ready for the live upload. Its `-t1c` file stays out.
5. Plug in the laptop, turn off sleep, close heavy programs, and set the browser zoom so the viewer fits the projector.
6. Open `04_Verification/app_tour/contact_sheet.png` in a second window as the fallback.

## The script

| Time | Screen | Do | Say |
|---|---|---|---|
| 0:00 to 0:15 | Home | Click **Launch Workspace**. | "This is OncoScope 3D, running offline on this laptop. It is a research workstation, and the workspace says so: not for clinical diagnosis." |
| 0:15 to 0:50 | New Analysis | Name the study `Demo 00100 without T1Gd`. Assign the T1, T2 and FLAIR files of patient 00100 and leave T1Gd empty. Point at "3 present, 1 missing". Click **Prepare & validate**, then **Run AdaMM analysis**. | "We give it only three of the four sequences: the contrast scan, T1Gd, is missing. The page shows what is present. The backend checks the volumes, then runs the CPU model in the background. That takes about half a minute to a minute." |
| 0:50 to 1:40 | Viewer of `Demo 00090 complete` | Open it from Recent analysis. Scroll the axial slices, switch to coronal and sagittal, toggle the ED overlay, rotate the 3D reconstruction, point at Region measurements. | "While it runs, here is a complete-input result: three planes with the overlay, a 3D surface built by marching cubes on the server and drawn with three.js, and the volume of each class. An honest caveat: for this patient the oedema prediction has Dice zero. The demo shows the workflow, not accuracy." |
| 1:40 to 2:05 | Viewer of the new job | Go back to the 00100 job, now completed. Point at the missing T1Gd and at NET and ET, both 0. | "The missing-T1Gd job has finished. Without the contrast scan the model predicts no enhancing tumour, which is the T1Gd dependence from our 15-combination table." |
| 2:05 to 2:25 | Research Laboratory, then System | Show the registered evaluation (8 patients, 15 combinations, 120 observations), then the paper, dataset, split and checkpoint hash. | "Every result in the app is tied to its evidence: the registered evaluation with its limits, and the provenance of the deployed checkpoint." |
| 2:25 to 2:30 | Viewer | Point at the NIfTI, JSON and GLB export buttons. | "Results export as NIfTI, JSON and a 3D model. Back to the slides." |

**What the live job should show.** Patient 00100 without T1Gd should give about 32.4 mL of oedema (32,381 voxels) and no NET or ET. The same model and input gave exactly this in the recorded HTTP check (`artifacts/adamm_cpu/http_inference_verification_result.json`) and in the cached research output. If the numbers differ, do not explain it away; say the run differs from the recorded one and move on.

**What the pre-run study shows.** Patient 00090 with complete input: 28,335 voxels of oedema (28.3 mL), no NET or ET. Its oedema Dice is 0 (`artifacts/adamm_cpu/student_val_results.csv`). Say so if anyone asks about accuracy.

## If something goes wrong

| Problem | Do this |
|---|---|
| The job is still running at 1:40 | Keep talking over the complete study. At 2:05 move on to the Research page and come back to the job only if it has finished. |
| The job fails | Show `app_09_viewer_missing_t1gd.png`: the same build, recorded on 6 December 2026. Say it is a recording. |
| The page does not load | Run `START_DEMO.bat` again. If that takes more than 20 seconds, switch to the screenshots. |
| The 3D view is slow | Stay with the slice views. |
| Anything else | Do not debug live for more than 10 seconds. Switch to the screenshots and say so. |

## Screenshot evidence

All screenshots are unedited captures, taken by `04_Verification/app_tour/capture_app.js` against the portable build of commit `d2bd26d` with its own demo database. The deployed backend, the tunnel and Vercel were not used. Input: patient 00090 (complete; T1Gd missing). Log: `04_Verification/app_tour/screens/capture_log.txt`.

| Required view | File in `04_Verification/app_tour/screens/` | What it shows |
|---|---|---|
| Homepage | `app_01_home.png` | Landing page, Launch Workspace |
| New Analysis | `app_03_upload_complete.png` | New Analysis page, one student for all 15 combinations |
| Complete MRI upload | `app_03_upload_complete.png` | Four sequences assigned, "4 present, 0 missing" |
| Missing-modality upload | `app_08_upload_missing_t1gd.png` | T1Gd left empty, "3 present, 1 missing" |
| Validated upload | `app_04_inference_running.png` | "Backend validation accepted T1, T1Gd, T2, FLAIR", ready to run (the file name says running; the captured state is just before submission) |
| Completed inference | `app_05_viewer_complete.png` | Status completed, CPU inference 29.1 s |
| Multiplanar MRI viewer | `app_05_viewer_complete.png`, `app_05_viewer_complete_full.png` | Axial, coronal and sagittal planes with the overlay |
| 3D reconstruction | `app_06_3d_reconstruction.png` | Marching-cubes surface of the predicted oedema |
| Region measurements | `app_05_viewer_complete_full.png` | Per-class volumes and connected-region counts |
| Missing-modality result | `app_09_viewer_missing_t1gd.png` | Same patient without T1Gd, CPU inference 27.7 s |
| Research Laboratory | `app_10_research.png`, `app_10_research_full.png` | Registered evaluation: 8 patients, 15 combinations, 120 observations |
| Experiment history | `app_11_experiments.png`, `app_11_experiments_full.png` | Registered experiments, including both refinement protocols |
| System provenance | `app_12_system.png`, `app_12_system_full.png` | Approved paper, dataset, split, deployed checkpoint hash |
| Study library | `app_13_studies.png` | Saved studies with status |
| Cross-device inference | none | Not captured. The group reports a successful run from a second PC through the public chain, but no log or screenshot of it is stored, so none is presented. |

## Architecture to mention if asked

- **Public demo:** Vercel frontend → HTTPS Cloudflare tunnel → FastAPI backend on the group's PC → AdaMM student on the CPU → SQLite and files. It is reachable from outside but is not a hosted service. When the PC or the tunnel is off, the site cannot analyse anything, and no uptime is promised.
- **Defense demo:** the same backend serves the built frontend and the API from one process on the laptop, with its own database.
- **Details:** `DEFENSE_GUIDE.md`, Q23 and Q24, and Appendix F.
