# Final QA report

Group G-18 (Prj-02), OncoScope 3D. Prepared on 6 December 2026 for the defense on 8 December 2026.

Code and experiment results: commit `d2bd26d`. The deliverables in `submission_final/` are added by the
submission commit that contains this file. Its hash is in the completion message and in
`PACKAGE_CONTENTS.md` of the course submission package.

## Summary

| Item | Result |
|---|---|
| Report | `submission_final/01_Report/OncoScope3D_Research_Report.pdf`, 14 pages, two columns, CVPR author kit |
| Presentation | `submission_final/02_Presentation/OncoScope3D_Final_Defense.pptx` (PDF copy alongside), 14 slides: 13 main and 1 backup |
| Duration | 12 min 10 s: 9 min 40 s of speaking time on the main slides plus the 2 min 30 s live demo (`deck_number_audit.md`) |
| Evidence sources | Committed artifacts read by `evidence/extract_evidence.py` and `evidence/derive_values.py`, mapped claim by claim in `EVIDENCE_LEDGER.md` (90 claims) |
| Numbers checked | Report 198, deck 117, guide and demo script 280 distinct numbers, each traced to an artifact value; 0 unmatched |
| Citations | 31 entries; 30 identifier checks against Crossref, DataCite and arXiv with 0 problems; 5 cited web addresses returned HTTP 200 (`CITATION_CHECK.md`) |
| Visual checks | All 14 report pages and all 14 slides rendered and inspected one by one (`previews/`) |
| Requirements | `REQUIREMENTS_TRACEABILITY.md`: each section of the directive mapped to where it is met |

## Report

The report was compiled with Tectonic 0.17.0, the official Windows release. The download's SHA-256 matched
the digest GitHub publishes, and the group approved the download on 6 December 2026. Tectonic runs XeTeX,
BibTeX and the reruns itself.

1. **Compilation.** It succeeds. Rebuild with `tectonic main.tex` in `01_Report/`. The source also builds with pdfLaTeX: the font block applies only under XeTeX.
2. **Citations and references.** There are no undefined citations or references.
3. **Warnings.** The first build showed three problems, each fixed:
   - the body font fell back to Latin Modern, because `cvpr.sty` loads `times`, whose Type 1 fonts XeTeX lacks;
   - five spots in tables and paragraphs overran their column by 2 to 21 pt;
   - three software entries had no year.

   The final build has no overfull or underfull boxes and no font, citation or BibTeX warnings.
4. **Rendering.** All 14 pages were rendered to `previews/report/` (page images and a contact sheet).
5. **Visual inspection.** Every page was inspected. The fixes:
   - the text font is now TeX Gyre Termes, the OpenType Times clone;
   - Tables 2 and 11 were narrowed to fit;
   - a stretched blank band on page 3 was removed by letting equation groups continue in the next column;
   - the reference columns on the last page were balanced with `flushend`;
   - the indicator symbol in the LGRM paragraph was rendered as a stray glyph and is now a bold 1.
6. **Layout.** No text is clipped and nothing overlaps. All labels are legible.
7. **Mathematics.** Equations 1 to 6 render correctly.
8. **References and links.** All checked; see the summary.
9. **Numbers.** `check_report_numbers.py` matched all 198 distinct numbers. `lint_report.py` reports no problems: 31 citations, 10 figures, 11 tables, every label defined.
10. **Final build.** The final PDF was rendered again and pages 3, 4, 5 and 14 were re-inspected after the last changes.
11. **Repository link removed.** At the group's request the link was taken out of the title block and the Reproducibility paragraph. That paragraph is now set ragged-right, because `cvpr.sty` lets file paths stretch on justified lines. Pages 1 and 13 were re-inspected; the other twelve pages are pixel-identical to the previous build.

## Presentation

1. **Generation.** `02_Presentation/build_deck.js` builds the deck with PptxGenJS. The PowerPoint skill's `validate.py` passes.
2. **Rendering.** LibreOffice headless exported a PDF, which was rasterised at 1400 px.
3. **Montage.** The contact sheet (`previews/deck_contact_sheet.png`) was inspected.
4. **Individual slides.** Each slide was inspected in several rounds.
5. **Overlaps.** No unintended overlaps and nothing out of bounds in the final render.
6. **Typography.** Titles and headings meet the targets. Body text is mostly 16 to 18 pt, below the 20 to 24 pt target, to fit the 14-slide limit.
7. **Charts.** The native bar chart on slide 6 has labelled axes, values and units. The other graphics are editable shapes with their values written on them.
8. **Numbering and notes.** Slide numbers are on the layout. Every slide has speaker notes of 153 to 198 words.
9. **Opening the file.** It opens and renders in LibreOffice. It was not opened in Microsoft PowerPoint; open it once on the presenting laptop.
10. **PDF.** The PDF copy is `02_Presentation/OncoScope3D_Final_Defense.pdf`.

`check_report_numbers.py --deck` matched all 117 numbers on the slides and in the notes. Chart series are read
from the evidence JSON by the builder and are not audited separately.

## Defense guide and demo script

- **Generated tables.** `make_guide_tables.py` fills the guide's tables from the artifacts. It stops if the explanatory text no longer matches the data.
- **Number audit.** `check_report_numbers.py --docs` matched all 280 numbers in both files.
- **Demo expectations.** These were checked against cached outputs: patient 00100 without T1Gd gives 32,381 oedema voxels; patient 00090 with complete input gives 28,335.

## Discrepancies and deviations

1. **Deployment and API key.** The public Vercel bundle (frontend commit `00cff8b`) sends no API key. The backend on port 8000 was observed to require one. The group must confirm which backend the tunnel serves before showing the public site. Slide 12 and Report §9 now describe this accurately.
2. **Running backend is behind.** The backend on port 8000 runs code older than `d2bd26d`.
3. **"Refined" option.** The application's "refined" option still applies v1's configuration C*. The supported v2 arm B is not selectable; the integration gap is stated in Report §9 and Guide Q26.
4. **Cross-device inference.** No log or screenshot of the cross-device inference is stored, so it is reported only as the group's statement.
5. **Checkpoint selection overlap.** Six of the eight baseline validation patients also selected the checkpoint. This is stated with Table 5.
6. **HD95 in v2.** HD95 rose in 19 of the 52 v2 cases. HD95 is a percentile of surface distances, so deleting voxels can raise it.
7. **Outdated note.** `docs/research/adamm_traceability.md` (line 30) still describes a single joint optimiser; the code uses two optimisers.
8. **Assignment sources.** The professor's original assignment document is not in the repository, and no document names the instructor.
9. **Number-audit limits.** The audit proves every number has a matching artifact value, but a match can be coincidental. `EVIDENCE_LEDGER.md` is the authoritative mapping.
10. **Report length.** 14 pages against the suggested 8 to 10; the directive allows extra pages for figures and references.
11. **Deck size.** The group's 12 to 15 slide limit replaced the directive's 15 slides plus an appendix. The appendix topics are in the guide.
12. **Reference file name.** The directive names `report(1).pdf`; the file supplied was `report.pdf`.
13. **Screenshot file name.** `app_04_inference_running.png` shows the validated upload just before submission, not a running job (noted in `DEMO_SCRIPT.md`).
14. **Minor figure points, not changed.**
    - In Fig. 4(c) the legend touches the ED curve.
    - Figs. 1 and 4 cite some equation numbers of the AdaMM paper (Eqs. 15, 16, 20), while the report numbers its own equations 1 to 6.
15. **Repository link.** The directive lists the repository under project identity. The group asked for the link to be removed from the report, which now names commit `d2bd26d` of the project's Git repository without its address.

## Application features not integrated

- **Foreground-only refinement (v2, arm B).** Evaluated and supported, but not selectable in the application.
- **Whole-body PET/CT.** The endpoint returns 503; this part of the assignment was not implemented.
- **Necrotic-core prediction.** Never produced, because the LGRM presence gate stays closed.

## AI assistance

- **Who did what.** Claude (Anthropic, through Claude Code) produced these deliverables under the group's direction, as did the implementation work recorded in the repository. OpenAI Codex built most of the web frontend.
- **Where it is stated.** The report says so in "Use of AI assistance".
- **Purpose.** The files are for the group's review and defense, not presented as unassisted work.

## Git

- **What is committed.** The submission commit adds `submission_final/` and the training-progress logs of `artifacts/adamm_cpu/`. It stages only those paths.
- **What stays out.** No research artifact was overwritten. Model weights, datasets and the local database stay out of Git, as `.gitignore` requires.
- **Generated files.** The report and deck files are about 2 MB each, and the previews are small PNGs.

## Course submission package

The course submission package is outside the repository:
- the folder `D:\Projects\i232609_i232091\`;
- its zip, `D:\Projects\i232609_i232091.zip`.

The folder has exactly three items:
- **`1_Code_Models_Dataset/`**
  - The repository files.
  - Seven model files, each AdaMM file with a recorded SHA-256 checked against it:
    - deployed student, teacher and lesion head;
    - best and last student training checkpoints;
    - best teacher training checkpoint;
    - the earlier MONAI reference model.
  - The part of the Pretreat-MetsToBrain-Masks dataset that the reported evaluation uses: 47 patients (the first 8 validation patients and all 39 test patients), 235 NIfTI files, each checked against the SHA-256 in the dataset manifest. The other 153 patients are used by no reported evaluation and are left out.
  - A `PACKAGE_CONTENTS.md` guide.
- **`2_OncoScope3D_Research_Report.pdf`**
- **`3_OncoScope3D_Final_Defense.pptx`**

The zip passes a CRC check of every file.
