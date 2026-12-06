# Requirements traceability

Each section of the master directive for the final report and defense, mapped to where it is met.

**Status values**
- **Done**: the requirement is met.
- **Partly**: partly met, with the reason given.
- **Changed**: the group decided otherwise.
- **Not done**: not met.

**Short names used below**
- **Report**: `01_Report/OncoScope3D_Research_Report.pdf` (14 pages; source `main.tex`).
- **Deck**: `02_Presentation/OncoScope3D_Final_Defense.pptx` (14 slides).
- **Guide**: `03_Defense/DEFENSE_GUIDE.md`.
- **Demo**: `03_Defense/DEMO_SCRIPT.md`.
- **Ledger**: `04_Verification/EVIDENCE_LEDGER.md`.
- **QA**: `04_Verification/FINAL_QA_REPORT.md`.

## 1. Role and objective

| Requirement | Status | Where |
|---|---|---|
| Research report as PDF with reproducible LaTeX source | Done | Report; `01_Report/` (source, bibliography, figure and table scripts) |
| Editable defense deck with speaker notes | Done | Deck; notes on all 14 slides (153 to 198 words each) |
| Project identity: G-18, Prj-02, course, institution, repository, defense date | Changed | Report title block; Deck slide 1. The group had the repository link removed from the report |
| Student names and registration numbers | Done | Talha Zaheer 23i-2609 and Abdullah Tariq 23i-2091, as given by the group |
| Instructor name | Not done | No project document names the instructor, so it is left out rather than guessed |

## 2. Execution constraints

| Requirement | Status | Where |
|---|---|---|
| No subagents, delegation or forks | Done | One session did all the work |
| No training, fine-tuning or new experiments; weights unchanged | Done | Every number comes from committed artifacts. The checkpoint SHA-256 values equal those recorded in `artifacts/adamm_cpu/final_experiment_artifact.json` |
| No fabricated results, images or references | Done | Ledger (90 claims); number audits with 0 unmatched (report 198, deck 117, guide and demo script 280 numbers); `CITATION_CHECK.md` |
| No cherry-picking | Done | Figure cases are chosen by fixed rules (`01_Report/figures/figure_cases.json`, `PROVENANCE.md`) |
| No unnecessary backend or frontend changes | Done | No application code was changed for these deliverables |
| No paid services | Done | Tectonic, LibreOffice, Python and Node, all free |
| Preserve research artifacts | Done | No artifact was modified; new files are only under `submission_final/` |
| Do not interfere with the running backend, tunnel or Vercel | Done | Screenshots come from the portable build on port 8765 with its own database. The public site was only read (bundle check, home page) |
| Latest completed results | Done | Protocol v2 confirmatory result (`2cdfa10`) |
| AI assistance recorded | Done | Report, "Use of AI assistance"; Guide header |

## 3. Production skills

| Requirement | Status | Where |
|---|---|---|
| PDF and PowerPoint skills read and used | Done | Deck: PptxGenJS, the skill's `validate.py`, LibreOffice rendering. Report: page rendering with pypdfium2 |
| CVPR author kit as the layout base, without ID, anonymity or watermark | Done | `cvpr.sty` and `ieeenat_fullname.bst` in final mode with page numbers |
| Matplotlib, vector diagrams, native PowerPoint charts | Done | `01_Report/figures/src/`; a native bar chart on Deck slide 6; the other deck graphics are editable shapes |

## 4. Reference report

| Requirement | Status | Where |
|---|---|---|
| Read and render all seven pages; use only as a benchmark | Done | The file supplied was `report.pdf` (the directive names `report(1).pdf`). Its wording, numbers and figures were not reused |

## 5. Source hierarchy

| Requirement | Status | Where |
|---|---|---|
| Evidence inventory before writing | Done | `04_Verification/evidence/` (`extract_evidence.py`, `derive_values.py` and their JSON outputs) |
| Professor's original description | Partly | Not in the repository. The assignment items and the approval of AdaMM are taken from `CLAUDE.md` and `docs/research/00_registry.md` |
| Conflicts between documents and code reconciled | Done | The deployed frontend sends no API key, so Deck slide 12 and Report §9 were corrected. `docs/research/adamm_traceability.md` (line 30) still describes a single joint optimiser; the code uses two (`oncoscope/models/adamm/training.py`), and the Report follows the code (§7). See QA, discrepancies |
| Repository revision recorded | Done | Report, "Reproducibility" (`d2bd26d`); QA (submission commit) |

## 6. References

| Requirement | Status | Where |
|---|---|---|
| Approved paper, official code, dataset (TCIA and Scientific Data), nnU-Net, MONAI, PyTorch, NiiVue, three.js | Done | `01_Report/references.bib` (31 entries) |
| Every citation checked: DOI, authors, year, venue | Done | `CITATION_CHECK.md`: 30 identifier checks, 0 problems; 5 cited web addresses returned HTTP 200 |

## 7. Repository inspection

| Requirement | Status | Where |
|---|---|---|
| Listed files and commits inspected (77a8230 to 2cdfa10, plus later commits d2bd26d and 00cff8b) | Done | Ledger, commit table; `docs_number_audit.md` |
| Evidence ledger: claim, artifact, field, cohort, commit | Done | Ledger, generated by `make_evidence_ledger.py` |

## 8. Narrative and contributions

| Requirement | Status | Where |
|---|---|---|
| One story from problem to application | Done | Report §1 to §11; Deck slides 2 to 13 |
| The eight contributions, kept apart from the paper's | Done | Report §1, "Contributions", and Table 2; Deck slide 13; Guide Q1 to Q3 |
| Filtering and masking presented as established techniques | Done | Report §2 and Table 2; Guide Q20 |

## 9. Scientific accuracy

| Requirement | Status | Where |
|---|---|---|
| Dataset facts: 200, 137, 24 and 39 patients, 4 sequences, disjoint classes, NIfTI, 15 combinations | Done | Report §4, Tables 3 and 4, Fig. 3; Deck slide 4 |
| Training facts: CPU, 64³ patches, 11 and 16 epochs, balanced adapters, probe and defective run excluded | Done | Report §5.1 and §7; Deck slide 5 |
| Corrected implementation kept apart from new methods | Done | Report §3, "Objective": the added segmentation loss is called a deviation, not a contribution |
| Not described as an exact reproduction | Done | Abstract, §5.7, Table 7 |
| Equations and module names checked against paper and code | Done | Report §3 (Eqs. 1 to 5); Fig. 1 caption names the code files |

## 10. Baseline evaluation

| Requirement | Status | Where |
|---|---|---|
| 8 patients × 15 combinations = 120 student observations, plus 8 teacher, 128 in total | Done | Report §5.1, Table 6, Fig. 5 |
| Per-class Dice of teacher and student; 0.160 kept apart from the 0.181 selection-cohort value | Done | Table 5 |
| Why NET fails, why low loss is not accuracy, why the student trails, undefined metrics, empty ground truth, no comparison with the paper | Done | Report §5.2 to §5.7 |

## 11. Spatial refinement v1

| Requirement | Status | Where |
|---|---|---|
| Arms A, B and C, the selection rule and the frozen configuration C_core50_edema250 | Done | Report §6 and §8.1, Fig. 2 |
| Results on 13 patients (26 cases): Dice +0.0020, FP −1.95 mL, HD95 −6.7 mm, matched lesions 56 → 45 of 178; verdict not supported | Done | Report §8.1, Table 9; Deck slide 9 |
| Root cause, with a real overlay of the removed tissue | Done | Report "Why v1 failed", Fig. 7; Guide, Appendix D |
| B reported as exploratory in v1 | Done | Report, "The comparison arm" |

## 12. Spatial refinement v2

| Requirement | Status | Where |
|---|---|---|
| Protocol pushed before the run (`698efbe`); result in `2cdfa10` | Done | Report §8.2 |
| 26 untouched patients, 52 cases, A against B, same model, patient bootstrap (10,000 resamples, seed 42) | Done | Report §8.2, Table 10 |
| Dice +0.0007 [0.0004, 0.0010]; FP −0.75 mL [−1.08, −0.51]; 100 → 100 of 326 lesions; verdict supported | Done | Table 10, Fig. 9; Deck slides 10 and 11 |
| 0.07 percentage points, not 7%; small effect; most false positives inside the brain | Done | Report, "How large is the improvement?" and "Why the gain is small" |
| Keeping 100 of 100 matches does not mean finding all 326 lesions | Done | Report §8.2 |
| The deployed "refined" option still applies v1's C*; the integration gap is named | Done | Report §9, "Evidence and integration gap"; Deck slide 12; Guide Q26 |

## 13. Report structure

| Requirement | Status | Where |
|---|---|---|
| Two-column article of about 8 to 10 pages; more allowed for figures and references | Partly | 14 pages, with 10 figures, 11 tables and 31 references |
| Title | Done | The suggested title, shortened |
| The 13 required parts | Done | Abstract; §1 Introduction and Problem Definition; §2 Literature Review; §3 Baseline Methodology and System Architecture; §4 Dataset; §5 Failure Analysis; §6 Proposed Spatial Refinement; §7 Implementation Details; §8 Experimental Protocol and Comparative Results; §9 Live Application and Deployment; §10 Discussion; §11 Conclusion; References |
| v1 and v2 in separate subsections | Done | §8.1 and §8.2 |
| Early contributions list; assignment items mapped to sections | Done | §1; Table 1 |
| No generic cover page | Done | Title block in paper style |

## 14. Figures

| Requirement | Status | Where |
|---|---|---|
| 1 Architecture | Done | Fig. 1 |
| 2 Shared pipeline with arms A, B and C | Done | Fig. 2 |
| 3 Split with the v1 and v2 cohorts | Done | Fig. 3 |
| 4 Training curves, teacher and student separate | Done | Fig. 4 |
| 5 Missing-modality heatmap | Done | Fig. 5 |
| 6 Baseline failures | Done | Fig. 6 (fixed selection rules) |
| 7 v1 lost lesion | Done | Fig. 7 |
| 8 v2 before and after | Done | Fig. 8 |
| 9 Quantitative comparison with intervals and cohort labels | Done | Fig. 9 (axis starts at −0.001, no exaggeration) |
| 10 Workstation screenshots | Done | Fig. 10 (portable build of `d2bd26d`) |
| Labels, legends, captions, numbering, provenance; no generated scans | Done | `01_Report/figures/PROVENANCE.md` |

## 15. Tables

| Requirement | Status | Where |
|---|---|---|
| Dataset and split | Done | Table 4 |
| Modalities and labels | Done | Table 3 |
| Paper against our CPU implementation | Done | Table 7 |
| Teacher against student | Done | Table 5 |
| Missing-modality evaluation | Done | Table 6 |
| v1 results | Done | Table 9 |
| v2 results with confidence intervals | Done | Table 10 |
| Implementation and latency | Done | Table 8 |
| Contributions against the paper | Done | Table 2 |
| Limitations | Done | Table 11 |
| booktabs style, consistent precision, tables fit their columns | Done | Final compile has no overfull boxes |

## 16. Report typography

| Requirement | Status | Where |
|---|---|---|
| White page, serif Times-like text, two columns, equations, numbered figures, tables and citations, restrained colour, page numbers | Done | TeX Gyre Termes, the OpenType Times clone, because Tectonic compiles with XeTeX |
| Balanced final reference columns | Done | `flushend` |
| Vector figures | Done | Diagrams and charts are vector PDFs; MRI panels and screenshots are raster by nature |

## 17. Defense deck

| Requirement | Status | Where |
|---|---|---|
| 16:9 editable PPTX for 10 to 15 minutes | Done | 12:10 including the 2:30 live demo (`deck_number_audit.md`) |
| About 15 main slides plus appendix slides | Changed | The group capped the deck at 12 to 15 slides: 13 main slides and 1 backup. The appendix topics are in the Guide (Appendices A to J) and the Report |
| Suggested sequence | Done (merged) | Directive slide → deck slide: 1→1, 2 and 3→2, 4 and 6→3, 5→4, 7→5, 8→6, 9→7, 10→8, 11→9, 12→10, 13→11, 14→12, 15→13 |
| Appendix: equations and metrics | Done | Deck slide 14; Guide, Appendix A |
| Appendix: 15 combinations, lost lesions, v1 and v2 tables, system, failure cases | Changed | Guide, Appendices B to G |

## 18. Slide design

| Requirement | Status | Where |
|---|---|---|
| Ivory background, emerald and sage, charcoal text, amber failures, dark imaging panels | Done | Deck theme |
| Title 40 to 48 pt, headings 30 to 36 pt | Done | |
| Body 20 to 24 pt, chart labels at least 16 to 18 pt | Partly | Body text is mostly 16 to 18 pt to fit the slide limit |
| Varied compositions; native, editable text and charts | Done | |
| Not promotional | Done | Slide 1 states it is a research prototype, not for clinical use |

## 19. Speaker notes and defense preparation

| Requirement | Status | Where |
|---|---|---|
| Notes on every slide: what, why, what it establishes, what it does not, transition | Done | Deck notes |
| Guide answering the 26 listed questions, with file references | Done | Guide Q1 to Q26, plus further questions and an appendix |

## 20. Application evidence

| Requirement | Status | Where |
|---|---|---|
| Screenshots of the 12 listed views | Partly | 11 of 12, in `04_Verification/app_tour/screens/` (Demo, screenshot table). Cross-device inference has no stored evidence and is not presented |
| No fabricated views | Done | Unedited captures by `capture_app.js` |
| Verified architecture, not presented as a hosted service, no promise of uptime | Done | Report §9; Deck slide 12; Demo |
| De-identified data only | Done | TCIA dataset; the portable demo uses its own database |

## 21. Limitations

| Requirement | Status | Where |
|---|---|---|
| All 15 limitations acknowledged | Done | Report Table 11 and §10; Deck slide 13; Guide, Appendix H |

## 22. Quality assurance

| Requirement | Status | Where |
|---|---|---|
| Report steps 1 to 10 | Done | QA, report section |
| Deck steps 1 to 8 and 10 | Done | QA, deck section |
| Deck step 9: opens in PowerPoint or a compatible application | Partly | Opens and renders in LibreOffice and passes the skill's validator; not opened in Microsoft PowerPoint |

## 23. Output structure

| Requirement | Status | Where |
|---|---|---|
| `01_Report/`: PDF, LaTeX, bibliography, figures | Done | |
| `02_Presentation/`: PPTX, PDF, generation source | Done | |
| `03_Defense/`: guide and demo script | Done | |
| `04_Verification/`: ledger, traceability, QA report, report and slide previews | Done | `previews/report/` (14 pages) and `previews/slides/` (14 slides) |
| No datasets, checkpoints or private data among these files | Done | |

## 24. Git and integrity

| Requirement | Status | Where |
|---|---|---|
| Status inspected; only these files staged; no artifact overwritten | Done | QA, Git section |
| Committed and pushed to `main` | Done | QA, Git section |
| Large binaries kept out of Git where the repository's policy says so | Done | `.gitignore` excludes weights and data; the PDF and PPTX deliverables are about 2 MB each |
| Exact source commit recorded | Done | `d2bd26d` for code and results; the submission commit in QA |

## 25. Completion report

| Requirement | Status | Where |
|---|---|---|
| Paths, page and slide counts, duration, sources, claims, visual checks, discrepancies, missing integration, commits | Done | QA, summary; also reported to the group in the session |
