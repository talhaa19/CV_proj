"use strict";
/**
 * OncoScope 3D final defense deck: 13 main slides and 1 backup slide (16:9, editable).
 *
 *   set NODE_PATH=C:\Users\Administrator\node_modules      (where pptxgenjs is installed)
 *   node submission_final\02_Presentation\build_deck.js
 *
 * Images: report figure panels (01_Report/figures/slide_panels), app screenshots
 * (04_Verification/app_tour/screens) and assets/ (assets/src/make_deck_assets.py).
 * Chart and table values are read from the evidence JSON files below, not typed.
 * The theme colours are written with the pptx skill's apply_theme.js; set
 * PPTX_SKILL_DIR if the skill is installed somewhere else.
 */
const fs = require("fs");
const path = require("path");

function load(name, fallback) {
  try {
    return require(name);
  } catch (e) {
    return require(fallback);
  }
}
const PptxGenJS = load("pptxgenjs", "C:/Users/Administrator/node_modules/pptxgenjs");
const SKILL_DIR = process.env.PPTX_SKILL_DIR ||
  "C:/Users/Administrator/AppData/Roaming/Claude/local-agent-mode-sessions/skills-plugin/" +
  "a849f714-324f-4579-9d17-95e8a0d79d92/cb260e6a-204c-404b-9af6-895963a54be0/skills/pptx";
const { applyTheme } = require(path.join(SKILL_DIR, "scripts", "apply_theme.js"));

// ------------------------------------------------------------------ inputs
const HERE = __dirname;
const ROOT = path.resolve(HERE, "..", "..");
const OUT = path.join(HERE, "OncoScope3D_Final_Defense.pptx");
const rel = (p) => path.join(ROOT, ...p.split("/"));
const readJSON = (p) => JSON.parse(fs.readFileSync(rel(p), "utf8"));
const EV = readJSON("submission_final/04_Verification/evidence/evidence_values.json");
const DV = readJSON("submission_final/04_Verification/evidence/derived_values.json");
const MAN = readJSON("submission_final/02_Presentation/assets/manifest.json");
const V2S = readJSON("artifacts/spatial_refinement/confirmatory_v2/summary.json");
const LOST = readJSON("artifacts/spatial_refinement/lost_lesions.json");
const FIGCASES = readJSON("submission_final/01_Report/figures/figure_cases.json");
const panel = (n) => rel(`submission_final/01_Report/figures/slide_panels/${n}.png`);
const screen = (n) => rel(`submission_final/04_Verification/app_tour/screens/${n}.png`);
const asset = (n) => rel(`submission_final/02_Presentation/assets/${n}.png`);

// ------------------------------------------------------------------ theme
const THEME = {
  name: "OncoScope Defense",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "2B2F33", lt1: "FFFFFF", dk2: "123B34", lt2: "FAF8F2",
    accent1: "0F7B5F", accent2: "8DB59A", accent3: "5E6B78", accent4: "D08A16",
    accent5: "56B4E9", accent6: "B48CF0", hlink: "0F7B5F", folHlink: "5E6B78",
  },
};
// Fixed colours: MRI overlay legends must match the rendered PNGs; tints and
// darker text variants keep text contrast at or above 4.5:1 on the ivory background.
const X = {
  char: "2B2F33", deep: "123B34", ivory: "FAF8F2", emerald: "0F7B5F", sage: "8DB59A", slate: "5E6B78",
  amber: "D08A16", amberText: "8F5600", amberBig: "B06D00", grey: "6B737B", line: "D5DBD6",
  tintSage: "EAF1EC", tintAmber: "FBF1E1", tintSlate: "ECEFF2", slateLight: "A9B4BF", black: "000000",
  onDark: "D9E1DC", net: "B48CF0", ed: "56B4E9", et: "F0E442", tp: "009E73", fp: "E69F00", fn: "CC79A7",
  white: "FFFFFF", grid: "E2E6E2",
};

const pres = new PptxGenJS();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "OncoScope 3D: final project defense";
pres.subject = "Missing-modality brain metastasis segmentation, FAST-NUCES Computer Vision, Group G-18";
pres.author = "Talha Zaheer and Abdullah Tariq";
pres.company = "FAST-NUCES Islamabad";
const S = pres.SchemeColor;
const C = {
  text: S.text1, title: S.text2, bg: S.background2,
  emerald: S.accent1, sage: S.accent2, slate: S.accent3, amber: S.accent4,
};
const MX = 0.6; // side margin
const CW = 13.333 - 2 * MX;

// ------------------------------------------------------------------ layouts
const titlePh = () => ({
  placeholder: {
    options: { name: "title", type: "title", x: MX, y: 0.42, w: CW, h: 0.8, fontSize: 32, color: C.title,
      align: "left", valign: "middle", margin: 0 },
    text: "",
  },
});
const footer = (t) => ({
  text: { text: t, options: { x: MX, y: 7.02, w: 9, h: 0.3, fontSize: 12, color: X.grey, margin: 0, valign: "middle" } },
});
const slideNo = () => ({ x: 12.03, y: 7.02, w: 0.7, h: 0.3, fontSize: 12, color: X.grey, align: "right" });

pres.defineSlideMaster({
  title: "TITLE",
  background: { color: C.bg },
  objects: [
    { rect: { x: 8.1, y: 0, w: 5.233, h: 7.5, fill: { color: X.black } } },
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 1.85, w: 7.1, h: 1.0, fontSize: 48,
      color: C.title, align: "left", valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: MX, y: 3.0, w: 7.1, h: 1.4, fontSize: 22,
      color: C.text, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.bg },
  objects: [titlePh(), footer("OncoScope 3D  \u00B7  Group G-18  \u00B7  FAST-NUCES Computer Vision")],
  slideNumber: slideNo(),
});
pres.defineSlideMaster({
  title: "BACKUP",
  background: { color: C.bg },
  objects: [titlePh(), footer("Backup slide  \u00B7  OncoScope 3D  \u00B7  Group G-18")],
  slideNumber: slideNo(),
});

// ------------------------------------------------------------------ helpers
const sections = new Set();
function newSlide(master, section, title) {
  if (!sections.has(section)) {
    pres.addSection({ title: section });
    sections.add(section);
  }
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  if (title) s.addText(title, { placeholder: "title" });
  return s;
}
function T(s, text, o) {
  s.addText(text, Object.assign({ isTextBox: true, margin: 0, valign: "top", fontSize: 20, color: C.text }, o));
}
function rect(s, o) {
  const opts = { x: o.x, y: o.y, w: o.w, h: o.h };
  if (o.fill) opts.fill = { color: o.fill, transparency: o.tr || 0 };
  opts.line = o.line ? { color: o.line, width: o.lw || 1, dashType: o.dash || "solid" } : { type: "none" };
  if (o.r) opts.rectRadius = o.r;
  if (o.name) opts.objectName = o.name;
  s.addShape(o.r ? pres.shapes.ROUNDED_RECTANGLE : pres.shapes.RECTANGLE, opts);
}
function oval(s, o) {
  const opts = { x: o.x, y: o.y, w: o.w, h: o.h, fill: { color: o.fill } };
  opts.line = o.line ? { color: o.line, width: o.lw || 1 } : { type: "none" };
  s.addShape(pres.shapes.OVAL, opts);
}
// Straight connector; drawn left-to-right or top-to-bottom only.
function line(s, x1, y1, x2, y2, o = {}) {
  const ln = { color: o.color || X.grey, width: o.w || 1.25, dashType: o.dash || "solid" };
  if (o.end) ln.endArrowType = o.end;
  s.addShape(pres.shapes.LINE, { x: x1, y: y1, w: Math.max(x2 - x1, 0), h: Math.max(y2 - y1, 0), line: ln });
}
function img(s, file, x, y, w, h, alt) {
  if (!fs.existsSync(file)) throw new Error(`missing image ${file}`);
  s.addImage({ path: file, x, y, w, h, altText: alt });
}
// Legend chips: coloured square plus label.
function chips(s, x, y, items, o = {}) {
  const w = o.w || 1.5;
  items.forEach(([color, label], i) => {
    const cx = x + i * (w + (o.gap || 0));
    rect(s, { x: cx, y: y + 0.08, w: 0.2, h: 0.2, fill: color, line: o.outline === false ? null : X.slate, lw: 0.5 });
    T(s, label, { x: cx + 0.28, y, w: w - 0.28, h: 0.36, fontSize: o.fs || 16, color: o.color || C.text, valign: "middle" });
  });
}
function pill(s, x, y, w, h, text, kind, fs = 16) {
  const style = {
    ok: { fill: X.emerald, line: null, color: X.white },
    partial: { fill: X.sage, line: null, color: X.char },
    warn: { fill: X.tintAmber, line: X.amber, color: X.amberText },
    neutral: { fill: X.white, line: X.slate, color: X.slate },
  }[kind];
  rect(s, { x, y, w, h, fill: style.fill, line: style.line, lw: 1.25, r: h / 2 });
  T(s, text, { x, y, w, h, fontSize: fs, bold: true, color: style.color, align: "center", valign: "middle" });
}
function card(s, x, y, w, h, fill = X.white) {
  rect(s, { x, y, w, h, fill, line: X.line, lw: 0.75, r: 0.08 });
}
// Diagram box with centred label.
function node(s, x, y, w, h, text, o = {}) {
  rect(s, { x, y, w, h, fill: o.fill || X.white, line: o.line || X.slate, lw: o.lw || 1, r: 0.06, dash: o.dash });
  T(s, text, { x: x + 0.06, y, w: w - 0.12, h, fontSize: o.fs || 16, bold: !!o.bold, color: o.color || C.text,
    align: "center", valign: "middle" });
}
// TIME is estimated from the SAY text at a steady speaking pace, so the two cannot drift apart.
const WPM = 140;
function notes(s, n) {
  const words = n.say.split(/\s+/).filter(Boolean).length;
  const secs = Math.round((words / WPM) * 12) * 5; // nearest 5 s
  const time = n.backup ? `Backup only, not presented: ${n.backup}`
    : `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")} (${words} words at ${WPM} words per minute)` +
      (n.demo ? `, then ${n.demo}` : "");
  s.addNotes([
    `TIME: ${time}`,
    `SAY: ${n.say}`,
    `WHAT THIS ESTABLISHES: ${n.est}`,
    `WHAT IT DOES NOT ESTABLISH: ${n.not}`,
    `WHY THIS DESIGN: ${n.design}`,
    `TRANSITION: ${n.next}`,
  ].join("\n\n"));
}
const fmt = (v, nd) => (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(nd);
const sgn = (v, nd) => (v >= 0 ? "+" : "\u2212") + Math.abs(v).toFixed(nd);
const sub = (base, s) => [{ text: base }, { text: s, options: { subscript: true } }];
const shortId = (p) => p.replace(/^BraTS-MET-/, "").replace(/-000$/, "");
const floor2 = (v) => Math.floor(v * 100) / 100;
const ceil2 = (v) => Math.ceil(v * 100) / 100;
const utc = (iso) => new Date(iso).toISOString().slice(11, 19);
// A sentence on a slide that summarises data is checked against that data at build time.
function check(ok, claim) {
  if (!ok) throw new Error(`slide claim no longer matches the artifacts: ${claim}`);
}
// Image cases: the same patients and slices as the report figures (figure_cases.json).
const SEQ = MAN.checks.sequence_panels;
const FIG6_FP = FIGCASES.fig6.find((c) => c.reason === "largest WT false-positive volume");
const FIG6_NET = FIGCASES.fig6.find((c) => c.reason === "largest NET volume");
const FIG7 = FIGCASES.fig7;
check(SEQ.patient === FIG6_NET.patient && SEQ.axial === FIG6_NET.axial, "sequence panels show the Figure 6 NET case");
check(MAN.checks.fig6_case1_slice.patient === FIG6_FP.patient && MAN.checks.fig6_case1_slice.axial === FIG6_FP.axial,
  "slide 7 shows the Figure 6 false-positive case");
// Figure 8, bottom row: the v2 figure-rule patient at the slice with the largest ground-truth area
// (make_figures.py fig8_v2_before_after, z_gt; the report caption gives slice 34).
const FIG8 = { patient: FIGCASES.fig8.patient, axial: 34 };
// Commit times from `git show -s --format=%cI <hash>`; the slides show them in UTC.
const COMMITS = { prereg: ["698efbe", "2026-12-06T14:49:31+05:00"], result: ["2cdfa10", "2026-12-06T15:38:15+05:00"] };
check(V2S.preregistration.protocol_commit.startsWith(COMMITS.prereg[0]) &&
  V2S.preregistration.protocol_committed_at === COMMITS.prereg[1], "v2 pre-registration commit and time");

// ================================================================== 1. Title
{
  const s = newSlide("TITLE", "Opening");
  T(s, "COMPUTER VISION  \u00B7  FINAL PROJECT DEFENSE", { x: MX, y: 1.35, w: 7.1, h: 0.35, fontSize: 14, bold: true,
    color: C.emerald, charSpacing: 2 });
  s.addText("OncoScope 3D", { placeholder: "title" });
  s.addText("CPU-constrained AdaMM reproduction and anatomical false-positive reduction for missing-modality " +
    "brain metastasis segmentation", { placeholder: "body", bullet: false });
  T(s, [
    { text: "Talha Zaheer", options: { bold: true } }, { text: "   23i-2609", options: { breakLine: true } },
    { text: "Abdullah Tariq", options: { bold: true } }, { text: "   23i-2091" },
  ], { x: MX, y: 4.6, w: 7.1, h: 0.8, fontSize: 20 });
  T(s, [
    { text: "FAST-NUCES Islamabad  \u00B7  Computer Vision, Fall 2026", options: { breakLine: true } },
    { text: "Group G-18  \u00B7  Project Prj-02  \u00B7  Defense, 8 December 2026" },
  ], { x: MX, y: 5.5, w: 7.1, h: 0.75, fontSize: 16, color: X.grey });
  T(s, "Research prototype for coursework; not for clinical use.", { x: MX, y: 6.5, w: 7.1, h: 0.32, fontSize: 14,
    italic: true, color: X.grey });
  const ih = 4.9;
  const iw = ih * MAN.images.seq_FLAIR.px[0] / MAN.images.seq_FLAIR.px[1];
  img(s, asset("seq_FLAIR"), 8.1 + (5.233 - iw) / 2, 0.75, iw, ih,
    `Axial FLAIR slice of validation patient ${shortId(SEQ.patient)}`);
  T(s, `FLAIR MRI, validation patient ${shortId(SEQ.patient)}, axial slice ${SEQ.axial}`, { x: 8.35, y: 5.9, w: 4.73,
    h: 0.35, fontSize: 14, color: X.onDark, align: "center" });
  notes(s, {
    say: "Good morning. We are Talha Zaheer and Abdullah Tariq, group G-18. Our project is OncoScope 3D: " +
      "segmenting brain metastases on MRI when some of the four standard sequences are missing. We re-implemented " +
      "a 2026 method called AdaMM on an ordinary desktop CPU, measured where it fails, and tested one training-free " +
      "fix under protocols we fixed before seeing results. We will also show the working application. Every number " +
      "we present comes from logged experiments in our repository, and where the results are weak we say so.",
    est: "Who we are, the scope, and the tone: an honest research prototype.",
    not: "Any clinical use, or a reproduction of the paper's accuracy.",
    design: "The dark imaging panel shows a real scan; the same patient returns on the next slides.",
    next: "First, why missing sequences are a problem.",
  });
}

// ================================================================== 2. Problem and objective
{
  const s = newSlide("CONTENT", "Opening", "In clinical practice, an MRI sequence can be missing");
  const th = 2.1;
  const tw = th * MAN.images.seq_T1.px[0] / MAN.images.seq_T1.px[1];
  const gap = 0.15;
  rect(s, { x: MX, y: 1.45, w: 4 * tw + 3 * gap + 0.3, h: 2.95, fill: X.black, name: "Four MRI sequences" });
  const seqs = [["T1", "anatomy"], ["T1Gd", "enhancing tumour"], ["T2", "fluid, oedema"], ["FLAIR", "oedema"]];
  seqs.forEach(([n, d], i) => {
    const x = MX + 0.15 + i * (tw + gap);
    img(s, asset(`seq_${n}`), x, 1.6, tw, th, `${n}, axial slice ${SEQ.axial} of patient ${shortId(SEQ.patient)}`);
    T(s, [{ text: n, options: { bold: true, breakLine: true, color: X.white, fontSize: 16 } },
      { text: d, options: { color: X.onDark, fontSize: 14 } }], { x, y: 3.76, w: tw, h: 0.6, align: "center" });
  });
  const vx = MX + 0.15 + tw + gap;
  rect(s, { x: vx, y: 1.6, w: tw, h: th, fill: X.black, tr: 25, line: X.amber, lw: 2, dash: "dash",
    name: "T1Gd shown as missing" });
  T(s, [{ text: "If missing:", options: { breakLine: true } }, { text: "input is all zeros" }],
    { x: vx + 0.05, y: 2.25, w: tw - 0.1, h: 0.8, fontSize: 16, bold: true, color: X.white, align: "center",
      valign: "middle" });

  T(s, "15", { x: 8.3, y: 1.3, w: 4.43, h: 1.0, fontSize: 60, fontFace: "Cambria", color: C.emerald, valign: "bottom" });
  T(s, [{ text: "input combinations of four sequences (2" }, { text: "4", options: { superscript: true } },
    { text: "\u00a0\u2212\u00a01), all handled by one network" }], { x: 8.3, y: 2.38, w: 4.43, h: 0.64, fontSize: 18 });
  T(s, "Every voxel is labelled as:", { x: 8.3, y: 3.12, w: 4.43, h: 0.32, fontSize: 16, color: X.grey });
  [[X.net, "NET  necrotic core"], [X.ed, "ED  oedema"], [X.et, "ET  enhancing tumour"]].forEach((chip, i) =>
    chips(s, 8.3, 3.46 + i * 0.34, [chip], { w: 4.0 }));

  T(s, "Our objective", { x: MX, y: 4.65, w: 4, h: 0.4, fontSize: 18, bold: true, color: C.title });
  const steps = [["Reproduce", "AdaMM from its equations, on a CPU"], ["Measure", "all 15 input combinations"],
    ["Diagnose", "the dominant errors and their cause"], ["Fix", "one failure, under pre-registered tests"],
    ["Deliver", "a web workstation with 3D review"]];
  const colW = 2.226;
  const cg = 0.25;
  steps.forEach(([t, d], i) => {
    const x = MX + i * (colW + cg);
    if (i < steps.length - 1) line(s, x + 0.6, 5.4, x + colW + cg - 0.1, 5.4, { color: X.sage, w: 2 });
    oval(s, { x, y: 5.15, w: 0.5, h: 0.5, fill: X.emerald });
    T(s, String(i + 1), { x, y: 5.15, w: 0.5, h: 0.5, fontSize: 18, bold: true, color: X.white, align: "center",
      valign: "middle" });
    T(s, t, { x, y: 5.75, w: colW, h: 0.38, fontSize: 18, bold: true, color: C.title });
    T(s, d, { x, y: 6.12, w: colW, h: 0.68, fontSize: 16 });
  });
  notes(s, {
    say: "Brain tumour MRI normally has four sequences, each showing different tissue: T1 gives anatomy, " +
      "contrast-enhanced T1Gd the enhancing tumour, T2 and FLAIR the oedema. In practice a sequence can be " +
      "missing: a scan is aborted or ruined by motion, protocols differ, or contrast is not given. A network " +
      "trained on four inputs then receives zeros. Four sequences give fifteen possible combinations, too many to " +
      "train a model for each. The task is to label every voxel as necrotic core, oedema or enhancing tumour. Our " +
      "plan had five steps: reproduce AdaMM, measure all fifteen combinations, diagnose the errors, fix one under " +
      "pre-registered tests, and deliver a working workstation.",
    est: "The problem, the three labels, and the plan of the talk.",
    not: "How often sequences are missing in clinics: we have no data on that.",
    design: "Real slices of one patient; the veiled tile is what the network receives when T1Gd is absent. " +
      "The numbered steps double as the agenda.",
    next: "The method we started from is AdaMM.",
  });
}

// ================================================================== 3. AdaMM
{
  const s = newSlide("CONTENT", "Method and data", "AdaMM: a full-input teacher distils into one adaptable student");
  T(s, [{ text: "Zhu et al., " }, { text: "Medical Image Analysis", options: { italic: true } },
    { text: ", 2026  \u00B7  approved reference paper" }], { x: MX, y: 1.4, w: 8.5, h: 0.35, fontSize: 16,
    color: X.grey, valign: "middle" });
  line(s, 9.3, 1.575, 9.75, 1.575, { color: X.char, w: 1.5 });
  T(s, "inference", { x: 9.82, y: 1.4, w: 0.95, h: 0.35, fontSize: 14, color: X.grey, valign: "middle" });
  line(s, 10.85, 1.575, 11.3, 1.575, { color: X.char, w: 1.5, dash: "dash" });
  T(s, "training only", { x: 11.37, y: 1.4, w: 1.36, h: 0.35, fontSize: 14, color: X.grey, valign: "middle" });

  const col = (i) => MX + i * 1.77;
  const bw = 1.5;
  const bh = 0.8;
  const tY = 2.25;
  const sY = 3.9;
  T(s, "TEACHER  \u00B7  all four sequences", { x: MX, y: 1.9, w: 4, h: 0.3, fontSize: 14, bold: true,
    color: C.slate, charSpacing: 1 });
  T(s, "STUDENT  \u00B7  any of the 15 combinations", { x: MX, y: 3.55, w: 5.5, h: 0.3, fontSize: 14, bold: true,
    color: C.slate, charSpacing: 1 });
  const teacher = [[0, "All four sequences"], [1, "Encoder"], [2, sub("Bottleneck G", "t")], [4, "Decoder"],
    [6, "Segmentation"]];
  teacher.forEach(([i, t]) => node(s, col(i), tY, bw, bh, t, { fill: X.tintSlate }));
  [[0, 1], [1, 2], [2, 4], [4, 6]].forEach(([a, b]) =>
    line(s, col(a) + bw, tY + bh / 2, col(b), tY + bh / 2, { color: X.char, w: 1.25, end: "triangle" }));
  const student = [[0, "Available sequences", {}], [1, "Shared encoder", {}],
    [2, [{ text: "Adapter c", options: { breakLine: true } }, { text: "(1 of 15)" }], { fill: X.tintSage }],
    [3, "GARM", { fill: X.tintSage, bold: true }],
    [4, "Decoder", {}], [5, "LGRM gate", { fill: X.tintSage, bold: true }], [6, "Segmentation", {}]];
  student.forEach(([i, t, o]) => node(s, col(i), sY, bw, bh, t, o));
  for (let i = 0; i < 6; i++) {
    line(s, col(i) + bw, sY + bh / 2, col(i + 1), sY + bh / 2, { color: X.char, w: 1.25, end: "triangle" });
  }
  // Training-only connectors between the lanes
  const bx = col(2) + bw / 2;
  line(s, bx, tY + bh, bx, sY, { color: X.slate, w: 1.5, dash: "dash" });
  pill(s, bx - 0.5, 3.24, 1.0, 0.36, "BBDM", "neutral", 14);
  const mx = col(6) + bw / 2;
  line(s, mx, tY + bh, mx, sY, { color: X.slate, w: 1.5, dash: "dash" });
  rect(s, { x: mx - 0.5, y: 3.24, w: 1.0, h: 0.36, fill: X.white, line: X.slate, lw: 1.25, r: 0.18 });
  T(s, sub("L", "mse"), { x: mx - 0.5, y: 3.24, w: 1.0, h: 0.36, fontSize: 14, bold: true, color: C.slate,
    align: "center", valign: "middle" });
  // Annotations under the student lane
  T(s, "missing ones set to 0", { x: col(0), y: 4.78, w: bw, h: 0.5, fontSize: 14, color: X.grey, align: "center" });
  T(s, "picked by the input combination", { x: col(2), y: 4.78, w: bw, h: 0.5, fontSize: 14, color: X.grey,
    align: "center" });
  T(s, "class off if presence \u2264 0.5", { x: col(5), y: 4.78, w: bw, h: 0.5, fontSize: 14, color: X.grey,
    align: "center" });
  rect(s, { x: col(6), y: 4.8, w: bw, h: 0.38, fill: X.emerald, r: 0.19 });
  T(s, [{ text: "+ L" }, { text: "seg", options: { subscript: true } }, { text: " (ours)" }], { x: col(6), y: 4.8,
    w: bw, h: 0.38, fontSize: 14, bold: true, color: X.white, align: "center", valign: "middle" });

  const mods = [["GARM", "Graph reasoning over 32 nodes fuses the shared and the combination-specific features."],
    ["BBDM", "Training only: matches the student\u2019s bottleneck statistics to the teacher\u2019s, plus an adversarial term."],
    ["LGRM", "Predicts which tumour classes are present and switches the others off."]];
  mods.forEach(([k, d], i) => {
    const x = MX + i * 4.11;
    card(s, x, 5.42, 3.91, 1.38, X.tintSage);
    T(s, k, { x: x + 0.2, y: 5.5, w: 3.5, h: 0.4, fontSize: 20, bold: true, fontFace: "Cambria", color: C.title });
    T(s, d, { x: x + 0.2, y: 5.9, w: 3.55, h: 0.85, fontSize: 16 });
  });
  notes(s, {
    say: "Our reference paper is AdaMM, published this year in Medical Image Analysis. The teacher, on top, always " +
      "sees all four sequences. The student, below, gets whatever is available, with missing sequences set to " +
      "zero, and the input combination selects one of fifteen small adapters. GARM fuses shared and " +
      "combination-specific features by graph reasoning. BBDM, used only in training, matches the student's " +
      "bottleneck statistics to the teacher's. LGRM predicts which tumour classes are present and switches off the " +
      "rest. The student also imitates the teacher's output. Our one addition, in green, is a direct segmentation " +
      "loss against the ground truth. At inference only the student runs.",
    est: "The data flow, what belongs to the paper, and what runs at inference.",
    not: "Every GARM operation; the equations are on the backup slide and in Section 3 of the report.",
    design: "Two lanes aligned by stage; dashed means training only; green marks our only change to the method.",
    next: "Here is the data we trained on.",
  });
}

// ================================================================== 4. Data
{
  const s = newSlide("CONTENT", "Method and data", "Data: 200 patients, four sequences, three tumour classes");
  rect(s, { x: MX, y: 1.45, w: 3.7, h: 5.3, fill: X.black, name: "Expert labels" });
  const iw = 2.8;
  const ih = iw * 736 / 576;
  img(s, panel("fig6_case2_gt"), MX + (3.7 - iw) / 2, 1.6, iw, ih,
    `FLAIR slice of patient ${shortId(FIG6_NET.patient)} with expert labels`);
  T(s, `Validation patient ${shortId(FIG6_NET.patient)}, expert labels`, { x: MX + 0.2, y: 5.22, w: 3.3, h: 0.3,
    fontSize: 14, color: X.onDark, align: "center" });
  const labs = [[X.net, "1   NET  necrotic core"], [X.ed, "2   ED  oedema"], [X.et, "3   ET  enhancing tumour"]];
  labs.forEach(([c, t], i) => chips(s, MX + 0.3, 5.62 + i * 0.36, [[c, t]], { w: 3.2, color: X.white, outline: false }));

  const [nChecks, nFailed] = EV.dataset.checks; // [n_checks_run, n_checks_failed]
  check(nFailed === 0, "no dataset check failed");
  const stats = [[String(EV.dataset.n_patients), "patients with brain metastases (Pretreat-MetsToBrain-Masks)"],
    [nChecks.toLocaleString("en-US"), "automated data checks, none failed"],
    ["1 mm\u00B3", "voxels after resampling, four sequences each"]];
  stats.forEach(([b, t], i) => {
    const x = 4.7 + i * 2.77;
    T(s, b, { x, y: 1.4, w: 2.5, h: 0.75, fontSize: 40, fontFace: "Cambria", color: C.emerald, valign: "bottom" });
    T(s, t, { x, y: 2.2, w: 2.5, h: 0.8, fontSize: 16 });
  });
  T(s, "Patient-level split, stratified by tumour volume", { x: 4.7, y: 3.15, w: 8, h: 0.4, fontSize: 18,
    bold: true, color: C.title });
  const sp = EV.dataset.split_counts; // [train, val, test]
  const unit = 8.03 / EV.dataset.n_patients;
  const v1n = EV.dataset.v1_test_patients.length;
  const v2n = EV.dataset.v2_test_patients.length;
  const segs = [[`Train  ${sp[0]}`, sp[0], X.sage, X.char], [`Val  ${sp[1]}`, sp[1], X.slateLight, X.char],
    [String(v1n), v1n, X.slate, X.white], [String(v2n), v2n, X.emerald, X.white]];
  let sx = 4.7;
  segs.forEach(([t, n, fill, color]) => {
    rect(s, { x: sx, y: 3.62, w: n * unit, h: 0.55, fill, line: X.ivory, lw: 1.5 });
    T(s, t, { x: sx, y: 3.62, w: n * unit, h: 0.55, fontSize: 16, bold: true, color, align: "center", valign: "middle" });
    sx += n * unit;
  });
  check(v1n + v2n === sp[2], "the v1 and v2 test patients make up the test split");
  T(s, `Test ${sp[2]}: ${v1n} patients for refinement protocol v1, ${v2n} for v2, nothing else`,
    { x: 4.7, y: 4.27, w: 8.03, h: 0.4, fontSize: 16, color: X.grey });
  T(s, "Preprocessing", { x: 4.7, y: 4.85, w: 4, h: 0.4, fontSize: 18, bold: true, color: C.title });
  const pp = ["Reorient to RAS", "Resample to 1 mm","z-score per sequence", "64\u00B3 patches, half on tumour",
    "Missing sequence \u2192 zeros"];
  pp.forEach((t, i) => {
    const x = 4.7 + i * 1.655;
    node(s, x, 5.3, 1.41, 1.1, t, { fill: X.white, line: X.line });
    if (i < pp.length - 1) line(s, x + 1.43, 5.85, x + 1.635, 5.85, { color: X.grey, w: 1.25, end: "triangle" });
  });
  notes(s, {
    say: "We use Pretreat-MetsToBrain-Masks: 200 patients with brain metastases, each with all four sequences and " +
      "an expert segmentation into necrotic core, oedema and enhancing tumour. Our validation script ran 2,002 " +
      "automated checks without a failure. There is no official split, so we built a patient-level split " +
      "stratified by tumour volume: 137 training, 24 validation and 39 test patients. The test patients were used " +
      "only by the refinement protocols: 13 in the first, the other 26 in the second, so the final result comes " +
      "from patients nothing else had touched. Volumes are resampled to 1 millimetre voxels and normalised per " +
      "sequence, and training uses 64-cubed patches.",
    est: "Data provenance and a clean split.",
    not: "Generalisation to other hospitals or scanners; there is one dataset and no external test.",
    design: "The split bar is drawn to scale from the split file; the label colours match every MRI overlay.",
    next: "How we trained AdaMM on a desktop computer.",
  });
}

// ================================================================== 5. Implementation
{
  const s = newSlide("CONTENT", "Method and data", "Our implementation: AdaMM rebuilt for a 4-core desktop CPU");
  const probe = DV.paper_size_probe;
  const bench64 = EV.compute.patch_benchmark.find((b) => b.patch_size === 64);
  const statRow = (y, fill, big, bigColor, l1, l2, l2Color) => {
    card(s, MX, y, 6.2, 1.22, fill);
    T(s, big, { x: MX + 0.2, y, w: 1.85, h: 1.22, fontSize: 40, fontFace: "Cambria", color: bigColor, valign: "middle" });
    T(s, l1, { x: 2.75, y: y + 0.12, w: 3.9, h: 0.6, fontSize: 16 });
    T(s, l2, { x: 2.75, y: y + 0.74, w: 3.9, h: 0.38, fontSize: 18, bold: true, color: l2Color });
  };
  statRow(1.45, X.tintAmber, `${probe.step_s.toFixed(0)} s`, X.amberBig,
    "one training step at the paper\u2019s 160\u00A0\u00D7\u00A0192\u00A0\u00D7\u00A0168 input (probe)",
    `\u2248 ${probe.days_for_1000_epochs.toFixed(0)} days for 1,000 epochs`, X.amberText);
  statRow(2.82, X.tintSage, `${bench64.mean_step_seconds.toFixed(1)} s`, C.emerald,
    "mean training step with 64\u00B3 patches (benchmark on real data)", "so we trained on 64\u00B3 patches", C.emerald);
  const tr = EV.training;
  const hrs = DV.training_hours;
  const facts = [["Teacher", `${tr.teacher.epochs} epochs, ${hrs.teacher.toFixed(1)} h, BCE + Dice`],
    ["Student", `${tr.student.epochs} epochs, ${hrs.student.toFixed(1)} h, seed ${tr.summary_corrected.seed}`],
    ["Adapters", `each combination: ${tr.adapter_usage.min}\u2013${tr.adapter_usage.max} of ` +
      `${tr.adapter_usage.total.toLocaleString("en-US")} updates`],
    ["Hardware", "Intel Core i5-3470, 4 cores, 16 GB RAM, no GPU"]];
  facts.forEach(([k, v], i) => {
    const y = 4.3 + i * 0.6;
    T(s, k, { x: MX, y, w: 1.35, h: 0.62, fontSize: 18, bold: true, color: C.title });
    T(s, v, { x: 1.95, y, w: 4.85, h: 0.62, fontSize: 18 });
  });
  card(s, 7.2, 1.45, 5.53, 5.3);
  T(s, "Decisions and corrections", { x: 7.45, y: 1.6, w: 5.0, h: 0.45, fontSize: 20, bold: true, color: C.title });
  const P = DV.parameters;
  const items = [
    "Written from the paper\u2019s equations; the official code has no licence.",
    "Added a segmentation loss (BCE + Dice) on the student output: the published losses give the deployed " +
      "logits no ground-truth gradient.",
    "The discriminator gets its own optimiser and sees detached features.",
    `Student: ${P.student_total_M.toFixed(1)} M parameters, ${P.adapter_bank_M.toFixed(1)} M of them in the 15 ` +
      `adapters; ${P.active_per_forward_M.toFixed(2)} M active per input (paper: 7.10 M).`,
  ];
  T(s, items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { x: 7.45, y: 2.2, w: 5.05, h: 4.4, fontSize: 18, paraSpaceAfter: 12 });
  notes(s, {
    say: "The paper's setting was out of reach. On our CPU one training step at the paper's input size took 53 " +
      "seconds and 5 gigabytes, so 1,000 epochs would take about 84 days. With 64-cubed patches a step takes about " +
      "3 seconds, so we trained on patches: the teacher for 11 epochs, 1.7 hours, and the student for 16 epochs, " +
      "3.3 hours, with each combination drawn 146 or 147 times. We wrote the code from the equations because the " +
      "official code has no licence. An audit showed that the paper's student losses never give the deployed " +
      "logits a ground-truth gradient, so we added a segmentation loss.",
    est: "Why our setting differs from the paper, and exactly what we changed.",
    not: "Equivalence with the published training; this is a constrained adaptation, not a reproduction.",
    design: "Two large numbers make the compute trade-off visible at a glance; the corrections are listed so " +
      "nobody mistakes them for the paper's method.",
    next: "What does this model achieve?",
  });
}

// ================================================================== 6. Baseline evaluation
{
  const s = newSlide("CONTENT", "Baseline and diagnosis", "Baseline: some oedema and enhancing tumour, no necrosis");
  const t = EV.baseline.teacher_complete;
  const st = EV.baseline.student_by_condition.complete;
  T(s, "Dice on 8 validation patients, all four inputs", { x: MX, y: 1.45, w: 7, h: 0.4, fontSize: 18, bold: true,
    color: C.title });
  s.addChart(pres.charts.BAR, [
    { name: "Teacher", labels: ["NET", "ED", "ET", "Class mean"],
      values: [t.NET, t.ED, t.ET, EV.baseline.teacher_complete_macro] },
    { name: "Student", labels: ["NET", "ED", "ET", "Class mean"],
      values: [st.NET, st.ED, st.ET, EV.baseline.student_complete_macro] },
  ], {
    x: MX, y: 1.9, w: 6.6, h: 4.4, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
    chartColors: [X.slateLight, X.slate],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 16,
    dataLabelColor: X.char, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 18, catAxisLabelColor: X.char, catAxisLabelFontFace: "+mn-lt",
    valAxisMinVal: 0, valAxisMaxVal: 0.45, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
    valAxisLabelFontSize: 16, valAxisLabelColor: X.grey, valAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: X.grid, size: 0.75 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "t", legendFontSize: 16, legendColor: X.char, legendFontFace: "+mn-lt",
  });
  const comb = DV.combinations;
  const byCond = Object.values(EV.baseline.student_by_condition);
  check(byCond.length === 15 && byCond.every((r) => r.NET === 0), "student NET Dice is 0 in all 15 combinations");
  check(comb.ET_max_without_T1Gd < 1e-4, "ET Dice below 0.0001 in every combination without T1Gd");
  const rows = [
    ["0.000", "NET Dice in all 15 input combinations", X.amberBig],
    ["< 0.0001", `ET Dice in all ${comb.n_without_T1Gd} combinations without T1Gd`, X.amberBig],
    [`\u2265 ${floor2(comb.ED_min_with_FLAIR).toFixed(2)}`,
      `ED Dice with FLAIR (\u2264\u00a0${ceil2(comb.ED_max_without_FLAIR).toFixed(2)} without)`, X.slate],
    [comb.mean_of_class_means.toFixed(3), "student class mean over all 15 combinations " +
      `(${EV.baseline.student_complete_macro.toFixed(3)} with all four)`, X.slate],
  ];
  rows.forEach(([b, d, c], i) => {
    const y = 1.5 + i * 1.18;
    T(s, b, { x: 7.5, y, w: 1.95, h: 0.6, fontSize: 30, fontFace: "Cambria", color: c, valign: "middle" });
    T(s, d, { x: 9.55, y, w: 3.18, h: 1.05, fontSize: 18, valign: "middle" });
  });
  T(s, "Six of these eight patients also chose the checkpoint, so the numbers are not held out. NET is scored for the " +
    `${st.NET_n_defined} patients who have it; an empty class is excluded, not counted as 0.`, { x: MX, y: 6.38, w: CW, h: 0.55,
    fontSize: 14, color: X.grey });
  notes(s, {
    say: "These are full-volume results on eight validation patients with all four inputs. The teacher reaches a " +
      "class-mean Dice of 0.201, the student 0.160. Both find some oedema and enhancing tumour, but the student's " +
      "necrotic-core Dice is exactly zero in all fifteen combinations. Results follow the sequences: without T1Gd, " +
      "enhancing tumour falls below 0.0001; without FLAIR, oedema stays at or below 0.19. Over all fifteen " +
      "combinations the student averages 0.100. It trails the teacher partly because each adapter saw only about " +
      "7 percent of the updates. Six of these patients also chose the checkpoint, so these are not held-out numbers.",
    est: "The baseline level and its dependence on T1Gd and FLAIR.",
    not: "A comparison with the paper: training length, split and class definitions all differ.",
    design: "Native chart; slate for the baseline, amber for failures; empty classes are excluded and the slide " +
      "says so.",
    next: "Why does it fail?",
  });
}

// ================================================================== 7. Failure diagnosis
{
  const s = newSlide("CONTENT", "Baseline and diagnosis", "Why it fails: scattered false positives and a gate stuck shut");
  rect(s, { x: MX, y: 1.45, w: 6.55, h: 5.3, fill: X.black, name: "Failure case" });
  const tw = 2.003;
  const th = tw * 728 / 596;
  [["fig6_case1_flair", "FLAIR"], ["fig6_case1_gt", "Ground truth"], ["fig6_case1_err", "AdaMM errors"]]
    .forEach(([n, lab], i) => {
      const x = MX + 0.15 + i * (tw + 0.12);
      T(s, lab, { x, y: 1.58, w: tw, h: 0.35, fontSize: 16, bold: true, color: X.white, align: "center" });
      img(s, panel(n), x, 1.98, tw, th, `${lab}, validation patient 00164, axial slice 76`);
    });
  chips(s, MX + 0.25, 4.55, [[X.fp, "false positive"], [X.tp, "true positive"], [X.fn, "missed"]],
    { w: 2.0, color: X.white, outline: false });
  const chk = MAN.checks.fig6_case1_slice;
  check(chk.gt_voxels_on_slice === 0, "the slide 7 slice contains no ground truth");
  T(s, `Validation patient 00164, complete input, axial slice ${chk.axial}: the slice with the most false-positive ` +
    `area. It contains no tumour, so all ${chk.pred_voxels_on_slice.toLocaleString("en-US")} predicted voxels on ` +
    "it are false positives. Case chosen by a fixed rule (largest false-positive volume).",
  { x: MX + 0.25, y: 5.05, w: 6.05, h: 1.6, fontSize: 16, color: X.onDark });

  const v2d = DV.v2;
  const A2 = V2S.by_config.A.all;
  T(s, A2.WT_n_pred_lesions_mean.toFixed(1), { x: 7.5, y: 1.4, w: 2.5, h: 0.7, fontSize: 40, fontFace: "Cambria",
    color: X.amberBig, valign: "bottom" });
  T(s, [{ text: "predicted regions per case", options: { breakLine: true } },
    { text: `vs ${v2d.gt_lesions_per_case.toFixed(1)} true lesions`, options: { bold: true } }],
  { x: 7.5, y: 2.15, w: 2.5, h: 0.7, fontSize: 16 });
  T(s, `${(A2.WT_fp_volume_mm3_mean / 1000).toFixed(1)} mL`, { x: 10.23, y: 1.4, w: 2.5, h: 0.7, fontSize: 40,
    fontFace: "Cambria", color: X.amberBig, valign: "bottom" });
  T(s, [{ text: "false positive per case", options: { breakLine: true } },
    { text: `vs ${(A2.WT_fn_volume_mm3_mean / 1000).toFixed(1)} mL missed`, options: { bold: true } }],
  { x: 10.23, y: 2.15, w: 2.5, h: 0.7, fontSize: 16 });
  T(s, `${V2S.patients.length} test patients (${V2S.n_cases} cases) before any refinement; voxel precision ` +
    `${A2.WT_precision_mean.toFixed(2)}, sensitivity ${A2.WT_recall_mean.toFixed(2)}`,
  { x: 7.5, y: 2.95, w: 5.23, h: 0.6, fontSize: 14, color: X.grey });

  const g = DV.gate_presence;
  T(s, `Lesion-presence gate (LGRM), ${g.n_cases} cached cases`, { x: 7.5, y: 3.75, w: 5.23, h: 0.4, fontSize: 18,
    bold: true, color: C.title });
  const x0 = 9.3;
  const x1 = 12.6;
  const xv = (v) => x0 + (v - 0.3) / 0.4 * (x1 - x0);
  [["NET", g.NET, X.amber], ["ED", g.ED, X.slate], ["ET", g.ET, X.slate]].forEach(([k, r, c], i) => {
    const y = 4.35 + i * 0.55;
    T(s, k, { x: 7.5, y, w: 0.7, h: 0.4, fontSize: 18, bold: true, valign: "middle" });
    T(s, `${r.min.toFixed(2)}\u2013${r.max.toFixed(2)}`, { x: 8.2, y, w: 1.05, h: 0.4, fontSize: 16, color: X.grey,
      valign: "middle" });
    rect(s, { x: xv(r.min), y: y + 0.06, w: xv(r.max) - xv(r.min), h: 0.28, fill: c });
  });
  line(s, xv(0.5), 4.25, xv(0.5), 5.95, { color: X.amber, w: 2, dash: "dash" });
  line(s, x0, 6.0, x1, 6.0, { color: X.grey, w: 1 });
  [0.3, 0.4, 0.5, 0.6, 0.7].forEach((v) => T(s, v.toFixed(1), { x: xv(v) - 0.3, y: 6.04, w: 0.6, h: 0.3,
    fontSize: 16, color: v === 0.5 ? X.amberText : X.grey, bold: v === 0.5, align: "center" }));
  check(g.NET.n_open === 0 && g.ED.n_open === g.n_cases && g.ET.n_open === g.n_cases, "gate: NET always off, ED/ET on");
  T(s, `NET is off in all ${g.n_cases} cases; ED and ET are always on.`,
    { x: 7.5, y: 6.4, w: 5.23, h: 0.4, fontSize: 16, color: X.amberText, bold: true });
  notes(s, {
    say: "Two failures dominate. First, false positives. This is the validation case with the largest " +
      "false-positive volume, chosen by a fixed rule. The slice contains no tumour, yet the model predicts " +
      "scattered oedema across it. On the 26 test patients the unrefined model predicts 99 regions per case against " +
      "about 6 real lesions, and 33.8 millilitres of false positive against 20.7 missed. Second, necrosis. LGRM " +
      "switches a class off when its presence probability is below 0.5. For necrotic core it stayed between 0.37 " +
      "and 0.44 in all 94 cached cases, so necrosis was always deleted, although the ungated decoder reached a " +
      "Dice of 0.197 on validation crops. A gate that barely varies suggests under-training.",
    est: "The dominant error type, and the mechanism behind the zero necrosis score.",
    not: "That longer training would fix the gate; that is a hypothesis we could not test.",
    design: "A real case chosen by a rule, not by hand; the gate chart shows the full range over all 94 cases " +
      "against the threshold.",
    next: "Most errors are spurious fragments, so we tried to delete them.",
  });
}

// ================================================================== 8. Refinement arms
{
  const s = newSlide("CONTENT", "Refinement experiments", "Proposed fix: delete predictions that cannot be tumour");
  node(s, MX, 3.05, 2.3, 1.3, [{ text: "Frozen AdaMM prediction", options: { bold: true, breakLine: true } },
    { text: "one per case, no retraining", options: { fontSize: 14 } }], { fill: X.tintSlate, fs: 18 });
  const arms = [
    ["A", X.slate, X.white, "Unchanged output", "the baseline for every comparison"],
    ["B", X.emerald, X.white, "Remove voxels outside the brain",
      "foreground F = filled union of the non-zero voxels of the supplied sequences"],
    ["C", X.sage, X.char, "B, then remove small fragments",
      [{ text: "components with NET or ET below t" }, { text: "core", options: { subscript: true } },
        { text: ", oedema-only ones below t" }, { text: "ed", options: { subscript: true } }, { text: " (mm\u00B3)" }]],
  ];
  line(s, 2.9, 3.7, 3.15, 3.7, { color: X.char, w: 1.5 });
  line(s, 3.15, 2.15, 3.15, 5.25, { color: X.char, w: 1.5 });
  arms.forEach(([k, fill, color, head, body], i) => {
    const y = 1.5 + i * 1.55;
    line(s, 3.15, y + 0.65, 3.4, y + 0.65, { color: X.char, w: 1.5, end: "triangle" });
    rect(s, { x: 3.42, y: y + 0.25, w: 0.8, h: 0.8, fill, r: 0.1 });
    T(s, k, { x: 3.42, y: y + 0.25, w: 0.8, h: 0.8, fontSize: 28, bold: true, fontFace: "Cambria", color,
      align: "center", valign: "middle" });
    T(s, head, { x: 4.45, y: y + 0.12, w: 4.7, h: 0.45, fontSize: 20, bold: true, color: C.title });
    T(s, body, { x: 4.45, y: y + 0.58, w: 4.7, h: 0.72, fontSize: 18 });
  });
  rect(s, { x: 9.4, y: 1.5, w: 3.33, h: 4.4, fill: X.black, name: "Foreground example" });
  const iw = 3.0;
  const ih = iw * 528 / 520;
  img(s, panel("fig8_gt_fg"), 9.4 + (3.33 - iw) / 2, 1.65, iw, ih, `FLAIR slice of patient ${shortId(FIG8.patient)} ` +
    "with the anatomical foreground outlined in cyan");
  T(s, `Cyan: foreground F (test patient ${shortId(FIG8.patient)}, axial ${FIG8.axial})`, { x: 9.55, y: 4.9, w: 3.03,
    h: 0.8, fontSize: 14, color: X.onDark, align: "center" });
  const foot = [["Removal only", "false positives can fall; a missed voxel can never come back"],
    ["Cheap", `${EV.compute.v2_refinement_latency_s_mean.toFixed(1)} s (B) to ` +
      `${EV.compute.v1_refinement_latency_s_mean.toFixed(1)} s (C*) per case on the CPU`],
    ["Not new", "both are established techniques; our part is the missing-input adaptation and the test"]];
  foot.forEach(([k, d], i) => {
    const x = MX + i * 4.11;
    T(s, [{ text: `${k}: `, options: { bold: true, color: C.title } }, { text: d }], { x, y: 6.1, w: 3.91, h: 0.75,
      fontSize: 16 });
  });
  notes(s, {
    say: "Most errors are spurious fragments, so we tested a clean-up of the frozen prediction, without retraining, " +
      "in three arms. A is the unchanged output. B deletes every predicted voxel outside the brain foreground: the " +
      "filled union of the non-zero voxels of whatever sequences were supplied, which works because the inputs are " +
      "skull-stripped. C applies B, then removes small connected components, with separate size thresholds for " +
      "core and oedema-only fragments. Both arms only delete voxels: they can remove false positives but never " +
      "recover a missed lesion. Neither technique is new; our part is the adaptation to missing inputs and the test.",
    est: "The exact definition of the arms that the next three slides compare.",
    not: "Any novelty for masking or component filtering.",
    design: "One input, three arms; the colours (slate A, green B, sage C) are reused on every later chart.",
    next: "We first tested C.",
  });
}

// ================================================================== 9. Protocol v1
{
  const s = newSlide("CONTENT", "Refinement experiments", "Protocol v1: fewer false positives, but real lesions deleted");
  rect(s, { x: MX, y: 1.45, w: 6.45, h: 5.3, fill: X.black, name: "Lost lesion example" });
  const tw = 1.97;
  [["fig7_gt_zoom", "Ground truth"], ["fig7_A_zoom", "A: baseline"], ["fig7_C_zoom", "C*: filtered"]]
    .forEach(([n, lab], i) => {
      const x = MX + 0.15 + i * (tw + 0.12);
      T(s, lab, { x, y: 1.58, w: tw, h: 0.35, fontSize: 16, bold: true, color: X.white, align: "center" });
      img(s, panel(n), x, 1.98, tw, tw, `${lab}, zoomed view of patient ${shortId(FIG7.patient)}, axial slice ${FIG7.axial}`);
    });
  chips(s, MX + 0.15, 4.12, [[X.tp, "true positive"], [X.fn, "missed"], [X.ed, "GT oedema"]],
    { w: 1.75, color: X.white, outline: false, fs: 14 });
  rect(s, { x: MX + 5.4, y: 4.2, w: 0.2, h: 0.2, line: X.white, lw: 1.5 });
  T(s, "removed", { x: MX + 5.68, y: 4.12, w: 0.75, h: 0.36, fontSize: 14, color: X.white, valign: "middle" });
  const c7 = LOST.cases.find((c) => c.patient === FIG7.patient && c.condition === FIG7.condition);
  check(FIG7.condition === "complete" && String(c7.matched_lesions_A) === FIG7.A_lesion_tp &&
    String(c7.matched_lesions_selected) === FIG7.C_lesion_tp, "slide 9 case and its lesion counts");
  T(s, `Patient ${shortId(FIG7.patient)}, complete input, axial slice ${FIG7.axial} (zoomed), chosen by the ` +
    "protocol\u2019s rule: largest increase in missed volume. The lesion was found only through one small fragment, " +
    `and C* deleted it. Matched lesions in this case: ${c7.matched_lesions_A} \u2192 ${c7.matched_lesions_selected}.`,
  { x: MX + 0.25, y: 4.65, w: 6.0, h: 1.95, fontSize: 16, color: X.onDark });

  pill(s, 7.4, 1.45, 5.33, 0.5, "Pre-registered verdict: NOT SUPPORTED", "warn", 18);
  const cva = EV.v1.test.C_vs_A;
  const v1A = EV.v1.test.configs.A;
  const v1C = EV.v1.test.configs.C_core50_edema250;
  const st = [
    [sgn(cva.class_mean_dice.mean_diff, 4), "class-mean Dice, C* \u2212 A, 95% CI " +
      `[${fmt(cva.class_mean_dice.ci_low, 4)}, ${fmt(cva.class_mean_dice.ci_high, 4)}]`, X.slate],
    [`${fmt(cva.WT_fp_volume_mm3.mean_diff / 1000, 2)} mL`, "false-positive volume per case", X.slate],
    [`${v1A.matched_lesions} \u2192 ${v1C.matched_lesions}`, `matched lesions of ${v1A.gt_lesions}: ` +
      `${DV.v1_lost.matched_drop} lost`, X.amberBig],
  ];
  st.forEach(([b, d, c], i) => {
    const y = 2.15 + i * 0.78;
    T(s, b, { x: 7.4, y, w: 2.2, h: 0.65, fontSize: 28, fontFace: "Cambria", color: c, valign: "middle" });
    T(s, d, { x: 9.7, y, w: 3.03, h: 0.65, fontSize: 16, valign: "middle" });
  });
  card(s, 7.4, 4.6, 5.33, 2.15);
  const ll = DV.v1_lost;
  const bva = EV.v1.test.B_vs_A;
  check(EV.v1.test.configs.B.matched_lesions === v1A.matched_lesions, "v1 arm B lost no matched lesion");
  check(ll.all_edema_only, "every lost lesion was covered only by oedema-only fragments");
  T(s, [
    { text: "Why: ", options: { bold: true, color: C.title } },
    { text: `${ll.lesions_listed} lesions in ${ll.cases} cases (${ll.gt_volume_min.toFixed(0)}\u2013` +
      `${ll.gt_volume_max.toLocaleString("en-US")} mm\u00B3) had been found only through oedema-only fragments of ` +
      `${ll.component_min.toFixed(0)}\u2013${ll.component_max.toFixed(0)} mm\u00B3. A size rule cannot tell them ` +
      "from false positives.", options: { breakLine: true } },
    { text: `Arm B alone lost nothing (Dice ${sgn(bva.class_mean_dice.mean_diff, 4)}, FP ` +
      `${fmt(bva.WT_fp_volume_mm3.mean_diff / 1000, 2)} mL), but it was not the pre-registered choice.`,
      options: { color: X.grey } },
  ], { x: 7.6, y: 4.72, w: 4.95, h: 1.95, fontSize: 16, paraSpaceAfter: 6 });
  notes(s, {
    say: "Protocol v1 chose one C variant on validation data, froze it, and tested it once on 13 held-out patients, " +
      "with the decision rule fixed in advance: Dice must improve, false positives must fall, and no matched lesion " +
      "may be lost. C-star raised Dice by 0.002 and removed almost 2 millilitres of false positive per case, but " +
      "matched lesions fell from 56 to 45 of 178, so the verdict is not supported. The audit explains why: ten real " +
      "lesions in five cases had been found only through tiny oedema-only fragments of 2 to 201 cubic millimetres, " +
      "which a size rule cannot tell from false positives. B alone lost nothing, but it was not the pre-registered " +
      "choice.",
    est: "Size filtering trades real detections for cleaner masks with this model, so we rejected it.",
    not: "That B works: v1 was not designed to test B.",
    design: "A zoomed real case chosen by the protocol's own rule; amber marks the failure.",
    next: "So we wrote a second, narrower protocol.",
  });
}

// ================================================================== 10. Protocol v2 design
{
  const s = newSlide("CONTENT", "Refinement experiments", "Protocol v2: test B alone, once, on 26 untouched patients");
  T(s, "6 December 2026, all times UTC", { x: MX, y: 1.4, w: 6, h: 0.35, fontSize: 14, color: X.grey });
  line(s, 0.9, 2.3, 12.4, 2.3, { color: X.line, w: 2.5 });
  const v1v = EV.v1.frozen_selection_file.test_verdict;
  const ms = [
    [utc(v1v.evaluated_at), `v1 verdict: ${v1v.verdict}`, X.amber],
    [utc(COMMITS.prereg[1]), `v2 protocol and code committed and pushed (${COMMITS.prereg[0]})`, X.emerald],
    [`${utc(V2S.run_started_at)}\u2013${utc(V2S.run_finished_at)}`,
      `inference and scoring on ${V2S.patients.length} new patients, ${V2S.n_cases} cases`, X.emerald],
    [utc(COMMITS.result[1]), `result committed (${COMMITS.result[0]})`, X.emerald],
  ];
  ms.forEach(([t, d, c], i) => {
    const cx = 2.05 + i * 3.05;
    T(s, t, { x: cx - 1.45, y: 1.72, w: 2.9, h: 0.4, fontSize: 18, bold: true, color: C.title, align: "center" });
    oval(s, { x: cx - 0.14, y: 2.16, w: 0.28, h: 0.28, fill: c });
    T(s, d, { x: cx - 1.45, y: 2.55, w: 2.9, h: 0.9, fontSize: 16, align: "center" });
  });
  const cards = [
    ["Cohort", `${V2S.patients.length} test patients never used before (v1 used the other ` +
      `${EV.dataset.v1_test_patients.length}), each with complete input and with T1Gd missing: ${V2S.n_cases} cases.`],
    ["Frozen", "B has no parameter to tune. The runner refuses to start unless protocol and code are committed " +
      "unchanged and pushed, and it runs only once."],
    ["Primary analysis", "Class-mean Dice, B \u2212 A, with a 95% bootstrap over patients (10,000 resamples, " +
      "seed 42), keeping each patient\u2019s two cases together."],
    ["Decision rule, fixed in advance", "Supported only if the Dice interval is above 0, the false-positive " +
      "interval is below 0, and no case loses a matched lesion."],
  ];
  cards.forEach(([h, b], i) => {
    const x = MX + (i % 2) * 6.17;
    const y = 3.6 + Math.floor(i / 2) * 1.62;
    card(s, x, y, 5.96, 1.5);
    T(s, h, { x: x + 0.22, y: y + 0.1, w: 5.5, h: 0.38, fontSize: 18, bold: true, color: C.title });
    T(s, b, { x: x + 0.22, y: y + 0.48, w: 5.55, h: 0.95, fontSize: 18 });
  });
  notes(s, {
    say: "Protocol v2 tests only B, on the 26 test patients v1 never touched, with complete input and with T1Gd " +
      "missing: 52 cases. The protocol and analysis code were committed and pushed at 09:49:31 UTC, and inference " +
      "started 24 seconds later; the runner refuses to start unless protocol and code are committed unchanged and " +
      "pushed. B has no parameter, so nothing could be tuned. The primary analysis is the Dice difference with a 95 " +
      "percent bootstrap over patients, because a patient's two cases are not independent. The decision rule was " +
      "fixed in advance: Dice interval above zero, false-positive interval below zero, and no case losing a matched " +
      "lesion.",
    est: "The evidence chain that rules out tuning on the test patients.",
    not: "Anything beyond this dataset and this model.",
    design: "A timeline, because the order of events is the argument; the timestamps come from the commits and " +
      "the run log.",
    next: "Here is what happened.",
  });
}

// ================================================================== 11. Protocol v2 result
{
  const s = newSlide("CONTENT", "Refinement experiments", "Result: supported, but small");
  pill(s, MX, 1.4, 4.6, 0.5, "Pre-registered verdict: SUPPORTED", "ok", 18);
  const pd = EV.v2.primary.class_mean_dice;
  const pf = EV.v2.primary.WT_fp_volume_mm3;
  const A2 = EV.v2.configs.A;
  const B2 = EV.v2.configs.B;
  const d2 = DV.v2;
  check(V2S.verdict === "supported" && V2S.lesion_constraint.holds && V2S.lesion_constraint.cases_losing_lesions.length === 0,
    "v2: supported, and no case lost a matched lesion");
  const cards = [
    [sgn(pd.mean_diff, 4), "class-mean Dice, B \u2212 A", `95% CI [${fmt(pd.ci_low, 4)}, ${fmt(pd.ci_high, 4)}]`,
      `= ${d2.dice_diff_percentage_points.toFixed(2)} percentage points, ${d2.dice_diff_relative_pct.toFixed(1)}% relative`],
    [`${fmt(pf.mean_diff / 1000, 2)} mL`, "false-positive volume per case",
      `95% CI [${fmt(pf.ci_low / 1000, 2)}, ${fmt(pf.ci_high / 1000, 2)}]`,
      `only ${d2.fp_share_removed_pct.toFixed(1)}%; ${d2.fp_share_inside_foreground_pct.toFixed(0)}% lies inside the brain`],
    [`${A2.matched_lesions} \u2192 ${B2.matched_lesions}`, "matched lesions, A \u2192 B", "no case lost a lesion",
      `but only ${A2.matched_lesions} of ${A2.gt_lesions} are found at all`],
  ];
  cards.forEach(([big, l1, l2, l3], i) => {
    const x = MX + i * 4.12;
    card(s, x, 2.1, 3.89, 2.3);
    T(s, big, { x: x + 0.22, y: 2.15, w: 3.5, h: 0.8, fontSize: 40, fontFace: "Cambria", color: C.emerald,
      valign: "bottom" });
    T(s, l1, { x: x + 0.22, y: 3.0, w: 3.5, h: 0.35, fontSize: 16, bold: true });
    T(s, l2, { x: x + 0.22, y: 3.35, w: 3.5, h: 0.35, fontSize: 16 });
    T(s, l3, { x: x + 0.22, y: 3.72, w: 3.5, h: 0.6, fontSize: 16, italic: true, color: X.amberText });
  });
  // Forest plot of the class-mean Dice difference against A
  T(s, "Class-mean Dice difference against A, with 95% interval", { x: MX, y: 4.6, w: 8, h: 0.35, fontSize: 16,
    bold: true, color: C.title });
  const ax0 = 3.9;
  const ax1 = 11.2;
  const lo = -0.001;
  const hi = 0.004;
  const xv = (v) => ax0 + (v - lo) / (hi - lo) * (ax1 - ax0);
  const v1c = EV.v1.test.C_vs_A.class_mean_dice;
  const v1b = EV.v1.test.B_vs_A.class_mean_dice;
  const fr = [
    ["v1 C* (13 patients)", v1c, X.sage, X.sage, `lost ${DV.v1_lost.matched_drop} lesions`, X.amberText],
    ["v1 B, exploratory", v1b, X.white, X.emerald, "no lesion lost", X.grey],
    ["v2 B (26 new patients)", pd, X.emerald, X.emerald, "no lesion lost", C.emerald],
  ];
  line(s, xv(0), 5.0, xv(0), 6.27, { color: X.slate, w: 1, dash: "dash" });
  fr.forEach(([lab, r, fill, edge, note, nc], i) => {
    const y = 5.2 + i * 0.4;
    T(s, lab, { x: MX, y: y - 0.18, w: 3.2, h: 0.36, fontSize: 16, valign: "middle" });
    line(s, xv(r.ci_low), y, xv(r.ci_high), y, { color: edge, w: 3 });
    oval(s, { x: xv(r.mean_diff) - 0.1, y: y - 0.1, w: 0.2, h: 0.2, fill, line: edge, lw: 2 });
    T(s, note, { x: 11.35, y: y - 0.18, w: 1.4, h: 0.36, fontSize: 14, color: nc, bold: i !== 1, valign: "middle" });
  });
  line(s, ax0, 6.3, ax1, 6.3, { color: X.grey, w: 1 });
  [-0.001, 0, 0.001, 0.002, 0.003, 0.004].forEach((v) => T(s, v === 0 ? "0" : fmt(v, 3), { x: xv(v) - 0.4, y: 6.34,
    w: 0.8, h: 0.32, fontSize: 16, color: X.grey, align: "center" }));
  notes(s, {
    say: "B met all three criteria, so the verdict is supported. Class-mean Dice rose by 0.0007, with a 95 percent " +
      "interval from 0.0004 to 0.0010, entirely above zero. That is 0.07 percentage points, or 0.4 percent of the " +
      "baseline. False-positive volume fell by 0.75 millilitres per case, but that is only 2.2 percent: 98 percent " +
      "lies inside the brain, where masking cannot reach. All 100 baseline lesion matches were kept, although only " +
      "100 of 326 lesions are found at all. The forest plot shows v1's C-star with a larger gain but eleven lost " +
      "lesions; B's gain is smaller, and it held on new patients.",
    est: "A small, real and safe improvement, confirmed on untouched patients.",
    not: "A solution to the false-positive problem, or clinical usefulness.",
    design: "Each number carries its plain-language meaning next to it; the forest plot puts all three tests on " +
      "one axis so the effect sizes compare honestly.",
    next: "All of this runs in our application.",
  });
}

// ================================================================== 12. Application
{
  const s = newSlide("CONTENT", "Application and conclusion", "OncoScope 3D: upload, segment and review in 3D");
  const w = 7.0;
  const h = w * 1125 / 1800;
  img(s, screen("app_05_viewer_complete"), MX, 1.45, w, h, "OncoScope 3D result viewer: MRI slices with overlay, " +
    "3D reconstruction and region measurements");
  rect(s, { x: MX, y: 1.45, w, h, line: X.line, lw: 1 });
  T(s, "Upload 1\u20134 sequences \u2192 checks \u2192 CPU inference (\u2248 30 s) \u2192 slices, 3D mesh, " +
    "volumes \u2192 export NIfTI, JSON, GLB", { x: MX, y: 5.92, w, h: 0.62, fontSize: 16 });
  check(Number(EV.baseline.demo_sample_00090_complete.ED_dice) === 0, "the screenshot case has ED Dice 0");
  T(s, "Portable build d2bd26d \u00b7 shows the workflow, not accuracy (this case\u2019s ED Dice is 0)",
    { x: MX, y: 6.55, w, h: 0.32, fontSize: 14, color: X.grey });
  T(s, "How the live demo runs", { x: 8.3, y: 1.45, w: 4.43, h: 0.45, fontSize: 20, bold: true, color: C.title });
  // No "API key" here: the deployed Vercel bundle (frontend commit 00cff8b) sends no X-API-Key header.
  const chain = ["Vercel: web frontend", "Cloudflare tunnel (HTTPS)", "FastAPI backend on our PC",
    "AdaMM student on the CPU", "SQLite + files (NIfTI, masks, meshes)"];
  chain.forEach((t, i) => {
    const y = 2.0 + i * 0.74;
    node(s, 8.3, y, 4.43, 0.52, t, { fill: i === 3 ? X.tintSage : X.white, line: X.line });
    if (i < chain.length - 1) line(s, 10.515, y + 0.52, 10.515, y + 0.74, { color: X.grey, w: 1.25, end: "triangle" });
  });
  T(s, [
    { text: "One host: if this PC or the tunnel is off, the site cannot analyse.", options: { breakLine: true } },
    { text: "The \u201Crefined\u201D option still applies v1\u2019s C*, not B." },
  ], { x: 8.3, y: 5.8, w: 4.43, h: 1.05, fontSize: 16, color: X.amberText, paraSpaceAfter: 4 });
  notes(s, {
    demo: "the live demo, 2:30 (03_Defense/DEMO_SCRIPT.md)",
    say: "OncoScope 3D wraps the model in a research workstation. You upload one to four NIfTI sequences, and the " +
      "page shows which are present. The backend checks the volumes and runs the CPU student in about thirty " +
      "seconds. The viewer shows slices with the overlay, a 3D surface built by marching cubes, and per-class " +
      "volumes, and results can be exported. The live site runs as Vercel, a Cloudflare tunnel, and our FastAPI " +
      "backend on our own PC. Two caveats: if that PC is off, the site cannot analyse, and the refined option " +
      "still applies v1's C-star, not B. Let us show it.",
    est: "An end-to-end working system with provenance.",
    not: "Accuracy: the demo case's oedema Dice is 0. The demo shows the workflow, not performance.",
    design: "An unedited screenshot with the deployment chain beside it; the caveats are printed, not hidden.",
    next: "To conclude.",
  });
}

// ================================================================== 13. Conclusion
{
  const s = newSlide("CONTENT", "Application and conclusion", "Conclusion: an honest baseline and one small, verified gain");
  T(s, "What we showed", { x: MX, y: 1.45, w: 5.8, h: 0.45, fontSize: 22, bold: true, color: C.emerald });
  const shown = ["Re-implemented AdaMM and evaluated all 15 input combinations on a CPU.",
    "Diagnosed about 100 false fragments per case and a necrosis gate that never opens.",
    "Rejected size filtering (it lost lesions); confirmed brain masking on new patients.",
    "Built a working research workstation with 3D review and provenance."];
  shown.forEach((t, i) => {
    const y = 2.0 + i * 0.82;
    oval(s, { x: MX, y: y + 0.05, w: 0.42, h: 0.42, fill: X.emerald });
    T(s, String(i + 1), { x: MX, y: y + 0.05, w: 0.42, h: 0.42, fontSize: 16, bold: true, color: X.white,
      align: "center", valign: "middle" });
    T(s, t, { x: MX + 0.62, y, w: 5.3, h: 0.75, fontSize: 18 });
  });
  T(s, "Limits", { x: 6.9, y: 1.45, w: 5.8, h: 0.45, fontSize: 22, bold: true, color: X.amberText });
  const lim = [`Low accuracy: class-mean Dice ${EV.baseline.student_complete_macro.toFixed(2)}`,
    `Tiny gain: class-mean Dice ${sgn(EV.v2.primary.class_mean_dice.mean_diff, 4)}`,
    `${DV.v2.fp_share_inside_foreground_pct.toFixed(0)}% of false-positive volume remains`, "Necrosis never segmented",
    `${DV.training_hours.total.toFixed(0)} h of CPU training, not the paper\u2019s protocol`,
    "No external or clinical validation"];
  T(s, lim.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < lim.length - 1 } })),
    { x: 6.9, y: 2.0, w: 5.83, h: 2.6, fontSize: 18, paraSpaceAfter: 4 });
  T(s, [{ text: "Next: ", options: { bold: true, color: C.emerald } },
    { text: "GPU training to recalibrate the gate \u00B7 a lesion-level false-positive filter \u00B7 deploy B" }],
  { x: 6.9, y: 4.7, w: 5.83, h: 0.7, fontSize: 18 });
  const cov = [["Addressed", "ok", "Multimodal MRI segmentation \u00B7 missing-modality robustness \u00B7 feature " +
    "distillation \u00B7 research application"], ["Small effect", "partial", "False-positive reduction"],
  ["Not addressed", "warn", "Artifact reduction \u00B7 whole-body PET/CT"]];
  T(s, "Assigned project items", { x: MX, y: 5.45, w: 6, h: 0.32, fontSize: 14, bold: true, color: X.grey });
  cov.forEach(([k, kind, t], i) => {
    const y = 5.82 + i * 0.37;
    pill(s, MX, y, 1.75, 0.32, k, kind, 14);
    T(s, t, { x: MX + 1.95, y, w: 10.15, h: 0.32, fontSize: 16, valign: "middle" });
  });
  notes(s, {
    say: "To conclude. We re-implemented AdaMM from its equations, trained it on a CPU budget, and evaluated all " +
      "fifteen input combinations. We found why it fails: about a hundred false fragments per case and a presence " +
      "gate that never lets necrosis through. We tested a clean-up twice under pre-registered rules: size " +
      "filtering deleted real lesions and was rejected; masking outside the brain gave a small gain that held on " +
      "new patients. The limits are real: accuracy is low, the gain is tiny, artifact reduction and PET/CT were " +
      "not addressed, and nothing is clinically validated. The most promising next step is proper GPU training. " +
      "Thank you; we welcome your questions.",
    est: "The contributions and the limits that bound them, including the assignment items not addressed.",
    not: "Clinical readiness, or a reproduction of the paper's accuracy.",
    design: "What we showed beside what limits it; the assignment coverage uses text labels, not colour alone.",
    next: "Questions. Equations and metric definitions are on the backup slide; full answers in DEFENSE_GUIDE.md.",
  });
}

// ================================================================== 14. Backup: equations
{
  const s = newSlide("BACKUP", "Backup", "Backup: AdaMM equations and evaluation metrics");
  const eqImg = (name, x, y, alt) => {
    const [w, h] = MAN.images[name].in_at_300dpi;
    img(s, asset(name), x, y, w, h, alt);
    return y + h;
  };
  const label = (t, x, y) => T(s, t, { x, y, w: 5.9, h: 0.32, fontSize: 16, bold: true, color: C.title });
  label("GARM: soft assignment to K = 32 graph nodes (Eq. 6)", MX, 1.45);
  eqImg("eq_garm_assign", MX, 1.8, "GARM soft assignment equation");
  label("BBDM: Gram-matrix matching and total loss (Eqs. 2, 4)", MX, 2.85);
  const yb = eqImg("eq_bbdm_gsme", MX, 3.2, "BBDM GSME loss equation");
  eqImg("eq_bbdm_total", MX, yb + 0.05, "BBDM total loss equation");
  label("LGRM: presence gate (Eq. 16)", MX, 4.5);
  eqImg("eq_lgrm_gate", MX, 4.85, "LGRM gating equation");
  label([{ text: "Our objective: the paper\u2019s joint loss plus L" }, { text: "seg", options: { subscript: true } }],
    MX, 5.45);
  eqImg("eq_joint_ours", MX, 5.8, "Objective with the added segmentation loss");
  const rx = 6.9;
  label("Overlap", rx, 1.45);
  eqImg("eq_dice_iou", rx, 1.8, "Dice and IoU definitions");
  label("Voxel detection", rx, 2.45);
  eqImg("eq_prec_sens", rx, 2.8, "Precision and sensitivity definitions");
  label("Boundary error (as computed by MONAI, mm)", rx, 3.35);
  eqImg("eq_hd95", rx, 3.7, "HD95 definition");
  T(s, [{ text: "Undefined values: ", options: { bold: true, color: C.title } },
    { text: "if both masks are empty, Dice and HD95 are undefined and excluded, never scored 0 or 1; if one side " +
      "is empty, HD95 is infinite and excluded." }], { x: rx, y: 4.25, w: 5.83, h: 0.95, fontSize: 16 });
  T(s, [{ text: "Bootstrap (v2): ", options: { bold: true, color: C.title } },
    { text: "resample the 26 patients with both of their cases, 10,000 times (seed 42); the 95% interval is the " +
      "2.5th to 97.5th percentile of the mean difference." }], { x: rx, y: 5.3, w: 5.83, h: 0.95, fontSize: 16 });
  T(s, "Equation numbers refer to Zhu et al. (2026). Interpretations, all tables and the lost-lesion audit: report " +
    "Sections 3 to 8 and 03_Defense/DEFENSE_GUIDE.md.", { x: MX, y: 6.45, w: CW, h: 0.4, fontSize: 14, color: X.grey });
  notes(s, {
    backup: "show it when asked about the equations or the metrics.",
    say: "GARM soft-assigns voxel features to 32 graph nodes with learnable means and scales, then reasons over the " +
      "graphs. BBDM compares Gram-type correlation matrices of the full-input and missing-input branches and adds " +
      "an adversarial term; both weights are 1. LGRM multiplies each class by an indicator that its predicted " +
      "presence exceeds 0.5. Our objective is the paper's joint loss plus a segmentation loss on the student " +
      "output. Dice, IoU, precision and sensitivity are computed per class; HD95 is MONAI's symmetric 95th " +
      "percentile surface distance in millimetres. Empty-versus-empty cases are excluded rather than scored, and " +
      "intervals come from a bootstrap over patients.",
    est: "The exact definitions behind every number in the talk.",
    not: "Numerical agreement with the authors' own implementation, which we did not run.",
    design: "One dense backup slide instead of an appendix, as the group asked for a 12 to 15 slide deck.",
    next: "Return to questions.",
  });
}

// ------------------------------------------------------------------ write
(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log(`wrote ${OUT}`);
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
