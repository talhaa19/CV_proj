"""Figures for the OncoScope 3D report, drawn from the committed artifacts.

Run from the repository root with the project venv (needs the local dataset
and the cached AdaMM masks for the MRI figures):

    .venv\\Scripts\\python.exe submission_final\\01_Report\\figures\\src\\make_figures.py

Writes figN_*.pdf (vector, for LaTeX) and figN_*.png (previews and slides)
into submission_final/01_Report/figures/, plus slide_panels/*.png (MRI
panels without text, for the deck) and PROVENANCE.md. No value is typed in:
numbers come from the CSV/JSON artifacts named in PROVENANCE.md.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap, LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from oncoscope.evaluation.tumor_analytics import spacing_from_affine  # noqa: E402
from oncoscope.postprocessing.spatial_refinement import (  # noqa: E402
    RefinementConfig, anatomical_foreground, label_map_to_masks, refine_segmentation)
from oncoscope.preprocessing.adamm_transforms import convert_pretreat_label_to_onehot, patient_files  # noqa: E402

FIG = ROOT / "submission_final" / "01_Report" / "figures"
PANELS = FIG / "slide_panels"
ART = ROOT / "artifacts"
DATASET = ROOT / "data" / "raw" / "pretreat_metstobrain_masks" / "Pretreat-MetsToBrain-Masks"
CACHE = ROOT / "data" / "processed" / "spatial_refinement_cache"
PROTOCOL = json.loads((ROOT / "configs" / "spatial_refinement_protocol.json").read_text())

# Colour roles shared with the slides.
SLATE, EMERALD, SAGE, AMBER = "#5E6B78", "#0F7B5F", "#8DB59A", "#D08A16"
CHAR, GREY, LIGHT, IVORY = "#2B2F33", "#8A9199", "#E9EDEA", "#FAF8F2"
# MRI overlays (Okabe-Ito based, no red/green pair).
CLS = {"NET": "#B48CF0", "ED": "#56B4E9", "ET": "#F0E442"}
ERR = {"TP": "#009E73", "FP": "#E69F00", "FN": "#CC79A7"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 7.5,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.8, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.edgecolor": CHAR, "text.color": CHAR,
    "axes.labelcolor": CHAR, "xtick.color": CHAR, "ytick.color": CHAR,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})
PROV: dict[str, list[str]] = {}


def save(fig, name: str, sources: list[str]) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=220)
    plt.close(fig)
    PROV[name] = sources


def rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


# ---------------------------------------------------------------- diagrams
def canvas(w: float, h: float):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc="white", ec=SLATE, lw=0.8, ls="-", fs=6.8, color=CHAR,
        weight="normal", r=0.05, align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    tx = x + w / 2 if align == "center" else x + 0.07
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=fs, color=color,
            weight=weight, linespacing=1.18)


def arrow(ax, p0, p1, color=CHAR, ls="-", lw=0.8, cs="arc3", ms=6):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color,
                                 lw=lw, ls=ls, shrinkA=0, shrinkB=0, connectionstyle=cs))


def fig1_architecture() -> None:
    fig, ax = canvas(7.0, 3.15)
    seq = ["T1", "T1Gd", "T2", "FLAIR"]
    for i, s in enumerate(seq):
        box(ax, 0.05, 2.45 - i * 0.45, 0.56, 0.33, s, fc=LIGHT, ec=GREY, fs=6.8)
        ax.plot([0.61, 0.76], [2.615 - i * 0.45] * 2, color=GREY, lw=0.6)
    ax.plot([0.76, 0.76], [1.265, 2.615], color=GREY, lw=0.6)
    ax.text(0.33, 2.88, "MRI sequences", ha="center", fontsize=6.8, weight="bold")
    # teacher lane (training only)
    ty, th = 2.45, 0.46
    box(ax, 0.95, ty, 1.0, th, "Complete input\n(all 4 sequences)", ls="--", ec=GREY)
    box(ax, 2.15, ty, 0.9, th, "Teacher\nencoder $E_t$", ls="--")
    box(ax, 5.1, ty, 0.85, th, "Teacher\ndecoder $D_t$", ls="--")
    box(ax, 6.12, ty, 0.83, th, "Teacher\nprobabilities", ls="--", ec=GREY)
    arrow(ax, (0.76, 2.55), (0.95, ty + th / 2), color=GREY, ls="--", cs="arc3,rad=-0.2")
    arrow(ax, (1.95, ty + th / 2), (2.15, ty + th / 2), ls="--")
    arrow(ax, (3.05, ty + th / 2), (5.1, ty + th / 2), ls="--")
    ax.text(3.75, ty + th / 2 + 0.06, "teacher bottleneck", ha="center", fontsize=6.2, color=GREY)
    arrow(ax, (5.95, ty + th / 2), (6.12, ty + th / 2), ls="--")
    ax.text(0.95, 3.0, "Teacher branch: pre-trained on complete input, then frozen; used only while "
            "training the student", fontsize=6.6, color=GREY, style="italic")
    # student lane (deployed)
    sy, sh = 0.95, 0.56
    box(ax, 0.95, sy, 1.0, sh, "Available subset\nabsent sequences = 0\ncombination $k\\in\\{1..15\\}$",
        ec=GREY, fs=6.4)
    arrow(ax, (0.76, 1.35), (0.95, sy + sh / 2), color=GREY, cs="arc3,rad=0.2")
    box(ax, 2.15, sy, 0.9, sh, "Student\nencoder $E_s$")
    box(ax, 3.2, sy, 0.72, sh, "Adapter\nBank\n(adapter $k$)", ec=CHAR, lw=1.0)
    box(ax, 4.07, sy - 0.08, 0.88, sh + 0.16, "GARM\ngraph-node\nalignment, cross-\ngraph enhance-\nment, GAT",
        ec=CHAR, lw=1.0, fs=6.2)
    box(ax, 5.1, sy, 0.85, sh, "Student\ndecoder $D_s$")
    box(ax, 6.12, sy, 0.83, sh, "Gate $g$ (Eq. 16)\n$\\rightarrow$ NET/ED/ET\nmasks", ec=CHAR, lw=1.0, fs=6.4)
    arrow(ax, (1.95, sy + sh / 2), (2.15, sy + sh / 2))
    arrow(ax, (3.05, sy + sh / 2), (3.2, sy + sh / 2))
    ax.text(3.125, sy + sh / 2 + 0.05, "GF", fontsize=5.8, ha="center", va="bottom")
    arrow(ax, (3.92, sy + sh / 2), (4.07, sy + sh / 2))
    ax.text(3.995, sy + sh / 2 + 0.05, "CF", fontsize=5.8, ha="center", va="bottom")
    arrow(ax, (2.8, sy + sh), (4.22, sy + sh + 0.08), cs="arc3,rad=-0.42")
    ax.text(3.45, sy + sh + 0.41, "GF", fontsize=5.8, ha="center")
    arrow(ax, (4.95, sy + sh / 2), (5.1, sy + sh / 2))
    arrow(ax, (5.95, sy + sh / 2), (6.12, sy + sh / 2))
    ax.text(6.035, sy + sh / 2 + 0.05, "$S$", fontsize=6.2, ha="center", va="bottom")
    arrow(ax, (2.6, sy), (5.28, sy), color=GREY, lw=0.6, cs="arc3,rad=0.16")
    ax.text(3.95, sy - 0.33, "skip connections", fontsize=6.0, color=GREY, ha="center")
    ax.text(0.95, 0.66, "Student branch (deployed)", fontsize=6.6, color=CHAR, style="italic")
    # LGRM
    box(ax, 5.1, 0.08, 0.85, 0.46, "LGRM presence head\n$\\hat p=\\sigma(\\mathrm{GAP}(q))$ (Eq. 15)",
        fs=6.0, ec=CHAR, lw=1.0)
    arrow(ax, (5.62, sy), (5.62, 0.54))
    ax.text(5.66, 0.72, "$u_2$", fontsize=6.4)
    arrow(ax, (5.95, 0.45), (6.22, sy), cs="arc3,rad=0.3")
    ax.text(6.25, 0.66, "$\\hat{p}$", fontsize=6.6)
    # training-only couplings
    box(ax, 4.15, 1.84, 1.8, 0.42, "BBDM (training only): GSME Gram\nmatching (Eq. 1-2) + discriminator (Eq. 3)",
        ls="--", fs=6.0)
    arrow(ax, (4.62, ty + th / 2), (4.62, 2.26), ls="--")
    arrow(ax, (4.62, sy + sh + 0.08), (4.62, 1.84), ls="--")
    box(ax, 6.12, 1.84, 0.83, 0.42, "$\\mathcal{L}_{mse}$ (Eq. 20)\nstudent vs. teacher", ls="--", fs=6.0)
    arrow(ax, (6.53, ty), (6.53, 2.26), ls="--")
    arrow(ax, (6.53, sy + sh), (6.53, 1.84), ls="--")
    box(ax, 6.32, 0.08, 0.63, 0.46, "$\\mathcal{L}_{seg}$ (ours):\nBCE + soft\nDice vs. GT", ec=EMERALD,
        ls="--", lw=1.1, fs=5.8, color=EMERALD)
    arrow(ax, (6.7, sy), (6.7, 0.54), color=EMERALD, ls="--")
    # legend
    lx, ly = 0.05, 0.08
    ax.plot([lx, lx + 0.25], [ly + 0.42, ly + 0.42], color=CHAR, lw=0.8)
    ax.text(lx + 0.3, ly + 0.42, "inference path", va="center", fontsize=6.2)
    ax.plot([lx, lx + 0.25], [ly + 0.26, ly + 0.26], color=CHAR, lw=0.8, ls="--")
    ax.text(lx + 0.3, ly + 0.26, "training only", va="center", fontsize=6.2)
    ax.plot([lx, lx + 0.25], [ly + 0.1, ly + 0.1], color=EMERALD, lw=1.1, ls="--")
    ax.text(lx + 0.3, ly + 0.1, "our addition", va="center", fontsize=6.2, color=EMERALD)
    save(fig, "fig1_architecture", ["oncoscope/models/adamm/model.py (AdaMMTeacher, AdaMMStudent, joint_loss)",
                                    "oncoscope/inference/adamm_predict.py (gate, decoding)",
                                    "Zhu et al. 2026, Sec. 3 and Eq. 1-20 (arXiv 2509.15017v2)"])


def fig2_pipeline() -> None:
    fig, ax = canvas(7.0, 1.72)
    box(ax, 0.05, 0.62, 1.0, 0.5, "Supplied MRI\nsequences", fc=LIGHT, ec=GREY)
    box(ax, 1.25, 0.62, 1.2, 0.5, "Frozen AdaMM student\n+ LGRM gate (unchanged)", ec=SLATE, lw=1.0)
    box(ax, 2.65, 0.62, 0.95, 0.5, "NET / ED / ET\nmasks", ec=SLATE)
    arrow(ax, (1.05, 0.87), (1.25, 0.87))
    arrow(ax, (2.45, 0.87), (2.65, 0.87))
    xs, w = 3.95, 2.25
    box(ax, xs, 1.25, w, 0.4, "A  unmodified AdaMM output", ec=SLATE, lw=1.1, fs=6.8, align="left")
    box(ax, xs, 0.66, w, 0.46, "B  foreground masking: $F$ = fill_holes($\\cup$ nonzero\n"
        "     supplied sequences); voxels outside $F$ set to background", ec=EMERALD, lw=1.3, fs=6.3,
        align="left")
    box(ax, xs, 0.05, w, 0.48, "C  B + 26-connected component filter: drop core\n"
        "     (NET/ET) < 50 mm$^3$ and edema-only < 250 mm$^3$", ec=SAGE, lw=1.3, fs=6.3, align="left")
    for y in (1.45, 0.89, 0.29):
        arrow(ax, (3.6, 0.87), (xs, y), cs="arc3,rad=0")
    box(ax, 2.65, 0.05, 0.95, 0.38, "foreground $F$", ec=EMERALD, ls="--", fs=6.4, color=EMERALD)
    arrow(ax, (0.55, 0.62), (2.65, 0.24), color=EMERALD, ls="--", lw=0.7, cs="angle,angleA=-90,angleB=180,rad=0")
    arrow(ax, (3.6, 0.3), (xs, 0.74), color=EMERALD, ls="--", lw=0.7)
    arrow(ax, (3.6, 0.18), (xs, 0.18), color=EMERALD, ls="--", lw=0.7)
    box(ax, 6.38, 0.3, 0.57, 1.15, "paired\nmetrics\nvs. GT:\nDice, HD95,\nFP/FN mL,\nlesions", fs=6.0, ec=GREY)
    for y in (1.45, 0.89, 0.29):
        arrow(ax, (xs + w, y), (6.38, min(max(y, 0.42), 1.33)), color=GREY, lw=0.6)
    ax.text(0.05, 1.5, "Refinement removes voxels only;\nit never adds or relabels them.", fontsize=6.3,
            color=GREY, style="italic", va="center")
    save(fig, "fig2_pipeline", ["oncoscope/postprocessing/spatial_refinement.py",
                                "configs/spatial_refinement_protocol.json, configs/spatial_refinement_selected.json"])


def fig3_split() -> None:
    split = json.loads((ROOT / "data/manifests/pretreat_metstobrain_masks_splits.json").read_text())["split"]
    v1 = json.loads((ART / "spatial_refinement/test_summary.json").read_text())["test_patients"]
    v2 = json.loads((ART / "spatial_refinement/confirmatory_v2/summary.json").read_text())["patients"]
    n_tr, n_va, n_te = (len(split[k]) for k in ("train", "val", "test"))
    total = n_tr + n_va + n_te
    fig, ax = canvas(3.35, 1.62)
    x0, W, y, h = 0.05, 3.25, 1.05, 0.3
    segs = [("train", n_tr, "#C9D8CE"), ("val", n_va, "#AEB8C2"), ("test", n_te, "#6F7C88")]
    x = x0
    pos = {}
    for name, n, c in segs:
        w = W * n / total
        ax.add_patch(Rectangle((x, y), w, h, fc=c, ec="white", lw=0.8))
        pos[name] = (x, w)
        x += w
    ax.text(x0 + pos["train"][1] / 2, y + h / 2, f"training {n_tr}", ha="center", va="center", fontsize=7)
    ax.text(pos["val"][0] + pos["val"][1] / 2, y + h + 0.05, f"val. {n_va}", ha="center", fontsize=6.8)
    ax.text(pos["test"][0] + pos["test"][1] / 2, y + h + 0.05, f"test {n_te}", ha="center", fontsize=6.8)
    ax.text(x0, 1.5, f"{total} patients (Pretreat-MetsToBrain-Masks), tumour-volume-stratified split",
            fontsize=6.6, va="bottom")
    # zoom rows
    zy, zh = 0.42, 0.26
    vx, vw = 0.55, 1.15
    ax.add_patch(Rectangle((vx, zy), vw * 8 / n_va, zh, fc=SLATE, ec="white", lw=0.6))
    ax.add_patch(Rectangle((vx + vw * 8 / n_va, zy), vw * (n_va - 8) / n_va, zh, fc="#D5DBE0", ec="white", lw=0.6))
    ax.text(vx + vw * 4 / n_va, zy + zh / 2, "8", ha="center", va="center", fontsize=6.6, color="white")
    ax.text(vx + vw * (8 + n_va) / 2 / n_va, zy + zh / 2, "16", ha="center", va="center", fontsize=6.6)
    tx, tw = 1.95, 1.35
    ax.add_patch(Rectangle((tx, zy), tw * len(v1) / n_te, zh, fc=SAGE, ec="white", lw=0.6))
    ax.add_patch(Rectangle((tx + tw * len(v1) / n_te, zy), tw * len(v2) / n_te, zh, fc=EMERALD, ec="white", lw=0.6))
    ax.text(tx + tw * len(v1) / n_te / 2, zy + zh / 2, f"v1 {len(v1)}", ha="center", va="center", fontsize=6.6)
    ax.text(tx + tw * (len(v1) + len(v2) / 2) / n_te, zy + zh / 2, f"v2 {len(v2)}", ha="center", va="center",
            fontsize=6.6, color="white")
    for (sx, sw), (dx, dw) in ((pos["val"], (vx, vw)), (pos["test"], (tx, tw))):
        ax.plot([sx, dx], [y, zy + zh], color=GREY, lw=0.5)
        ax.plot([sx + sw, dx + dw], [y, zy + zh], color=GREY, lw=0.5)
    ax.text(vx + vw / 2, zy - 0.06, "8: baseline evaluation and v1\ncalibration (6 of them also\nchose the checkpoint)",
            ha="center", va="top", fontsize=6.0)
    ax.text(tx + tw / 2, zy - 0.06, "held out; v1 and v2 disjoint\n(26 and 52 paired cases)", ha="center",
            va="top", fontsize=6.0)
    save(fig, "fig3_split", ["data/manifests/pretreat_metstobrain_masks_splits.json",
                             "artifacts/spatial_refinement/test_summary.json (test_patients)",
                             "artifacts/spatial_refinement/confirmatory_v2/summary.json (patients)"])


# ------------------------------------------------------------------ charts
def fig4_training() -> None:
    t = rows(ART / "adamm_cpu/teacher_training_history.csv")[1:]  # row 0 = 1-epoch probe run
    s = rows(ART / "adamm_cpu/student_corrected_training_history.csv")
    te = [int(r["epoch"]) + 1 for r in t]
    se = [int(r["epoch"]) + 1 for r in s]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.95))
    ax = axs[0]
    ax.plot(te, [num(r["train_loss"]) for r in t], color=SLATE, marker="o", ms=2.5, lw=1, label="train")
    ax.plot(te, [num(r["val_loss"]) for r in t], color=EMERALD, marker="s", ms=2.5, lw=1, label="validation")
    ax.set_title("(a) Teacher: seg. loss (BCE + soft Dice)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_xticks([1, 3, 5, 7, 9, 11])
    ax.legend(frameon=False, loc="upper right")
    ax = axs[1]
    ax.plot(se, [num(r["train_loss"]) for r in s], color=SLATE, marker="o", ms=2.5, lw=1, label="train")
    ax.plot(se, [num(r["val_loss"]) for r in s], color=EMERALD, marker="s", ms=2.5, lw=1, label="validation")
    ax.set_yscale("log")
    ax.set_title("(b) Student: joint loss (Eq. 20 + $\\mathcal{L}_{seg}$)")
    ax.set_xlabel("epoch")
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.legend(frameon=False, loc="upper right")
    ax = axs[2]
    for key, c, lab, mk in (("val_dice_NET", CLS["NET"], "NET", "^"), ("val_dice_ED", "#3A8FC4", "ED", "v"),
                            ("val_dice_ET", "#B5A300", "ET", "D")):
        ax.plot(se, [num(r[key]) for r in s], color=c, lw=0.9, marker=mk, ms=2.2, label=lab)
    ax.plot(se, [num(r["val_dice"]) for r in s], color=CHAR, lw=1.4, label="mean")
    best = max(s, key=lambda r: num(r["val_dice"]))
    ax.axvline(int(best["epoch"]) + 1, color=GREY, lw=0.6, ls=":")
    ax.text(int(best["epoch"]) + 0.6, 0.02, f"best {num(best['val_dice']):.3f}", fontsize=6.2, ha="right", color=GREY)
    ax.set_ylim(0, 0.32)
    ax.set_title("(c) Student: val. Dice, 64$^3$ centre crop")
    ax.set_xlabel("epoch")
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.legend(frameon=False, ncol=2, loc="upper left", columnspacing=0.8, handlelength=1.4)
    for a in axs:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color=LIGHT, lw=0.5)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig4_training", ["artifacts/adamm_cpu/teacher_training_history.csv (rows 2-12; row 1 = probe)",
                                "artifacts/adamm_cpu/student_corrected_training_history.csv"])


MODS = ["T1", "T1Gd", "T2", "FLAIR"]


def present_from_condition(cond: str) -> list[str]:
    if cond == "complete":
        return MODS[:]
    missing = cond.replace("missing_", "").split("_")
    return [m for m in MODS if m not in missing]


def fig5_heatmap() -> None:
    s = rows(ART / "adamm_cpu/student_val_results.csv")
    t = rows(ART / "adamm_cpu/teacher_val_results.csv")
    conds = sorted({r["condition"] for r in s},
                   key=lambda c: (-len(present_from_condition(c)), [m not in present_from_condition(c) for m in MODS]))
    def mean_def(rs, key):
        v = [num(r[key]) for r in rs if math.isfinite(num(r[key]))]
        return (sum(v) / len(v), len(v)) if v else (float("nan"), 0)
    data, ndef = [], []
    for c in conds:
        rs = [r for r in s if r["condition"] == c]
        vals = [mean_def(rs, f"{k}_dice") for k in ("NET", "ED", "ET")]
        data.append([v for v, _ in vals])
        ndef.append([n for _, n in vals])
    tvals = [mean_def(t, f"{k}_dice")[0] for k in ("NET", "ED", "ET")]
    cmap = LinearSegmentedColormap.from_list("em", ["#F4F6F4", "#9CC9B4", EMERALD])
    fig = plt.figure(figsize=(3.35, 3.55))
    nrow = len(conds) + 1
    ax = fig.add_axes([0.32, 0.08, 0.62, 0.82])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(nrow - 0.5 + 0.35, -0.5)
    def cell(ri, ci, v, y):
        col = cmap(min(v / 0.4, 1.0)) if math.isfinite(v) else "white"
        ax.add_patch(Rectangle((ci - 0.5, y - 0.5), 1, 1, fc=col, ec="white", lw=1.0))
        ax.text(ci, y, f"{v:.3f}", ha="center", va="center", fontsize=6.6,
                color="white" if math.isfinite(v) and v > 0.26 else CHAR)
    for ci, v in enumerate(tvals):
        cell(0, ci, v, 0)
    for ri, row in enumerate(data):
        for ci, v in enumerate(row):
            cell(ri + 1, ci, v, ri + 1 + 0.35)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["NET", "ED", "ET"])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    # modality dot matrix
    dx = [-0.105, -0.075, -0.045, -0.015]
    lax = fig.add_axes([0.02, 0.08, 0.30, 0.82])
    lax.set_xlim(0, 1)
    lax.set_ylim(nrow - 0.5 + 0.35, -0.5)
    lax.axis("off")
    for j, m in enumerate(MODS):
        lax.text(0.38 + j * 0.17, -0.85, m, rotation=60, fontsize=6.2, ha="left", va="bottom")
    lax.text(0.02, 0, "Teacher", va="center", fontsize=6.6, weight="bold")
    for j in range(4):
        lax.plot(0.42 + j * 0.17, 0, marker="o", ms=4.4, mfc=CHAR, mec=CHAR, mew=0.6)
    for ri, c in enumerate(conds):
        y = ri + 1 + 0.35
        pres = present_from_condition(c)
        if ri == 0:
            lax.text(0.02, y, "Student", va="center", fontsize=6.6, weight="bold")
        for j, m in enumerate(MODS):
            filled = m in pres
            lax.plot(0.42 + j * 0.17, y, marker="o", ms=4.4, mfc=CHAR if filled else "white", mec=CHAR, mew=0.6)
    del dx
    fig.text(0.63, 0.015, "mean Dice, 8 validation patients (NET: 4 defined)", ha="center", fontsize=6.4, color=GREY)
    save(fig, "fig5_heatmap", ["artifacts/adamm_cpu/student_val_results.csv (120 rows)",
                               "artifacts/adamm_cpu/teacher_val_results.csv (8 rows)"])
    return data, tvals, conds


def fig9_forest() -> None:
    v1 = json.loads((ART / "spatial_refinement/test_summary.json").read_text())
    v2 = json.loads((ART / "spatial_refinement/confirmatory_v2/summary.json").read_text())
    c_vs_a = v1["paired_comparisons"]["C_core50_edema250_vs_A"]
    b_vs_a = v1["paired_comparisons"]["B_vs_A"]
    p2 = v2["primary_patient_cluster_bootstrap"]
    items = [
        ("v1 C vs A (26 cases)", c_vs_a["class_mean_dice"], c_vs_a["WT_fp_volume_mm3"], SAGE),
        ("v1 B vs A (26 cases, exploratory)", b_vs_a["class_mean_dice"], b_vs_a["WT_fp_volume_mm3"], "#9FB7A8"),
        ("v2 B vs A (52 cases, confirmatory)", p2["class_mean_dice"], p2["WT_fp_volume_mm3"], EMERALD),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.75), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})
    ys = [2, 1, 0]
    for ax, key, scale, xlabel, title in ((axs[0], 1, 1.0, "$\\Delta$ class-mean Dice (absolute)", "(a) Dice change"),
                                         (axs[1], 2, 1e-3, "$\\Delta$ WT false-positive volume (mL / case)",
                                          "(b) False-positive volume change")):
        for y, it in zip(ys, items):
            d = it[key]
            ax.plot([d["ci_low"] * scale, d["ci_high"] * scale], [y, y], color=it[3], lw=2.2, solid_capstyle="butt")
            ax.plot(d["mean_diff"] * scale, y, "o", color=it[3], ms=4.5, mec=CHAR, mew=0.5)
        ax.axvline(0, color=CHAR, lw=0.7)
        ax.set_yticks(ys)
        ax.set_ylim(-0.6, 2.6)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticklabels([it[0] for it in items], fontsize=6.6)
    axs[1].set_yticklabels([])
    axs[0].set_xlim(-0.001, 0.004)
    axs[1].set_xlim(-2.6, 0.3)
    # lesion preservation as pooled percentage of all GT lesions
    ax = axs[2]
    bars = [("v1 A", v1["by_config"]["A"], SLATE), ("v1 C", v1["by_config"]["C_core50_edema250"], SAGE),
            ("v2 A", v2["by_config"]["A"], SLATE), ("v2 B", v2["by_config"]["B"], EMERALD)]
    xs = [0, 0.8, 2.0, 2.8]
    for x, (lab, d, c) in zip(xs, bars):
        pct = 100 * d["matched_gt_lesions_total"] / d["gt_lesions_total"]
        ax.bar(x, pct, width=0.7, color=c, ec=CHAR, lw=0.4)
        ax.text(x, pct + 2, f"{d['matched_gt_lesions_total']}\nof {d['gt_lesions_total']}", ha="center",
                fontsize=6.0, linespacing=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in bars], fontsize=6.6)
    ax.set_ylim(0, 100)
    ax.set_ylabel("GT lesions matched (%)")
    ax.set_title("(c) Lesion detection (pooled)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=LIGHT, lw=0.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig9_forest", ["artifacts/spatial_refinement/test_summary.json (paired_comparisons, by_config)",
                              "artifacts/spatial_refinement/confirmatory_v2/summary.json "
                              "(primary_patient_cluster_bootstrap, by_config)"])


# ------------------------------------------------------------- MRI figures
def load_case(pid: str, condition: str):
    lab = nib.load(str(CACHE / f"{pid}__{condition}.nii.gz"))
    meta = json.loads((CACHE / f"{pid}__{condition}.json").read_text())
    assert meta["student_sha256"] == PROTOCOL["model"]["student_sha256"], "cache from another checkpoint"
    masks = label_map_to_masks(np.asarray(lab.dataobj, dtype=np.uint8))
    files = patient_files(DATASET / pid, pid)
    imgs = {m: np.asarray(nib.load(files[m]).dataobj, dtype=np.float32) for m in PROTOCOL["conditions"][condition]}
    flair_all = np.asarray(nib.load(files["FLAIR"]).dataobj, dtype=np.float32)
    gt = convert_pretreat_label_to_onehot(np.asarray(nib.load(files["label"]).dataobj)).astype(np.uint8)
    vox = float(np.prod(spacing_from_affine(lab.affine)))
    return masks, imgs, flair_all, gt, vox


def labels_rgba(masks: np.ndarray) -> np.ndarray:
    rgba = np.zeros(masks.shape[1:] + (4,), dtype=float)
    for i, k in enumerate(("NET", "ED", "ET")):
        c = matplotlib.colors.to_rgb(CLS[k])
        rgba[masks[i] > 0] = (*c, 0.85)
    return rgba


def error_rgba(pred_wt: np.ndarray, gt_wt: np.ndarray) -> np.ndarray:
    rgba = np.zeros(pred_wt.shape + (4,), dtype=float)
    for key, m in (("TP", pred_wt & gt_wt), ("FP", pred_wt & ~gt_wt), ("FN", ~pred_wt & gt_wt)):
        rgba[m] = (*matplotlib.colors.to_rgb(ERR[key]), 0.9)
    return rgba


def show(ax, img2d, overlay=None, window=None, title=None, contour=None, contour_color="white", ls="-"):
    sl = (slice(None), slice(None)) if window is None else window
    base = img2d[sl]
    lo, hi = np.percentile(base[base > 0], [1, 99.5]) if (base > 0).any() else (0, 1)
    ax.imshow(np.rot90(np.clip((base - lo) / max(hi - lo, 1e-6), 0, 1)), cmap="gray", interpolation="nearest")
    if overlay is not None:
        ax.imshow(np.rot90(overlay[sl]), interpolation="nearest")
    if contour is not None and contour[sl].any():
        ax.contour(np.rot90(contour[sl].astype(float)), levels=[0.5], colors=[contour_color], linewidths=0.7,
                   linestyles=ls)
    if title:
        ax.set_title(title, fontsize=6.8, pad=2)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def panel_png(name: str, img2d, overlay=None, window=None, contour=None, contour_color="white", ls="-") -> None:
    PANELS.mkdir(parents=True, exist_ok=True)
    sl = (slice(None), slice(None)) if window is None else window
    h, w = img2d[sl].shape[1], img2d[sl].shape[0]
    f = plt.figure(figsize=(w / 60, h / 60))
    a = f.add_axes([0, 0, 1, 1])
    show(a, img2d, overlay, window, None, contour, contour_color, ls)
    a.set_facecolor("black")
    f.savefig(PANELS / f"{name}.png", dpi=240, facecolor="black")
    plt.close(f)


def crop_window(shape, centre, size=64):
    x0 = min(max(centre[0] - size // 2, 0), shape[0] - size)
    y0 = min(max(centre[1] - size // 2, 0), shape[1] - size)
    return (slice(x0, x0 + size), slice(y0, y0 + size)), (x0, y0)


def brain_window(flair_slice, margin=6):
    xs, ys = np.nonzero(flair_slice > 0)
    return (slice(max(xs.min() - margin, 0), xs.max() + margin), slice(max(ys.min() - margin, 0), ys.max() + margin))


def legend_handles(kind: str):
    if kind == "cls":
        return [Patch(fc=CLS[k], ec="none", label=k) for k in ("NET", "ED", "ET")]
    return [Patch(fc=ERR["TP"], label="true positive"), Patch(fc=ERR["FP"], label="false positive"),
            Patch(fc=ERR["FN"], label="false negative")]


def fig6_baseline_failures() -> list[dict]:
    vr = [r for r in rows(ART / "spatial_refinement/validation_per_case.csv")
          if r["config"] == "A" and r["condition"] == "complete"]
    # Pre-declared rule: (i) largest WT false-positive volume; (ii) largest NET ground-truth volume.
    pick_fp = max(vr, key=lambda r: (num(r["WT_fp_volume_mm3"]), r["patient"]))
    s_rows = [r for r in rows(ART / "adamm_cpu/student_val_results.csv") if r["condition"] == "complete"]
    pick_net = max(s_rows, key=lambda r: (num(r["NET_fn_volume_mm3"]), r["patient"]))
    picks = [(pick_fp["patient"], "largest WT false-positive volume"), (pick_net["patient"], "largest NET volume")]
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.85))
    info = []
    for ri, (pid, why) in enumerate(picks):
        masks, imgs, flair, gt, vox = load_case(pid, "complete")
        pred_wt, gt_wt = masks.any(0), gt.any(0)
        if why.startswith("largest WT"):
            z = int(np.argmax((pred_wt & ~gt_wt).sum(axis=(0, 1))))
        else:
            z = int(np.argmax(gt[0].sum(axis=(0, 1))))
        win = brain_window(flair[:, :, z])
        r = next(x for x in vr if x["patient"] == pid)
        show(axs[ri, 0], flair[:, :, z], window=win, title=f"FLAIR, axial {z}")
        show(axs[ri, 1], flair[:, :, z], labels_rgba(gt[:, :, :, z]), win, "ground truth")
        show(axs[ri, 2], flair[:, :, z], labels_rgba(masks[:, :, :, z]), win, "AdaMM prediction (A)")
        show(axs[ri, 3], flair[:, :, z], error_rgba(pred_wt[:, :, z], gt_wt[:, :, z]), win,
             f"WT errors: Dice {num(r['WT_dice']):.2f}, FP {num(r['WT_fp_volume_mm3']) / 1000:.1f} mL")
        axs[ri, 0].set_ylabel(f"{pid.replace('BraTS-MET-', '').replace('-000', '')}\n({why})", fontsize=6.6)
        axs[ri, 0].yaxis.set_label_coords(-0.06, 0.5)
        for c, (ov, tag) in enumerate(((None, "flair"), (labels_rgba(gt[:, :, :, z]), "gt"),
                                       (labels_rgba(masks[:, :, :, z]), "pred"),
                                       (error_rgba(pred_wt[:, :, z], gt_wt[:, :, z]), "err"))):
            panel_png(f"fig6_case{ri + 1}_{tag}", flair[:, :, z], ov, win)
        info.append({"patient": pid, "reason": why, "axial": z, "WT_dice": num(r["WT_dice"]),
                     "WT_fp_mL": num(r["WT_fp_volume_mm3"]) / 1000,
                     "NET_gt_mm3": float(gt[0].sum() * vox), "NET_pred_vox": int(masks[0].sum())})
    fig.legend(handles=legend_handles("cls") + legend_handles("err"), loc="lower center", ncol=6, frameon=False,
               fontsize=6.6, bbox_to_anchor=(0.5, -0.005), handlelength=1.0, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.6, w_pad=0.3)
    save(fig, "fig6_baseline_failures", ["artifacts/spatial_refinement/validation_per_case.csv (config A, complete)",
                                          "artifacts/adamm_cpu/student_val_results.csv (NET_fn_volume_mm3)",
                                          "data/processed/spatial_refinement_cache/<patient>__complete.nii.gz",
                                          "data/raw/pretreat_metstobrain_masks (FLAIR, seg)"])
    return info


def fig7_v1_lost_lesion() -> dict:
    v1 = json.loads((ART / "spatial_refinement/figures/index.json").read_text())
    entry = next(e for e in (v1 if isinstance(v1, list) else v1.get("figures", []))
                 if e["reason"] == "largest_fn_increase" and e["condition"] == "complete")
    pid, cond = entry["patient"], entry["condition"]
    masks, imgs, flair, gt, vox = load_case(pid, cond)
    cfg = RefinementConfig(name="C_core50_edema250", foreground_mask=True, core_min_volume_mm3=50,
                           edema_min_volume_mm3=250)
    refined, _ = refine_segmentation(masks, anatomical_foreground(imgs.values()), vox, cfg)
    removed = masks.any(0) & ~refined.any(0)
    removed_tp = removed & gt.any(0)
    z = int(np.argmax(removed_tp.sum(axis=(0, 1))))
    xs, ys = np.nonzero(removed_tp[:, :, z])
    win, (x0, y0) = crop_window(flair.shape[:2], (int(xs.mean()), int(ys.mean())), 48)
    pc = {(r["patient"], r["condition"], r["config"]): r for r in rows(ART / "spatial_refinement/test_per_case.csv")}
    a, c = pc[(pid, cond, "A")], pc[(pid, cond, "C_core50_edema250")]
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.95))
    bw = brain_window(flair[:, :, z])
    show(axs[0], flair[:, :, z], error_rgba(masks.any(0)[:, :, z], gt.any(0)[:, :, z]), bw,
         f"A, axial {z} (box = zoom)")
    # zoom box in rotated display coordinates of the brain window
    H = bw[1].stop - bw[1].start
    rx = (x0 - bw[0].start)
    ry = H - (y0 - bw[1].start) - 48
    axs[0].add_patch(Rectangle((rx - 0.5, ry - 0.5), 48, 48, fill=False, ec="white", lw=0.8))
    show(axs[1], flair[:, :, z], labels_rgba(gt[:, :, :, z]), win, "ground truth (zoom)")
    show(axs[2], flair[:, :, z], error_rgba(masks.any(0)[:, :, z], gt.any(0)[:, :, z]), win,
         f"A: WT Dice {num(a['WT_dice']):.3f}")
    show(axs[3], flair[:, :, z], error_rgba(refined.any(0)[:, :, z], gt.any(0)[:, :, z]), win,
         f"C: WT Dice {num(c['WT_dice']):.3f}", contour=removed[:, :, z])
    for ov, tag in ((error_rgba(masks.any(0)[:, :, z], gt.any(0)[:, :, z]), "A"),
                    (error_rgba(refined.any(0)[:, :, z], gt.any(0)[:, :, z]), "C")):
        panel_png(f"fig7_{tag}_zoom", flair[:, :, z], ov, win, contour=removed[:, :, z] if tag == "C" else None)
    panel_png("fig7_A_full", flair[:, :, z], error_rgba(masks.any(0)[:, :, z], gt.any(0)[:, :, z]), bw)
    panel_png("fig7_gt_zoom", flair[:, :, z], labels_rgba(gt[:, :, :, z]), win)
    fig.legend(handles=legend_handles("err") + [Patch(fc="none", ec="black", label="removed by C (outline)")],
               loc="lower center", ncol=4, frameon=False, fontsize=6.6, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.3)
    save(fig, "fig7_v1_lost_lesion", ["artifacts/spatial_refinement/figures/index.json (protocol figure rule)",
                                      "artifacts/spatial_refinement/test_per_case.csv",
                                      f"data/processed/spatial_refinement_cache/{pid}__{cond}.nii.gz",
                                      "oncoscope/postprocessing/spatial_refinement.py (C_core50_edema250)"])
    return {"patient": pid, "condition": cond, "axial": z, "removed_tp_vox_slice": int(removed_tp[:, :, z].sum()),
            "removed_tp_vox_total": int(removed_tp.sum()), "A_WT_dice": num(a["WT_dice"]),
            "C_WT_dice": num(c["WT_dice"]), "A_lesion_tp": a["WT_lesion_tp"], "C_lesion_tp": c["WT_lesion_tp"]}


def fig8_v2_before_after() -> dict:
    v2 = json.loads((ART / "spatial_refinement/confirmatory_v2/summary.json").read_text())
    entry = next(f for f in v2["figures"] if "complete" in f["file"])
    pid, cond = entry["patient"], entry["condition"]
    masks, imgs, flair, gt, vox = load_case(pid, cond)
    fg = anatomical_foreground(imgs.values())
    refined, _ = refine_segmentation(masks, fg, vox, RefinementConfig(name="B", foreground_mask=True))
    removed = masks.any(0) & ~refined.any(0)
    # Same two slices as the protocol's own figure: most voxels removed, and largest GT area.
    z_rm = int(np.argmax(removed.sum(axis=(0, 1))))
    z_gt = int(np.argmax(gt.any(0).sum(axis=(0, 1))))
    xs, ys = np.nonzero(fg[:, :, z_rm] | removed[:, :, z_rm])
    m = 14
    win_rm = (slice(max(xs.min() - m, 0), xs.max() + m), slice(max(ys.min() - m, 0), ys.max() + m))
    win_gt = brain_window(flair[:, :, z_gt])
    pc = {(r["patient"], r["condition"], r["config"]): r
          for r in rows(ART / "spatial_refinement/confirmatory_v2/per_case.csv")}
    a, b = pc[(pid, cond, "A")], pc[(pid, cond, "B")]
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.6))
    for ri, (z, win, lab) in enumerate(((z_rm, win_rm, f"axial {z_rm}: most voxels\nremoved (zoomed)"),
                                         (z_gt, win_gt, f"axial {z_gt}: largest\nground-truth area"))):
        show(axs[ri, 0], flair[:, :, z], None, win, "FLAIR + foreground $F$" if ri == 0 else None,
             contour=fg[:, :, z], contour_color="#7FD3F0")
        show(axs[ri, 1], flair[:, :, z], labels_rgba(gt[:, :, :, z]), win, "ground truth" if ri == 0 else None)
        show(axs[ri, 2], flair[:, :, z], error_rgba(masks.any(0)[:, :, z], gt.any(0)[:, :, z]), win,
             f"A (case FP {num(a['WT_fp_volume_mm3']) / 1000:.1f} mL)" if ri == 0 else None)
        show(axs[ri, 3], flair[:, :, z], error_rgba(refined.any(0)[:, :, z], gt.any(0)[:, :, z]), win,
             f"B (case FP {num(b['WT_fp_volume_mm3']) / 1000:.1f} mL)" if ri == 0 else None,
             contour=removed[:, :, z])
        axs[ri, 0].set_ylabel(lab, fontsize=6.6)
        tag = "rm" if ri == 0 else "gt"
        panel_png(f"fig8_{tag}_fg", flair[:, :, z], None, win, contour=fg[:, :, z], contour_color="#7FD3F0")
        panel_png(f"fig8_{tag}_gt", flair[:, :, z], labels_rgba(gt[:, :, :, z]), win)
        panel_png(f"fig8_{tag}_A", flair[:, :, z], error_rgba(masks.any(0)[:, :, z], gt.any(0)[:, :, z]), win)
        panel_png(f"fig8_{tag}_B", flair[:, :, z], error_rgba(refined.any(0)[:, :, z], gt.any(0)[:, :, z]), win,
                  contour=removed[:, :, z])
    fig.legend(handles=legend_handles("cls") + legend_handles("err") +
               [Patch(fc="none", ec="black", label="removed by B (outline)")],
               loc="lower center", ncol=7, frameon=False, fontsize=6.4, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.0, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=0.4, w_pad=0.3)
    z = z_rm
    save(fig, "fig8_v2_before_after", ["artifacts/spatial_refinement/confirmatory_v2/summary.json (figures rule)",
                                       "artifacts/spatial_refinement/confirmatory_v2/per_case.csv",
                                       f"data/processed/spatial_refinement_cache/{pid}__{cond}.nii.gz"])
    return {"patient": pid, "condition": cond, "axial": [z, z_gt], "removed_vox_total": int(removed.sum()),
            "removed_vox_on_gt_slice": int(removed[:, :, z_gt].sum()),
            "csv_removed_outside_fg": b["removed_outside_foreground_voxels"],
            "A_fp_mL": num(a["WT_fp_volume_mm3"]) / 1000, "B_fp_mL": num(b["WT_fp_volume_mm3"]) / 1000,
            "removed_tp_vox": int((removed & gt.any(0)).sum())}


def main() -> None:
    fig1_architecture()
    fig2_pipeline()
    fig3_split()
    fig4_training()
    fig5_heatmap()
    fig9_forest()
    details = {"fig6": fig6_baseline_failures(), "fig7": fig7_v1_lost_lesion(), "fig8": fig8_v2_before_after()}
    (FIG / "figure_cases.json").write_text(json.dumps(details, indent=1), encoding="utf-8")
    lines = ["# Figure provenance", "", "Generated by `src/make_figures.py` from the artifacts below "
             "(paths relative to the repository root). MRI panels show real FLAIR slices, the dataset's "
             "ground truth and the cached AdaMM masks; nothing is synthesised.", ""]
    for name, src in PROV.items():
        lines.append(f"- **{name}**: " + "; ".join(src))
    lines += ["", "Case details (selection rule, slice, consistency checks): `figure_cases.json`."]
    (FIG / "PROVENANCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(details, indent=1))


if __name__ == "__main__":
    main()
