"""Image assets for the defense deck that the report figures do not already provide.

Run from the repository root with the project venv (needs the local dataset):

    .venv\\Scripts\\python.exe submission_final\\02_Presentation\\assets\\src\\make_deck_assets.py

Writes into submission_final/02_Presentation/assets/:
  seq_<T1|T1Gd|T2|FLAIR>.png  real axial slices of one patient, one per sequence
  eq_*.png                    equations for the backup slide (matplotlib mathtext, 20 pt at 300 dpi)
  manifest.json               natural size of every image at 300 dpi, plus checks

The patient and slice are the ones the report's Figure 6 picked by a fixed
rule (largest necrotic-core volume among the validation patients), so the
deck shows the same case as the report. No value is typed in.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parents[1]
FIGSRC = ROOT / "submission_final" / "01_Report" / "figures" / "src"
sys.path.insert(0, str(FIGSRC))
import make_figures as mf  # noqa: E402  (shared loaders and the panel style of the report)

CHAR = "#2B2F33"
plt.rcParams.update({"mathtext.fontset": "cm"})
manifest: dict = {"images": {}, "checks": {}}


def record(name: str) -> None:
    w, h = Image.open(OUT / f"{name}.png").size
    manifest["images"][name] = {"px": [w, h], "in_at_300dpi": [round(w / 300, 3), round(h / 300, 3)]}


def panel(name: str, img2d, window) -> None:
    h, w = img2d[window].shape[1], img2d[window].shape[0]
    f = plt.figure(figsize=(w / 60, h / 60))
    a = f.add_axes([0, 0, 1, 1])
    mf.show(a, img2d, None, window)
    a.set_facecolor("black")
    f.savefig(OUT / f"{name}.png", dpi=240, facecolor="black")
    plt.close(f)
    record(name)


def sequences() -> None:
    cases = json.loads((mf.FIG / "figure_cases.json").read_text())["fig6"]
    case = next(c for c in cases if c["reason"] == "largest NET volume")
    pid, z = case["patient"], case["axial"]
    masks, imgs, flair, gt, vox = mf.load_case(pid, "complete")
    win = mf.brain_window(flair[:, :, z])
    for seq in ("T1", "T1Gd", "T2", "FLAIR"):
        panel(f"seq_{seq}", imgs[seq][:, :, z], win)
    manifest["checks"]["sequence_panels"] = {"patient": pid, "axial": z, "sequences": list(imgs)}

    # The report's other Figure 6 case: confirm the slide shows a slice without ground truth,
    # so every coloured voxel on it is a false positive (the deck says so).
    other = next(c for c in cases if c["reason"] == "largest WT false-positive volume")
    m2, _, _, gt2, _ = mf.load_case(other["patient"], "complete")
    zz = other["axial"]
    manifest["checks"]["fig6_case1_slice"] = {
        "patient": other["patient"], "axial": zz,
        "gt_voxels_on_slice": int(gt2.any(0)[:, :, zz].sum()),
        "pred_voxels_on_slice": int(m2.any(0)[:, :, zz].sum()),
        "pred_components_on_slice": int(ndimage.label(m2.any(0)[:, :, zz])[1]),
    }


# Backup slide only: the equations a viva is most likely to ask about.
EQUATIONS = {
    # GARM soft assignment (paper Eq. 6)
    "eq_garm_assign": r"$P_{k,i}=\frac{\exp\left(-\frac{1}{2}\Vert(f_i-\mu_k)\odot\sigma_k^{-1}\Vert_2^2\right)}"
                      r"{\sum_{j=1}^{K}\exp\left(-\frac{1}{2}\Vert(f_i-\mu_j)\odot\sigma_j^{-1}\Vert_2^2\right)}$",
    # BBDM (paper Eqs. 2 and 4)
    "eq_bbdm_gsme": r"$\mathcal{L}_{\mathrm{GSME}}=\frac{1}{4n^2}\sum_{i,j}\left(M^{f}_{i,j}-M^{m}_{i,j}\right)^2$",
    "eq_bbdm_total": r"$\mathcal{L}_{\mathrm{BBDM}}=\lambda\,\mathcal{L}_{\mathrm{adv}}+\theta\,\mathcal{L}_{\mathrm{GSME}},"
                     r"\qquad\lambda=\theta=1$",
    # LGRM gate (paper Eq. 16)
    "eq_lgrm_gate": r"$S^{*}_{i}=\mathbf{1}\left[\hat{p}_{i}>0.5\right]\,S_{i},"
                    r"\qquad i\in\{\mathrm{NET},\mathrm{ED},\mathrm{ET}\}$",
    # Objective: paper Eq. 20 plus our segmentation term (report Eq. 5)
    "eq_joint_ours": r"$\mathcal{L}=\mathcal{L}_{\mathrm{joint}}+\mathcal{L}_{\mathrm{seg}},\qquad "
                     r"\mathcal{L}_{\mathrm{seg}}=\mathcal{L}_{\mathrm{BCE}}+\mathcal{L}_{\mathrm{Dice}}$",
    # Metrics (report Section 8; HD95 as MONAI computes it: larger of the two directed 95th percentiles)
    "eq_dice_iou": r"$\mathrm{Dice}=\frac{2|P\cap G|}{|P|+|G|},\qquad \mathrm{IoU}=\frac{|P\cap G|}{|P\cup G|}$",
    "eq_prec_sens": r"$\mathrm{Precision}=\frac{TP}{TP+FP},\qquad \mathrm{Sensitivity}=\frac{TP}{TP+FN}$",
    "eq_hd95": r"$\mathrm{HD95}=\max\left(P_{95}\,d(\partial P\to\partial G),\ P_{95}\,d(\partial G\to\partial P)\right)$",
}


def equations(fontsize: float = 20) -> None:
    for old in OUT.glob("eq_*.png"):  # clean build: only the equations listed above
        old.unlink()
    for name, tex in EQUATIONS.items():
        f = plt.figure(figsize=(0.01, 0.01))
        f.text(0, 0, tex, fontsize=fontsize, color=CHAR)
        f.savefig(OUT / f"{name}.png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.03)
        plt.close(f)
        record(name)
    manifest["equation_fontsize_pt"] = fontsize


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sequences()
    equations()
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest["checks"], indent=1))
    print(len(manifest["images"]), "images")
