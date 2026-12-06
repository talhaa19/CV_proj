"""Controlled A/B/C evaluation of validation-calibrated spatial refinement.

Run the phases in order:

    python scripts/run_spatial_refinement_evaluation.py validate
    python scripts/run_spatial_refinement_evaluation.py test
    python scripts/run_spatial_refinement_evaluation.py figures
    python scripts/run_spatial_refinement_evaluation.py report

validateBaseline AdaMM masks for the protocol's 8 validation patients
          (complete and missing-T1Gd) are inferred once and cached. A, B and
          every C grid point are evaluated on them, and the pre-registered
          rule in configs/spatial_refinement_protocol.json picks one
          configuration, frozen in configs/spatial_refinement_selected.json.
test      Refuses to run without that frozen file, or if the protocol changed
          after it was written. Infers and caches the protocol's fixed test
          subset and evaluates A, B and the selected configuration on
          identical patients and conditions, then applies the protocol's
          verdict rule.
figures   Before/after overlays from the cached test masks.
report    experiment_artifact.json (registered with the backend by
          scripts/register_spatial_refinement_experiment.py) and RESULTS.md,
          built only from the files the earlier phases wrote.

Never trains, never changes weights and never touches the backend database.
Baseline masks are cached under data/processed/spatial_refinement_cache/
(gitignored); results go to artifacts/spatial_refinement/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oncoscope.evaluation.metrics import aggregate_metric_rows, lesion_matching_metrics, paired_bootstrap_ci, per_region_voxel_metrics  # noqa: E402
from oncoscope.evaluation.tumor_analytics import spacing_from_affine  # noqa: E402
from oncoscope.postprocessing.spatial_refinement import (  # noqa: E402
    RefinementConfig,
    anatomical_foreground,
    label_map_to_masks,
    masks_to_label_map,
    refine_segmentation,
)
from oncoscope.preprocessing.adamm_transforms import convert_pretreat_label_to_onehot, patient_files  # noqa: E402

DATASET_ROOT = ROOT / "data" / "raw" / "pretreat_metstobrain_masks" / "Pretreat-MetsToBrain-Masks"
PROTOCOL_PATH = ROOT / "configs" / "spatial_refinement_protocol.json"
SELECTED_PATH = ROOT / "configs" / "spatial_refinement_selected.json"
CACHE_DIR = ROOT / "data" / "processed" / "spatial_refinement_cache"
OUT_DIR = ROOT / "artifacts" / "spatial_refinement"
REGIONS = ("NET", "ED", "ET", "WT")
CLASS_REGIONS = ("NET", "ED", "ET")
SUMMARY_KEYS = [
    "class_mean_dice", *(f"{r}_{m}" for r in REGIONS for m in (
        "dice", "iou", "precision", "recall", "hd95_mm", "fp_volume_mm3", "fn_volume_mm3",
        "n_pred_lesions", "lesion_tp", "lesion_fp", "lesion_fn", "lesion_recall",
    )),
    "refinement_latency_s", "inference_latency_s", "removed_components", "removed_outside_foreground_voxels",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_safe(obj):
    """NaN/inf -> null, so the written JSON is strict (the backend serves it)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return json_safe(obj.item())
    return obj


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(data), indent=2, allow_nan=False) + "\n")


def canonical_json_sha256(path: Path) -> str:
    """SHA-256 of the JSON content, not the file bytes: git may rewrite line
    endings on checkout (core.autocrlf), which must not look like an edit."""
    canonical = json.dumps(json.loads(Path(path).read_text()), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_protocol() -> tuple[dict, str]:
    return json.loads(PROTOCOL_PATH.read_text()), canonical_json_sha256(PROTOCOL_PATH)


def protocol_configs(protocol: dict) -> list[RefinementConfig]:
    spec = protocol["configurations"]
    configs = [RefinementConfig(**spec["A"]), RefinementConfig(**spec["B"])]
    grid = spec["C_grid"]
    for core in grid["core_min_volume_mm3"]:
        for edema in grid["edema_min_volume_mm3"]:
            configs.append(RefinementConfig(
                name=f"C_core{core:g}_edema{edema:g}", foreground_mask=grid["foreground_mask"],
                core_min_volume_mm3=float(core), edema_min_volume_mm3=float(edema),
            ))
    return configs


def verify_checkpoints(protocol: dict) -> tuple[Path, Path]:
    model = protocol["model"]
    student, lesion_head = ROOT / model["student"], ROOT / model["lesion_head"]
    for path, expected in ((student, model["student_sha256"]), (lesion_head, model["lesion_head_sha256"])):
        actual = sha256_file(path)
        if actual != expected:
            raise SystemExit(f"{path} has SHA-256 {actual}, protocol expects {expected}; refusing to mix checkpoints")
    return student, lesion_head


def cached_baseline(pid: str, condition: str, protocol: dict, checkpoints: tuple[Path, Path]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Baseline (configuration A) masks for one case: inferred once with the
    deployed inference path, then reused by every configuration and phase."""
    from oncoscope.inference.adamm_predict import run_adamm_inference

    mask_path = CACHE_DIR / f"{pid}__{condition}.nii.gz"
    meta_path = CACHE_DIR / f"{pid}__{condition}.json"
    expected = {
        "patient": pid, "condition": condition,
        "student_sha256": protocol["model"]["student_sha256"],
        "lesion_head_sha256": protocol["model"]["lesion_head_sha256"],
    }
    if mask_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if all(meta.get(k) == v for k, v in expected.items()):
            image = nib.load(str(mask_path))
            return label_map_to_masks(np.asarray(image.dataobj, dtype=np.uint8)), image.affine, meta

    files = patient_files(DATASET_ROOT / pid, pid)
    modality_paths = {m: Path(files[m]) for m in protocol["conditions"][condition]}
    student, lesion_head = checkpoints
    result = run_adamm_inference(checkpoint_path=student, modality_paths=modality_paths, lesion_checkpoint_path=lesion_head)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(masks_to_label_map(result.binary_masks), result.affine), str(mask_path))
    meta = {
        **expected,
        "latency_seconds": result.latency_seconds,
        "missing_modalities": result.missing_modalities,
        "presence_probabilities": None if result.presence_probabilities is None else result.presence_probabilities.tolist(),
        "device": result.device,
        "created": datetime.now(timezone.utc).isoformat(),
    }
    write_json(meta_path, meta)
    return result.binary_masks.astype(np.uint8), result.affine, meta


def load_ground_truth(pid: str) -> np.ndarray:
    label = np.asarray(nib.load(patient_files(DATASET_ROOT / pid, pid)["label"]).dataobj)
    return convert_pretreat_label_to_onehot(label).astype(np.uint8)


def load_modalities(pid: str, modalities: list[str]) -> dict[str, np.ndarray]:
    files = patient_files(DATASET_ROOT / pid, pid)
    return {m: np.asarray(nib.load(files[m]).dataobj, dtype=np.float32) for m in modalities}


def case_metrics(masks: np.ndarray, gt: np.ndarray, voxel_volume_mm3: float, spacing: tuple) -> dict:
    """Per-class and whole-tumor voxel metrics (the project's MONAI-based
    implementation, HD95 in mm from the real spacing) plus lesion metrics."""
    pred4 = np.concatenate([masks, masks.any(axis=0, keepdims=True)]).astype(np.uint8)
    gt4 = np.concatenate([gt, gt.any(axis=0, keepdims=True)]).astype(np.uint8)
    row = per_region_voxel_metrics(pred4, gt4, voxel_volume_mm3, regions=REGIONS, spacing=spacing)
    for i, region in enumerate(REGIONS):
        row.update({f"{region}_{k}": v for k, v in lesion_matching_metrics(pred4[i], gt4[i]).items()})
    finite = [row[f"{c}_dice"] for c in CLASS_REGIONS if math.isfinite(row[f"{c}_dice"])]
    row["class_mean_dice"] = float(np.mean(finite)) if finite else float("nan")
    return row


def evaluate_cohort(phase: str, patients: list[str], protocol: dict, configs: list[RefinementConfig], checkpoints) -> list[dict]:
    rows = []
    for n, pid in enumerate(patients, 1):
        gt = load_ground_truth(pid)
        for condition, present in protocol["conditions"].items():
            started = time.perf_counter()
            masks, affine, meta = cached_baseline(pid, condition, protocol, checkpoints)
            spacing = spacing_from_affine(affine)
            voxel_volume = float(np.prod(spacing))
            images = load_modalities(pid, present)
            t0 = time.perf_counter()
            foreground = anatomical_foreground(images.values())
            foreground_seconds = time.perf_counter() - t0
            metrics_cache: dict[bytes, dict] = {}  # identical refined masks share one metrics computation
            for config in configs:
                if config.name == "A":
                    refined, removed, outside, latency = masks, 0, 0, 0.0
                else:
                    refined, report = refine_segmentation(masks, foreground if config.foreground_mask else None, voxel_volume, config)
                    removed = len(report.removed_components)
                    outside = sum(report.removed_outside_foreground_voxels.values())
                    latency = report.latency_seconds + (foreground_seconds if config.foreground_mask else 0.0)
                digest = hashlib.blake2b(np.ascontiguousarray(refined).tobytes(), digest_size=16).digest()
                if digest not in metrics_cache:
                    metrics_cache[digest] = case_metrics(refined, gt, voxel_volume, spacing)
                rows.append({
                    "phase": phase, "patient": pid, "condition": condition, "config": config.name,
                    "voxel_volume_mm3": voxel_volume, "inference_latency_s": meta["latency_seconds"],
                    "refinement_latency_s": latency, "removed_components": removed,
                    "removed_outside_foreground_voxels": outside, **metrics_cache[digest],
                })
            print(f"[{phase}] {n}/{len(patients)} {pid} {condition}: {len(metrics_cache)} distinct masks, {time.perf_counter() - started:.1f}s", flush=True)
    return rows


def write_rows_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    leading = ["phase", "patient", "condition", "config"]
    fieldnames = leading + sorted({k for r in rows for k in r} - set(leading))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)  # undefined metrics stay "nan"/"inf", as in the earlier evaluation CSVs


def summarize(rows: list[dict], configs: list[str]) -> dict:
    out = {}
    for name in configs:
        subset = [r for r in rows if r["config"] == name]
        out[name] = {"all": aggregate_metric_rows(subset, SUMMARY_KEYS)}
        for condition in sorted({r["condition"] for r in subset}):
            out[name][condition] = aggregate_metric_rows([r for r in subset if r["condition"] == condition], SUMMARY_KEYS)
        out[name]["matched_gt_lesions_total"] = int(sum(r["WT_lesion_tp"] for r in subset))
        out[name]["gt_lesions_total"] = int(sum(r["WT_n_gt_lesions"] for r in subset))
    return out


def _finite_mean(values) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


def apply_selection_rule(rows: list[dict], configs: list[RefinementConfig]) -> tuple[RefinementConfig, list[dict]]:
    by_name = {c.name: [r for r in rows if r["config"] == c.name] for c in configs}
    reference = sum(r["WT_lesion_tp"] for r in by_name["A"])
    trace = []
    for order, config in enumerate(c for c in configs if c.name != "A"):
        subset = by_name[config.name]
        matched = sum(r["WT_lesion_tp"] for r in subset)
        trace.append({
            "config": config.name, "order": order, "matched_gt_lesions": int(matched), "reference_matched_gt_lesions": int(reference),
            "feasible": matched >= reference,
            "mean_class_dice": _finite_mean(r["class_mean_dice"] for r in subset),
            "mean_wt_fp_volume_mm3": _finite_mean(r["WT_fp_volume_mm3"] for r in subset),
        })
    feasible = [t for t in trace if t["feasible"]]
    if not feasible:
        raise SystemExit("no refinement candidate keeps every matched validation lesion; nothing to select")
    best = max(t["mean_class_dice"] for t in feasible)
    tied = [t for t in feasible if best - t["mean_class_dice"] < 0.001]
    chosen = min(tied, key=lambda t: (t["mean_wt_fp_volume_mm3"], t["order"]))
    for t in trace:
        t["selected"] = t is chosen
    return next(c for c in configs if c.name == chosen["config"]), trace


def run_validate(args) -> None:
    protocol, protocol_sha = load_protocol()
    if SELECTED_PATH.exists() and not args.force:
        raise SystemExit(f"{SELECTED_PATH} already freezes a selection; pass --force only to redo the validation phase deliberately")
    checkpoints = verify_checkpoints(protocol)
    configs = protocol_configs(protocol)
    rows = evaluate_cohort("validation", protocol["validation"]["patients"], protocol, configs, checkpoints)
    write_rows_csv(OUT_DIR / "validation_per_case.csv", rows)
    selected, trace = apply_selection_rule(rows, configs)
    summary = {
        "protocol_canonical_sha256": protocol_sha,
        "n_patients": len(protocol["validation"]["patients"]),
        "n_cases": len(rows) // len(configs),
        "selection_trace": trace,
        "selected": selected.name,
        "by_config": summarize(rows, [c.name for c in configs]),
    }
    write_json(OUT_DIR / "validation_summary.json", summary)
    write_json(SELECTED_PATH, {
        "experiment": protocol["experiment"],
        "selected": {"config": selected.to_dict()},
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "protocol_canonical_sha256": protocol_sha,
        "validation_summary_canonical_sha256": canonical_json_sha256(OUT_DIR / "validation_summary.json"),
        "selection_trace": trace,
        "test_verdict": None,
    })
    print(f"Selected {selected.name}; frozen in {SELECTED_PATH}")


def paired_comparison(rows: list[dict], baseline: str, candidate: str) -> dict:
    keyed = {(r["patient"], r["condition"], r["config"]): r for r in rows}
    cases = sorted({(r["patient"], r["condition"]) for r in rows})
    out = {"n_pairs": len(cases)}
    for key in ("class_mean_dice", "WT_dice", "ED_dice", "ET_dice", "WT_fp_volume_mm3", "WT_fn_volume_mm3", "WT_hd95_mm", "WT_precision", "WT_recall", "WT_n_pred_lesions", "WT_lesion_tp"):
        a = [float(keyed[(p, c, baseline)][key]) for p, c in cases]
        b = [float(keyed[(p, c, candidate)][key]) for p, c in cases]
        stats = paired_bootstrap_ci(a, b)
        # Direction-neutral counts: higher is better for Dice, worse for FP volume or HD95.
        stats["n_higher"] = sum(1 for x, y in zip(a, b) if math.isfinite(x) and math.isfinite(y) and y > x)
        stats["n_lower"] = sum(1 for x, y in zip(a, b) if math.isfinite(x) and math.isfinite(y) and y < x)
        out[key] = stats
    out["lost_lesions"] = [
        {"patient": p, "condition": c, "baseline_matched": int(keyed[(p, c, baseline)]["WT_lesion_tp"]), "candidate_matched": int(keyed[(p, c, candidate)]["WT_lesion_tp"])}
        for p, c in cases if keyed[(p, c, candidate)]["WT_lesion_tp"] < keyed[(p, c, baseline)]["WT_lesion_tp"]
    ]
    return out


def verdict(comparison: dict) -> str:
    dice, fp = comparison["class_mean_dice"], comparison["WT_fp_volume_mm3"]
    if comparison["lost_lesions"]:
        return "not supported"
    if dice["ci_low"] > 0 and fp["ci_high"] < 0:
        return "supported"
    if dice["mean_diff"] > 0 and fp["mean_diff"] < 0:
        return "descriptive only"
    return "not supported"


def run_test(args) -> None:
    protocol, protocol_sha = load_protocol()
    if not SELECTED_PATH.exists():
        raise SystemExit("run the validate phase first: no frozen selection exists")
    record = json.loads(SELECTED_PATH.read_text())
    if record["protocol_canonical_sha256"] != protocol_sha:
        raise SystemExit("the protocol changed after the selection was frozen; refusing to evaluate the test subset")
    checkpoints = verify_checkpoints(protocol)
    selected = RefinementConfig(**record["selected"]["config"])
    spec = protocol["configurations"]
    configs = [RefinementConfig(**spec["A"]), RefinementConfig(**spec["B"])]
    if selected.name != "B":
        configs.append(selected)
    rows = evaluate_cohort("test", protocol["test"]["patients"], protocol, configs, checkpoints)
    write_rows_csv(OUT_DIR / "test_per_case.csv", rows)
    comparisons = {f"{c.name}_vs_A": paired_comparison(rows, "A", c.name) for c in configs if c.name != "A"}
    result = verdict(comparisons[f"{selected.name}_vs_A"])
    summary = {
        "protocol_canonical_sha256": protocol_sha,
        "selected": selected.name,
        "test_patients": protocol["test"]["patients"],
        "n_cases": len(rows) // len(configs),
        "by_config": summarize(rows, [c.name for c in configs]),
        "paired_comparisons": comparisons,
        "verdict": result,
    }
    write_json(OUT_DIR / "test_summary.json", summary)
    record["test_verdict"] = {"verdict": result, "test_summary_canonical_sha256": canonical_json_sha256(OUT_DIR / "test_summary.json"), "evaluated_at": datetime.now(timezone.utc).isoformat()}
    write_json(SELECTED_PATH, record)
    print(f"Test verdict for {selected.name}: {result}")


def _overlay(ax, image: np.ndarray, labels: np.ndarray, title: str, removed: np.ndarray | None = None) -> None:
    from matplotlib.colors import ListedColormap

    ax.imshow(np.rot90(image), cmap="gray")
    colors = ListedColormap([(0, 0, 0, 0), (0.86, 0.15, 0.15, 0.75), (0.2, 0.75, 0.3, 0.55), (0.98, 0.82, 0.1, 0.8)])
    ax.imshow(np.rot90(labels), cmap=colors, vmin=0, vmax=3, interpolation="nearest")
    if removed is not None and removed.any():
        ax.contour(np.rot90(removed.astype(float)), levels=[0.5], colors=["#ff2bd6"], linewidths=1.2)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def run_figures(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    protocol, _ = load_protocol()
    record = json.loads(SELECTED_PATH.read_text())
    summary = json.loads((OUT_DIR / "test_summary.json").read_text())
    selected = RefinementConfig(**record["selected"]["config"])
    rows = list(csv.DictReader(open(OUT_DIR / "test_per_case.csv", newline="")))
    keyed = {(r["patient"], r["condition"], r["config"]): r for r in rows}
    checkpoints = verify_checkpoints(protocol)
    figure_dir = OUT_DIR / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for condition in protocol["conditions"]:
        cases = [p for p in protocol["test"]["patients"]]
        fp_gain = {p: float(keyed[(p, condition, "A")]["WT_fp_volume_mm3"]) - float(keyed[(p, condition, selected.name)]["WT_fp_volume_mm3"]) for p in cases}
        fn_cost = {p: float(keyed[(p, condition, selected.name)]["WT_fn_volume_mm3"]) - float(keyed[(p, condition, "A")]["WT_fn_volume_mm3"]) for p in cases}
        picks = [("largest_fp_reduction", max(cases, key=lambda p: (fp_gain[p], p)))]
        worst = max(cases, key=lambda p: (fn_cost[p], p))
        if fn_cost[worst] > 0:
            picks.append(("largest_fn_increase", worst))
        for reason, pid in picks:
            masks, affine, _ = cached_baseline(pid, condition, protocol, checkpoints)
            voxel_volume = float(np.prod(spacing_from_affine(affine)))
            images = load_modalities(pid, protocol["conditions"][condition])
            refined, _ = refine_segmentation(masks, anatomical_foreground(images.values()), voxel_volume, selected)
            removed = masks.any(axis=0) & ~refined.any(axis=0)
            gt = load_ground_truth(pid)
            gt_labels = masks_to_label_map(gt)
            axial = int(np.argmax(removed.sum(axis=(0, 1)))) if removed.any() else int(np.argmax(gt.any(axis=0).sum(axis=(0, 1))))
            fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
            flair = images["FLAIR"][:, :, axial]
            a, c = keyed[(pid, condition, "A")], keyed[(pid, condition, selected.name)]
            _overlay(axes[0], flair, gt_labels[:, :, axial], "Ground truth")
            _overlay(axes[1], flair, masks_to_label_map(masks)[:, :, axial], f"A: AdaMM  (WT Dice {float(a['WT_dice']):.3f}, FP {float(a['WT_fp_volume_mm3']) / 1000:.1f} mL)")
            _overlay(axes[2], flair, masks_to_label_map(refined)[:, :, axial], f"{selected.name}  (WT Dice {float(c['WT_dice']):.3f}, FP {float(c['WT_fp_volume_mm3']) / 1000:.1f} mL)", removed[:, :, axial])
            fig.suptitle(f"{pid}, {condition.replace('_', ' ')}, axial slice {axial}. NET red, ED green, ET yellow; magenta outline = removed by refinement", fontsize=9)
            fig.tight_layout()
            out = figure_dir / f"{condition}_{reason}_{pid}.png"
            fig.savefig(out, dpi=130)
            plt.close(fig)
            written.append({"file": str(out.relative_to(ROOT)).replace("\\", "/"), "patient": pid, "condition": condition, "reason": reason, "axial_slice": axial})
    write_json(OUT_DIR / "figures" / "index.json", {"selected": selected.name, "verdict": summary["verdict"], "figures": written})
    print("\n".join(w["file"] for w in written))


def _fmt(value, digits: int = 3, scale: float = 1.0) -> str:
    return "n/a" if value is None else f"{value * scale:.{digits}f}"


def _metric_table(by_config: dict, names: list[str], condition: str) -> list[str]:
    lines = [
        "| Config | Class-mean Dice | NET Dice | ED Dice | ET Dice | WT Dice | WT IoU | WT precision | WT sensitivity | WT HD95 (mm) | WT FP (mL) | WT FN (mL) | WT components | Lesion sensitivity | Refinement (ms) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in names:
        a = by_config[name][condition]
        lines.append("| " + " | ".join([
            name, _fmt(a["class_mean_dice_mean"]), _fmt(a["NET_dice_mean"]), _fmt(a["ED_dice_mean"]), _fmt(a["ET_dice_mean"]),
            _fmt(a["WT_dice_mean"]), _fmt(a["WT_iou_mean"]), _fmt(a["WT_precision_mean"]), _fmt(a["WT_recall_mean"]),
            _fmt(a["WT_hd95_mm_mean"], 1), _fmt(a["WT_fp_volume_mm3_mean"], 2, 1e-3), _fmt(a["WT_fn_volume_mm3_mean"], 2, 1e-3),
            _fmt(a["WT_n_pred_lesions_mean"], 1), _fmt(a["WT_lesion_recall_mean"]), _fmt(a["refinement_latency_s_mean"], 0, 1e3),
        ]) + " |")
    return lines


def run_report(args) -> None:
    """experiment_artifact.json (registered with the backend) and RESULTS.md,
    built only from the files the earlier phases wrote."""
    protocol, protocol_sha = load_protocol()
    record = json.loads(SELECTED_PATH.read_text())
    validation = json.loads((OUT_DIR / "validation_summary.json").read_text())
    test = json.loads((OUT_DIR / "test_summary.json").read_text())
    figures_index = json.loads((OUT_DIR / "figures" / "index.json").read_text())
    selected = record["selected"]["config"]["name"]
    comparison = test["paired_comparisons"][f"{selected}_vs_A"]
    a_all, s_all = test["by_config"]["A"]["all"], test["by_config"][selected]["all"]
    description = (
        f"Post-processing only (no training, weights unchanged). Selected on 8 validation patients x 2 conditions: {selected}. "
        f"Held-out test subset ({len(test['test_patients'])} patients x complete/missing-T1Gd, {comparison['n_pairs']} paired cases): "
        f"class-mean Dice {_fmt(a_all['class_mean_dice_mean'])} -> {_fmt(s_all['class_mean_dice_mean'])} "
        f"(mean diff {_fmt(comparison['class_mean_dice']['mean_diff'], 4)}, 95% CI {_fmt(comparison['class_mean_dice']['ci_low'], 4)} to {_fmt(comparison['class_mean_dice']['ci_high'], 4)}); "
        f"whole-tumor FP volume {_fmt(a_all['WT_fp_volume_mm3_mean'], 2, 1e-3)} -> {_fmt(s_all['WT_fp_volume_mm3_mean'], 2, 1e-3)} mL; "
        f"matched lesions {test['by_config']['A']['matched_gt_lesions_total']} -> {test['by_config'][selected]['matched_gt_lesions_total']} "
        f"of {test['by_config']['A']['gt_lesions_total']}. Pre-registered verdict: {test['verdict']}."
    )
    write_json(OUT_DIR / "experiment_artifact.json", {
        "experiment": protocol["experiment"],
        "description": description,
        "implementation": {
            "module": "oncoscope/postprocessing/spatial_refinement.py",
            "evaluation": "scripts/run_spatial_refinement_evaluation.py",
            "backend": "POST/GET /api/v1/jobs/{job_id}/refinement; variant=refined on slices, measurements, mesh and exports",
        },
        "protocol_canonical_sha256": protocol_sha,
        "protocol": protocol,
        "selection": record,
        "validation_summary": validation,
        "test_summary": test,
        "figures": figures_index["figures"],
        "per_case_csv": ["artifacts/spatial_refinement/validation_per_case.csv", "artifacts/spatial_refinement/test_per_case.csv"],
    })

    names_val = [t["config"] for t in validation["selection_trace"]]
    lines = [
        "# Spatial refinement: measured results", "",
        f"Generated by `scripts/run_spatial_refinement_evaluation.py report` from the phase outputs. Protocol canonical SHA-256 `{protocol_sha}`.",
        f"Model: deployed AdaMM student `{protocol['model']['student_sha256'][:16]}...`, LGRM gating on, weights unchanged.", "",
        "## Validation grid (8 patients x 2 conditions = 16 cases; used for selection only)", "",
        "| Config | Mean class Dice | Mean WT FP (mL) | Matched lesions (A = reference) | Feasible | Selected |",
        "|---|---|---|---|---|---|",
        f"| A | {_fmt(validation['by_config']['A']['all']['class_mean_dice_mean'])} | {_fmt(validation['by_config']['A']['all']['WT_fp_volume_mm3_mean'], 2, 1e-3)} | {validation['by_config']['A']['matched_gt_lesions_total']} of {validation['by_config']['A']['gt_lesions_total']} | reference | |",
    ]
    for t in validation["selection_trace"]:
        lines.append(f"| {t['config']} | {_fmt(t['mean_class_dice'])} | {_fmt(t['mean_wt_fp_volume_mm3'], 2, 1e-3)} | {t['matched_gt_lesions']} | {'yes' if t['feasible'] else 'no'} | {'**selected**' if t['selected'] else ''} |")
    test_names = list(test["by_config"])
    lines += ["", f"## Held-out test subset ({len(test['test_patients'])} patients, fixed in the protocol before any result)", ""]
    for condition in protocol["conditions"]:
        lines += [f"### {condition}", "", *_metric_table(test["by_config"], test_names, condition), ""]
    lines += ["### Both conditions", "", *_metric_table(test["by_config"], test_names, "all"), ""]
    lines += [
        f"## Paired comparison, {selected} minus A ({comparison['n_pairs']} cases)", "",
        "| Metric | Mean difference | 95% bootstrap CI | Pairs used | Higher | Lower |", "|---|---|---|---|---|---|",
    ]
    for key, stats in comparison.items():
        if isinstance(stats, dict):
            lines.append(f"| {key} | {_fmt(stats['mean_diff'], 4)} | {_fmt(stats['ci_low'], 4)} to {_fmt(stats['ci_high'], 4)} | {stats['n_pairs']} | {stats['n_higher']} | {stats['n_lower']} |")
    lost = comparison["lost_lesions"]
    lines += [
        "", f"Cases that lost a matched lesion: {len(lost)}" + (" (" + ", ".join(f"{x['patient']} {x['condition']}" for x in lost) + ")" if lost else "") + ".",
        f"Undefined WT HD95 (empty prediction or ground truth): A {test['by_config']['A']['all']['WT_hd95_mm_n_undefined_or_infinite']}, {selected} {test['by_config'][selected]['all']['WT_hd95_mm_n_undefined_or_infinite']} of {test['by_config']['A']['all']['WT_hd95_mm_n_total']}.",
        "", f"**Pre-registered verdict: {test['verdict']}.**", "",
        "## Figures", "", *[f"- `{f['file']}`: {f['patient']}, {f['condition']}, {f['reason'].replace('_', ' ')}, axial slice {f['axial_slice']}" for f in figures_index["figures"]], "",
    ]
    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines))
    print(description)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=["validate", "test", "figures", "report"])
    parser.add_argument("--threads", type=int, default=3, help="torch CPU threads (default 3 leaves a core for the live backend)")
    parser.add_argument("--force", action="store_true", help="validate only: overwrite an existing frozen selection")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(args.threads)
    {"validate": run_validate, "test": run_test, "figures": run_figures, "report": run_report}[args.phase](args)


if __name__ == "__main__":
    main()
