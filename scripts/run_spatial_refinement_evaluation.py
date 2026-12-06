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
confirm   Protocol v2 (configs/spatial_refinement_protocol_v2.json): the
          confirmatory test of B against A on the 26 test patients v1 did not
          use. Refuses to run unless the protocol and this analysis code are
          committed unchanged and pushed to origin/main, and runs only once.
          Writes artifacts/spatial_refinement/confirmatory_v2/.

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
import subprocess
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
PROTOCOL_V2_PATH = ROOT / "configs" / "spatial_refinement_protocol_v2.json"
OUT_DIR_V2 = OUT_DIR / "confirmatory_v2"
# Code that produces protocol v2's numbers; it must be committed unchanged before the run.
V2_ANALYSIS_CODE = (
    "scripts/run_spatial_refinement_evaluation.py",
    "oncoscope/postprocessing/spatial_refinement.py",
    "oncoscope/evaluation/metrics.py",
    "oncoscope/inference/adamm_predict.py",
)
V2_KEYS = (
    "class_mean_dice", "WT_fp_volume_mm3", "WT_fn_volume_mm3", "WT_dice", "WT_hd95_mm",
    "WT_precision", "WT_recall", "WT_n_pred_lesions", "WT_lesion_tp",
)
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


def lost_lesion_details(masks: np.ndarray, refined: np.ndarray, foreground: np.ndarray, gt: np.ndarray, voxel_volume: float, config: RefinementConfig) -> list[dict]:
    """Ground-truth whole-tumor lesions (6-connected, as in the lesion
    metrics) that the AdaMM prediction overlaps and the refined prediction
    does not, with the AdaMM components (26-connected, as in the filter) that
    covered them and why those were removed."""
    from scipy import ndimage

    gt_labels, n_gt = ndimage.label(gt.any(axis=0))
    pred_a, pred_r = masks.any(axis=0), refined.any(axis=0)
    components, _ = ndimage.label(pred_a & foreground, structure=np.ones((3, 3, 3), dtype=bool))
    lost = []
    for lesion in range(1, n_gt + 1):
        region = gt_labels == lesion
        if not (pred_a & region).any() or (pred_r & region).any():
            continue
        covering = []
        for comp in np.unique(components[region & pred_a & foreground]):
            comp_mask = components == comp
            has_core = bool(masks[0][comp_mask].any() or masks[2][comp_mask].any())
            volume = float(comp_mask.sum() * voxel_volume)
            covering.append({
                "kind": "core" if has_core else "edema_only", "volume_mm3": volume,
                "threshold_mm3": config.core_min_volume_mm3 if has_core else config.edema_min_volume_mm3,
            })
        lost.append({
            "gt_volume_mm3": float(region.sum() * voxel_volume),
            "gt_voxels_by_class": {name: int(gt[i][region].sum()) for i, name in enumerate(("NET", "ED", "ET"))},
            "overlap_outside_foreground_only": not covering,
            "covering_components": covering,
        })
    return lost


def _repo_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def figure_picks(keyed: dict, patients: list[str], condition: str, config_name: str) -> list[tuple[str, str]]:
    """The cases drawn for one condition, by a fixed rule: the largest false-positive reduction
    and, if any case's false-negative volume rose, the largest increase."""
    fp_gain = {p: float(keyed[(p, condition, "A")]["WT_fp_volume_mm3"]) - float(keyed[(p, condition, config_name)]["WT_fp_volume_mm3"]) for p in patients}
    fn_cost = {p: float(keyed[(p, condition, config_name)]["WT_fn_volume_mm3"]) - float(keyed[(p, condition, "A")]["WT_fn_volume_mm3"]) for p in patients}
    picks = [("largest_fp_reduction", max(patients, key=lambda p: (fp_gain[p], p)))]
    worst = max(patients, key=lambda p: (fn_cost[p], p))
    if fn_cost[worst] > 0:
        picks.append(("largest_fn_increase", worst))
    return picks


def render_case_figure(pid: str, condition: str, reason: str, protocol: dict, checkpoints, config: RefinementConfig,
                       keyed: dict, figure_dir: Path, case_label: str) -> dict:
    """FLAIR with ground truth, A and `config` side by side; voxels `config` removed outlined."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    masks, affine, _ = cached_baseline(pid, condition, protocol, checkpoints)
    voxel_volume = float(np.prod(spacing_from_affine(affine)))
    images = load_modalities(pid, protocol["conditions"][condition])
    foreground = anatomical_foreground(images.values()) if config.foreground_mask else None
    refined, _ = refine_segmentation(masks, foreground, voxel_volume, config)
    removed = masks.any(axis=0) & ~refined.any(axis=0)
    gt = load_ground_truth(pid)
    gt_labels, a_labels, r_labels = masks_to_label_map(gt), masks_to_label_map(masks), masks_to_label_map(refined)
    # Row 1: for the false-negative case, the slice where refinement removed the most
    # true-positive voxels, zoomed on them; otherwise the slice where it removed the most.
    # Row 2: the largest ground-truth area, to show whether the main lesion survived.
    removed_tp = removed & gt.any(axis=0)
    slices = []  # (why, axial slice, zoom centre or None)
    if reason == "largest_fn_increase" and removed_tp.any():
        axial = int(np.argmax(removed_tp.sum(axis=(0, 1))))
        xs, ys = np.nonzero(removed_tp[:, :, axial])
        slices.append(("most true-positive voxels removed, zoomed", axial, (int(xs.mean()), int(ys.mean()))))
    elif removed.any():
        slices.append(("most voxels removed", int(np.argmax(removed.sum(axis=(0, 1)))), None))
    gt_slice = int(np.argmax(gt.any(axis=0).sum(axis=(0, 1))))
    if not slices or slices[0][1] != gt_slice:
        slices.append(("largest ground-truth area", gt_slice, None))
    a, c = keyed[(pid, condition, "A")], keyed[(pid, condition, config.name)]
    fig, axes = plt.subplots(len(slices), 3, figsize=(10.5, 3.7 * len(slices)), squeeze=False)
    for row_axes, (why, axial, centre) in zip(axes, slices):
        window = (slice(None), slice(None))
        if centre is not None:  # 64 x 64 voxel window around the removed true positives
            x0 = min(max(centre[0] - 32, 0), gt.shape[1] - 64)
            y0 = min(max(centre[1] - 32, 0), gt.shape[2] - 64)
            window = (slice(x0, x0 + 64), slice(y0, y0 + 64))
        flair = images["FLAIR"][:, :, axial][window]
        _overlay(row_axes[0], flair, gt_labels[:, :, axial][window], f"Ground truth, axial {axial}\n{why}")
        _overlay(row_axes[1], flair, a_labels[:, :, axial][window], f"A: AdaMM\ncase WT Dice {float(a['WT_dice']):.3f}, FP {float(a['WT_fp_volume_mm3']) / 1000:.1f} mL")
        _overlay(row_axes[2], flair, r_labels[:, :, axial][window], f"{config.name}\ncase WT Dice {float(c['WT_dice']):.3f}, FP {float(c['WT_fp_volume_mm3']) / 1000:.1f} mL", removed[:, :, axial][window])
    fig.suptitle(f"{pid}, {condition.replace('_', ' ')}, {case_label}. NET red, ED green, ET yellow; magenta outline = removed by refinement", fontsize=9)
    fig.tight_layout()
    figure_dir.mkdir(parents=True, exist_ok=True)
    out = figure_dir / f"{condition}_{reason}_{pid}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return {"file": _repo_path(out), "patient": pid, "condition": condition, "reason": reason, "axial_slices": [s for _, s, _ in slices]}


def run_figures(args) -> None:
    protocol, _ = load_protocol()
    record = json.loads(SELECTED_PATH.read_text())
    summary = json.loads((OUT_DIR / "test_summary.json").read_text())
    selected = RefinementConfig(**record["selected"]["config"])
    rows = list(csv.DictReader(open(OUT_DIR / "test_per_case.csv", newline="")))
    keyed = {(r["patient"], r["condition"], r["config"]): r for r in rows}
    checkpoints = verify_checkpoints(protocol)
    written = [
        render_case_figure(pid, condition, reason, protocol, checkpoints, selected, keyed, OUT_DIR / "figures", "held-out test case")
        for condition in protocol["conditions"]
        for reason, pid in figure_picks(keyed, protocol["test"]["patients"], condition, selected.name)
    ]
    write_json(OUT_DIR / "figures" / "index.json", {"selected": selected.name, "verdict": summary["verdict"], "figures": written})
    print("\n".join(w["file"] for w in written))

    # Every test case where the selected configuration matched fewer lesions than A.
    lost_cases = []
    for condition in protocol["conditions"]:
        for pid in protocol["test"]["patients"]:
            a_tp, s_tp = int(float(keyed[(pid, condition, "A")]["WT_lesion_tp"])), int(float(keyed[(pid, condition, selected.name)]["WT_lesion_tp"]))
            if s_tp >= a_tp:
                continue
            masks, affine, _ = cached_baseline(pid, condition, protocol, checkpoints)
            voxel_volume = float(np.prod(spacing_from_affine(affine)))
            foreground = anatomical_foreground(load_modalities(pid, protocol["conditions"][condition]).values())
            refined, _ = refine_segmentation(masks, foreground, voxel_volume, selected)
            lost_cases.append({
                "patient": pid, "condition": condition, "matched_lesions_A": a_tp, "matched_lesions_selected": s_tp,
                "lesions_overlapped_by_A_but_not_by_selected": lost_lesion_details(masks, refined, foreground, load_ground_truth(pid), voxel_volume, selected),
            })
    write_json(OUT_DIR / "lost_lesions.json", {"selected": selected.name, "cases": lost_cases})
    print(f"lost_lesions.json: {len(lost_cases)} cases")


def patient_cluster_bootstrap(rows: list[dict], baseline: str, candidate: str, key: str, n_boot: int = 1000, seed: int = 42) -> dict:
    """Paired difference (candidate - baseline) with patients, not cases, as
    the resampling unit, because each patient contributes a complete and a
    missing-T1Gd case that are not independent. A post-hoc check in protocol
    v1; the pre-registered primary interval in protocol v2."""
    keyed = {(r["patient"], r["condition"], r["config"]): r for r in rows}
    patients = sorted({r["patient"] for r in rows})
    conditions = sorted({r["condition"] for r in rows})
    diffs = {}
    for p in patients:
        pairs = [(float(keyed[(p, c, baseline)][key]), float(keyed[(p, c, candidate)][key])) for c in conditions]
        diffs[p] = [b - a for a, b in pairs if math.isfinite(a) and math.isfinite(b)]
    pooled = [d for p in patients for d in diffs[p]]
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = [d for i in rng.integers(0, len(patients), len(patients)) for d in diffs[patients[i]]]
        if sample:
            means.append(float(np.mean(sample)))
    return {
        "mean_diff": float(np.mean(pooled)) if pooled else float("nan"),
        "ci_low": float(np.quantile(means, 0.025)) if means else float("nan"),
        "ci_high": float(np.quantile(means, 0.975)) if means else float("nan"),
        "n_patients": len(patients), "n_cases": len(pooled), "n_boot": n_boot, "seed": seed,
    }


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
    test_rows = list(csv.DictReader(open(OUT_DIR / "test_per_case.csv", newline="")))
    lost_lesions = json.loads((OUT_DIR / "lost_lesions.json").read_text())
    post_hoc = {
        "note": "Post-hoc sensitivity check added after the protocol was frozen; it does not change the pre-registered verdict.",
        "patient_cluster_bootstrap": {key: patient_cluster_bootstrap(test_rows, "A", selected, key) for key in ("class_mean_dice", "WT_dice", "WT_fp_volume_mm3", "WT_fn_volume_mm3")},
    }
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
        "lost_lesions": lost_lesions,
        "post_hoc": post_hoc,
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
        f"## Lesions lost by {selected} on the test subset", "",
        "Ground-truth whole-tumor lesions that the AdaMM prediction overlaps and the refined prediction does not "
        "(`lost_lesions.json`). The one-to-one matched count can drop by more than this, because removing a component can also change which lesion another component is matched to.", "",
        "| Patient | Condition | Matched, A -> selected | Lesion volume (mm³) | Lesion voxels NET/ED/ET | AdaMM component(s) covering it, removed |",
        "|---|---|---|---|---|---|",
        *[
            f"| {case['patient']} | {case['condition']} | {case['matched_lesions_A']} -> {case['matched_lesions_selected']} | {lesion['gt_volume_mm3']:.0f} | "
            f"{lesion['gt_voxels_by_class']['NET']}/{lesion['gt_voxels_by_class']['ED']}/{lesion['gt_voxels_by_class']['ET']} | "
            + ("outside the foreground" if lesion["overlap_outside_foreground_only"] else ", ".join(f"{c['kind'].replace('_', '-')} {c['volume_mm3']:.0f} mm³ (< {c['threshold_mm3']:g})" for c in lesion["covering_components"])) + " |"
            for case in lost_lesions["cases"] for lesion in case["lesions_overlapped_by_A_but_not_by_selected"]
        ], "",
        f"## Post-hoc check: patients as the resampling unit ({selected} minus A)", "",
        "Added after the protocol was frozen and not part of the verdict. Each test patient contributes two cases; "
        "resampling the 13 patients (both conditions together, 1000 resamples, seed 42) instead of the 26 cases accounts for that.", "",
        "| Metric | Mean difference | 95% CI, patients resampled |", "|---|---|---|",
        *[f"| {key} | {_fmt(s['mean_diff'], 4)} | {_fmt(s['ci_low'], 4)} to {_fmt(s['ci_high'], 4)} |" for key, s in post_hoc["patient_cluster_bootstrap"].items()], "",
        "## Figures", "", *[f"- `{f['file']}`: {f['patient']}, {f['condition']}, {f['reason'].replace('_', ' ')}, axial slices {', '.join(map(str, f['axial_slices']))}" for f in figures_index["figures"]], "",
    ]
    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(description)


# ------------------------------------------------------------ protocol v2 ---

def remaining_test_patients(split: dict, protocol_v1: dict) -> list[str]:
    """Every test patient protocol v1 did not use, sorted."""
    used = set(protocol_v1["test"]["patients"]) | set(protocol_v1["validation"]["patients"])
    return [p for p in sorted(split["split"]["test"]) if p not in used]


def check_v2_patients(protocol: dict) -> list[str]:
    """The protocol's patient list must be exactly the split's test patients that v1 did not use."""
    split = json.loads((ROOT / protocol["split"]["path"]).read_text())
    if split["hash"] != protocol["split"]["hash"]:
        raise SystemExit("the split's hash differs from the one in protocol v2")
    v1_path = ROOT / protocol["relation_to_v1"]["protocol_v1"]
    if canonical_json_sha256(v1_path) != protocol["relation_to_v1"]["protocol_v1_canonical_sha256"]:
        raise SystemExit("protocol v1 changed; protocol v2's patients are defined relative to it")
    expected = remaining_test_patients(split, json.loads(v1_path.read_text()))
    if protocol["patients"]["list"] != expected or protocol["patients"]["n"] != len(expected):
        raise SystemExit("protocol v2's patient list is not sorted(split.test) minus v1's patients")
    return expected


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def verify_preregistration(protocol_path: Path, code_paths) -> dict:
    """Protocol v2 counts as pre-registered only if it and the code that analyses it are
    committed unchanged, and both commits are already on origin/main."""
    rel = protocol_path.relative_to(ROOT).as_posix()
    dirty = _git("status", "--porcelain", "--", rel, *code_paths)
    if dirty:
        raise SystemExit(f"uncommitted changes; commit and push them before the confirmatory run:\n{dirty}")
    protocol_commit = _git("log", "-1", "--format=%H", "--", rel)
    if not protocol_commit:
        raise SystemExit(f"{rel} has never been committed")
    head = _git("rev-parse", "HEAD")
    for commit in (protocol_commit, head):
        if "origin/main" not in _git("branch", "-r", "--contains", commit).split():
            raise SystemExit(f"commit {commit[:12]} is not on origin/main yet; push it before the confirmatory run")
    return {
        "protocol_commit": protocol_commit,
        "protocol_committed_at": _git("show", "-s", "--format=%cI", protocol_commit),
        "code_commit": head,
    }


def _digits(key: str) -> int:
    """Decimals for a difference: volumes, distances and counts need fewer than scores."""
    return 1 if key.endswith(("_mm3", "_mm", "_lesions", "_tp")) else 4


def _v2_results_markdown(summary: dict, protocol: dict) -> str:
    reg, by = summary["preregistration"], summary["by_config"]
    conditions = list(protocol["conditions"])
    lines = [
        "# Spatial refinement, protocol v2: confirmatory test of foreground masking", "",
        "Generated by `scripts/run_spatial_refinement_evaluation.py confirm`. Protocol "
        f"`configs/spatial_refinement_protocol_v2.json`, canonical SHA-256 `{summary['protocol_canonical_sha256']}`, "
        f"committed in `{reg['protocol_commit'][:12]}` at {reg['protocol_committed_at']}; analysis code at "
        f"`{reg['code_commit'][:12]}`; run started {summary['run_started_at']}.", "",
        f"B (predictions outside the anatomical foreground removed, nothing else) against A (AdaMM unchanged) on "
        f"{len(summary['patients'])} test patients no earlier step had used, with and without T1Gd: {summary['n_cases']} paired cases. "
        "Model, inference and metrics as in protocol v1.", "",
    ]
    for condition in conditions:
        lines += [f"## {condition}", "", *_metric_table(by, ["A", "B"], condition), ""]
    lines += ["## Both conditions", "", *_metric_table(by, ["A", "B"], "all"), ""]
    primary = summary["primary_patient_cluster_bootstrap"]
    boot = protocol["primary_analysis"]
    lines += [
        f"## Primary analysis: B minus A, patients resampled ({boot['n_boot']} resamples, seed {boot['seed']})", "",
        "| Metric | Mean difference | 95% CI | Patients | Cases used |", "|---|---|---|---|---|",
        *[f"| {key} | {_fmt(s['mean_diff'], _digits(key))} | {_fmt(s['ci_low'], _digits(key))} to {_fmt(s['ci_high'], _digits(key))} | {s['n_patients']} | {s['n_cases']} |" for key, s in primary.items()], "",
    ]
    lesion = summary["lesion_constraint"]
    lines += [
        f"Matched ground-truth lesions: A {by['A']['matched_gt_lesions_total']}, B {by['B']['matched_gt_lesions_total']} of {by['A']['gt_lesions_total']}. "
        f"Cases where B matched fewer lesions than A: {len(lesion['cases_losing_lesions'])}"
        + (" (" + ", ".join(f"{x['patient']} {x['condition']}" for x in lesion["cases_losing_lesions"]) + ")" if lesion["cases_losing_lesions"] else "") + ".",
        f"Cases where B removed nothing: {len(summary['cases_where_B_removed_nothing'])} of {summary['n_cases']}.", "",
        f"**Pre-registered verdict: {summary['verdict']}.**", "",
        "## Secondary: per condition, patients resampled", "",
        "| Condition | Class-mean Dice difference (95% CI) | WT FP volume difference, mm³ (95% CI) |", "|---|---|---|",
        *[
            f"| {c} | {_fmt(s['class_mean_dice']['mean_diff'], 4)} ({_fmt(s['class_mean_dice']['ci_low'], 4)} to {_fmt(s['class_mean_dice']['ci_high'], 4)}) "
            f"| {_fmt(s['WT_fp_volume_mm3']['mean_diff'], 1)} ({_fmt(s['WT_fp_volume_mm3']['ci_low'], 1)} to {_fmt(s['WT_fp_volume_mm3']['ci_high'], 1)}) |"
            for c, s in summary["primary_by_condition"].items()
        ], "",
        "## Secondary: cases resampled, as in protocol v1 (1000 resamples, seed 42)", "",
        "| Metric | Mean difference | 95% CI | Pairs used | Higher | Lower |", "|---|---|---|---|---|---|",
        *[
            f"| {key} | {_fmt(s['mean_diff'], _digits(key))} | {_fmt(s['ci_low'], _digits(key))} to {_fmt(s['ci_high'], _digits(key))} | {s['n_pairs']} | {s['n_higher']} | {s['n_lower']} |"
            for key, s in summary["secondary_case_level_bootstrap"].items() if isinstance(s, dict)
        ], "",
        "## Figures", "",
        *[f"- `{f['file']}`: {f['patient']}, {f['condition']}, {f['reason'].replace('_', ' ')}, axial slices {', '.join(map(str, f['axial_slices']))}" for f in summary["figures"]], "",
    ]
    return "\n".join(lines)


def run_confirm(args) -> None:
    """Protocol v2, run once: B against A on the 26 test patients v1 did not use."""
    protocol = json.loads(PROTOCOL_V2_PATH.read_text())
    protocol_sha = canonical_json_sha256(PROTOCOL_V2_PATH)
    summary_path = OUT_DIR_V2 / "summary.json"
    if summary_path.exists():
        raise SystemExit(f"{summary_path} exists: protocol v2 runs once. Remove it only deliberately, and record why with the results.")
    registration = verify_preregistration(PROTOCOL_V2_PATH, V2_ANALYSIS_CODE)
    patients = check_v2_patients(protocol)
    checkpoints = verify_checkpoints(protocol)
    spec, boot = protocol["configurations"], protocol["primary_analysis"]
    a_config, b_config = RefinementConfig(**spec["A"]), RefinementConfig(**spec["B"])
    started = datetime.now(timezone.utc).isoformat()

    rows = evaluate_cohort("confirmatory_v2", patients, protocol, [a_config, b_config], checkpoints)
    write_rows_csv(OUT_DIR_V2 / "per_case.csv", rows)
    primary = {key: patient_cluster_bootstrap(rows, "A", "B", key, boot["n_boot"], boot["seed"]) for key in V2_KEYS}
    by_condition = {
        c: {key: patient_cluster_bootstrap([r for r in rows if r["condition"] == c], "A", "B", key, boot["n_boot"], boot["seed"]) for key in V2_KEYS}
        for c in protocol["conditions"]
    }
    case_level = paired_comparison(rows, "A", "B")
    lost = case_level["lost_lesions"]
    result = verdict({"class_mean_dice": primary["class_mean_dice"], "WT_fp_volume_mm3": primary["WT_fp_volume_mm3"], "lost_lesions": lost})

    keyed = {(r["patient"], r["condition"], r["config"]): r for r in rows}
    lost_details = []
    for case in lost:
        masks, affine, _ = cached_baseline(case["patient"], case["condition"], protocol, checkpoints)
        voxel_volume = float(np.prod(spacing_from_affine(affine)))
        foreground = anatomical_foreground(load_modalities(case["patient"], protocol["conditions"][case["condition"]]).values())
        refined, _ = refine_segmentation(masks, foreground, voxel_volume, b_config)
        lost_details.append({**case, "lesions": lost_lesion_details(masks, refined, foreground, load_ground_truth(case["patient"]), voxel_volume, b_config)})
    figures = [
        render_case_figure(pid, condition, reason, protocol, checkpoints, b_config, keyed, OUT_DIR_V2 / "figures", "held-out test case, protocol v2")
        for condition in protocol["conditions"]
        for reason, pid in figure_picks(keyed, patients, condition, "B")
    ]
    summary = {
        "experiment": protocol["experiment"],
        "protocol_canonical_sha256": protocol_sha,
        "preregistration": registration,
        "run_started_at": started,
        "run_finished_at": datetime.now(timezone.utc).isoformat(),
        "patients": patients,
        "n_cases": len(rows) // 2,
        "by_config": summarize(rows, ["A", "B"]),
        "primary_patient_cluster_bootstrap": primary,
        "primary_by_condition": by_condition,
        "secondary_case_level_bootstrap": case_level,
        "lesion_constraint": {"holds": not lost, "cases_losing_lesions": lost, "details": lost_details},
        "cases_where_B_removed_nothing": [
            {"patient": p, "condition": c} for p in patients for c in protocol["conditions"]
            if keyed[(p, c, "B")]["removed_outside_foreground_voxels"] == 0
        ],
        "figures": figures,
        "verdict": result,
    }
    write_json(summary_path, summary)
    (OUT_DIR_V2 / "RESULTS.md").write_text(_v2_results_markdown(json.loads(summary_path.read_text()), protocol), encoding="utf-8")
    by, dice, fp = summary["by_config"], primary["class_mean_dice"], primary["WT_fp_volume_mm3"]
    description = (
        f"Protocol v2, pre-registered in commit {registration['protocol_commit'][:12]}: foreground masking only (B) against AdaMM (A) "
        f"on {len(patients)} test patients no earlier step had used x complete/missing-T1Gd ({summary['n_cases']} paired cases). "
        f"Class-mean Dice difference {_fmt(dice['mean_diff'], 4)} (95% CI, patients resampled, {_fmt(dice['ci_low'], 4)} to {_fmt(dice['ci_high'], 4)}); "
        f"whole-tumor FP volume difference {_fmt(fp['mean_diff'], 2, 1e-3)} mL ({_fmt(fp['ci_low'], 2, 1e-3)} to {_fmt(fp['ci_high'], 2, 1e-3)}); "
        f"matched lesions {by['A']['matched_gt_lesions_total']} -> {by['B']['matched_gt_lesions_total']} of {by['A']['gt_lesions_total']}. "
        f"Pre-registered verdict: {result}."
    )
    write_json(OUT_DIR_V2 / "experiment_artifact.json", {
        "experiment": protocol["experiment"],
        "description": description,
        "protocol_canonical_sha256": protocol_sha,
        "protocol": protocol,
        "summary": json.loads(summary_path.read_text()),
        "per_case_csv": _repo_path(OUT_DIR_V2 / "per_case.csv"),
    })
    print(description)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=["validate", "test", "figures", "report", "confirm"])
    parser.add_argument("--threads", type=int, default=3, help="torch CPU threads (default 3 leaves a core for the live backend)")
    parser.add_argument("--force", action="store_true", help="validate only: overwrite an existing frozen selection")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(args.threads)
    {"validate": run_validate, "test": run_test, "figures": run_figures, "report": run_report, "confirm": run_confirm}[args.phase](args)


if __name__ == "__main__":
    main()
