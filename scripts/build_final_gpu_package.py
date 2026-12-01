"""Builds OncoScope3D_Final_GPU_Package.zip: a 2-3GB, self-contained Colab
upload package for the missing-modality distillation GPU cycle.

Unlike scripts/build_drive_training_package.py (the existing ~4.7GB package:
ALL 484 labeled patients, no subsetting -- kept as-is, referenced as this
package's "optional full-dataset execution mode"), this script selects a
SUBSET of the frozen `train` split to fit a hard byte budget, while always
including every `val` and `test` patient in full. This is a packaging
decision about which files to physically ship, not a new data split: the
original train/val/test membership (data/manifests/msd_task01_splits.json,
hash e0a597e6...) is read, never altered, and the subset-of-train selected
here stays a subset of `train` -- no val/test patient is ever excluded or
exchanged for a train patient.

Train-subset selection is deterministic and stratified by the same
tumor-volume tertile boundaries the original split itself used
(`strata_tertile_bounds_mm3`), seeded, and selected by sorted patient ID
before shuffling (same convention as oncoscope.data_acquisition.splits) --
never by measured model performance on those patients.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "artifacts" / "m2c"
OUTPUT_ZIP = OUTPUT_DIR / "OncoScope3D_Final_GPU_Package.zip"

DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour"
SPLITS_PATH = PROJECT_ROOT / "data" / "manifests" / "msd_task01_splits.json"
TUMOR_STATS_PATH = PROJECT_ROOT / "data" / "manifests" / "m1_tumor_stats.json"
PATIENT_MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "msd_task01_patient_manifest.json"
SUBSET_MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "m2c_gpu_package_subset_manifest.json"
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "checkpoints" / "monai_brats_mri_segmentation"
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "OncoScope3D_Final_GPU_Training.ipynb"

HARD_CAP_BYTES = 3_000_000_000
TARGET_BYTES = 2_700_000_000  # leave real headroom below the hard cap, not aimed at the ceiling
OVERHEAD_RESERVE_BYTES = 60_000_000  # code/docs/checkpoint/notebook/manifests, measured below but reserved up front for the search
SEED = 42

CODE_INCLUDE_DIRS = ["oncoscope", "configs", "docs"]
CODE_INCLUDE_FILES = [".gitignore", "CLAUDE.md", "README.md", "requirements.txt"]
RESULTS_GLOBS = ["artifacts/m2b/*.csv", "artifacts/m2b/*.json"]
STORE_SUFFIXES = {".gz", ".nii", ".pt"}
EXCLUDE_DIR_NAMES = {"__pycache__", ".pytest_cache", "m2a", "m2c"}


def is_real_nifti(path: Path) -> bool:
    return path.name.startswith("BRATS_") and not path.name.startswith("._")


def load_json(path: Path):
    return json.loads(path.read_text())


def build_subset_selection() -> dict:
    """Returns {"val": [...all...], "test": [...all...], "train_included": [...subset...],
    "train_excluded": [...rest...], "strata_debug": {...}}."""
    splits = load_json(SPLITS_PATH)["split"]
    tumor_stats = load_json(TUMOR_STATS_PATH)
    tertile_bounds = load_json(SPLITS_PATH)["strata_tertile_bounds_mm3"]

    val_ids = list(splits["val"])
    test_ids = list(splits["test"])
    train_ids = list(splits["train"])

    def stratum_of(pid: str) -> str:
        vol = tumor_stats[pid]["tumor_volume_mm3"]
        if vol <= tertile_bounds[0]:
            return "low"
        if vol <= tertile_bounds[1]:
            return "mid"
        return "high"

    patient_bytes = patient_file_sizes()
    guaranteed_bytes = sum(patient_bytes[pid] for pid in val_ids + test_ids)
    budget_for_train = TARGET_BYTES - OVERHEAD_RESERVE_BYTES - guaranteed_bytes
    if budget_for_train <= 0:
        raise RuntimeError(
            f"val+test alone ({guaranteed_bytes:,} bytes) plus overhead reserve "
            f"({OVERHEAD_RESERVE_BYTES:,}) already exceeds the target budget ({TARGET_BYTES:,}) -- "
            "cannot fit any train patients. This did not happen in practice (see the printed "
            "sizes at build time) but is checked explicitly rather than assumed."
        )

    by_stratum: dict[str, list[str]] = {"low": [], "mid": [], "high": []}
    for pid in train_ids:
        by_stratum[stratum_of(pid)].append(pid)

    # Proportional, seeded, deterministic: shuffle each stratum (sorted first, so the
    # shuffle is reproducible regardless of dict/filesystem iteration order -- same
    # convention as oncoscope.data_acquisition.splits.stratified_patient_split),
    # then round-robin one patient at a time across strata (in proportion to stratum
    # size) until the budget is spent. Round-robin (not "fill stratum 1 completely,
    # then 2, then 3") keeps the included subset proportionally stratified at every
    # budget size, not just at the final one.
    for stratum in by_stratum:
        shuffled = sorted(by_stratum[stratum])
        random.Random(SEED).shuffle(shuffled)
        by_stratum[stratum] = shuffled

    cursors = {s: 0 for s in by_stratum}
    train_included: list[str] = []
    used_bytes = 0
    progressed = True
    while progressed:
        progressed = False
        for stratum in ("low", "mid", "high"):
            ids = by_stratum[stratum]
            c = cursors[stratum]
            if c >= len(ids):
                continue
            pid = ids[c]
            size = patient_bytes[pid]
            if used_bytes + size > budget_for_train:
                continue
            train_included.append(pid)
            used_bytes += size
            cursors[stratum] += 1
            progressed = True

    train_included_set = set(train_included)
    train_excluded = [pid for pid in train_ids if pid not in train_included_set]

    return {
        "val": val_ids,
        "test": test_ids,
        "train_included": sorted(train_included, key=lambda p: train_ids.index(p)),
        "train_excluded": train_excluded,
        "train_included_bytes": used_bytes,
        "guaranteed_bytes": guaranteed_bytes,
        "budget_for_train": budget_for_train,
        "strata_sizes": {s: len(v) for s, v in by_stratum.items()},
        "strata_included_counts": {s: cursors[s] for s in by_stratum},
    }


_PATIENT_BYTES_CACHE: dict[str, int] | None = None


def patient_file_sizes() -> dict[str, int]:
    global _PATIENT_BYTES_CACHE
    if _PATIENT_BYTES_CACHE is not None:
        return _PATIENT_BYTES_CACHE
    manifest = load_json(PATIENT_MANIFEST_PATH)
    out = {}
    for entry in manifest:
        pid = entry["patient_id"]
        image_path = PROJECT_ROOT / entry["modality_paths"]["FLAIR"]  # single 4D file, same path for all 4 modality keys
        mask_path = PROJECT_ROOT / entry["mask_path"]
        out[pid] = image_path.stat().st_size + mask_path.stat().st_size
    _PATIENT_BYTES_CACHE = out
    return out


def verify_no_leakage(selection: dict, original_splits: dict) -> None:
    val, test, train_inc = set(selection["val"]), set(selection["test"]), set(selection["train_included"])
    assert val == set(original_splits["val"]), "val subset must equal the full original val split"
    assert test == set(original_splits["test"]), "test subset must equal the full original test split"
    assert train_inc.issubset(set(original_splits["train"])), "train subset escaped the original train split"
    assert not (val & test) and not (val & train_inc) and not (test & train_inc), "cross-split leakage in subset selection"


def write_subset_manifest(selection: dict, patient_bytes: dict[str, int]) -> Path:
    manifest = load_json(PATIENT_MANIFEST_PATH)
    by_id = {e["patient_id"]: e for e in manifest}
    parent_hash = load_json(SPLITS_PATH)["hash"]

    def entry_for(pid: str, split_label: str) -> dict:
        m = by_id[pid]
        return {
            "patient_id": pid, "split": split_label, "bytes": patient_bytes[pid],
            "sha256_image": m["sha256"]["image"], "sha256_label": m["sha256"]["label"],
        }

    doc = {
        "parent_split_hash": parent_hash,
        "note": "This subset NEVER redefines train/val/test membership -- it only chooses which "
                "`train` patients are physically included in this one 2-3GB package. val and test "
                "are always included in full. See docs/handoff/ for the scientific results this "
                "package exists to extend (missing-FLAIR / Gaussian-noise findings).",
        "dataset_license": "CC-BY-SA 4.0 (see dataset.json 'licence' field, included in this package)",
        "val": [entry_for(p, "val") for p in selection["val"]],
        "test": [entry_for(p, "test") for p in selection["test"]],
        "train_included": [entry_for(p, "train") for p in selection["train_included"]],
        "train_excluded_count": len(selection["train_excluded"]),
        "train_excluded_ids": selection["train_excluded"],
        "summary": {
            "val_count": len(selection["val"]), "test_count": len(selection["test"]),
            "train_included_count": len(selection["train_included"]),
            "train_excluded_count": len(selection["train_excluded"]),
            "train_included_bytes": selection["train_included_bytes"],
            "guaranteed_val_test_bytes": selection["guaranteed_bytes"],
            "strata_sizes_full_train": selection["strata_sizes"],
            "strata_included_counts": selection["strata_included_counts"],
        },
    }
    SUBSET_MANIFEST_PATH.write_text(json.dumps(doc, indent=2))
    return SUBSET_MANIFEST_PATH


def iter_code_files():
    for rel_dir in CODE_INCLUDE_DIRS:
        base = PROJECT_ROOT / rel_dir
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if any(part in EXCLUDE_DIR_NAMES for part in path.parts):
                continue
            yield path, path.relative_to(PROJECT_ROOT)
    for rel_file in CODE_INCLUDE_FILES:
        path = PROJECT_ROOT / rel_file
        if path.exists():
            yield path, Path(rel_file)
    # data/manifests as a whole (frozen originals + the new subset manifest), scripts/, notebooks/
    for rel_dir in ["data/manifests", "scripts"]:
        base = PROJECT_ROOT / rel_dir
        for path in base.rglob("*"):
            if path.is_file() and not any(part in EXCLUDE_DIR_NAMES for part in path.parts):
                yield path, path.relative_to(PROJECT_ROOT)
    if NOTEBOOK_PATH.exists():
        yield NOTEBOOK_PATH, NOTEBOOK_PATH.relative_to(PROJECT_ROOT)
    for glob in RESULTS_GLOBS:
        for path in PROJECT_ROOT.glob(glob):
            yield path, path.relative_to(PROJECT_ROOT)
    if CHECKPOINT_DIR.exists():
        for path in CHECKPOINT_DIR.rglob("*"):
            if path.is_file():
                yield path, path.relative_to(PROJECT_ROOT)


def iter_patient_dataset_files(patient_ids: set[str]):
    for sub in ["imagesTr", "labelsTr"]:
        base = DATASET_DIR / sub
        for path in sorted(base.glob("*.nii.gz")):
            if is_real_nifti(path) and path.stem.replace(".nii", "") in patient_ids:
                yield path, Path("data/raw/msd_task01/Task01_BrainTumour") / sub / path.name
    yield DATASET_DIR / "dataset.json", Path("data/raw/msd_task01/Task01_BrainTumour/dataset.json")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    original_splits = load_json(SPLITS_PATH)["split"]

    selection = build_subset_selection()
    verify_no_leakage(selection, original_splits)
    patient_bytes = patient_file_sizes()
    manifest_path = write_subset_manifest(selection, patient_bytes)
    print(f"subset manifest written: {manifest_path}")
    print(
        f"val={len(selection['val'])} test={len(selection['test'])} "
        f"train_included={len(selection['train_included'])} train_excluded={len(selection['train_excluded'])}"
    )

    all_included_ids = set(selection["val"]) | set(selection["test"]) | set(selection["train_included"])
    dataset_files = list(iter_patient_dataset_files(all_included_ids))
    code_files = list(iter_code_files())

    n_images = sum(1 for p, arc in dataset_files if "imagesTr" in arc.parts)
    n_labels = sum(1 for p, arc in dataset_files if "labelsTr" in arc.parts)
    print(f"dataset files to package: {n_images} imagesTr + {n_labels} labelsTr + dataset.json")
    print(f"code/config/doc/manifest/script/notebook/checkpoint/results files: {len(code_files)}")

    with zipfile.ZipFile(OUTPUT_ZIP, "w", allowZip64=True) as zf:
        for path, arcname in code_files:
            compress = zipfile.ZIP_STORED if path.suffix in STORE_SUFFIXES else zipfile.ZIP_DEFLATED
            zf.write(path, Path("oncoscope3d") / arcname, compress_type=compress)
        for path, arcname in dataset_files:
            compress = zipfile.ZIP_STORED if path.suffix in STORE_SUFFIXES else zipfile.ZIP_DEFLATED
            zf.write(path, Path("oncoscope3d") / arcname, compress_type=compress)

    size_bytes = OUTPUT_ZIP.stat().st_size
    print("computing sha256 (reads the whole zip once)...")
    sha256 = hashlib.sha256()
    with open(OUTPUT_ZIP, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha256.update(chunk)

    print(f"zip path: {OUTPUT_ZIP}")
    print(f"zip size: {size_bytes:,} bytes ({size_bytes / 1e9:.3f} GB)")
    print(f"zip sha256: {sha256.hexdigest()}")
    if size_bytes > HARD_CAP_BYTES:
        raise RuntimeError(f"zip size {size_bytes:,} exceeds the hard cap of {HARD_CAP_BYTES:,} bytes")

    with zipfile.ZipFile(OUTPUT_ZIP) as zf:
        names = zf.namelist()
        assert not any("imagesTs" in n for n in names), "unlabeled challenge images leaked into the package"
        assert not any(n.endswith(".tar") for n in names), "the redundant source archive leaked into the package"
        assert not any("._BRATS" in n for n in names), "macOS junk files leaked into the package"
        assert sum(1 for n in names if "/imagesTr/" in n) == len(all_included_ids)
        assert sum(1 for n in names if "/labelsTr/" in n) == len(all_included_ids)
        assert any(n.endswith("model.pt") for n in names), "checkpoint missing from package"
        assert any(n.endswith("dataset.json") for n in names)
    print("exclusion/inclusion spot-checks passed.")
    print(json.dumps({"sha256": sha256.hexdigest(), "size_bytes": size_bytes, **selection["strata_included_counts"]}))


if __name__ == "__main__":
    main()
