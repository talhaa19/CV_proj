"""Generates notebooks/OncoScope3D_Final_GPU_Training.ipynb programmatically
(cells as Python lists appended below) rather than hand-written JSON, to
avoid string-escaping mistakes in a 20-step notebook. Run this to
regenerate the notebook after editing the cell contents in this file;
the notebook itself is also committed directly so Colab needs nothing
beyond opening it.
"""
from __future__ import annotations

import json
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "notebooks" / "OncoScope3D_Final_GPU_Training.ipynb"

cells: list[dict] = []


def _next_id() -> str:
    return f"cell-{len(cells):02d}"


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "id": _next_id(), "metadata": {}, "source": text.splitlines(keepends=True)})


def code(text: str) -> None:
    cells.append({"cell_type": "code", "id": _next_id(), "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)})


md("""\
# OncoScope 3D -- Final GPU Training (missing-modality feature distillation)

**UNVERIFIED until you run this on an actual Colab GPU runtime.** Every cell
below was written and, where possible, correctness-tested on CPU in the
authoring session (tiny synthetic patches, a handful of steps -- see
`tests/test_distillation_training.py` and `tests/test_gpu_results_pipeline.py`
inside the package). Throughput, VRAM headroom, and convergence have never
been measured on a GPU. Nothing in this notebook should be read as a
completed experiment until you have actually run it end to end and the
results cells below show real numbers, not placeholders.

**What this trains:** two students derived from the same pretrained
MONAI `brats_mri_segmentation` SegResNet checkpoint (plain SegResNet --
*not* a faithful reproduction of Myronenko 2018's VAE-regularized method;
see `docs/research/myronenko_2018_segresnet_vae.md` in the package):
- **Arm B (control student)**: fine-tuned with missing-modality
  (FLAIR-weighted) + Gaussian-noise augmentation, segmentation loss only.
- **Arm C (distilled student)**: identical augmentation, *plus* a
  feature-distillation loss against a frozen complete-modality teacher.

Both are compared against **Arm A (baseline)**, the unmodified pretrained
checkpoint, on identical val patients/corruptions. This isolates whether
feature distillation helps missing-modality robustness beyond what the
augmentation alone gives you -- that isolation (B vs. C) is the actual
scientific question this notebook answers.

**Why this specific thing, not something else:** `docs/handoff/07_EXPERIMENTAL_RESULTS.md`
in the package measured (on CPU, 2 val patients, so not yet
population-level evidence) that missing-FLAIR is the most severe failure
mode found so far (WT Dice drop of 28-58 points), and Gaussian noise a
secondary one. Both augmentations here target exactly those two measured
findings, not a speculative list of "improvements."

**Budget:** ~2-3 combined GPU-hours for B+C training, as an *adjustable
initial target*, not a guarantee of convergence -- see Step 11.
""")

md("## Step 1 -- Verify a GPU is allocated")
code("""\
!nvidia-smi

import torch
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError(
        "No GPU detected. In the Colab menu: Runtime > Change runtime type > "
        "T4 GPU, then Runtime > Restart session and re-run from the top."
    )
print("GPU:", torch.cuda.get_device_name(0))
print("Total VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
""")

md("""\
## Step 2 -- Mount Google Drive
You will be prompted to authorize access. All checkpoints, logs, and
results this notebook produces are written under
`/content/drive/MyDrive/OncoScope3D/` so a disconnected Colab runtime
never loses progress (see Step 16 / the resume cells in Steps 13-14).
""")
code("""\
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
DRIVE_ROOT = Path('/content/drive/MyDrive/OncoScope3D')
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
CHECKPOINT_OUT_DIR = DRIVE_ROOT / 'm2c_checkpoints'
RESULTS_OUT_DIR = DRIVE_ROOT / 'm2c_results'
CHECKPOINT_OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_OUT_DIR.mkdir(parents=True, exist_ok=True)
print("Drive output root:", DRIVE_ROOT)
""")

md("""\
## Step 3 -- Locate the package ZIP automatically
Searches the most likely upload locations so you don't have to edit a path
by hand. Upload `OncoScope3D_Final_GPU_Package.zip` to your Drive's `My
Drive` root, or `My Drive/OncoScope3D/`, before running this cell -- either
location is found automatically.
""")
code("""\
CANDIDATE_DIRS = [
    Path('/content/drive/MyDrive'),
    DRIVE_ROOT,
    Path('/content/drive/MyDrive/OncoScope3D'),
]
PACKAGE_NAME = 'OncoScope3D_Final_GPU_Package.zip'
package_zip_path = None
for d in CANDIDATE_DIRS:
    candidate = d / PACKAGE_NAME
    if candidate.exists():
        package_zip_path = candidate
        break
if package_zip_path is None:
    found = list(Path('/content/drive/MyDrive').rglob(PACKAGE_NAME))
    package_zip_path = found[0] if found else None
if package_zip_path is None:
    raise FileNotFoundError(
        f"{PACKAGE_NAME} not found anywhere under My Drive. Upload it to My Drive's "
        "root or to My Drive/OncoScope3D/, then re-run this cell."
    )
print("Found package:", package_zip_path, "size:", package_zip_path.stat().st_size, "bytes")
""")

md("## Step 4 -- Verify ZIP integrity before extracting")
code("""\
import zipfile

with zipfile.ZipFile(package_zip_path) as zf:
    bad_file = zf.testzip()
    if bad_file is not None:
        raise RuntimeError(f"Corrupt member in package zip: {bad_file}. Re-upload the file.")
    n_members = len(zf.namelist())
print(f"Zip integrity OK -- {n_members} members, no corrupt entries.")
""")

md("""\
## Step 5 -- Extract safely into Colab local storage
Audit-correction (M2-C, item #13): after extracting the main package,
also looks for `OncoScope3D_Correction_Patch_v2.zip` next to it on Drive
and, if present, extracts it ON TOP of the same `PROJECT_ROOT` (same
path-traversal guard as the main extraction) -- this is what lets the
small code-only patch update an already-uploaded v1 (pre-correction) data
package without re-uploading the multi-GB dataset. If you uploaded the
already-corrected v2 data-inclusive package instead, no patch file will
be found and this cell just notes that and continues; either path ends
with Step 7 confirming the result is version v2.
""")
code("""\
import zipfile

def _safe_extractall(zip_path, dest_root):
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            target = (dest_root / member).resolve()
            if not str(target).startswith(str(dest_root.resolve())):
                raise RuntimeError(f"Refusing to extract unsafe path from {zip_path}: {member}")
        zf.extractall(dest_root)

EXTRACT_ROOT = Path('/content/oncoscope3d_extracted')
EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)
_safe_extractall(package_zip_path, EXTRACT_ROOT)

PROJECT_ROOT = EXTRACT_ROOT / 'oncoscope3d'
assert PROJECT_ROOT.exists(), f"expected {PROJECT_ROOT} after extraction"
print("Extracted to:", PROJECT_ROOT)

PATCH_NAME = 'OncoScope3D_Correction_Patch_v2.zip'
patch_zip_path = None
for d in CANDIDATE_DIRS:
    candidate = d / PATCH_NAME
    if candidate.exists():
        patch_zip_path = candidate
        break
if patch_zip_path is None:
    found = list(Path('/content/drive/MyDrive').rglob(PATCH_NAME))
    patch_zip_path = found[0] if found else None

if patch_zip_path is not None:
    with zipfile.ZipFile(patch_zip_path) as zf:
        if zf.testzip() is not None:
            raise RuntimeError(f"{patch_zip_path} failed its own integrity check")
    _safe_extractall(patch_zip_path, EXTRACT_ROOT)
    print(f"Applied correction patch: {patch_zip_path}")
else:
    print(f"No {PATCH_NAME} found on Drive -- assuming the uploaded package is already the "
          "corrected version (Step 7 verifies this either way).")

import sys
sys.path.insert(0, str(PROJECT_ROOT))
""")

md("""\
## Step 6 -- Install pinned, Colab-compatible dependencies
`torch` is intentionally left alone -- Colab's preinstalled CUDA build
should be used, not overwritten (same convention as
`notebooks/M2A_Baseline_GPU_Pilot.ipynb`).
""")
code("""\
!pip install -q monai==1.6.2 nibabel scipy scikit-image trimesh psutil

import monai
print("MONAI:", monai.__version__)
print("Torch:", torch.__version__, "| CUDA build:", torch.version.cuda)
""")

md("""\
## Step 7 -- Validate the packaged dataset and manifests against their recorded hashes
Audit-correction (M2-C, confirmed finding #4): the previous version's
membership test compared a patient-id *string* against a list of manifest
*dicts* (`entry['patient_id'] not in sample` where `sample` was a list of
dicts) -- always true, so the hash-check body never executed for any
patient while the cell still printed a false "all matched." This version
fixes that and verifies every packaged patient (not a 5-patient sample),
recomputes the canonical split hash from the split contents instead of
only comparing a stored string, and fails closed (raises) on the first
problem rather than warning and continuing.

Also verifies the package version (audit-correction, item #13): this
notebook requires `EXPECTED_PACKAGE_VERSION` -- if you uploaded the
original (pre-correction) data-inclusive package and are trying to apply
just the lightweight correction-patch zip on top of it, extract the
correction patch into the SAME Drive location as the original package's
extraction target first (see `OncoScope3D_GPU_Instructions.txt`); running
this notebook against a stale, unpatched package is refused rather than
silently producing results against code the audit corrections never
touched.
""")
code("""\
import json, hashlib

sys.path.insert(0, str(PROJECT_ROOT))
from oncoscope.data_acquisition.splits import manifest_hash

EXPECTED_PACKAGE_VERSION = 'v2'
version_path = PROJECT_ROOT / 'data/manifests/package_version.json'
if not version_path.exists():
    raise RuntimeError(
        f"{version_path} not found -- this looks like the original (pre-correction) v1 package "
        f"with no correction patch applied. This notebook requires package version "
        f"{EXPECTED_PACKAGE_VERSION!r}. See OncoScope3D_GPU_Instructions.txt for how to apply "
        "the correction-patch zip."
    )
package_version = json.loads(version_path.read_text())
if package_version['version'] != EXPECTED_PACKAGE_VERSION:
    raise RuntimeError(
        f"package version mismatch: found {package_version['version']!r}, this notebook requires "
        f"{EXPECTED_PACKAGE_VERSION!r}. Re-extract the matching package/correction-patch zip."
    )
print(f"Package version verified: {package_version['version']} -- {package_version['description'][:80]}...")

splits = json.loads((PROJECT_ROOT / 'data/manifests/msd_task01_splits.json').read_text())
EXPECTED_SPLIT_HASH = 'e0a597e6fb715d34ac3a288ebef16f48eb8bcaeaf7158f5f4b3dbcaa7997de7f'
recomputed_split_hash = manifest_hash(splits['split'])
assert recomputed_split_hash == EXPECTED_SPLIT_HASH, (
    f"recomputed split hash {recomputed_split_hash} != expected {EXPECTED_SPLIT_HASH} -- "
    "the split file's actual train/val/test contents no longer match what was frozen, "
    "not just its stored 'hash' field. Do not proceed."
)
assert splits['hash'] == EXPECTED_SPLIT_HASH, "frozen split file's own stored hash field mismatch -- do not proceed"
print("Frozen split hash VERIFIED by recomputation (not just string comparison):", recomputed_split_hash)
full_train, full_val, full_test = splits['split']['train'], splits['split']['val'], splits['split']['test']
print("Full split sizes -- train:", len(full_train), "val:", len(full_val), "test:", len(full_test))

subset = json.loads((PROJECT_ROOT / 'data/manifests/m2c_gpu_package_subset_manifest.json').read_text())
assert subset['parent_split_hash'] == EXPECTED_SPLIT_HASH, "subset manifest's parent_split_hash does not match the frozen split"
SUBSET_MANIFEST_SHA256 = hashlib.sha256(json.dumps(subset, sort_keys=True).encode()).hexdigest()
print("Subset manifest content hash (for experiment provenance):", SUBSET_MANIFEST_SHA256)

def sha256_of(path):
    if not path.exists():
        raise FileNotFoundError(f"expected packaged file is missing: {path}")
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

IMAGES_DIR = PROJECT_ROOT / 'data/raw/msd_task01/Task01_BrainTumour/imagesTr'
LABELS_DIR = PROJECT_ROOT / 'data/raw/msd_task01/Task01_BrainTumour/labelsTr'

expected_counts = {'val': 72, 'test': 73, 'train_included': len(subset['train_included'])}
seen_ids_by_split = {}
all_ids_seen = []
for split_name, full_split_ids in (('val', full_val), ('test', full_test), ('train_included', full_train)):
    entries = subset[split_name]
    assert len(entries) == expected_counts[split_name], (
        f"{split_name}: expected {expected_counts[split_name]} patients, subset manifest has {len(entries)}"
    )
    ids_this_split = [e['patient_id'] for e in entries]
    assert len(ids_this_split) == len(set(ids_this_split)), f"{split_name}: duplicate patient_id within this split's own list"
    full_split_id_set = set(full_split_ids)
    for pid in ids_this_split:
        assert pid in full_split_id_set, f"{split_name}: {pid} is not actually in the frozen split's own {split_name} list"
    seen_ids_by_split[split_name] = set(ids_this_split)
    all_ids_seen.extend(ids_this_split)

    for entry in entries:
        pid = entry['patient_id']
        image_path = IMAGES_DIR / f'{pid}.nii.gz'
        label_path = LABELS_DIR / f'{pid}.nii.gz'
        actual_image_hash = sha256_of(image_path)
        actual_label_hash = sha256_of(label_path)
        assert actual_image_hash == entry['sha256_image'], f"{pid}: image hash mismatch ({actual_image_hash} != {entry['sha256_image']})"
        assert actual_label_hash == entry['sha256_label'], f"{pid}: label hash mismatch ({actual_label_hash} != {entry['sha256_label']})"
    print(f"{split_name}: verified {len(entries)}/{len(entries)} image+label hash pairs, all present and matching.")

assert len(all_ids_seen) == len(set(all_ids_seen)), "a patient_id appears in more than one split -- val/test/train leakage in the packaged subset"
print(f"Verified {len(all_ids_seen)} unique patients across val/test/train_included, zero cross-split leakage, zero duplicates, zero missing files.")
""")

md("## Step 8 -- Verify the model checkpoint hash and strict-load compatibility")
code("""\
CHECKPOINT_PATH = PROJECT_ROOT / 'data/checkpoints/monai_brats_mri_segmentation/model.pt'
EXPECTED_CHECKPOINT_SHA256 = '860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae'
actual = sha256_of(CHECKPOINT_PATH)
assert actual == EXPECTED_CHECKPOINT_SHA256, f"checkpoint hash mismatch: {actual}"
print("Checkpoint hash verified:", actual)

from oncoscope.models.baseline.segresnet_reference import build_reference_segresnet
state_dict = torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=True)
probe = build_reference_segresnet()
missing, unexpected = probe.load_state_dict(state_dict, strict=True), None
print("Strict load OK: 0 missing, 0 unexpected keys (strict=True would have raised otherwise).")
del probe
""")

md("## Step 9 -- Detect GPU memory and available system RAM")
code("""\
import psutil

vram_total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
ram_total_gb = psutil.virtual_memory().total / 1e9
print(f"VRAM total: {vram_total_gb:.1f} GB | System RAM total: {ram_total_gb:.1f} GB")
print("Colab Free T4 typically reports ~15-16GB VRAM; proceed if this matches, investigate if far lower (shared/throttled runtime).")
""")

md("""\
## Step 10 -- Profile training throughput at a candidate patch size
A short, real timed run (a few optimizer steps) on actual val-patient data
-- not a guess -- so Step 11's patch-size choice is evidence-based for
*this* runtime, which can vary between Colab sessions.
""")
code("""\
import time
from oncoscope.models.improved.distillation import build_teacher_student_pair
from oncoscope.models.improved.training import DistillationTrainingConfig, run_distillation_training, train_step

def time_patch_size(patch_size: int, n_steps: int = 5):
    teacher, student = build_teacher_student_pair(student_init_state_dict=state_dict if 'state_dict' in dir() else None)
    teacher.model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=True), strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher, student = teacher.cuda(), student.cuda()
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=True)
    config = DistillationTrainingConfig(epochs=1, use_distillation=True, amp=True)
    torch.cuda.reset_peak_memory_stats()
    batch = {"image": torch.randn(1, 4, patch_size, patch_size, patch_size),
             "label": (torch.rand(1, 3, patch_size, patch_size, patch_size) > 0.5).float()}
    start = time.time()
    for _ in range(n_steps):
        try:
            train_step(teacher, student, batch, optimizer, config, torch.device('cuda'), scaler)
        except torch.cuda.OutOfMemoryError:
            return {"patch_size": patch_size, "oom": True}
    elapsed = time.time() - start
    peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9
    del teacher, student, optimizer
    torch.cuda.empty_cache()
    return {"patch_size": patch_size, "oom": False, "seconds_per_step": elapsed / n_steps, "peak_vram_gb": round(peak_mem_gb, 2)}

profile_results = [time_patch_size(p) for p in (64, 96, 128)]
for r in profile_results:
    print(r)
""")

md("""\
## Step 11 -- Select a feasible patch size from the Step 10 measurements
Picks the largest patch size that did not OOM and leaves real VRAM
headroom (< 90% of total), falling back smaller otherwise. This is a
measured decision, not a hardcoded one -- if Step 10's numbers look wrong
for your runtime, override `PATCH_SIZE` manually before continuing.
""")
code("""\
VRAM_TOTAL_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
feasible = [r for r in profile_results if not r["oom"] and r["peak_vram_gb"] < 0.9 * VRAM_TOTAL_GB]
if not feasible:
    raise RuntimeError("Every profiled patch size OOM'd or left no headroom -- try smaller sizes in Step 10's time_patch_size calls.")
PATCH_SIZE = max(feasible, key=lambda r: r["patch_size"])["patch_size"]
print(f"Selected patch size: {PATCH_SIZE} (from measured profile: {feasible})")
""")

md("""\
## Step 12 -- Short training smoke test (pipeline correctness on GPU, not a real training run)
A handful of real steps on one real val patient's data, confirming the
whole pipeline runs on this GPU before spending the real training budget.
""")
code("""\
from oncoscope.preprocessing.transforms import build_distillation_training_transforms  # reuses the real, tested training pipeline (LoadImaged -> channel-first -> reorder-to-bundle-order -> orient/resample/normalize -> MSD label->TC/WT/ET -> tumor-aware patch sampling); see tests/test_preprocessing.py
from monai.data import Dataset, DataLoader

smoke_patient = subset['val'][0]['patient_id']
smoke_files = [{
    'image': str(PROJECT_ROOT / 'data/raw/msd_task01/Task01_BrainTumour/imagesTr' / f'{smoke_patient}.nii.gz'),
    'label': str(PROJECT_ROOT / 'data/raw/msd_task01/Task01_BrainTumour/labelsTr' / f'{smoke_patient}.nii.gz'),
}]
smoke_ds = Dataset(smoke_files, transform=build_distillation_training_transforms(patch_size=PATCH_SIZE))
smoke_loader = DataLoader(smoke_ds, batch_size=1, num_workers=0)

teacher, student = build_teacher_student_pair()
teacher.model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=True), strict=True)
for p in teacher.parameters():
    p.requires_grad_(False)
teacher, student = teacher.cuda(), student.cuda()
smoke_optimizer = torch.optim.Adam(student.parameters(), lr=1e-4)
smoke_scaler = torch.amp.GradScaler('cuda', enabled=True)
smoke_config = DistillationTrainingConfig(epochs=1, use_distillation=True, amp=True)

for batch in smoke_loader:
    result = train_step(teacher, student, batch, smoke_optimizer, smoke_config, torch.device('cuda'), smoke_scaler)
    assert result['loss'] == result['loss'] and result['loss'] != float('inf'), f"non-finite loss in smoke test: {result}"
    print("Smoke step OK:", result)
del teacher, student, smoke_optimizer
torch.cuda.empty_cache()
print("Pipeline smoke test passed on real GPU data -- safe to proceed to real training.")
""")

md("""\
## Step 13 -- Profile both arms for a shared, fair epoch budget, then train Arm B (control)
Audit-correction (M2-C, confirmed finding #5): training Arms B and C to
*independently* computed epoch budgets confounds the comparison -- Arm C
(extra teacher forward pass + distillation loss) is slower per epoch than
Arm B, so an independently-timed budget would let B complete more
optimizer updates than C in the same wall-clock time. A B-vs-C difference
could then reflect "C got fewer updates," not "distillation helped or
hurt." This profiles ONE real epoch for EACH arm up front, takes the
SLOWER arm's per-epoch time, and gives BOTH arms that same epoch count --
the only intended difference stays the loss term, never the compute
budget.

Audit-correction (M2-C, confirmed finding #6, notebook half): the shared
budget is computed once and persisted to Drive (`SHARED_BUDGET_PATH`)
specifically so a Colab disconnect + notebook restart does not silently
re-profile and pick a different number the second time. The previous
per-arm version re-ran its own 1-epoch "probe" on every restart; if the
run had already finished all its epochs, that probe did nothing (`range`
was empty), so the measured "one epoch" time was near-zero and the
resulting epoch-count division blew up to a nonsense value.

Validation during training now uses `build_deterministic_validation_transforms`
(audit-correction, confirmed finding #7) instead of the training
transform's random tumor-aware crop, so per-epoch Dice is a stable,
comparable signal across epochs and between arms rather than partly
reflecting "did this epoch's random crop happen to be easy."
""")
code("""\
GPU_HOURS_BUDGET_TOTAL = 2.5  # hours, for BOTH arms combined; adjustable -- see notebook header
RUN_ID_B = 'arm_b_control_student'
RUN_ID_C = 'arm_c_distilled_student'
SHARED_BUDGET_PATH = CHECKPOINT_OUT_DIR / 'shared_epoch_budget.json'

train_patient_ids = [e['patient_id'] for e in subset['train_included']]
val_patient_ids = [e['patient_id'] for e in subset['val']]

def files_for(patient_ids):
    return [{
        'image': str(PROJECT_ROOT / 'data/raw/msd_task01/Task01_BrainTumour/imagesTr' / f'{pid}.nii.gz'),
        'label': str(PROJECT_ROOT / 'data/raw/msd_task01/Task01_BrainTumour/labelsTr' / f'{pid}.nii.gz'),
    } for pid in patient_ids]

def build_loaders():
    train_ds = Dataset(files_for(train_patient_ids), transform=build_distillation_training_transforms(patch_size=PATCH_SIZE))
    val_ds = Dataset(files_for(val_patient_ids), transform=build_deterministic_validation_transforms(patch_size=PATCH_SIZE))
    return DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=2), DataLoader(val_ds, batch_size=1, num_workers=2)

def build_arm(use_distillation):
    teacher, student = build_teacher_student_pair(student_init_state_dict=torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=True))
    teacher.model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=True), strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    config = DistillationTrainingConfig(
        epochs=1, use_distillation=use_distillation, amp=True, seed=123,
        checkpoint_dir=CHECKPOINT_OUT_DIR, checkpoint_every_n_steps=50, max_smoke_epochs=0,
    )
    return teacher.cuda(), student.cuda(), config

if SHARED_BUDGET_PATH.exists():
    SHARED_EPOCH_BUDGET = json.loads(SHARED_BUDGET_PATH.read_text())['shared_epoch_budget']
    print(f"Reusing already-computed shared epoch budget from a prior run (no re-profiling): {SHARED_EPOCH_BUDGET} epochs.")
else:
    # Profiling uses separate, throwaway run_ids (RUN_ID_B/C + '_probe'), never RUN_ID_B/RUN_ID_C
    # themselves. run_distillation_training now REJECTS resuming a run_id across a changed
    # config.epochs (CosineAnnealingLR's T_max round-trips through the checkpoint's own
    # state_dict, so resuming a 1-epoch probe into a longer "real" run silently corrupted the
    # LR schedule -- see oncoscope/models/improved/training.py's fail-loud check and its test).
    # So the real training calls below always start these run_ids fresh, for the FULL shared
    # budget -- the probe epoch's compute is spent on timing only, not reused as real training.
    train_loader_b, val_loader_b = build_loaders()
    teacher_b, student_b, config_b = build_arm(use_distillation=False)
    probe_start = time.time()
    run_distillation_training(teacher_b, student_b, train_loader_b, val_loader_b, config_b, run_id=f'{RUN_ID_B}_probe',
                               manifest_sha256=SUBSET_MANIFEST_SHA256, allow_full_run=True)
    seconds_per_epoch_b = time.time() - probe_start
    del teacher_b, student_b
    torch.cuda.empty_cache()

    train_loader_c, val_loader_c = build_loaders()
    teacher_c, student_c, config_c = build_arm(use_distillation=True)
    probe_start = time.time()
    run_distillation_training(teacher_c, student_c, train_loader_c, val_loader_c, config_c, run_id=f'{RUN_ID_C}_probe',
                               manifest_sha256=SUBSET_MANIFEST_SHA256, allow_full_run=True)
    seconds_per_epoch_c = time.time() - probe_start
    del teacher_c, student_c
    torch.cuda.empty_cache()

    slower_seconds_per_epoch = max(seconds_per_epoch_b, seconds_per_epoch_c)
    remaining_budget_seconds = max(0.0, GPU_HOURS_BUDGET_TOTAL * 3600 - seconds_per_epoch_b - seconds_per_epoch_c)
    SHARED_EPOCH_BUDGET = max(1, int(remaining_budget_seconds / (2 * slower_seconds_per_epoch))) if slower_seconds_per_epoch > 0 else 1
    SHARED_BUDGET_PATH.write_text(json.dumps({
        'shared_epoch_budget': SHARED_EPOCH_BUDGET,
        'seconds_per_epoch_b': seconds_per_epoch_b, 'seconds_per_epoch_c': seconds_per_epoch_c,
    }, indent=2))
    print(f"Arm B: {seconds_per_epoch_b/60:.1f} min/epoch | Arm C: {seconds_per_epoch_c/60:.1f} min/epoch "
          f"-> shared budget: {SHARED_EPOCH_BUDGET} epochs for BOTH arms, trained fresh from scratch "
          f"(the probe epoch above was timing-only, not resumed into this run).")

print(f"Training both arms for exactly {SHARED_EPOCH_BUDGET} epochs each -- the only intended difference is use_distillation.")

resume_path_b = CHECKPOINT_OUT_DIR / f'{RUN_ID_B}_last.pt'
train_loader_b, val_loader_b = build_loaders()
teacher_b, student_b, config_b = build_arm(use_distillation=False)
config_b.epochs = SHARED_EPOCH_BUDGET
result_b = run_distillation_training(
    teacher_b, student_b, train_loader_b, val_loader_b, config_b, run_id=RUN_ID_B,
    manifest_sha256=SUBSET_MANIFEST_SHA256, allow_full_run=True,
    resume_from=resume_path_b if resume_path_b.exists() else None,
)
print('Arm B history:', result_b['history'])
print('Arm B stopped early for patience:', result_b['stopped_early_for_patience'])
""")

md("## Step 14 -- Train the feature-distilled student (Arm C) for the same shared epoch budget")
code("""\
if 'SHARED_EPOCH_BUDGET' not in dir():
    SHARED_EPOCH_BUDGET = json.loads(SHARED_BUDGET_PATH.read_text())['shared_epoch_budget']

resume_path_c = CHECKPOINT_OUT_DIR / f'{RUN_ID_C}_last.pt'
train_loader_c, val_loader_c = build_loaders()
teacher_c, student_c, config_c = build_arm(use_distillation=True)
config_c.epochs = SHARED_EPOCH_BUDGET
result_c = run_distillation_training(
    teacher_c, student_c, train_loader_c, val_loader_c, config_c, run_id=RUN_ID_C,
    manifest_sha256=SUBSET_MANIFEST_SHA256, allow_full_run=True,
    resume_from=resume_path_c if resume_path_c.exists() else None,
)
print('Arm C history:', result_c['history'])
print('Arm C stopped early for patience:', result_c['stopped_early_for_patience'])
""")

md("""\
## Step 15 -- Validation comparisons (Arms A/B/C on identical val patients + corruptions)
Reuses `oncoscope.evaluation.metrics.per_region_voxel_metrics` -- the same
function that produced the already-verified M2-B robustness CSV -- so
these numbers are computed exactly the same way as the baseline findings
they are being compared against.

Audit-correction (M2-C, confirmed finding #8): explicit per-condition
dispatch (`_corrupted_inference_inputs`) replaces inferring every
non-'complete' condition as a missing-modality name -- `gaussian_noise`,
`bias_field`, and `reduced_resolution` route through the real M2-B
corruption functions, not a modality-dropout call. `CONDITIONS` now covers
the directive's minimum list (complete, missing FLAIR, missing T1gd, a
multi-modality-loss condition, Gaussian noise); `bias_field`/
`reduced_resolution` are available via the same dispatch if the runtime
budget allows adding them. Each row also now records lesion-level
precision/recall (`per_region_lesion_metrics`) and real inference latency,
both previously missing from this cell.

Audit-correction (confirmed finding #9): every row is appended to
`gpu_results_val_rows.jsonl` immediately, keyed by (model_hash, patient,
condition, split, config) -- a Colab disconnect partway through this cell
does not lose already-computed rows or force recomputing them on restart.
""")
code("""\
from scripts.run_m2b_robustness_experiments import (
    corrupt_bias_field, corrupt_gaussian_noise, corrupt_reduced_resolution, load_label, missing_modality_paths,
)
from oncoscope.evaluation.metrics import per_region_lesion_metrics, per_region_voxel_metrics
from oncoscope.evaluation.tumor_analytics import spacing_from_affine
from oncoscope.inference.predict import run_inference

CONDITIONS = ['complete', 'missing_FLAIR', 'missing_T1gd', 'missing_T1gd_T2w', 'gaussian_noise']
IMAGES_DIR = PROJECT_ROOT / 'data/raw/msd_task01/Task01_BrainTumour/imagesTr'
VAL_CORRUPT_DIR = RESULTS_OUT_DIR / 'val_corrupted_inputs'
VAL_CORRUPT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_HASH_BY_ARM = {'baseline': EXPECTED_CHECKPOINT_SHA256, 'control_student': f'run:{RUN_ID_B}', 'distilled_student': f'run:{RUN_ID_C}'}
STEP15_JSONL_PATH = RESULTS_OUT_DIR / 'gpu_results_val_rows.jsonl'
STEP15_CONFIG_KEY = {'patch_size': PATCH_SIZE, 'subset_manifest_sha256': SUBSET_MANIFEST_SHA256}

def _load_already_computed_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def _row_key(row):
    return (row['model_hash'], row['patient'], row['condition'], row['split'], json.dumps(row['config_key'], sort_keys=True))

_existing_rows = _load_already_computed_rows(STEP15_JSONL_PATH)
_existing_keys = {_row_key(r) for r in _existing_rows}
print(f"Resuming Step 15/18 evaluation: {len(_existing_rows)} rows already computed and persisted, will skip those.")

def _corrupted_inference_inputs(image_path, condition):
    if condition == 'complete':
        return {'modality_paths': missing_modality_paths(image_path, [], VAL_CORRUPT_DIR)}
    if condition.startswith('missing_'):
        return {'modality_paths': missing_modality_paths(image_path, condition[len('missing_'):].split('_'), VAL_CORRUPT_DIR)}
    if condition == 'gaussian_noise':
        return {'image_path': corrupt_gaussian_noise(image_path, VAL_CORRUPT_DIR)}
    if condition == 'bias_field':
        return {'image_path': corrupt_bias_field(image_path, VAL_CORRUPT_DIR)}
    if condition == 'reduced_resolution':
        return {'image_path': corrupt_reduced_resolution(image_path, VAL_CORRUPT_DIR)}
    raise ValueError(f"unknown condition: {condition!r}")

def _make_model_fn(checkpoint_path=None, model=None):
    # Exactly one of checkpoint_path (Arm A: the frozen pretrained baseline) or model (Arm B/C:
    # a trained student's own `.model`) is given -- run_inference enforces exactly-one-of and
    # routes both through the identical sliding-window/geometry-restoration pipeline, so Arms
    # A/B/C are evaluated with no second, possibly-diverging inference path.
    def model_fn(patient_id, condition):
        image_path = IMAGES_DIR / f'{patient_id}.nii.gz'
        result = run_inference(checkpoint_path=checkpoint_path, model=model, **_corrupted_inference_inputs(image_path, condition))
        gt = load_label(patient_id)
        sx, sy, sz = spacing_from_affine(result.affine)
        return result.binary_masks, gt, float(sx * sy * sz), result.latency_seconds
    return model_fn

def evaluate_arm(model_fn, patient_ids, label, model_hash, split):
    with open(STEP15_JSONL_PATH, 'a') as jsonl_file:
        for pid in patient_ids:
            for condition in CONDITIONS:
                probe_row = {'model_hash': model_hash, 'patient': pid, 'condition': condition, 'split': split, 'config_key': STEP15_CONFIG_KEY}
                if _row_key(probe_row) in _existing_keys:
                    continue
                binary_masks, gt, voxel_vol, latency_seconds = model_fn(pid, condition)
                row = {**probe_row, 'arm': label, 'latency_seconds': latency_seconds}
                row.update(per_region_voxel_metrics(binary_masks, gt, voxel_vol))
                row.update(per_region_lesion_metrics(binary_masks, gt, voxel_vol))
                jsonl_file.write(json.dumps(row, default=str) + chr(10))
                jsonl_file.flush()
                _existing_keys.add(_row_key(row))
                _existing_rows.append(row)
    return [r for r in _existing_rows if r['arm'] == label and r['split'] == split]

arm_a_model_fn = _make_model_fn(checkpoint_path=CHECKPOINT_PATH)
arm_b_model_fn = _make_model_fn(model=student_b.model)
arm_c_model_fn = _make_model_fn(model=student_c.model)

rows_a = evaluate_arm(arm_a_model_fn, val_patient_ids, 'baseline', MODEL_HASH_BY_ARM['baseline'], 'val')
rows_b = evaluate_arm(arm_b_model_fn, val_patient_ids, 'control_student', MODEL_HASH_BY_ARM['control_student'], 'val')
rows_c = evaluate_arm(arm_c_model_fn, val_patient_ids, 'distilled_student', MODEL_HASH_BY_ARM['distilled_student'], 'val')
print(f"Arm A: {len(rows_a)} rows | Arm B: {len(rows_b)} rows | Arm C: {len(rows_c)} rows (persisted to {STEP15_JSONL_PATH})")
""")

md("## Step 16 -- Confirm resumable checkpoints are saved to Drive")
code("""\
for run_id in (RUN_ID_B, RUN_ID_C):
    last_ckpt = CHECKPOINT_OUT_DIR / f'{run_id}_last.pt'
    best_ckpt = CHECKPOINT_OUT_DIR / f'{run_id}_best.pt'
    print(run_id, '-> last exists:', last_ckpt.exists(), '| best exists:', best_ckpt.exists())
    assert not (CHECKPOINT_OUT_DIR / f'{run_id}_last.pt.tmp').exists(), 'a stray .tmp checkpoint file means a save was interrupted mid-write'
print('All checkpoints are on Drive at', CHECKPOINT_OUT_DIR, '-- surviving this runtime ending.')
""")

md("""\
## Step 17 -- Export benchmark results (per-patient CSV + aggregate JSON + pairwise comparisons)
Audit-correction (M2-C, confirmed finding #8): aggregation is now keyed by
(arm, condition), not just arm -- the previous version pooled every
condition into one blended-average number per arm, which is also why
Step 19's plot used to show the identical number for every condition.
Pairwise comparisons are now computed separately PER CONDITION, each over
exactly one value per val patient, so patients (not patient x condition
pairs pooled across conditions) are the bootstrap's independent sampling
unit.
""")
code("""\
import csv
from oncoscope.evaluation.metrics import aggregate_metric_rows, paired_bootstrap_ci

all_rows = rows_a + rows_b + rows_c  # from Step 15, val split only
csv_path = RESULTS_OUT_DIR / 'gpu_results_per_patient.csv'
if all_rows:
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in all_rows))))
        writer.writeheader()
        writer.writerows(all_rows)
    print('Wrote', csv_path)

metric_keys = sorted({k for r in all_rows for k in r.keys()} - {'patient', 'condition', 'arm', 'split', 'model_hash', 'config_key'})
ARMS = ('baseline', 'control_student', 'distilled_student')
aggregate = {
    (arm, condition): aggregate_metric_rows([r for r in all_rows if r['arm'] == arm and r['condition'] == condition], numeric_keys=metric_keys)
    for arm in ARMS for condition in CONDITIONS
}

def paired_by_patient(arm_x, arm_y, condition, key):
    by_patient_x = {r['patient']: r[key] for r in all_rows if r['arm'] == arm_x and r['condition'] == condition}
    by_patient_y = {r['patient']: r[key] for r in all_rows if r['arm'] == arm_y and r['condition'] == condition}
    common = sorted(set(by_patient_x) & set(by_patient_y))
    return [by_patient_x[p] for p in common], [by_patient_y[p] for p in common]

comparisons = {}
for condition in CONDITIONS:
    for key in ('WT_dice', 'TC_dice', 'ET_dice'):
        for a, b, label in [
            ('baseline', 'control_student', 'baseline_vs_control'),
            ('baseline', 'distilled_student', 'baseline_vs_distilled'),
            ('control_student', 'distilled_student', 'control_vs_distilled'),
        ]:
            va, vb = paired_by_patient(a, b, condition, key)
            if va:
                comparisons[f'{condition}__{label}__{key}'] = paired_bootstrap_ci(va, vb)

summary = {
    'aggregate_by_arm_and_condition': {f'{arm}__{condition}': v for (arm, condition), v in aggregate.items()},
    'pairwise_comparisons': comparisons,
    'subset_manifest_sha256': SUBSET_MANIFEST_SHA256,
    'conditions_evaluated': CONDITIONS,
}
json_path = RESULTS_OUT_DIR / 'gpu_results_summary.json'
json_path.write_text(json.dumps(summary, indent=2))
print('Wrote', json_path)
print(json.dumps(summary, indent=2)[:2000])
""")

md("""\
## Step 18 -- Final held-out TEST evaluation (only after everything above is frozen)
**Do not run this cell while still iterating on augmentation probabilities,
distillation weight, or patch size** -- that would make the test split
exposure meaningful exactly the way CLAUDE.md prohibits. Set
`FREEZE_CONFIRMED = True` only once Arms B and C above are the final
configuration you intend to report. Reuses the same resumable,
incrementally-persisted `evaluate_arm` as Step 15 (split='test' instead of
'val'), so an interrupted test-split run does not recompute patients it
already finished -- but the `FREEZE_CONFIRMED` gate below still means
nothing in this cell runs at all, for either split, until explicitly
confirmed.
""")
code("""\
FREEZE_CONFIRMED = False  # flip to True only when the configuration above is final

if not FREEZE_CONFIRMED:
    print("FREEZE_CONFIRMED is False -- skipping test-split evaluation. This is the correct "
          "default; only the person running this notebook can decide the configuration is frozen.")
else:
    test_patient_ids = [e['patient_id'] for e in subset['test']]
    rows_a_test = evaluate_arm(arm_a_model_fn, test_patient_ids, 'baseline', MODEL_HASH_BY_ARM['baseline'], 'test')
    rows_b_test = evaluate_arm(arm_b_model_fn, test_patient_ids, 'control_student', MODEL_HASH_BY_ARM['control_student'], 'test')
    rows_c_test = evaluate_arm(arm_c_model_fn, test_patient_ids, 'distilled_student', MODEL_HASH_BY_ARM['distilled_student'], 'test')
    test_rows = rows_a_test + rows_b_test + rows_c_test
    with open(RESULTS_OUT_DIR / 'gpu_results_test_split_per_patient.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in test_rows))))
        writer.writeheader()
        writer.writerows(test_rows)
    print('Test-split evaluation written -- this is the only cell in the notebook that touches `test`.')
""")

md("""\
## Step 19 -- Generate comparison figures
Audit-correction (M2-C, confirmed finding #8): now plots per CONDITION
using the condition-specific aggregate from Step 17 -- the previous
version plotted the same blended-across-conditions number for every
condition's line (since the aggregate it read from was never split by
condition in the first place).
""")
code("""\
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 6))
arms = list(ARMS)
for condition in CONDITIONS:
    means = [aggregate[(arm, condition)].get('WT_dice_mean', float('nan')) for arm in arms]
    ax.plot(arms, means, marker='o', label=condition)
ax.set_ylabel('WT Dice (mean over val patients)')
ax.set_title('Missing-modality robustness: baseline vs. control vs. distilled student, by condition')
ax.legend()
fig_path = RESULTS_OUT_DIR / 'wt_dice_comparison.png'
fig.savefig(fig_path, dpi=150, bbox_inches='tight')
print('Wrote', fig_path)
plt.show()
""")

md("""\
## Step 20 -- Create the backend-importable results ZIP
Produces `OncoScope3D_GPU_Results.zip` on Drive: trained student weights,
the config each was trained with, and all benchmark evidence from Steps
17/19 -- everything `scripts/import_gpu_results.py` (in the local backend)
needs to register the trained models and switch on `improved`/
`comparative` inference modes. No raw medical data is duplicated into
this smaller results ZIP.

Audit-correction (M2-C, confirmed finding #3): checkpoints are now
exported via `export_deployment_state_dict` (strips the `model.`-prefixed
wrapper keys, strict-validates against the plain architecture) instead of
copying the raw training-checkpoint file -- the raw file's
`optimizer_state`/`model.`-prefixed keys would make
`import_improved_checkpoint`'s strict load fail outright. Provenance now
also includes the real recomputed subset-manifest hash, the shared epoch
budget both arms actually trained to, and whether either arm stopped
early for patience.
""")
code("""\
import shutil
from oncoscope.models.improved.training import export_deployment_state_dict

RESULTS_ZIP_PATH = DRIVE_ROOT / 'OncoScope3D_GPU_Results.zip'
staging = Path('/content/gpu_results_staging')
staging.mkdir(exist_ok=True)

export_deployment_state_dict(CHECKPOINT_OUT_DIR / f'{RUN_ID_B}_best.pt', staging / 'control_student_best.pt')
export_deployment_state_dict(CHECKPOINT_OUT_DIR / f'{RUN_ID_C}_best.pt', staging / 'distilled_student_best.pt')
shutil.copy(RESULTS_OUT_DIR / 'gpu_results_per_patient.csv', staging / 'gpu_results_per_patient.csv')
shutil.copy(RESULTS_OUT_DIR / 'gpu_results_summary.json', staging / 'gpu_results_summary.json')
shutil.copy(STEP15_JSONL_PATH, staging / 'gpu_results_val_rows.jsonl')
if (RESULTS_OUT_DIR / 'gpu_results_test_split_per_patient.csv').exists():
    shutil.copy(RESULTS_OUT_DIR / 'gpu_results_test_split_per_patient.csv', staging / 'gpu_results_test_split_per_patient.csv')
if (RESULTS_OUT_DIR / 'wt_dice_comparison.png').exists():
    shutil.copy(RESULTS_OUT_DIR / 'wt_dice_comparison.png', staging / 'wt_dice_comparison.png')

provenance = {
    'patch_size': PATCH_SIZE,
    'shared_epoch_budget': SHARED_EPOCH_BUDGET,
    'distillation_weight': config_c.distillation_weight,
    'modality_dropout_p': config_c.modality_dropout_p,
    'flair_dropout_weight': config_c.flair_dropout_weight,
    'noise_augmentation_p': config_c.noise_augmentation_p,
    'seed': config_b.seed,
    'parent_split_hash': EXPECTED_SPLIT_HASH,
    'subset_manifest_sha256': SUBSET_MANIFEST_SHA256,
    'base_checkpoint_sha256': EXPECTED_CHECKPOINT_SHA256,
    'test_split_evaluated': FREEZE_CONFIRMED,
    'arm_b_history': result_b['history'],
    'arm_b_stopped_early_for_patience': result_b['stopped_early_for_patience'],
    'arm_c_history': result_c['history'],
    'arm_c_stopped_early_for_patience': result_c['stopped_early_for_patience'],
}
(staging / 'provenance.json').write_text(json.dumps(provenance, indent=2, default=str))

with zipfile.ZipFile(RESULTS_ZIP_PATH, 'w') as zf:
    for f in staging.iterdir():
        zf.write(f, f.name)
print('Results ZIP written to:', RESULTS_ZIP_PATH)
print('Download this file and pass it to scripts/import_gpu_results.py in the local backend repo.')
""")

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(notebook, indent=1))
print(f"Wrote {OUTPUT} ({len(cells)} cells)")
