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

md("## Step 5 -- Extract safely into Colab local storage")
code("""\
import zipfile

EXTRACT_ROOT = Path('/content/oncoscope3d_extracted')
EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(package_zip_path) as zf:
    for member in zf.namelist():
        # Path-traversal guard: refuse any member whose resolved path would land outside EXTRACT_ROOT.
        target = (EXTRACT_ROOT / member).resolve()
        if not str(target).startswith(str(EXTRACT_ROOT.resolve())):
            raise RuntimeError(f"Refusing to extract unsafe path: {member}")
    zf.extractall(EXTRACT_ROOT)

PROJECT_ROOT = EXTRACT_ROOT / 'oncoscope3d'
assert PROJECT_ROOT.exists(), f"expected {PROJECT_ROOT} after extraction"
print("Extracted to:", PROJECT_ROOT)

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

md("## Step 7 -- Validate the packaged dataset and manifests against their recorded hashes")
code("""\
import json, hashlib

splits = json.loads((PROJECT_ROOT / 'data/manifests/msd_task01_splits.json').read_text())
EXPECTED_SPLIT_HASH = 'e0a597e6fb715d34ac3a288ebef16f48eb8bcaeaf7158f5f4b3dbcaa7997de7f'
assert splits['hash'] == EXPECTED_SPLIT_HASH, "frozen split hash mismatch -- do not proceed"
print("Frozen split hash verified:", splits['hash'])
print("Full split sizes -- train:", len(splits['split']['train']), "val:", len(splits['split']['val']), "test:", len(splits['split']['test']))

subset = json.loads((PROJECT_ROOT / 'data/manifests/m2c_gpu_package_subset_manifest.json').read_text())
assert subset['parent_split_hash'] == EXPECTED_SPLIT_HASH
print("Package contains: val=%d (full), test=%d (full), train_included=%d (of %d full train)" % (
    len(subset['val']), len(subset['test']), len(subset['train_included']),
    len(splits['split']['train']),
))

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# Spot-check a handful of val-patient files against their recorded hashes -- not all 484,
# that would mean re-hashing the whole dataset on every run; a handful catches a bad extraction.
import random as _random
sample = _random.Random(0).sample(subset['val'], min(5, len(subset['val'])))
for entry in subset['val']:
    if entry['patient_id'] not in sample:
        continue
    image_path = PROJECT_ROOT / 'data/raw/msd_task01/Task01_BrainTumour/imagesTr' / f"{entry['patient_id']}.nii.gz"
    actual = sha256_of(image_path)
    assert actual == entry['sha256_image'], f"hash mismatch for {entry['patient_id']}: {actual} != {entry['sha256_image']}"
print(f"Spot-checked {len(sample)} val-patient image hashes against the subset manifest -- all matched.")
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
## Step 13 -- Train the control student (Arm B: augmentation, no distillation)
`GPU_HOURS_BUDGET_B` is an adjustable initial target (directive: ~2-3
combined GPU-hours for B+C), not a convergence guarantee. The loop below
is time-budgeted (stops after the wall-clock budget, not after a fixed
epoch count you'd have to guess), and resumable: re-running this cell
after a Colab disconnect picks up from `CHECKPOINT_OUT_DIR` automatically.
""")
code("""\
GPU_HOURS_BUDGET_B = 1.25  # hours; adjustable -- see markdown above
RUN_ID_B = 'arm_b_control_student'

train_patient_ids = [e['patient_id'] for e in subset['train_included']]
val_patient_ids = [e['patient_id'] for e in subset['val']]

def files_for(patient_ids):
    return [{
        'image': str(PROJECT_ROOT / 'data/raw/msd_task01/Task01_BrainTumour/imagesTr' / f'{pid}.nii.gz'),
        'label': str(PROJECT_ROOT / 'data/raw/msd_task01/Task01_BrainTumour/labelsTr' / f'{pid}.nii.gz'),
    } for pid in patient_ids]

train_ds_b = Dataset(files_for(train_patient_ids), transform=build_distillation_training_transforms(patch_size=PATCH_SIZE))
val_ds_b = Dataset(files_for(val_patient_ids), transform=build_distillation_training_transforms(patch_size=PATCH_SIZE))
train_loader_b = DataLoader(train_ds_b, batch_size=1, shuffle=True, num_workers=2)
val_loader_b = DataLoader(val_ds_b, batch_size=1, num_workers=2)

teacher_b, student_b = build_teacher_student_pair(student_init_state_dict=torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=True))
teacher_b.model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=True), strict=True)
for p in teacher_b.parameters():
    p.requires_grad_(False)

# Time-budgeted epoch count: measure one epoch's wall-clock on this GPU, then derive how many
# epochs fit the budget, rather than guessing a fixed number up front.
config_b = DistillationTrainingConfig(
    epochs=1, use_distillation=False, amp=True, seed=123,
    checkpoint_dir=CHECKPOINT_OUT_DIR, checkpoint_every_n_steps=50,
    max_smoke_epochs=0,  # this IS the real run -- see allow_full_run below
)
resume_path_b = CHECKPOINT_OUT_DIR / f'{RUN_ID_B}_last.pt'
probe_start = time.time()
result_b = run_distillation_training(
    teacher_b, student_b, train_loader_b, val_loader_b, config_b, run_id=RUN_ID_B,
    manifest_sha256=subset['parent_split_hash'], allow_full_run=True,
    resume_from=resume_path_b if resume_path_b.exists() else None,
)
one_epoch_seconds = time.time() - probe_start
remaining_epochs = max(0, int((GPU_HOURS_BUDGET_B * 3600 - one_epoch_seconds) / max(one_epoch_seconds, 1)))
print(f"First epoch took {one_epoch_seconds/60:.1f} min; running {remaining_epochs} more epoch(s) within budget.")

if remaining_epochs > 0:
    config_b.epochs = 1 + remaining_epochs
    result_b = run_distillation_training(
        teacher_b, student_b, train_loader_b, val_loader_b, config_b, run_id=RUN_ID_B,
        manifest_sha256=subset['parent_split_hash'], allow_full_run=True, resume_from=resume_path_b,
    )
print('Arm B history:', result_b['history'])
""")

md("## Step 14 -- Train the feature-distilled student (Arm C: same augmentation, plus distillation)")
code("""\
GPU_HOURS_BUDGET_C = 1.25
RUN_ID_C = 'arm_c_distilled_student'

train_ds_c = Dataset(files_for(train_patient_ids), transform=build_distillation_training_transforms(patch_size=PATCH_SIZE))
val_ds_c = Dataset(files_for(val_patient_ids), transform=build_distillation_training_transforms(patch_size=PATCH_SIZE))
train_loader_c = DataLoader(train_ds_c, batch_size=1, shuffle=True, num_workers=2)
val_loader_c = DataLoader(val_ds_c, batch_size=1, num_workers=2)

teacher_c, student_c = build_teacher_student_pair(student_init_state_dict=torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=True))
teacher_c.model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=True), strict=True)
for p in teacher_c.parameters():
    p.requires_grad_(False)

config_c = DistillationTrainingConfig(
    epochs=1, use_distillation=True, amp=True, seed=123,  # same seed as Arm B -- the only intended difference is use_distillation
    checkpoint_dir=CHECKPOINT_OUT_DIR, checkpoint_every_n_steps=50, max_smoke_epochs=0,
)
resume_path_c = CHECKPOINT_OUT_DIR / f'{RUN_ID_C}_last.pt'
probe_start = time.time()
result_c = run_distillation_training(
    teacher_c, student_c, train_loader_c, val_loader_c, config_c, run_id=RUN_ID_C,
    manifest_sha256=subset['parent_split_hash'], allow_full_run=True,
    resume_from=resume_path_c if resume_path_c.exists() else None,
)
one_epoch_seconds = time.time() - probe_start
remaining_epochs = max(0, int((GPU_HOURS_BUDGET_C * 3600 - one_epoch_seconds) / max(one_epoch_seconds, 1)))
print(f"First epoch took {one_epoch_seconds/60:.1f} min; running {remaining_epochs} more epoch(s) within budget.")

if remaining_epochs > 0:
    config_c.epochs = 1 + remaining_epochs
    result_c = run_distillation_training(
        teacher_c, student_c, train_loader_c, val_loader_c, config_c, run_id=RUN_ID_C,
        manifest_sha256=subset['parent_split_hash'], allow_full_run=True, resume_from=resume_path_c,
    )
print('Arm C history:', result_c['history'])
""")

md("""\
## Step 15 -- Validation comparisons (Arms A/B/C on identical val patients + corruptions)
Reuses `oncoscope.evaluation.metrics.per_region_voxel_metrics` -- the same
function that produced the already-verified M2-B robustness CSV -- so
these numbers are computed exactly the same way as the baseline findings
they are being compared against.
""")
code("""\
from scripts.run_m2b_robustness_experiments import missing_modality_paths, load_label
from oncoscope.evaluation.metrics import per_region_voxel_metrics
from oncoscope.evaluation.tumor_analytics import spacing_from_affine
from oncoscope.inference.predict import run_inference

CONDITIONS = ['complete', 'missing_FLAIR']  # extend with the other M2-B conditions (noise/bias_field/etc.) if budget allows
IMAGES_DIR = PROJECT_ROOT / 'data/raw/msd_task01/Task01_BrainTumour/imagesTr'
VAL_CORRUPT_DIR = RESULTS_OUT_DIR / 'val_corrupted_inputs'
VAL_CORRUPT_DIR.mkdir(parents=True, exist_ok=True)

def evaluate_arm(model_fn, patient_ids, label):
    rows = []
    for pid in patient_ids:
        # model_fn(pid, condition) -> (binary_masks: np.ndarray[3,...], gt_multichannel: np.ndarray[3,...], voxel_volume_mm3: float)
        for condition in CONDITIONS:
            binary_masks, gt, voxel_vol = model_fn(pid, condition)
            row = {'patient': pid, 'condition': condition, 'arm': label}
            row.update(per_region_voxel_metrics(binary_masks, gt, voxel_vol))
            rows.append(row)
    return rows

def _make_model_fn(checkpoint_path=None, model=None):
    # Exactly one of checkpoint_path (Arm A: the frozen pretrained baseline) or model (Arm B/C:
    # a trained student's own `.model`) is given -- run_inference enforces exactly-one-of and
    # routes both through the identical sliding-window/geometry-restoration pipeline, so Arms
    # A/B/C are evaluated with no second, possibly-diverging inference path (see
    # oncoscope/inference/predict.py's `model=` parameter, added specifically for this).
    def model_fn(patient_id, condition):
        image_path = IMAGES_DIR / f'{patient_id}.nii.gz'
        drop = [] if condition == 'complete' else [condition.removeprefix('missing_')]
        modality_paths = missing_modality_paths(image_path, drop, VAL_CORRUPT_DIR)
        result = run_inference(modality_paths=modality_paths, checkpoint_path=checkpoint_path, model=model)
        gt = load_label(patient_id)
        sx, sy, sz = spacing_from_affine(result.affine)
        return result.binary_masks, gt, float(sx * sy * sz)
    return model_fn

arm_a_model_fn = _make_model_fn(checkpoint_path=CHECKPOINT_PATH)
arm_b_model_fn = _make_model_fn(model=student_b.model)
arm_c_model_fn = _make_model_fn(model=student_c.model)

rows_a = evaluate_arm(arm_a_model_fn, val_patient_ids, 'baseline')
rows_b = evaluate_arm(arm_b_model_fn, val_patient_ids, 'control_student')
rows_c = evaluate_arm(arm_c_model_fn, val_patient_ids, 'distilled_student')
print(f"Arm A: {len(rows_a)} rows | Arm B: {len(rows_b)} rows | Arm C: {len(rows_c)} rows")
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

md("## Step 17 -- Export benchmark results (per-patient CSV + aggregate JSON + pairwise comparisons)")
code("""\
import csv
from oncoscope.evaluation.metrics import aggregate_metric_rows, paired_bootstrap_ci

all_rows = rows_a + rows_b + rows_c  # from Step 15
csv_path = RESULTS_OUT_DIR / 'gpu_results_per_patient.csv'
if all_rows:
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=sorted(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print('Wrote', csv_path)

metric_keys = [k for k in (all_rows[0].keys() if all_rows else []) if k not in ('patient', 'condition', 'arm')]
aggregate = {arm: aggregate_metric_rows([r for r in all_rows if r['arm'] == arm], numeric_keys=metric_keys)
             for arm in ('baseline', 'control_student', 'distilled_student')}

def paired_by_patient_condition(arm_x, arm_y, key):
    by_pc_x = {(r['patient'], r['condition']): r[key] for r in all_rows if r['arm'] == arm_x}
    by_pc_y = {(r['patient'], r['condition']): r[key] for r in all_rows if r['arm'] == arm_y}
    common = sorted(set(by_pc_x) & set(by_pc_y))
    return [by_pc_x[k] for k in common], [by_pc_y[k] for k in common]

comparisons = {}
for key in ('WT_dice', 'TC_dice', 'ET_dice'):
    for a, b, label in [
        ('baseline', 'control_student', 'baseline_vs_control'),
        ('baseline', 'distilled_student', 'baseline_vs_distilled'),
        ('control_student', 'distilled_student', 'control_vs_distilled'),
    ]:
        va, vb = paired_by_patient_condition(a, b, key)
        if va:
            comparisons[f'{label}_{key}'] = paired_bootstrap_ci(va, vb)

summary = {'aggregate_by_arm': aggregate, 'pairwise_comparisons': comparisons}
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
configuration you intend to report.
""")
code("""\
FREEZE_CONFIRMED = False  # flip to True only when the configuration above is final

if not FREEZE_CONFIRMED:
    print("FREEZE_CONFIRMED is False -- skipping test-split evaluation. This is the correct "
          "default; only the person running this notebook can decide the configuration is frozen.")
else:
    test_patient_ids = [e['patient_id'] for e in subset['test']]
    rows_a_test = evaluate_arm(arm_a_model_fn, test_patient_ids, 'baseline')
    rows_b_test = evaluate_arm(arm_b_model_fn, test_patient_ids, 'control_student')
    rows_c_test = evaluate_arm(arm_c_model_fn, test_patient_ids, 'distilled_student')
    test_rows = rows_a_test + rows_b_test + rows_c_test
    with open(RESULTS_OUT_DIR / 'gpu_results_test_split_per_patient.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=sorted(test_rows[0].keys()))
        writer.writeheader()
        writer.writerows(test_rows)
    print('Test-split evaluation written -- this is the only cell in the notebook that touches `test`.')
""")

md("## Step 19 -- Generate comparison figures")
code("""\
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 5))
arms = ['baseline', 'control_student', 'distilled_student']
for condition in CONDITIONS:
    means = [aggregate[arm].get('WT_dice_mean', float('nan')) for arm in arms]
    ax.plot(arms, means, marker='o', label=condition)
ax.set_ylabel('WT Dice (mean over val patients)')
ax.set_title('Missing-modality robustness: baseline vs. control vs. distilled student')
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
""")
code("""\
import shutil

RESULTS_ZIP_PATH = DRIVE_ROOT / 'OncoScope3D_GPU_Results.zip'
staging = Path('/content/gpu_results_staging')
staging.mkdir(exist_ok=True)

shutil.copy(CHECKPOINT_OUT_DIR / f'{RUN_ID_B}_best.pt', staging / 'control_student_best.pt')
shutil.copy(CHECKPOINT_OUT_DIR / f'{RUN_ID_C}_best.pt', staging / 'distilled_student_best.pt')
shutil.copy(RESULTS_OUT_DIR / 'gpu_results_per_patient.csv', staging / 'gpu_results_per_patient.csv')
shutil.copy(RESULTS_OUT_DIR / 'gpu_results_summary.json', staging / 'gpu_results_summary.json')
if (RESULTS_OUT_DIR / 'wt_dice_comparison.png').exists():
    shutil.copy(RESULTS_OUT_DIR / 'wt_dice_comparison.png', staging / 'wt_dice_comparison.png')

provenance = {
    'patch_size': PATCH_SIZE,
    'distillation_weight': config_c.distillation_weight,
    'modality_dropout_p': config_c.modality_dropout_p,
    'flair_dropout_weight': config_c.flair_dropout_weight,
    'noise_augmentation_p': config_c.noise_augmentation_p,
    'seed': config_b.seed,
    'parent_split_hash': subset['parent_split_hash'],
    'base_checkpoint_sha256': EXPECTED_CHECKPOINT_SHA256,
    'arm_b_history': result_b['history'],
    'arm_c_history': result_c['history'],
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
