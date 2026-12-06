"""Builds the portable offline demo and its delivery ZIP.

    python scripts/build_portable_demo.py [--out portable_build] [--build-wheelhouse] [--zip]

1. Checks the AdaMM checkpoints against configs/demo_bundle.json and the
   hashes protocol v2 recorded, that the frontend build calls its own
   origin, and that the sample patients are validation patients.
2. Copies the paths listed in configs/demo_bundle.json into
   <out>/OncoScope3D_Demo/, and the sample patients' four MRI files (not
   their segmentations) into demo_samples/.
3. Adds the offline wheelhouse: <out>/wheelhouse, filled by
   --build-wheelhouse with `pip download` of requirements-runtime.txt (the
   only step that needs the internet).
4. Writes bundle_manifest.json (SHA-256 of every file) and refuses to
   finish if code, configuration, the frontend or the instructions name
   this machine's project folder, or any file names the home folder.
   Research artifacts that record the original runs' folder as provenance
   are kept unmodified and listed in the manifest.
5. With --zip, writes <out>/OncoScope3D_Portable_Demo.zip and re-reads it.

Nothing under <out> goes into git (see .gitignore).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "configs" / "demo_bundle.json").read_text(encoding="utf-8"))
BUNDLE_NAME = "OncoScope3D_Demo"
ZIP_NAME = "OncoScope3D_Portable_Demo.zip"
TEXT_SUFFIXES = {".py", ".json", ".md", ".bat", ".txt", ".csv", ".html", ".js", ".css", ".svg"}
STORED_SUFFIXES = {".whl", ".pt", ".gz", ".png", ".webp", ".woff2", ".glb", ".zip"}  # already compressed
REMOTE_API_BASE = re.compile(r"""["'`](https?://[^"'`\s]+?/api/v1)/?["'`]""")
SAMPLE_SUFFIX = {"t1n": "T1", "t1c": "T1Gd", "t2w": "T2", "t2f": "FLAIR"}
SAMPLES_README = """# Demo MRI samples

Two de-identified patients from the validation split of the project's frozen
137/24/39 split (never used for training or for the held-out test results):

| Folder | Use in the demo |
|---|---|
| `BraTS-MET-00090-000` | complete modalities: upload all four files |
| `BraTS-MET-00100-000` | missing modality: upload all files except `-t1c` (T1Gd) |

In **New analysis**, assign each file to its modality:

| File ending | Modality |
|---|---|
| `-t1n.nii.gz` | T1 |
| `-t1c.nii.gz` | T1Gd (post-contrast) |
| `-t2w.nii.gz` | T2 |
| `-t2f.nii.gz` | FLAIR |

## Source and licence

Ramakrishnan et al., Pretreat-MetsToBrain-Masks, *Scientific Data* 11 (2024),
The Cancer Imaging Archive, https://doi.org/10.7937/6be1-r748, licensed under
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The four MRI files
per patient are copied unmodified from the TCIA release; the segmentations
are not included. Their SHA-256 hashes are in `bundle_manifest.json`.

Research use only. OncoScope 3D is not a clinically validated device.
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def check_sources() -> None:
    protocol = json.loads((ROOT / "configs" / "spatial_refinement_protocol_v2.json").read_text(encoding="utf-8"))["model"]
    recorded = {protocol["student"]: protocol["student_sha256"], protocol["lesion_head"]: protocol["lesion_head_sha256"]}
    for relative, expected in SPEC["checkpoints"].items():
        if recorded.get(relative) != expected:
            raise SystemExit(f"{relative}: configs/demo_bundle.json and protocol v2 disagree on the checkpoint hash")
        if sha256(ROOT / relative) != expected:
            raise SystemExit(f"{relative} does not match its recorded SHA-256; refusing to bundle it")
    dist = ROOT / "frontend" / "dist"
    remote = {m for js in (dist / "assets").glob("*.js") for m in REMOTE_API_BASE.findall(js.read_text(encoding="utf-8", errors="replace"))}
    if remote:
        raise SystemExit(f"frontend/dist calls a remote API {sorted(remote)}; rebuild it: cd frontend, then npm run build with VITE_API_BASE unset")
    split = json.loads((ROOT / "data" / "manifests" / "pretreat_metstobrain_masks_splits.json").read_text(encoding="utf-8"))["split"]
    samples = SPEC["samples"]
    for pid in samples["patients"]:
        if pid not in split[samples["split"]]:
            raise SystemExit(f"{pid} is not in the {samples['split']} split; demo samples must not come from the test split")


def copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def stage(bundle: Path, wheelhouse: Path | None) -> None:
    if bundle.exists():
        shutil.rmtree(bundle)
    copied = 0
    for pattern in SPEC["copy"]:
        matches = [p for p in ROOT.glob(pattern) if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
        if not matches:
            raise SystemExit(f"nothing matches {pattern!r}")
        for source in matches:
            copy_file(source, bundle / source.relative_to(ROOT))
            copied += 1
    for source, target in SPEC["copy_as"].items():
        copy_file(ROOT / source, bundle / target)
        copied += 1
    for relative in SPEC["checkpoints"]:
        copy_file(ROOT / relative, bundle / relative)
        copied += 1
    samples = SPEC["samples"]
    for pid in samples["patients"]:
        for suffix in samples["files"]:
            name = f"{pid}-{suffix}.nii.gz"
            copy_file(ROOT / samples["source_dir"] / pid / name, bundle / "demo_samples" / pid / name)
            copied += 1
    (bundle / "demo_samples" / "README.md").write_text(SAMPLES_README, encoding="utf-8")
    if wheelhouse is not None:
        wheels = sorted(wheelhouse.glob("*.whl"))
        if not wheels:
            raise SystemExit(f"{wheelhouse} has no wheels; run with --build-wheelhouse")
        for wheel in wheels:
            copy_file(wheel, bundle / "wheelhouse" / wheel.name)
        copied += len(wheels)
    print(f"staged {copied} files in {bundle}")


def build_wheelhouse(wheelhouse: Path) -> None:
    wheelhouse.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sys.executable, "-m", "pip", "download", "--disable-pip-version-check",
        "-r", str(ROOT / "requirements-runtime.txt"), "-d", str(wheelhouse),
        "--only-binary=:all:", "--platform", "win_amd64", "--python-version", "3.12",
        "--implementation", "cp", "--abi", "cp312",
        "--extra-index-url", "https://download.pytorch.org/whl/cpu",
    ], check=True)


def _spellings(path: Path) -> set[str]:
    text = str(path)
    return {s.lower() for s in (text, text.replace("\\", "/"), text.replace("\\", "\\\\"))}


def check_no_machine_paths(bundle: Path) -> list[str]:
    """Refuses a bundle in which a file the demo runs or reads as
    instructions names this machine's project folder, and any file that
    names the home folder (it carries the user name). Research artifacts
    are the exception for the project folder: they record where the
    original training and evaluation runs found their checkpoints. They are
    bundled unmodified, the demo never opens those paths, and the returned
    list of them goes into the manifest."""
    project, home = _spellings(ROOT), _spellings(Path.home())
    failures, recorded = [], []
    for path in sorted(bundle.rglob("*")):
        if not (path.is_file() and path.suffix in TEXT_SUFFIXES):
            continue
        relative = path.relative_to(bundle).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace").lower()
        if any(n in text for n in home):
            failures.append(f"{relative}: the home folder")
        elif any(n in text for n in project):
            if relative.startswith("artifacts/"):
                recorded.append(relative)
            else:
                failures.append(f"{relative}: the project folder")
    if failures:
        raise SystemExit("machine-specific paths in the bundle:\n  " + "\n  ".join(failures))
    return recorded


def write_manifest(bundle: Path, recorded_paths: list[str]) -> int:
    files = sorted(p for p in bundle.rglob("*") if p.is_file())
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": git("rev-parse", "HEAD"),
        # Tracked files only: untracked ones (local logs, scratch output) are
        # not part of the source and would make every build look modified.
        "tracked_files_modified_since_commit": git("diff", "--name-only", "HEAD").splitlines(),
        "python_used_to_build": sys.version.split()[0],
        "artifacts_recording_original_run_paths": recorded_paths,
        "sha256": {p.relative_to(bundle).as_posix(): sha256(p) for p in files},
    }
    (bundle / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return len(files)


def write_zip(bundle: Path, zip_path: Path) -> None:
    tmp = zip_path.with_name(f".{zip_path.name}.tmp")
    files = sorted(p for p in bundle.rglob("*") if p.is_file())
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            method = zipfile.ZIP_STORED if path.suffix in STORED_SUFFIXES else zipfile.ZIP_DEFLATED
            archive.write(path, arcname=f"{BUNDLE_NAME}/{path.relative_to(bundle).as_posix()}", compress_type=method)
    with zipfile.ZipFile(tmp) as archive:
        bad = archive.testzip()
        names = archive.namelist()
    if bad is not None or len(names) != len(files):
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"ZIP verification failed (bad entry {bad}, {len(names)} of {len(files)} entries)")
    os.replace(tmp, zip_path)
    print(f"{zip_path}: {len(names)} entries, {zip_path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "portable_build")
    parser.add_argument("--build-wheelhouse", action="store_true", help="download the pinned wheels into <out>/wheelhouse first (needs internet)")
    parser.add_argument("--no-wheelhouse", action="store_true", help="leave the wheelhouse out (SETUP.bat then installs from the internet)")
    parser.add_argument("--zip", action="store_true", help="also write the delivery ZIP")
    args = parser.parse_args()

    check_sources()
    wheelhouse = args.out / "wheelhouse"
    if args.build_wheelhouse:
        build_wheelhouse(wheelhouse)
    bundle = args.out / BUNDLE_NAME
    stage(bundle, None if args.no_wheelhouse else wheelhouse)
    recorded = check_no_machine_paths(bundle)
    if recorded:
        print(f"{len(recorded)} research artifacts record the original runs' folder (kept unmodified, listed in the manifest)")
    count = write_manifest(bundle, recorded)
    print(f"bundle_manifest.json: {count} files hashed")
    if args.zip:
        write_zip(bundle, args.out / ZIP_NAME)


if __name__ == "__main__":
    main()
