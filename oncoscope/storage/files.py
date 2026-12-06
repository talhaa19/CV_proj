"""Filesystem helpers for study uploads -- path-traversal-safe, size-limited."""
from __future__ import annotations

import os
from pathlib import Path

from oncoscope.storage.db import storage_root

# Deployment-configuration finding (2026-12-05, manual acceptance testing, item 7): this was a
# hardcoded constant with no way to tune it per-deployment without editing source. Same
# ONCOSCOPE_* env-var convention as storage.db's ONCOSCOPE_DB_PATH/ONCOSCOPE_STORAGE_ROOT; unset
# keeps the previous 500MB default (MSD 4D volumes run ~25-30MB uncompressed-ish gz) unchanged.
MAX_UPLOAD_BYTES = int(os.environ.get("ONCOSCOPE_MAX_UPLOAD_BYTES", 500 * 1024 * 1024))


class UploadTooLargeError(ValueError):
    pass


class UnsupportedFileTypeError(ValueError):
    pass


class PathTraversalError(ValueError):
    pass


def study_dir(study_id: str) -> Path:
    root = storage_root() / "studies" / study_id
    root.mkdir(parents=True, exist_ok=True)
    return root


def safe_filename(name: str) -> str:
    """Rejects any path-separator or parent-reference content -- the only
    thing allowed through is a bare filename."""
    candidate = Path(name).name
    if candidate != name or candidate in ("", ".", "..") or "\\" in name or "/" in name:
        raise PathTraversalError(f"unsafe filename: {name!r}")
    suffix_ok = candidate.endswith(".nii.gz") or candidate.endswith(".nii")
    if not suffix_ok:
        raise UnsupportedFileTypeError(f"only .nii/.nii.gz accepted, got {candidate!r}")
    return candidate


def save_upload(study_id: str, filename: str, content: bytes) -> Path:
    if len(content) > MAX_UPLOAD_BYTES:
        raise UploadTooLargeError(f"{len(content)} bytes exceeds {MAX_UPLOAD_BYTES} byte limit")
    clean_name = safe_filename(filename)
    dest = study_dir(study_id) / clean_name
    resolved = dest.resolve()
    if study_dir(study_id).resolve() not in resolved.parents and resolved != study_dir(study_id).resolve():
        raise PathTraversalError(f"resolved path {resolved} escapes study directory")
    dest.write_bytes(content)
    return dest
