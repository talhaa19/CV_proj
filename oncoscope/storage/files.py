"""Filesystem helpers for study uploads -- path-traversal-safe, size-limited."""
from __future__ import annotations

from pathlib import Path

from oncoscope.storage.db import storage_root

MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500MB; MSD 4D volumes run ~25-30MB uncompressed-ish gz
ALLOWED_SUFFIXES = {".nii", ".gz"}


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
