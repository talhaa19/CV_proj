"""Patient-level manifest schema — the frozen record of what data exists, where
it came from, and how to tell if it has silently changed.

Fields match the schema specified in oncoscope_gate0/CLAUDE_GATE0.txt (M0 gate)."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path


@dataclasses.dataclass
class PatientRecord:
    patient_id: str
    source: str  # e.g. "MSD-Task01_BrainTumour-v1.0"
    split: str  # "train" | "val" | "test" — frozen before any training
    modality_paths: dict[str, str]  # {"FLAIR": "...", "T1w": "...", ...}
    mask_path: str | None
    sha256: dict[str, str]  # per-file hash, including the mask
    affine: list[list[float]]  # 4x4, reference affine for this patient
    spacing: tuple[float, float, float]
    provenance: str  # license, source URL, download date

    def to_json(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "PatientRecord":
        return cls(**data)


def load_manifest(path: Path) -> list[PatientRecord]:
    records = json.loads(Path(path).read_text())
    return [PatientRecord.from_json(r) for r in records]


def save_manifest(records: list[PatientRecord], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([r.to_json() for r in records], indent=2))


def manifest_sha256(path: Path) -> str:
    """Hash of the manifest file itself — freezes the split so it can't drift silently."""
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
