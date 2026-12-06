"""Real CPU (auto-CUDA) inference pipeline for the pretrained SegResNet
reference model. Loads NIfTI input (single 4D volume or four separate 3D
modality files), reorders channels to the checkpoint's expected order,
runs sliding-window inference, restores original geometry, and writes a
segmentation mask back to NIfTI.

Overlap-uncertain: see docs/research/checkpoint_acquisition_m2b.md. Any
result produced here using the acquired MONAI checkpoint on this project's
val/test patients is NOT independent generalization evidence.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import torch
from monai.inferers import SlidingWindowInferer
from monai.transforms import NormalizeIntensity

from oncoscope.models.baseline.segresnet_reference import build_reference_segresnet
from oncoscope.preprocessing.transforms import MONAI_BUNDLE_MODALITY_ORDER, MSD_BRAIN_MODALITY_ORDER

REQUIRED_MODALITIES = MSD_BRAIN_MODALITY_ORDER  # ["FLAIR", "T1w", "T1gd", "T2w"]


class MissingModalityError(ValueError):
    pass


class IncompatibleModalityGeometryError(ValueError):
    pass


@dataclass
class InferenceResult:
    probabilities: np.ndarray  # (3, H, W, D) float32, TC/WT/ET, in ORIGINAL geometry
    binary_masks: np.ndarray  # (3, H, W, D) uint8, thresholded at 0.5
    affine: np.ndarray
    original_shape: tuple
    present_modalities: list[str]
    missing_modalities: list[str]
    latency_seconds: float
    peak_rss_mb: Optional[float]
    device: str


class CheckpointRegistry:
    """Caches loaded models by checkpoint path so repeated inference calls
    (e.g. across API requests) don't re-deserialize weights each time."""

    _cache: dict[str, torch.nn.Module] = {}

    @classmethod
    def get(cls, checkpoint_path: Path) -> torch.nn.Module:
        key = str(checkpoint_path.resolve())
        if key not in cls._cache:
            model = build_reference_segresnet()
            state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            result = model.load_state_dict(state_dict, strict=True)
            if result.missing_keys or result.unexpected_keys:
                raise RuntimeError(f"checkpoint mismatch: missing={result.missing_keys} unexpected={result.unexpected_keys}")
            model.eval()
            cls._cache[key] = model
        return cls._cache[key]

    @classmethod
    def clear(cls) -> None:
        cls._cache.clear()


class VolumeTooLargeError(ValueError):
    pass


def _check_volume_size(img, label: str) -> None:
    """Refuses, from the header alone, a volume larger than
    ONCOSCOPE_MAX_VOXELS elements, every channel of a 4D file counted
    (unset or 0 = no limit; the public demo sets one). A small compressed
    upload can claim any shape, and loading it allocates four bytes per
    element before a single value is checked."""
    value = os.environ.get("ONCOSCOPE_MAX_VOXELS", "").strip()
    limit = int(value) if value else 0
    if len(img.shape) not in (3, 4):
        raise ValueError(f"{label} has {len(img.shape)} dimensions, expected a 3D (or 4D) volume")
    elements = math.prod(int(n) for n in img.shape)
    if limit > 0 and elements > limit:
        raise VolumeTooLargeError(f"{label} has shape {tuple(img.shape)} ({elements} voxels), more than this server's limit of {limit}")


def _load_single_4d(path: Path) -> tuple[np.ndarray, np.ndarray]:
    img = nib.load(str(path))
    _check_volume_size(img, str(path.name))
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim != 4 or data.shape[-1] != 4:
        raise ValueError(f"{path} is not a (H,W,D,4) 4D multimodal volume, got shape {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError(f"{path} contains non-finite (NaN/Inf) values")
    # MSD stores channel-last in order FLAIR, T1w, T1gd, T2w (dataset.json 'modality' field)
    channels = {name: data[..., i] for i, name in enumerate(MSD_BRAIN_MODALITY_ORDER)}
    return channels, img.affine


def _load_separate_modalities(paths: dict[str, Path]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Audit-correction (M2-C, confirmed finding #10): previously captured
    only the FIRST modality's affine and never checked that the others
    actually agreed with it in shape or affine -- silently proceeding on
    spatially misaligned input (or garbage values) and letting the
    resulting segmentation be presented as if the input were valid. Every
    modality's shape and affine are now checked against the first, and
    every modality's values are confirmed finite, before anything is
    returned -- raises loudly on the first mismatch rather than warning
    and continuing."""
    channels: dict[str, np.ndarray] = {}
    reference_affine: Optional[np.ndarray] = None
    reference_shape: Optional[tuple] = None
    reference_name: Optional[str] = None
    for name, p in paths.items():
        img = nib.load(str(p))
        _check_volume_size(img, f"modality {name!r}")
        arr = np.asarray(img.dataobj, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[..., 0]
        if not np.isfinite(arr).all():
            raise ValueError(f"modality {name!r} ({p}) contains non-finite (NaN/Inf) values")
        if reference_affine is None:
            reference_affine, reference_shape, reference_name = img.affine, arr.shape, name
        else:
            if arr.shape != reference_shape:
                raise IncompatibleModalityGeometryError(
                    f"modality {name!r} has shape {arr.shape}, does not match {reference_name!r}'s shape {reference_shape}"
                )
            if not np.allclose(img.affine, reference_affine, atol=1e-3):
                raise IncompatibleModalityGeometryError(
                    f"modality {name!r}'s affine does not match {reference_name!r}'s affine -- modalities "
                    "are not spatially aligned; refusing to segment a geometrically inconsistent input set"
                )
        channels[name] = arr
    return channels, reference_affine


def detect_missing_modalities(channels: dict[str, np.ndarray]) -> list[str]:
    return [m for m in REQUIRED_MODALITIES if m not in channels or channels[m] is None]


def _resource_peak_rss_mb() -> Optional[float]:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except ImportError:
        try:
            import resource

            # ru_maxrss is KB on Linux, bytes on macOS; Windows has no resource module.
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except (ImportError, AttributeError):
            return None


def run_inference(
    checkpoint_path: Optional[Path] = None,
    image_path: Optional[Path] = None,
    modality_paths: Optional[dict[str, Path]] = None,
    missing_modality_fill: str = "zeros",
    roi_size: tuple[int, int, int] = (96, 96, 96),
    sw_batch_size: int = 1,
    overlap: float = 0.25,
    model: Optional[torch.nn.Module] = None,
) -> InferenceResult:
    """Run real sliding-window inference on one patient.

    Exactly one of `image_path` (single 4D NIfTI) or `modality_paths`
    (dict of modality name -> 3D NIfTI path) must be given.

    Exactly one of `checkpoint_path` (loaded/cached via CheckpointRegistry
    -- the baseline-reference-checkpoint path used throughout M2-B) or
    `model` (an already-constructed, already-loaded nn.Module, e.g. a
    trained distillation student's `.model` from
    oncoscope.models.improved.distillation.FeatureExtractingSegResNet) must
    be given -- added so the M2-C GPU notebook can evaluate the trained
    students with the exact same sliding-window/geometry-restoration
    pipeline as the baseline, rather than a second, separately-written
    evaluation path for trained models."""
    if (image_path is None) == (modality_paths is None):
        raise ValueError("pass exactly one of image_path or modality_paths")
    if (checkpoint_path is None) == (model is None):
        raise ValueError("pass exactly one of checkpoint_path or model")

    t0 = time.perf_counter()

    if image_path is not None:
        channels, affine = _load_single_4d(image_path)
    else:
        channels, affine = _load_separate_modalities(modality_paths)

    missing = detect_missing_modalities(channels)
    present = [m for m in REQUIRED_MODALITIES if m not in missing]
    if missing:
        if missing_modality_fill != "zeros":
            raise MissingModalityError(f"missing modalities {missing} and no fill policy other than 'zeros' is implemented")
        reference_shape = next(iter(channels.values())).shape
        for m in missing:
            channels[m] = np.zeros(reference_shape, dtype=np.float32)

    original_shape = next(iter(channels.values())).shape

    # stack in MSD order, then reorder to the checkpoint's expected order
    stacked = np.stack([channels[m] for m in MSD_BRAIN_MODALITY_ORDER], axis=0)
    index_map = [MSD_BRAIN_MODALITY_ORDER.index(name) for name in MONAI_BUNDLE_MODALITY_ORDER]
    reordered = stacked[index_map]  # (4, H, W, D) in T1c, T1, T2, FLAIR order

    tensor = torch.from_numpy(reordered).unsqueeze(0).float()  # (1, 4, H, W, D)
    tensor = NormalizeIntensity(nonzero=True, channel_wise=True)(tensor[0]).unsqueeze(0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = CheckpointRegistry.get(checkpoint_path) if model is None else model
    net = net.to(device)
    net.eval()
    tensor = tensor.to(device)

    inferer = SlidingWindowInferer(roi_size=roi_size, sw_batch_size=sw_batch_size, overlap=overlap, mode="gaussian")

    with torch.no_grad():
        logits = inferer(tensor, net)
        probs = torch.sigmoid(logits)[0].cpu().numpy().astype(np.float32)  # (3, H, W, D), multi-label

    binary = (probs >= 0.5).astype(np.uint8)
    latency = time.perf_counter() - t0

    return InferenceResult(
        probabilities=probs,
        binary_masks=binary,
        affine=affine,
        original_shape=original_shape,
        present_modalities=present,
        missing_modalities=missing,
        latency_seconds=latency,
        peak_rss_mb=_resource_peak_rss_mb(),
        device=device,
    )


def save_segmentation_nifti(result: InferenceResult, output_path: Path, channel: int = 1) -> Path:
    """Writes one output channel (default channel 1 = Whole Tumor) as a
    single-volume NIfTI mask in the input's original affine/geometry."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask = result.binary_masks[channel]
    img = nib.Nifti1Image(mask.astype(np.uint8), result.affine)
    nib.save(img, str(output_path))
    return output_path
