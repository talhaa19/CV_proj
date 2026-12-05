"""Real CPU inference pipeline for the AdaMM student model (primary
methodology, instructor-approved 2026-12-05). Mirrors
oncoscope.inference.predict's structure (sliding-window inference, missing-
modality zero-fill, geometry restoration) for AdaMM's own architecture and
modality/label conventions, which genuinely differ from the MSD/SegResNet
pipeline (different channel order, different label taxonomy, modality-
specific Adapter Bank routing) -- kept as a parallel module rather than
parametrizing the MSD pipeline, to avoid risking that already-verified,
tested code under deadline pressure. Reuses the one piece that IS already
fully generic: oncoscope.inference.predict's `_load_separate_modalities`
(validates cross-modality shape/affine/finite-value agreement) and its
`IncompatibleModalityGeometryError`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import SlidingWindowInferer
from monai.transforms import NormalizeIntensity

from oncoscope.inference.predict import IncompatibleModalityGeometryError, _load_separate_modalities
from oncoscope.models.adamm.backbone import N_MODALITIES, modality_mask_to_combination_id
from oncoscope.models.adamm.lgrm import LesionPresenceHead, N_LESION_TYPES
from oncoscope.models.adamm.model import AdaMMConfig, AdaMMStudent, AdaMMTeacher
from oncoscope.preprocessing.adamm_transforms import PRETREAT_MODALITY_ORDER

REQUIRED_MODALITIES = PRETREAT_MODALITY_ORDER  # ["T1", "T1Gd", "T2", "FLAIR"]
REGIONS = ("NET", "ED", "ET")  # matches oncoscope.models.adamm.lgrm.LESION_TYPES order


class MissingModalityError(ValueError):
    pass


@dataclass
class AdaMMInferenceResult:
    probabilities: np.ndarray  # (3, H, W, D) float32, NET/ED/ET, ORIGINAL geometry
    binary_masks: np.ndarray  # (3, H, W, D) uint8, thresholded at 0.5 (gated by LGRM presence where available)
    presence_probabilities: Optional[np.ndarray]  # (3,) from LGRM, if lesion_head was supplied
    affine: np.ndarray
    original_shape: tuple
    present_modalities: list[str]
    missing_modalities: list[str]
    latency_seconds: float
    device: str


class AdaMMCheckpointRegistry:
    """Mirrors oncoscope.inference.predict.CheckpointRegistry's caching
    pattern, but keyed separately since AdaMM checkpoints are a different
    architecture/state-dict shape entirely and must never be cross-loaded
    into the MSD registry's cache by accident."""

    _cache: dict[str, tuple[AdaMMStudent, Optional[LesionPresenceHead]]] = {}

    @classmethod
    def get(cls, checkpoint_path: Path, lesion_checkpoint_path: Optional[Path], model_config: AdaMMConfig) -> tuple[AdaMMStudent, Optional[LesionPresenceHead]]:
        key = f"{Path(checkpoint_path).resolve()}|{Path(lesion_checkpoint_path).resolve() if lesion_checkpoint_path else ''}"
        if key not in cls._cache:
            student = AdaMMStudent(model_config)
            state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            result = student.load_state_dict(state_dict, strict=True)
            if result.missing_keys or result.unexpected_keys:
                raise RuntimeError(f"AdaMM student checkpoint mismatch: missing={result.missing_keys} unexpected={result.unexpected_keys}")
            student.eval()

            lesion_head = None
            if lesion_checkpoint_path is not None and Path(lesion_checkpoint_path).exists():
                lesion_channels = student.encoder.bottleneck_channels // 2
                lesion_head = LesionPresenceHead(in_channels=lesion_channels)
                lh_state = torch.load(lesion_checkpoint_path, map_location="cpu", weights_only=True)
                lh_result = lesion_head.load_state_dict(lh_state, strict=True)
                if lh_result.missing_keys or lh_result.unexpected_keys:
                    raise RuntimeError(f"LesionPresenceHead checkpoint mismatch: missing={lh_result.missing_keys} unexpected={lh_result.unexpected_keys}")
                lesion_head.eval()

            cls._cache[key] = (student, lesion_head)
        return cls._cache[key]

    @classmethod
    def clear(cls) -> None:
        cls._cache.clear()


class AdaMMTeacherCheckpointRegistry:
    """Mirrors AdaMMCheckpointRegistry's caching pattern for the teacher
    branch -- kept as a separate cache/class since AdaMMTeacher is a
    different architecture (no Adapter Bank, no GARM, no combination_id
    argument) and must never be cross-loaded with the student cache."""

    _cache: dict[str, AdaMMTeacher] = {}

    @classmethod
    def get(cls, checkpoint_path: Path, model_config: AdaMMConfig) -> AdaMMTeacher:
        key = str(Path(checkpoint_path).resolve())
        if key not in cls._cache:
            teacher = AdaMMTeacher(model_config)
            state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            result = teacher.load_state_dict(state_dict, strict=True)
            if result.missing_keys or result.unexpected_keys:
                raise RuntimeError(f"AdaMM teacher checkpoint mismatch: missing={result.missing_keys} unexpected={result.unexpected_keys}")
            teacher.eval()
            cls._cache[key] = teacher
        return cls._cache[key]

    @classmethod
    def clear(cls) -> None:
        cls._cache.clear()


def detect_missing_modalities(channels: dict[str, np.ndarray]) -> list[str]:
    return [m for m in REQUIRED_MODALITIES if m not in channels or channels[m] is None]


def _global_context_view(tensor: torch.Tensor, roi_size: tuple[int, int, int]) -> torch.Tensor:
    """A single reduced-resolution view of the ENTIRE volume at roi_size,
    for the LGRM presence head's "is there a lesion anywhere" decision.

    Real bug found and fixed (2026-12-05, independent audit, confirmed):
    the prior code called this a "center crop" but
    `tensor[:, :, :roi[0], :roi[1], :roi[2]]` actually takes the volume's
    first CORNER (index 0 in every spatial axis). A tumor essentially
    anywhere else in the volume would make that patch tumor-free, driving
    the presence decision toward "absent" and silently zeroing out a REAL
    detection project-wide regardless of where the tumor actually was.

    Fix: trilinear-downsample the whole volume to roi_size instead of
    cropping any sub-region, so every voxel contributes to the decision --
    the spatially appropriate choice for a single global judgment (a crop
    is local by construction and would still miss most of the volume no
    matter where it's centered). Returns the tensor unchanged if every
    spatial dimension is already <= roi_size."""
    if any(tensor.shape[2 + i] > roi_size[i] for i in range(3)):
        return F.interpolate(tensor, size=roi_size, mode="trilinear", align_corners=False)
    return tensor


def _decode_mutually_exclusive_masks(probs: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """probs: (C, H, W, D) independent per-channel sigmoid probabilities.

    Real bug found and fixed (2026-12-05, independent audit, item 8,
    confirmed): this module's NET/ED/ET convention (see lgrm.py's own
    HONEST NOTE) is the paper's raw, largely DISJOINT anatomical regions --
    NOT this project's established nested WT/TC/ET convention elsewhere,
    where overlap between channels is expected and correct. Thresholding
    each of the 3 independent sigmoid channels at 0.5 separately (the prior
    behavior) can and does produce voxels assigned to more than one of
    NET/ED/ET simultaneously, which is not a physically meaningful result
    for disjoint regions.

    Fix: decode as mutually exclusive by construction -- each voxel is
    assigned to at most one channel, the single highest-probability one,
    and only if that probability clears `threshold`; otherwise the voxel is
    background (all channels 0). This is the standard argmax-style decoding
    for independent-sigmoid heads over mutually-exclusive classes, applied
    only at this post-processing/inference step -- it does not touch how
    the model is trained (BCE per channel remains the correct training
    loss regardless of how predictions are decoded afterward)."""
    best_channel = np.argmax(probs, axis=0)  # (H, W, D), the single most-likely class per voxel
    best_prob = np.max(probs, axis=0)
    active = best_prob >= threshold
    binary = np.zeros_like(probs, dtype=np.uint8)
    for channel in range(probs.shape[0]):
        binary[channel] = ((best_channel == channel) & active).astype(np.uint8)
    return binary


def run_adamm_inference(
    checkpoint_path: Path,
    modality_paths: dict[str, Path],
    lesion_checkpoint_path: Optional[Path] = None,
    model_config: Optional[AdaMMConfig] = None,
    roi_size: tuple[int, int, int] = (64, 64, 64),
    sw_batch_size: int = 1,
    overlap: float = 0.25,
    presence_threshold: float = 0.5,
) -> AdaMMInferenceResult:
    """Real sliding-window inference with the trained AdaMM student. Exactly
    mirrors oncoscope.inference.predict.run_inference's missing-modality
    zero-fill + geometry-restoration philosophy, for AdaMM's own channel
    order (T1, T1Gd, T2, FLAIR) and 3-class (NET, ED, ET) label convention
    -- see oncoscope/preprocessing/adamm_transforms.py for why this dataset
    needs its own conventions rather than reusing MSD's.

    `lesion_checkpoint_path`: optional. If given and present, Eq. 16's
    inference-time false-positive suppression (gate the predicted
    probability map by the LGRM's own presence prediction) is applied; if
    absent, binary_masks is just a plain 0.5 threshold with no gating --
    disclosed via `presence_probabilities` being None in the result, not
    silently pretended to be gated."""
    model_config = model_config or AdaMMConfig(out_channels=N_LESION_TYPES)
    t0 = time.perf_counter()

    channels, affine = _load_separate_modalities(modality_paths)
    missing = detect_missing_modalities(channels)
    present = [m for m in REQUIRED_MODALITIES if m not in missing]
    if missing:
        reference_shape = next(iter(channels.values())).shape
        for m in missing:
            channels[m] = np.zeros(reference_shape, dtype=np.float32)

    original_shape = next(iter(channels.values())).shape
    stacked = np.stack([channels[m] for m in REQUIRED_MODALITIES], axis=0)  # already in this module's own order
    tensor = torch.from_numpy(stacked).float()
    tensor = NormalizeIntensity(nonzero=True, channel_wise=True)(tensor).unsqueeze(0)  # (1, 4, H, W, D)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    student, lesion_head = AdaMMCheckpointRegistry.get(checkpoint_path, lesion_checkpoint_path, model_config)
    student = student.to(device)
    tensor = tensor.to(device)

    present_flags = [m not in missing for m in REQUIRED_MODALITIES]
    combination_id = modality_mask_to_combination_id(present_flags)

    def _student_forward(x: torch.Tensor) -> torch.Tensor:
        out = student(x, combination_id)
        return out["logits"]

    inferer = SlidingWindowInferer(roi_size=roi_size, sw_batch_size=sw_batch_size, overlap=overlap, mode="gaussian")
    with torch.no_grad():
        logits = inferer(tensor, _student_forward)
        probs = torch.sigmoid(logits)[0].cpu().numpy().astype(np.float32)  # (3, H, W, D)

    presence_probs = None
    if lesion_head is not None:
        # LGRM's presence head operates on an intermediate decoder feature (u2), not the final
        # full-resolution logits -- re-run just the student's forward once more (not through the
        # sliding-window wrapper; a single global-context forward is enough for a presence decision).
        # See _global_context_view's docstring for the real corner-crop bug this replaced.
        with torch.no_grad():
            global_context = _global_context_view(tensor, roi_size)
            out = student(global_context, combination_id)
            _, p_hat = lesion_head(out["u2"])
            presence_probs = p_hat[0].cpu().numpy()
        gate = (presence_probs > presence_threshold).astype(np.float32)
        probs = probs * gate[:, None, None, None]

    binary = _decode_mutually_exclusive_masks(probs)
    latency = time.perf_counter() - t0

    return AdaMMInferenceResult(
        probabilities=probs, binary_masks=binary, presence_probabilities=presence_probs,
        affine=affine, original_shape=original_shape, present_modalities=present, missing_modalities=missing,
        latency_seconds=latency, device=device,
    )


def run_adamm_teacher_inference(
    checkpoint_path: Path,
    modality_paths: dict[str, Path],
    model_config: Optional[AdaMMConfig] = None,
    roi_size: tuple[int, int, int] = (64, 64, 64),
    sw_batch_size: int = 1,
    overlap: float = 0.25,
) -> AdaMMInferenceResult:
    """Teacher-branch counterpart to run_adamm_inference, added 2026-12-05
    for the required teacher-vs-student comparison (see model.py's own
    module docstring: "the teacher branch performs high-quality
    segmentation using complete multi-modal inputs"). Unlike the student,
    the teacher was never trained on a missing-modality input (no Adapter
    Bank, no combination_id routing) -- zero-filling a missing channel here
    would feed the teacher a distribution it never saw and produce a
    meaningless number, so this raises rather than silently zero-filling.
    Only ever called with all four modalities present (the "complete"
    condition), by construction from the evaluation script.

    presence_probabilities is always None: LGRM is shared architecture, but
    the real deployment flow never gates the teacher's output with it (the
    teacher is training/evaluation-only, discarded at inference -- model.py
    docstring), so there is no trained inference-time use of it here to
    reproduce honestly."""
    model_config = model_config or AdaMMConfig(out_channels=N_LESION_TYPES)
    t0 = time.perf_counter()

    channels, affine = _load_separate_modalities(modality_paths)
    missing = detect_missing_modalities(channels)
    if missing:
        raise MissingModalityError(f"AdaMM teacher inference requires all 4 modalities (complete condition only); missing: {missing}")
    present = list(REQUIRED_MODALITIES)

    original_shape = next(iter(channels.values())).shape
    stacked = np.stack([channels[m] for m in REQUIRED_MODALITIES], axis=0)
    tensor = torch.from_numpy(stacked).float()
    tensor = NormalizeIntensity(nonzero=True, channel_wise=True)(tensor).unsqueeze(0)  # (1, 4, H, W, D)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher = AdaMMTeacherCheckpointRegistry.get(checkpoint_path, model_config)
    teacher = teacher.to(device)
    tensor = tensor.to(device)

    def _teacher_forward(x: torch.Tensor) -> torch.Tensor:
        return teacher(x)["logits"]

    inferer = SlidingWindowInferer(roi_size=roi_size, sw_batch_size=sw_batch_size, overlap=overlap, mode="gaussian")
    with torch.no_grad():
        logits = inferer(tensor, _teacher_forward)
        probs = torch.sigmoid(logits)[0].cpu().numpy().astype(np.float32)  # (3, H, W, D)

    binary = _decode_mutually_exclusive_masks(probs)
    latency = time.perf_counter() - t0

    return AdaMMInferenceResult(
        probabilities=probs, binary_masks=binary, presence_probabilities=None,
        affine=affine, original_shape=original_shape, present_modalities=present, missing_modalities=[],
        latency_seconds=latency, device=device,
    )
