"""Deployment-checkpoint export for AdaMM -- directive section 13: "Export
deployment-compatible checkpoints separately from resumable training
checkpoints." Mirrors the MSD track's own
oncoscope.models.improved.training.export_deployment_state_dict pattern
(strip wrapper prefixes, strict-validate against the real plain
architecture before writing, never hand back a file that would only fail
later).

Training checkpoints here come in two kinds:
- teacher_main_best.pt / _last.pt: AdaMMTeacher.state_dict() directly (no
  wrapper -- oncoscope.models.adamm.teacher_training.pretrain_teacher saves
  the teacher model itself, not a bundle), so no prefix stripping is needed
  for the teacher -- it IS already deployment-shaped. This function still
  strict-validates it against a fresh AdaMMTeacher before calling it
  deployment-ready, same discipline as the student path.
- student_main_best.pt / _last.pt: AdaMMTrainableBundle.state_dict(), whose
  keys are prefixed `student.`, `lesion_head.`, `discriminator.` (see
  oncoscope.models.adamm.training.AdaMMTrainableBundle) -- this function
  splits that into two separate deployment files, since
  oncoscope.inference.adamm_predict loads the student and the lesion head
  as two independent checkpoints (the discriminator is training-only and
  is never exported -- it has no role at inference time, same as BBDM's
  discriminator and GSME per the paper's own Section 3 description of what
  the student branch retains)."""
from __future__ import annotations

from pathlib import Path

import torch

from oncoscope.models.adamm.lgrm import LesionPresenceHead
from oncoscope.models.adamm.model import AdaMMConfig, AdaMMStudent, AdaMMTeacher


def export_teacher_deployment_state_dict(checkpoint_path: Path, output_path: Path, model_config: AdaMMConfig) -> Path:
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    state = ckpt["model_state"]
    probe = AdaMMTeacher(model_config)
    result = probe.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"teacher deployment export of {checkpoint_path} is incompatible: missing={result.missing_keys} unexpected={result.unexpected_keys}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output_path)
    return output_path


def export_student_deployment_state_dicts(checkpoint_path: Path, student_output_path: Path, lesion_head_output_path: Path, model_config: AdaMMConfig) -> tuple[Path, Path]:
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    wrapped_state = ckpt["model_state"]

    student_state = {k[len("student."):]: v for k, v in wrapped_state.items() if k.startswith("student.")}
    lesion_head_state = {k[len("lesion_head."):]: v for k, v in wrapped_state.items() if k.startswith("lesion_head.")}
    if not student_state:
        raise RuntimeError(f"{checkpoint_path} contains no 'student.' prefixed keys -- not an AdaMMTrainableBundle checkpoint")
    if not lesion_head_state:
        raise RuntimeError(f"{checkpoint_path} contains no 'lesion_head.' prefixed keys -- not an AdaMMTrainableBundle checkpoint")

    student_probe = AdaMMStudent(model_config)
    student_result = student_probe.load_state_dict(student_state, strict=True)
    if student_result.missing_keys or student_result.unexpected_keys:
        raise RuntimeError(f"student deployment export of {checkpoint_path} is incompatible: missing={student_result.missing_keys} unexpected={student_result.unexpected_keys}")

    lesion_channels = student_probe.encoder.bottleneck_channels // 2
    lesion_probe = LesionPresenceHead(in_channels=lesion_channels)
    lesion_result = lesion_probe.load_state_dict(lesion_head_state, strict=True)
    if lesion_result.missing_keys or lesion_result.unexpected_keys:
        raise RuntimeError(f"lesion-head deployment export of {checkpoint_path} is incompatible: missing={lesion_result.missing_keys} unexpected={lesion_result.unexpected_keys}")

    student_output_path, lesion_head_output_path = Path(student_output_path), Path(lesion_head_output_path)
    student_output_path.parent.mkdir(parents=True, exist_ok=True)
    lesion_head_output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(student_state, student_output_path)
    torch.save(lesion_head_state, lesion_head_output_path)
    return student_output_path, lesion_head_output_path
