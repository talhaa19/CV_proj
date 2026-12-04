"""CPU feasibility probe for AdaMM at increasing spatial resolutions, up to
and including the paper's native 160x192x168 input size (Section 4.2).

Safety note (this machine is shared with other concurrent sessions,
confirmed via this project's own session history): this script checks its
own process RSS before attempting each larger resolution and aborts BEFORE
attempting a step if the current RSS already exceeds MEMORY_CEILING_BYTES,
rather than letting memory balloon unsupervised. Run in the foreground, not
backgrounded, so it can be interrupted immediately if needed.

Directive section 10-11: "The paper uses 160x192x168 input volumes. First
assess that original configuration. If it exceeds available RAM or compute,
investigate smaller architecturally compatible patches." This script
produces that assessment with real numbers, not an estimate.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oncoscope.models.adamm.backbone import N_MODALITIES, modality_mask_to_combination_id
from oncoscope.models.adamm.bbdm import BottleneckDiscriminator
from oncoscope.models.adamm.lgrm import LesionPresenceHead, N_LESION_TYPES
from oncoscope.models.adamm.model import AdaMMConfig, AdaMMStudent, AdaMMTeacher, joint_loss

MEMORY_CEILING_BYTES = 6 * 1024 ** 3  # 6GB -- leaves real headroom on a 16GB machine shared with other sessions
OUT_PATH = ROOT / "artifacts" / "adamm_cpu" / "feasibility_probe.json"
# Candidate sizes approaching the paper's 160x192x168 (not exactly cubic): tested as even cubes first
# (simpler to reason about memory scaling), then the paper's own exact non-cubic shape last if budget allows.
CANDIDATE_SIZES: list[tuple[int, int, int]] = [(32, 32, 32), (64, 64, 64), (96, 96, 96), (128, 128, 128), (160, 192, 168)]


def current_rss_bytes() -> int:
    return psutil.Process().memory_info().rss


def probe_one_size(shape: tuple[int, int, int], base_channels: int = 16) -> dict:
    torch.set_num_threads(4)
    config = AdaMMConfig(base_channels=base_channels, n_graph_nodes=32, out_channels=N_LESION_TYPES)
    teacher = AdaMMTeacher(config)
    student = AdaMMStudent(config)
    for p in teacher.parameters():
        p.requires_grad_(False)
    lesion_channels = teacher.encoder.bottleneck_channels // 2
    lesion_head = LesionPresenceHead(in_channels=lesion_channels)
    discriminator = BottleneckDiscriminator(channels=teacher.encoder.bottleneck_channels)

    x_complete = torch.randn(1, N_MODALITIES, *shape)
    x_missing = x_complete.clone()
    x_missing[:, 0] = 0.0
    combination_id = modality_mask_to_combination_id([False, True, True, True])
    ground_truth = (torch.rand(1, config.out_channels, *shape) > 0.5).float()

    rss_before = current_rss_bytes()
    t0 = time.perf_counter()

    teacher_out = teacher(x_complete)
    t_forward_teacher = time.perf_counter() - t0

    t1 = time.perf_counter()
    student_out = student(x_missing, combination_id)
    t_forward_student = time.perf_counter() - t1

    rss_after_forward = current_rss_bytes()

    t2 = time.perf_counter()
    out = joint_loss(teacher_out, student_out, lesion_head, discriminator, ground_truth, config)
    out.total.backward()
    t_backward = time.perf_counter() - t2

    rss_after_backward = current_rss_bytes()
    total_time = time.perf_counter() - t0

    result = {
        "shape": list(shape),
        "base_channels": base_channels,
        "rss_before_mb": rss_before / 1e6,
        "rss_after_forward_mb": rss_after_forward / 1e6,
        "rss_after_backward_mb": rss_after_backward / 1e6,
        "peak_rss_delta_mb": (rss_after_backward - rss_before) / 1e6,
        "forward_teacher_s": t_forward_teacher,
        "forward_student_s": t_forward_student,
        "backward_s": t_backward,
        "total_s": total_time,
        "loss_value": out.total.item(),
    }

    del teacher, student, lesion_head, discriminator, teacher_out, student_out, out, x_complete, x_missing, ground_truth
    gc.collect()
    return result


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results = []
    aborted_reason = None

    for shape in CANDIDATE_SIZES:
        rss_now = current_rss_bytes()
        if rss_now > MEMORY_CEILING_BYTES:
            aborted_reason = f"aborted before attempting shape={shape}: current RSS {rss_now/1e9:.2f}GB already exceeds the {MEMORY_CEILING_BYTES/1e9:.0f}GB safety ceiling"
            print(aborted_reason, flush=True)
            break
        print(f"Probing shape={shape} ...", flush=True)
        try:
            r = probe_one_size(shape)
        except (MemoryError, RuntimeError) as exc:
            aborted_reason = f"shape={shape} raised {type(exc).__name__}: {exc}"
            print(aborted_reason, flush=True)
            break
        results.append(r)
        print(f"  -> total={r['total_s']:.1f}s, peak RSS delta={r['peak_rss_delta_mb']:.0f}MB, RSS after backward={r['rss_after_backward_mb']:.0f}MB", flush=True)
        OUT_PATH.write_text(json.dumps({"results": results, "aborted_reason": aborted_reason, "complete": False}, indent=2))
        if r["rss_after_backward_mb"] * 1e6 > MEMORY_CEILING_BYTES:
            aborted_reason = f"shape={shape} pushed RSS past the {MEMORY_CEILING_BYTES/1e9:.0f}GB safety ceiling after completing -- stopping before the next, larger size"
            print(aborted_reason, flush=True)
            break

    OUT_PATH.write_text(json.dumps({"results": results, "aborted_reason": aborted_reason, "complete": aborted_reason is None}, indent=2))
    print(f"\nWrote {OUT_PATH}")
    if aborted_reason:
        print(f"Stopped early: {aborted_reason}")


if __name__ == "__main__":
    main()
