"""Smoke tests for figure generation -- confirms the plotting code produces
valid, non-empty image files using synthetic arrays. Real figures (M1 Task 4)
come from scripts/generate_m1_figures.py run against real data, saved under
artifacts/m1/, not here.
"""
from __future__ import annotations

import numpy as np

from oncoscope.evaluation.visualize import (
    plot_modalities_grid,
    plot_segmentation_overlay,
    plot_tri_planar_overlay,
    plot_tumor_class_distribution,
    plot_tumor_volume_distribution,
)


def test_plot_modalities_grid_creates_nonempty_file(tmp_path):
    slices = {name: np.random.rand(16, 16) for name in ["FLAIR", "T1w", "T1gd", "T2w"]}
    out = plot_modalities_grid(slices, tmp_path / "modalities.png")
    assert out.exists() and out.stat().st_size > 0


def test_plot_segmentation_overlay_creates_nonempty_file(tmp_path):
    image = np.random.rand(16, 16)
    mask = (np.random.rand(16, 16) > 0.8).astype(float)
    out = plot_segmentation_overlay(image, mask, tmp_path / "overlay.png")
    assert out.exists() and out.stat().st_size > 0


def test_plot_tri_planar_overlay_creates_nonempty_file(tmp_path):
    image = np.random.rand(16, 16, 16)
    mask = (np.random.rand(16, 16, 16) > 0.8).astype(float)
    out = plot_tri_planar_overlay(image, mask, (8, 8, 8), tmp_path / "tri_planar.png")
    assert out.exists() and out.stat().st_size > 0


def test_plot_tumor_class_distribution_creates_nonempty_file(tmp_path):
    out = plot_tumor_class_distribution({"TC": 100, "WT": 300, "ET": 50}, tmp_path / "class_dist.png")
    assert out.exists() and out.stat().st_size > 0


def test_plot_tumor_volume_distribution_creates_nonempty_file(tmp_path):
    out = plot_tumor_volume_distribution([100.0, 250.0, 180.0, 400.0, 90.0], tmp_path / "vol_dist.png")
    assert out.exists() and out.stat().st_size > 0
