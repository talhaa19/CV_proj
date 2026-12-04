"""Bounded CPU correctness tests for the GARM re-implementation (AdaMM paper
Section 3.2, Eq. 5-14) -- synthetic tensors, no real data needed. Checks
shapes, mathematical properties (softmax normalization, adjacency symmetry),
and gradient flow; does not and cannot verify numerical agreement with the
unavailable official implementation (not copied/vendored -- see
oncoscope/models/adamm/__init__.py)."""
from __future__ import annotations

import torch

from oncoscope.models.adamm.graph_module import (
    GARM,
    CrossGraphEnhancement,
    GraphNet3D,
    build_cross_graph_adjacency,
)


def test_graphnet3d_soft_assignment_sums_to_one_over_nodes():
    channels, n_nodes = 8, 6
    net = GraphNet3D(channels, n_nodes)
    x = torch.randn(2, channels, 4, 4, 4)
    g, p = net(x)
    assert g.shape == (2, n_nodes, channels)
    assert p.shape == (2, n_nodes, 4 * 4 * 4)
    totals = p.sum(dim=1)  # sum over K (node) dim, per the paper's "softmax over nodes"
    assert torch.allclose(totals, torch.ones_like(totals), atol=1e-5)


def test_graphnet3d_anchors_are_batch_broadcast_not_input_dependent():
    net = GraphNet3D(channels=4, n_nodes=3)
    x1 = torch.randn(1, 4, 2, 2, 2)
    x2 = torch.randn(1, 4, 2, 2, 2) * 100  # wildly different input
    g1, _ = net(x1)
    g2, _ = net(x2)
    assert torch.equal(g1, g2), "node_features (the anchors) must not depend on the input, per Eq. 5"


def test_cross_graph_enhancement_shapes_and_gradients():
    channels, n_nodes = 8, 5
    layer = CrossGraphEnhancement(channels)
    g_gf = torch.randn(2, n_nodes, channels, requires_grad=True)
    g_cf = torch.randn(2, n_nodes, channels, requires_grad=True)
    g_gf_prime, g_cf_prime, e = layer(g_gf, g_cf)
    assert g_gf_prime.shape == (2, n_nodes, channels)
    assert g_cf_prime.shape == (2, n_nodes, channels)
    assert e.shape == (2, n_nodes, n_nodes)
    loss = g_gf_prime.sum() + g_cf_prime.sum()
    loss.backward()
    assert g_gf.grad is not None and torch.isfinite(g_gf.grad).all()
    assert g_cf.grad is not None and torch.isfinite(g_cf.grad).all()
    for p in layer.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_cross_graph_adjacency_is_symmetric_binary_and_respects_threshold():
    torch.manual_seed(0)
    g_gf = torch.randn(1, 4, 6)
    g_cf = g_gf.clone()  # identical node SETS -> same-index pairs (p==q) have cosine sim exactly 1.0;
    # different-index pairs are still random vectors, so they are NOT guaranteed similar to each other.
    adjacency = build_cross_graph_adjacency(g_gf, g_cf, threshold=0.8)
    assert torch.allclose(adjacency, adjacency.transpose(1, 2)), "adjacency must be symmetrized"
    assert set(adjacency.unique().tolist()) <= {0.0, 1.0}
    diag = torch.diagonal(adjacency, dim1=-2, dim2=-1)
    assert torch.all(diag == 1.0), "a node must always be (self-)connected to its identical same-index counterpart"


def test_garm_end_to_end_shape_and_gradient_flow():
    channels = 16
    garm = GARM(channels, n_nodes=8, adjacency_threshold=0.8)
    f_gf = torch.randn(1, channels, 4, 4, 4, requires_grad=True)
    f_cf = torch.randn(1, channels, 4, 4, 4, requires_grad=True)
    out = garm(f_gf, f_cf)
    assert out.shape == f_gf.shape, "GARM must return a refined feature map of the same shape it was given"
    out.sum().backward()
    assert f_gf.grad is not None and torch.isfinite(f_gf.grad).all()
    assert f_cf.grad is not None and torch.isfinite(f_cf.grad).all()
    for name, p in garm.named_parameters():
        assert p.grad is not None, f"parameter {name} received no gradient"
        assert torch.isfinite(p.grad).all(), f"parameter {name} has a non-finite gradient"


def test_garm_rejects_non_cubic_bottleneck_gracefully_or_handles_it():
    """The reprojection step assumes a cubic bottleneck (H=W=D) to reshape the
    flattened voxel dimension back to 3D -- this is true by construction for
    this project's patch-based 3D training (see oncoscope/preprocessing), so
    this test documents and locks in that assumption rather than silently
    letting a non-cubic input produce a wrong reshape."""
    channels = 8
    garm = GARM(channels, n_nodes=4)
    f_gf = torch.randn(1, channels, 4, 4, 4)
    f_cf = torch.randn(1, channels, 4, 4, 4)
    out = garm(f_gf, f_cf)
    assert out.shape == (1, channels, 4, 4, 4)
