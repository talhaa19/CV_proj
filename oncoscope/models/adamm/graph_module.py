"""Graph-guided Adaptive Refinement Module (GARM) -- AdaMM paper Section 3.2.

Re-implemented from the paper's own equations (arXiv:2509.15017v2, Eq. 5-14),
not copied from the official repository (no LICENSE file there -- see
oncoscope/models/adamm/__init__.py). Where the paper's text underspecifies a
hyperparameter (number of graph nodes K, GAT head count), this module makes
an explicit, documented engineering choice rather than silently guessing the
official implementation's exact values.

Pipeline (Stage 0-2 in the paper's Figure 4): Graph-node Alignment
(GraphNet3D, Eq. 5-6) projects the Combination-aware Features (CF, from the
Adapter Bank) and Generalization Features (GF, from a plain 3D conv) into a
shared K-node graph space each. Cross-Graph Enhancement (Eq. 7-8) exchanges
information between the two graphs via a learned similarity-weighted GCN
step. Graph Refinement & Feature Reprojection (Eq. 9-14) builds a
thresholded cross-graph adjacency, applies graph attention jointly over the
concatenated 2K-node graph, and projects the refined node features back to
the dense voxel space via the original soft-assignment matrices.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GraphNet3D(nn.Module):
    """Eq. 5-6: projects a dense (B, C, H, W, D) voxel feature map onto a
    K-node graph via learnable anchors and per-anchor, per-channel Gaussian
    bandwidths. Returns (node_features, soft_assignment) where
    node_features: (B, K, C) are the (batch-broadcast) learnable anchors
    themselves -- the paper's G is the anchor matrix, not a function of the
    input -- and soft_assignment: (B, K, N) is P from Eq. 6 (N = H*W*D),
    softmax-normalized over the K node dimension per voxel, as the paper
    specifies ("applies a softmax over nodes")."""

    def __init__(self, channels: int, n_nodes: int):
        super().__init__()
        self.n_nodes = n_nodes
        self.anchors = nn.Parameter(torch.randn(n_nodes, channels) * 0.02)
        self.log_bandwidth = nn.Parameter(torch.zeros(n_nodes, channels))  # log(sigma); exp() keeps sigma > 0

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w, d = x.shape
        voxels = x.permute(0, 2, 3, 4, 1).reshape(b, h * w * d, c)  # (B, N, C)
        sigma = torch.exp(self.log_bandwidth)  # (K, C)
        diff = voxels.unsqueeze(2) - self.anchors.unsqueeze(0).unsqueeze(0)  # (B, N, K, C)
        scaled = diff / sigma.unsqueeze(0).unsqueeze(0).clamp_min(1e-6)
        dist2 = (scaled ** 2).sum(-1)  # (B, N, K)
        soft_assignment = F.softmax(-dist2 / 2, dim=-1).transpose(1, 2)  # (B, K, N)
        node_features = self.anchors.unsqueeze(0).expand(b, -1, -1)  # (B, K, C)
        return node_features, soft_assignment


class _GCNLayer(nn.Module):
    """One directed GCN aggregation step, per the paper's description: a
    learnable linear transform on the NEIGHBOR node features, a softmax
    normalization of the adjacency along the neighbor dimension, then a
    weighted aggregation. Used bipartitely in Cross-Graph Enhancement: GF
    nodes aggregate (transformed) CF neighbor features weighted by E, and
    vice versa with E transposed (Eq. 8)."""

    def __init__(self, channels: int):
        super().__init__()
        self.linear = nn.Linear(channels, channels)

    def forward(self, neighbor_features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        # neighbor_features: (B, K_neighbor, C); adjacency: (B, K_self, K_neighbor)
        transformed = self.linear(neighbor_features)
        weights = F.softmax(adjacency, dim=-1)
        return torch.bmm(weights, transformed)  # (B, K_self, C)


class CrossGraphEnhancement(nn.Module):
    """Eq. 7-8. Aligns CF's node-feature scale to GF's via a channel-wise
    linear transform, builds the full K x K cross-graph similarity matrix E,
    then exchanges information bipartitely via two _GCNLayer steps."""

    def __init__(self, channels: int):
        super().__init__()
        self.w_c = nn.Linear(channels, channels, bias=False)  # Eq. 7: G~_c = W_c G_c
        self.gcn_g = _GCNLayer(channels)
        self.gcn_c = _GCNLayer(channels)

    def forward(self, g_gf: torch.Tensor, g_cf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g_cf_tilde = self.w_c(g_cf)
        e = torch.bmm(g_gf, g_cf_tilde.transpose(1, 2))  # (B, K, K), Eq. 8
        g_gf_prime = self.gcn_g(g_cf_tilde, e)
        g_cf_prime = self.gcn_c(g_gf, e.transpose(1, 2))
        return g_gf_prime, g_cf_prime, e


class _SimpleGAT(nn.Module):
    """Single-head graph attention (Veličković et al. 2018's additive
    attention), applied over a provided (possibly joint, possibly
    non-binary-masked) adjacency. The paper cites GAT generically (Eq. 11-12)
    without specifying head count; a single-head implementation is the
    simplest faithful reading of the described mechanism and is what this
    module implements, documented explicitly rather than silently assumed to
    match the official repo's exact configuration."""

    def __init__(self, channels: int):
        super().__init__()
        self.linear = nn.Linear(channels, channels)
        self.attn = nn.Linear(2 * channels, 1)

    def forward(self, nodes: torch.Tensor, adjacency_mask: torch.Tensor) -> torch.Tensor:
        # nodes: (B, N, C); adjacency_mask: (B, N, N), 1.0 where an edge exists (or a soft weight), 0 elsewhere.
        b, n, c = nodes.shape
        h = self.linear(nodes)  # (B, N, C)
        h_i = h.unsqueeze(2).expand(b, n, n, c)
        h_j = h.unsqueeze(1).expand(b, n, n, c)
        e = F.leaky_relu(self.attn(torch.cat([h_i, h_j], dim=-1)).squeeze(-1), negative_slope=0.2)  # (B, N, N)
        e = e.masked_fill(adjacency_mask <= 0, float("-inf"))
        # A node with zero edges (adjacency_mask all-zero row) would softmax to NaN; self-loops guarantee at
        # least one finite entry per row (see build_joint_adjacency), but guard explicitly anyway.
        alpha = F.softmax(e, dim=-1)
        alpha = torch.nan_to_num(alpha, nan=0.0)
        return torch.bmm(alpha, h)


def build_cross_graph_adjacency(g_gf_prime: torch.Tensor, g_cf_prime: torch.Tensor, threshold: float = 0.8) -> torch.Tensor:
    """Eq. 9-10: inter-node cosine similarity between the two (already
    cross-enhanced) graphs, thresholded at `threshold` (paper's default
    tau=0.8, confirmed by its own ablation table as the tuned best value)
    into a binary adjacency, symmetrized."""
    gf_n = F.normalize(g_gf_prime, dim=-1)
    cf_n = F.normalize(g_cf_prime, dim=-1)
    similarity = torch.bmm(gf_n, cf_n.transpose(1, 2))  # (B, K, K), S_{p,q} = cos(v_p^gf, v_q^cf)
    adjacency = (similarity > threshold).float()
    return (adjacency + adjacency.transpose(1, 2)) / 2


class GraphRefinementAndReprojection(nn.Module):
    """Eq. 11-14: builds the joint 2K-node graph (GF nodes + CF nodes, with
    cross-edges from the thresholded adjacency and self-similarity along the
    diagonal blocks), applies a single joint GAT pass, then reprojects the
    refined CF-side node features back to dense voxel space using the
    original soft-assignment matrices (combined per Eq. 13's softmax-weighted
    merge), finally refining with 1x1x1 convs and a residual add (Eq. 14).

    KNOWN COLD-START CHARACTERISTIC (confirmed by direct test, not just
    suspected): only `g_cf_final` (the CF half of the joint GAT's output) is
    reprojected -- `g_gf_final` is computed (it participates in the joint
    attention, potentially influencing `g_cf_final` through cross-attention)
    but otherwise discarded, matching Eq. 14's residual term using the
    original `f_gf`/`f_cf`, not a GF-side reprojection. With random/
    untrained features, cosine similarity between GF and CF graph nodes
    essentially never exceeds the tau=0.8 threshold (confirmed: adjacency is
    entirely zero for random inputs), so the joint graph's cross-attention
    block is the identity self-loop only, and `CrossGraphEnhancement.gcn_g`
    (which exclusively feeds the discarded `g_gf_final` path) receives
    EXACTLY zero gradient at initialization -- not approximately small, but
    identically zero (verified directly). This is a faithful consequence of
    the paper's hard-threshold design, not a bug in this re-implementation;
    as encoder features become more structured during training, GF/CF
    cosine similarity is expected to rise, and real cross-graph edges (and
    gradient to gcn_g) should appear. See tests/test_adamm_model.py's
    optimizer-step test for where this is exercised and explicitly
    documented, rather than silently assumed away.

    The same cause cascades into `_SimpleGAT.attn`: when every node's only
    unmasked neighbor is itself (the cold-start case above), `F.softmax`
    over a single valid logit is identically 1.0 regardless of that
    logit's value -- so the attention-SCORING linear layer's output has no
    effect on the result, and it too receives exactly zero gradient.
    `_SimpleGAT.linear` (the feature transform actually used as the
    output) is unaffected by this and still receives real gradient, since
    the self-attention-only case reduces to `output = linear(nodes)`
    directly."""

    def __init__(self, channels: int):
        super().__init__()
        self.gat = _SimpleGAT(channels)
        self.conv0 = nn.Conv3d(channels, channels, kernel_size=1)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=1)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=1)

    def forward(
        self,
        g_gf_prime: torch.Tensor, g_cf_prime: torch.Tensor,
        adjacency: torch.Tensor,
        p_gf: torch.Tensor, p_cf: torch.Tensor,
        f_gf: torch.Tensor, f_cf: torch.Tensor,
    ) -> torch.Tensor:
        b, k, c = g_gf_prime.shape
        eye = torch.eye(k, device=adjacency.device, dtype=adjacency.dtype).unsqueeze(0).expand(b, -1, -1)
        # Eq. 11's A'' is built from cross-graph blocks (adjacency on both off-diagonal blocks, per the
        # paper's A''=[[A,A'],[A',A^T]] with A already symmetric here); self-loops (identity) are added on
        # the diagonal blocks so every node always has at least one attendable neighbor (itself), which
        # _SimpleGAT's softmax requires to avoid an all -inf row.
        top = torch.cat([eye, adjacency], dim=2)
        bottom = torch.cat([adjacency.transpose(1, 2), eye], dim=2)
        joint_adjacency = torch.cat([top, bottom], dim=1)  # (B, 2K, 2K)
        joint_adjacency = (joint_adjacency + joint_adjacency.transpose(1, 2)) / 2  # Eq. 11's final symmetrization

        joint_nodes = torch.cat([g_gf_prime, g_cf_prime], dim=1)  # (B, 2K, C)
        refined = self.gat(joint_nodes, joint_adjacency)  # Eq. 12
        g_gf_final, g_cf_final = refined[:, :k], refined[:, k:]

        # Eq. 13: softmax-weighted merge of the two soft-assignment matrices, then project the CF-side
        # refined node features back to voxel space.
        stacked_p = torch.stack([p_gf, p_cf], dim=1)  # (B, 2, K, N)
        weights = F.softmax(stacked_p, dim=1)
        p_merged = (weights[:, 0] * p_gf + weights[:, 1] * p_cf)  # (B, K, N)
        projected = torch.bmm(g_cf_final.transpose(1, 2), p_merged)  # (B, C, N) -- Eq. 14's F

        # Reshape back using f_gf's ACTUAL spatial shape (H, W, D), not an assumed cube root of N.
        # Bug found and fixed via scripts/run_adamm_feasibility_probe.py: a cube-root reshape silently
        # assumed H=W=D, which breaks for any non-cubic input -- including the paper's own 160x192x168
        # resolution, whose 3-stride-2-downsampled bottleneck (20, 24, 21) is not cubic. f_gf is already
        # (B, C, H, W, D) at this exact bottleneck resolution, so its own shape is the correct, general
        # source of truth, not a derived guess.
        projected = projected.view(b, c, *f_gf.shape[2:])

        # Eq. 14: F' = Conv2(Conv1(F) + Conv0(F_gf + F_cf))
        return self.conv2(self.conv1(projected) + self.conv0(f_gf + f_cf))


class GARM(nn.Module):
    """Ties GraphNet3D + CrossGraphEnhancement + GraphRefinementAndReprojection
    into the full GARM pipeline described in Section 3.2 and Figure 4."""

    def __init__(self, channels: int, n_nodes: int = 32, adjacency_threshold: float = 0.8):
        super().__init__()
        self.graph_gf = GraphNet3D(channels, n_nodes)
        self.graph_cf = GraphNet3D(channels, n_nodes)
        self.cross_enhance = CrossGraphEnhancement(channels)
        self.refine = GraphRefinementAndReprojection(channels)
        self.adjacency_threshold = adjacency_threshold

    def forward(self, f_gf: torch.Tensor, f_cf: torch.Tensor) -> torch.Tensor:
        """f_gf, f_cf: (B, C, H, W, D) bottleneck feature maps (Generalization
        Features from a plain conv path, Combination-aware Features from the
        Adapter Bank). Returns the refined feature map, same shape as input."""
        g_gf, p_gf = self.graph_gf(f_gf)
        g_cf, p_cf = self.graph_cf(f_cf)
        g_gf_prime, g_cf_prime, _ = self.cross_enhance(g_gf, g_cf)
        adjacency = build_cross_graph_adjacency(g_gf_prime, g_cf_prime, self.adjacency_threshold)
        return self.refine(g_gf_prime, g_cf_prime, adjacency, p_gf, p_cf, f_gf, f_cf)
