"""Flow4Spin: Pure SO(3)-Equivariant Riemannian Flow Network & Annealed Geodesic Sampler.

Built bottom-up from physical & geometric invariants:
  1. Exact paramagnetic-prior RMS field normalization:
       E_scale = sqrt(mean_i [ (1/3) sum_j ||J_dir_ij||_F^2 + (4/3) ||A_i||_F^2 + ||B_i||_2^2 ]) (1.0 if <= 1e-30)
     Strictly SO(3)-invariant, degree-1 homogeneous, and O(1) at t=0 across sparse (d=4) and
     dense frustrated (d=250-539) graphs alike.
  2. Complete SO(3)-invariant node & edge physical features:
       - Node scalars (8): s.h, ||g||, ||h||, Tr(A), ||A||_F, s^T A s, ||B||, B.s
       - Edge invariants (8): s_i.s_j, s_i^T J s_j, s_i^T J_sym s_j, s_i^T J_anti s_j (signed DMI),
         ||J s_j||, ||J||_F, Tr(J)/3, ||J - J^T||_F
  3. Exact Hamiltonian invariance: float64 edge coalescing, null-edge pruning, shell-tie-aware
     Top-k neighbor selection (1e-6 relative tie tolerance), and float64 raw couplings for exact
     energy and manifold refinement.
  4. Decoupled deterministic ODE and annealed midpoint SDE integrators with explicit, unconfounded
     `sde_noise_scale` and `guidance_scale`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flow4spin.diagnostics.config import is_test_mode
from flow4spin.neural.geometry import (
    SinusoidalTimeEmbedding,
    exp_map_s2,
    normalize_s2,
    project_tangent_s2,
)
from flow4spin.neural.polish import polish_riemannian_torch, polish_rlbfgs_torch
from flow4spin.neural.solver import TensorProposalBatch
from flow4spin.tensor.schema import TensorSpinProblem

RELEASE_TAG = "Flow4Spin-v4.0-SO3"


@dataclass
class TorchSpinGraph:
    """Directed graph coupling exact full-graph effective fields with bounded Top-k message passing."""

    n_sites: int
    repeat: tuple[int, int, int]
    basis_size: int
    # Full directed edges for 100% exact physics effective field h_i = -dE/dS_i / E_scale
    src_full: torch.Tensor
    dst_full: torch.Tensor
    J_dir_full: torch.Tensor
    # Bounded message-passing subgraph (shell-tie-aware top-k strongest per dst)
    src: torch.Tensor
    dst: torch.Tensor
    J_dir: torch.Tensor
    edge_inv: torch.Tensor        # (E_nn, 3) static SO(3) invariants: ||J||_F, Tr(J)/3, ||J - J^T||_F
    edge_weight: torch.Tensor     # (E_nn, 1) normalized Frobenius coupling weights
    aniso_A: torch.Tensor         # (N, 3, 3) normalized unified A_i / E_scale
    aniso_trace: torch.Tensor     # (N,) Tr(A_i) / E_scale
    aniso_frob: torch.Tensor      # (N,) ||A_i||_F / E_scale
    B: torch.Tensor               # (N, 3) normalized B_i / E_scale
    # Unnormalized float64 tensors for exact energy & machine-precision manifold polish
    u_raw: torch.Tensor
    v_raw: torch.Tensor
    J_raw: torch.Tensor           # (E_u, 3, 3) float64
    aniso_A_raw: torch.Tensor     # (N, 3, 3) float64
    B_raw: torch.Tensor           # (N, 3) float64
    offset_mev: float
    energy_scale: float

    def to(self, device: torch.device) -> "TorchSpinGraph":
        return TorchSpinGraph(
            n_sites=self.n_sites,
            repeat=self.repeat,
            basis_size=self.basis_size,
            src_full=self.src_full.to(device),
            dst_full=self.dst_full.to(device),
            J_dir_full=self.J_dir_full.to(device),
            src=self.src.to(device),
            dst=self.dst.to(device),
            J_dir=self.J_dir.to(device),
            edge_inv=self.edge_inv.to(device),
            edge_weight=self.edge_weight.to(device),
            aniso_A=self.aniso_A.to(device),
            aniso_trace=self.aniso_trace.to(device),
            aniso_frob=self.aniso_frob.to(device),
            B=self.B.to(device),
            u_raw=self.u_raw.to(device),
            v_raw=self.v_raw.to(device),
            J_raw=self.J_raw.to(device),
            aniso_A_raw=self.aniso_A_raw.to(device),
            B_raw=self.B_raw.to(device),
            offset_mev=self.offset_mev,
            energy_scale=self.energy_scale,
        )


def problem_to_torch_graph(
    problem: TensorSpinProblem,
    *,
    use_weighted_topk: bool = True,
    topk_edges: int = 24,
    device: torch.device | str = "cpu",
) -> TorchSpinGraph:
    """Convert a TensorSpinProblem into an exact Hamiltonian-invariant TorchSpinGraph."""
    N = int(problem.n_sites)
    u = np.asarray(problem.u, dtype=np.int64)
    v = np.asarray(problem.v, dtype=np.int64)
    J64 = np.asarray(problem.J, dtype=np.float64)

    # Coalesce duplicate / reversed undirected edges in float64 before norms or scaling
    if len(u) > 0:
        swap = u > v
        u_can = np.where(swap, v, u)
        v_can = np.where(swap, u, v)
        J_can = np.where(swap[:, None, None], np.transpose(J64, (0, 2, 1)), J64)
        keys = u_can * np.int64(N) + v_can
        order_k = np.argsort(keys, kind="mergesort")
        keys_s = keys[order_k]
        if len(keys_s) > 1 and bool(np.any(keys_s[1:] == keys_s[:-1])):
            u_s = u_can[order_k]
            v_s = v_can[order_k]
            J_s = J_can[order_k]
            uniq_mask = np.empty(len(keys_s), dtype=bool)
            uniq_mask[0] = True
            uniq_mask[1:] = keys_s[1:] != keys_s[:-1]
            starts_u = np.flatnonzero(uniq_mask)
            u = u_s[starts_u]
            v = v_s[starts_u]
            J64 = np.add.reduceat(J_s, starts_u, axis=0)
        else:
            u = u_can
            v = v_can
            J64 = J_can
        nz_mask = np.any(J64 != 0.0, axis=(1, 2))
        if not bool(np.all(nz_mask)):
            u = u[nz_mask]
            v = v[nz_mask]
            J64 = J64[nz_mask]

    A64 = problem.on_site_anisotropy_matrices().astype(np.float64)
    B64 = np.asarray(problem.B, dtype=np.float64)
    offset_mev = float(problem.offset_mev)

    # Fold any self-loop edges (u == v) exactly into on-site anisotropy A64 & offset_mev
    if len(u) > 0:
        self_mask = u == v
        if bool(np.any(self_mask)):
            u_self = u[self_mask]
            J_self_sym = 0.5 * (J64[self_mask] + np.transpose(J64[self_mask], (0, 2, 1)))
            iso_tr = np.trace(J_self_sym, axis1=-2, axis2=-1) / 3.0
            offset_mev += float(np.sum(iso_tr))
            eye3 = np.eye(3, dtype=np.float64)
            J_self_dev = J_self_sym - iso_tr[:, None, None] * eye3[None, :, :]
            np.add.at(A64, u_self, -J_self_dev)
            keep_ns = ~self_mask
            u = u[keep_ns]
            v = v[keep_ns]
            J64 = J64[keep_ns]

    # Preserve unpruned raw undirected couplings for exact float64 energy & optimization
    u_raw_np, v_raw_np, J_raw_np = u.copy(), v.copy(), J64.copy()

    dst_full = np.concatenate([u, v], axis=0)
    src_full = np.concatenate([v, u], axis=0)
    J_dir_raw64 = np.concatenate([J64, np.transpose(J64, (0, 2, 1))], axis=0)

    # Exact paramagnetic-prior RMS effective-field norm:
    #   E_{S ~ Unif(S^2)^N}[ ||h_i||_2^2 ] = (1/3) sum_j ||J_dir_ij||_F^2 + (4/3) ||A_i||_F^2 + ||B_i||_2^2
    j_frob_sq_64 = np.sum(J_dir_raw64 * J_dir_raw64, axis=(1, 2)) if len(dst_full) else np.zeros(0, dtype=np.float64)
    j_frob_64 = np.sqrt(j_frob_sq_64)
    node_j_sq = np.zeros(N, dtype=np.float64)
    if len(dst_full):
        np.add.at(node_j_sq, dst_full, j_frob_sq_64)
    a_frob_sq_64 = np.sum(A64 * A64, axis=(1, 2))
    a_frob_64 = np.sqrt(a_frob_sq_64)
    b_norm_sq_64 = np.sum(B64 * B64, axis=-1)
    site_field_sq = (1.0 / 3.0) * node_j_sq + (4.0 / 3.0) * a_frob_sq_64 + b_norm_sq_64
    rms_field = float(np.sqrt(np.mean(site_field_sq)))
    energy_scale = rms_field if rms_field > 1e-30 else 1.0

    # Drop numerically null edges (||J_ij||_F <= 1e-10 * energy_scale) symmetrically across both directions
    if len(u) > 0:
        sig_u = np.sqrt(np.sum(J64 * J64, axis=(1, 2))) > (1e-10 * energy_scale)
        if not bool(np.all(sig_u)):
            u = u[sig_u]
            v = v[sig_u]
            J64 = J64[sig_u]
            sig_dir = np.concatenate([sig_u, sig_u], axis=0)
            dst_full = dst_full[sig_dir]
            src_full = src_full[sig_dir]
            J_dir_raw64 = J_dir_raw64[sig_dir]
            j_frob_64 = j_frob_64[sig_dir]

    J_dir_full = (J_dir_raw64 / energy_scale).astype(np.float32)
    A_n = (A64 / energy_scale).astype(np.float32)
    A_tr = (np.trace(A64, axis1=-2, axis2=-1) / energy_scale).astype(np.float32)
    A_frob = (a_frob_64 / energy_scale).astype(np.float32)
    B_n = (B64 / energy_scale).astype(np.float32)

    # Shell-tie-aware Top-k selection in float64 (1e-6 relative tolerance preserves exact SO(3) symmetry)
    if use_weighted_topk and len(dst_full) > 0:
        deg = np.bincount(dst_full, minlength=N)
        if int(deg.max()) > topk_edges:
            order = np.lexsort((-j_frob_64, dst_full))
            dst_sorted = dst_full[order]
            frob_sorted = j_frob_64[order]
            starts = np.searchsorted(dst_sorted, dst_sorted, side="left")
            rank_in_dst = np.arange(len(dst_sorted)) - starts
            kth_thresh = np.zeros(N, dtype=np.float64)
            is_kth = rank_in_dst == (topk_edges - 1)
            kth_thresh[dst_sorted[is_kth]] = frob_sorted[is_kth]
            tied_keep = (
                (deg[dst_sorted] > topk_edges)
                & (frob_sorted >= kth_thresh[dst_sorted] * (1.0 - 1e-6))
                & (kth_thresh[dst_sorted] > 0.0)
            )
            keep = order[(rank_in_dst < topk_edges) | tied_keep]
            src_nn = src_full[keep]
            dst_nn = dst_full[keep]
            J_dir_nn = J_dir_full[keep]
            frob_nn = (j_frob_64[keep] / energy_scale).astype(np.float32)[:, None]
        else:
            src_nn, dst_nn, J_dir_nn = src_full, dst_full, J_dir_full
            frob_nn = (j_frob_64 / energy_scale).astype(np.float32)[:, None]
    else:
        src_nn, dst_nn, J_dir_nn = src_full, dst_full, J_dir_full
        frob_nn = (j_frob_64 / energy_scale).astype(np.float32)[:, None] if len(dst_full) else np.zeros((0, 1), dtype=np.float32)

    if len(dst_nn):
        norm_f = frob_nn
        tr_j = (J_dir_nn[:, 0, 0] + J_dir_nn[:, 1, 1] + J_dir_nn[:, 2, 2])[:, None] / 3.0
        skew_f = np.linalg.norm((J_dir_nn - np.transpose(J_dir_nn, (0, 2, 1))).reshape(-1, 9), axis=-1, keepdims=True)
        edge_inv = np.concatenate([norm_f, tr_j, skew_f], axis=-1).astype(np.float32)

        if use_weighted_topk:
            w_raw = np.maximum(norm_f[:, 0], 0.0).astype(np.float32)
            w_sum = np.zeros(N, dtype=np.float32)
            np.add.at(w_sum, dst_nn, w_raw)
            edge_weight = np.where(w_sum[dst_nn] > 0.0, w_raw / np.maximum(w_sum[dst_nn], 1e-30), 0.0)[:, None].astype(np.float32)
        else:
            deg_nn = np.bincount(dst_nn, minlength=N).astype(np.float32)
            edge_weight = (1.0 / np.maximum(deg_nn[dst_nn], 1.0))[:, None].astype(np.float32)
    else:
        edge_inv = np.zeros((0, 3), dtype=np.float32)
        edge_weight = np.zeros((0, 1), dtype=np.float32)

    dev = torch.device(device)
    return TorchSpinGraph(
        n_sites=N,
        repeat=tuple(problem.repeat),
        basis_size=int(problem.basis_size),
        src_full=torch.from_numpy(src_full).to(dev),
        dst_full=torch.from_numpy(dst_full).to(dev),
        J_dir_full=torch.from_numpy(J_dir_full).to(dev),
        src=torch.from_numpy(src_nn).to(dev),
        dst=torch.from_numpy(dst_nn).to(dev),
        J_dir=torch.from_numpy(J_dir_nn).to(dev),
        edge_inv=torch.from_numpy(edge_inv).to(dev),
        edge_weight=torch.from_numpy(edge_weight).to(dev),
        aniso_A=torch.from_numpy(A_n).to(dev),
        aniso_trace=torch.from_numpy(A_tr).to(dev),
        aniso_frob=torch.from_numpy(A_frob).to(dev),
        B=torch.from_numpy(B_n).to(dev),
        u_raw=torch.from_numpy(u_raw_np).to(dev),
        v_raw=torch.from_numpy(v_raw_np).to(dev),
        J_raw=torch.from_numpy(J_raw_np).to(dev),
        aniso_A_raw=torch.from_numpy(A64).to(dev),
        B_raw=torch.from_numpy(B64).to(dev),
        offset_mev=offset_mev,
        energy_scale=energy_scale,
    )


def torch_energy_per_site(graph: TorchSpinGraph, S: torch.Tensor, *, include_offset: bool = True) -> torch.Tensor:
    """Exact per-site Hamiltonian energy evaluated in `S.dtype`."""
    J_use = graph.J_raw.to(dtype=S.dtype)
    A_use = graph.aniso_A_raw.to(dtype=S.dtype)
    B_use = graph.B_raw.to(dtype=S.dtype)
    E = int(graph.u_raw.numel())
    if E > 0:
        chunk = 120_000
        if E <= chunk:
            su = S[:, graph.u_raw, :]
            sv = S[:, graph.v_raw, :]
            js = torch.einsum("mij,kmj->kmi", J_use, sv)
            pair_e = (su * js).sum(dim=(-1, -2))
        else:
            pair_e = torch.zeros(S.shape[0], device=S.device, dtype=S.dtype)
            for start in range(0, E, chunk):
                end = min(start + chunk, E)
                su = S[:, graph.u_raw[start:end], :]
                sv = S[:, graph.v_raw[start:end], :]
                js = torch.einsum("mij,kmj->kmi", J_use[start:end], sv)
                pair_e = pair_e + (su * js).sum(dim=(-1, -2))
    else:
        pair_e = torch.zeros(S.shape[0], device=S.device, dtype=S.dtype)
    as_vec = torch.einsum("nij,knj->kni", A_use, S)
    aniso_e = -(S * as_vec).sum(dim=(-1, -2))
    field_e = -(B_use[None, :, :] * S).sum(dim=(-1, -2))
    base_e = pair_e + aniso_e + field_e
    if include_offset:
        return (graph.offset_mev + base_e) / float(graph.n_sites)
    return base_e / float(graph.n_sites)


def torch_exact_effective_field(graph: TorchSpinGraph, S: torch.Tensor) -> torch.Tensor:
    """Exact normalized SO(3)-covariant effective field over all Hamiltonian bonds and A_i."""
    K, N, _ = S.shape
    B_use = graph.B.to(dtype=S.dtype)
    A_use = graph.aniso_A.to(dtype=S.dtype)
    J_use = graph.J_dir_full.to(dtype=S.dtype)
    h = B_use[None, :, :].expand(K, N, 3).clone()
    h = h + 2.0 * torch.einsum("nij,knj->kni", A_use, S)

    E = int(graph.src_full.numel())
    if E == 0:
        return h
    chunk = 120_000
    if E <= chunk:
        msg = torch.einsum("eij,kej->kei", J_use, S[:, graph.src_full, :])
        h.index_add_(1, graph.dst_full, -msg)
    else:
        for start in range(0, E, chunk):
            end = min(start + chunk, E)
            msg = torch.einsum(
                "eij,kej->kei",
                J_use[start:end],
                S[:, graph.src_full[start:end], :],
            )
            h.index_add_(1, graph.dst_full[start:end], -msg)
    return h


class EquivariantTensorSpinLayer(nn.Module):
    """Pure SO(3)-equivariant scalar/tangent-vector message-passing interaction layer."""

    def __init__(self, hidden_s: int, hidden_v: int, edge_inv_dim: int = 8) -> None:
        super().__init__()
        self.hidden_s = hidden_s
        self.hidden_v = hidden_v

        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_s + edge_inv_dim, hidden_s),
            nn.SiLU(),
            nn.Linear(hidden_s, hidden_s + 2 * hidden_v),
        )
        self.node_s_mlp = nn.Sequential(
            nn.Linear(2 * hidden_s + 2 * hidden_v, hidden_s),
            nn.SiLU(),
            nn.Linear(hidden_s, hidden_s),
        )
        self.norm_s = nn.LayerNorm(hidden_s)

        self.vec_mix_self = nn.Linear(hidden_v, hidden_v, bias=False)
        self.vec_mix_agg = nn.Linear(hidden_v, hidden_v, bias=False)
        self.vec_gate = nn.Sequential(
            nn.Linear(hidden_s, hidden_v),
            nn.Sigmoid(),
        )

    def forward(
        self,
        S: torch.Tensor,
        h_s: torch.Tensor,
        h_v: torch.Tensor,
        graph: TorchSpinGraph,
        js_edge: torch.Tensor,
        dyn_edge: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        E = int(graph.src.numel())
        agg_s = torch.zeros_like(h_s)
        agg_v = torch.zeros_like(h_v)
        if E > 0:
            chunk = 120_000
            for start in range(0, E, chunk):
                end = min(start + chunk, E)
                dst_c = graph.dst[start:end]
                src_c = graph.src[start:end]
                si = h_s[:, dst_c, :]
                sj = h_s[:, src_c, :]
                e_out = self.edge_mlp(torch.cat([si, sj, dyn_edge[:, start:end, :]], dim=-1))
                m_s = e_out[:, :, : self.hidden_s]
                g_js = e_out[:, :, self.hidden_s : self.hidden_s + self.hidden_v]
                g_vj = e_out[:, :, self.hidden_s + self.hidden_v :]

                vj = h_v[:, src_c, :, :]
                m_v = g_js.unsqueeze(-1) * js_edge[:, start:end, :].unsqueeze(-2) + g_vj.unsqueeze(-1) * vj

                ew = graph.edge_weight[None, start:end, :]
                agg_s.index_add_(1, dst_c, m_s * ew)
                agg_v.index_add_(1, dst_c, m_v * ew.unsqueeze(-1))

        norm_v = torch.sqrt((h_v * h_v).sum(dim=-1) + 1e-8)
        norm_agg_v = torch.sqrt((agg_v * agg_v).sum(dim=-1) + 1e-8)

        ds = self.node_s_mlp(torch.cat([h_s, agg_s, norm_v, norm_agg_v], dim=-1))
        h_s_new = self.norm_s(h_s + ds)

        v_self = self.vec_mix_self(h_v.transpose(-1, -2)).transpose(-1, -2)
        v_agg = self.vec_mix_agg(agg_v.transpose(-1, -2)).transpose(-1, -2)
        gate = self.vec_gate(h_s_new).unsqueeze(-1)
        h_v_new = h_v + gate * (v_self + v_agg)
        h_v_new = h_v_new - (h_v_new * S.unsqueeze(-2)).sum(dim=-1, keepdim=True) * S.unsqueeze(-2)
        return h_s_new, h_v_new


class SpinFlowNet(nn.Module):
    """Pure 3D SO(3)-equivariant physics-decoupled Riemannian velocity network."""

    NODE_SCALAR_DIM = 8
    EDGE_INV_DIM = 8

    def __init__(
        self,
        hidden_s: int = 96,
        hidden_v: int = 24,
        num_layers: int = 4,
        time_dim: int = 32,
        max_velocity_norm: float = 12.0,
        use_weighted_topk: bool = True,
        topk_edges: int = 24,
    ) -> None:
        super().__init__()
        self.hidden_s = hidden_s
        self.hidden_v = hidden_v
        self.num_layers = num_layers
        self.time_dim = time_dim
        self.max_velocity_norm = max_velocity_norm
        self.use_weighted_topk = use_weighted_topk
        self.topk_edges = topk_edges

        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.node_in = nn.Sequential(
            nn.Linear(self.NODE_SCALAR_DIM + time_dim, hidden_s),
            nn.SiLU(),
            nn.Linear(hidden_s, hidden_s),
        )
        self.vec_in = nn.Linear(3, hidden_v, bias=False)
        self.layers = nn.ModuleList(
            [EquivariantTensorSpinLayer(hidden_s, hidden_v, edge_inv_dim=self.EDGE_INV_DIM) for _ in range(num_layers)]
        )
        self.vec_out = nn.Linear(hidden_v, 1, bias=False)
        self.phys_head = nn.Sequential(
            nn.Linear(hidden_s, hidden_s // 2),
            nn.SiLU(),
            nn.Linear(hidden_s // 2, 2),
        )
        nn.init.zeros_(self.phys_head[-1].weight)
        with torch.no_grad():
            self.phys_head[-1].bias.copy_(torch.tensor([0.5, 0.0]))

    def forward(self, S: torch.Tensor, t: torch.Tensor, graph: TorchSpinGraph) -> torch.Tensor:
        K, N, _ = S.shape
        h_eff = torch_exact_effective_field(graph, S)
        s_dot_h = (S * h_eff).sum(dim=-1, keepdim=True)
        g = h_eff - s_dot_h * S
        p = torch.cross(S, h_eff, dim=-1)
        b_exp = graph.B[None, :, :].expand(K, N, 3)
        b_tan = project_tangent_s2(S, b_exp)

        g_norm = torch.sqrt((g * g).sum(dim=-1, keepdim=True) + 1e-8)
        h_norm = torch.sqrt((h_eff * h_eff).sum(dim=-1, keepdim=True) + 1e-8)

        # Complete SO(3)-invariant & representation-invariant anisotropy scalars:
        # Tr(A_i)/E_scale, ||A_i||_F/E_scale (nonzero even for traceless biaxial K_tensor), and S_i^T A_i S_i / E_scale
        aniso_tr = graph.aniso_trace[None, :, None].expand(K, N, 1)
        aniso_frob = graph.aniso_frob[None, :, None].expand(K, N, 1)
        as_vec = torch.einsum("nij,knj->kni", graph.aniso_A, S)
        aniso_inv = (S * as_vec).sum(dim=-1, keepdim=True)

        b_norm = torch.sqrt((b_exp * b_exp).sum(dim=-1, keepdim=True) + 1e-8)
        b_dot_s = (b_exp * S).sum(dim=-1, keepdim=True)

        t_node = self.time_emb(t)[:, None, :].expand(K, N, self.time_dim)
        h_s = self.node_in(
            torch.cat(
                [s_dot_h, g_norm, h_norm, aniso_tr, aniso_frob, aniso_inv, b_norm, b_dot_s, t_node],
                dim=-1,
            )
        )
        h_v = self.vec_in(torch.stack([g, p, b_tan], dim=-1)).transpose(-1, -2)

        if graph.src.numel() > 0:
            si_e = S[:, graph.dst, :]
            sj_e = S[:, graph.src, :]
            js_edge = torch.einsum("eij,kej->kei", graph.J_dir, sj_e)
            jt_edge = torch.einsum("eji,kej->kei", graph.J_dir, sj_e)
            s_dot = (si_e * sj_e).sum(dim=-1, keepdim=True)
            s_j_s = (si_e * js_edge).sum(dim=-1, keepdim=True)
            s_jt_s = (si_e * jt_edge).sum(dim=-1, keepdim=True)
            # Split into symmetric (Heisenberg + J_ani) and antisymmetric signed DMI D_ij . (S_i x S_j)
            s_j_sym_s = 0.5 * (s_j_s + s_jt_s)
            s_j_anti_s = 0.5 * (s_j_s - s_jt_s)
            js_norm = torch.sqrt((js_edge * js_edge).sum(dim=-1, keepdim=True) + 1e-8)
            static_e = graph.edge_inv[None, :, :].expand(K, -1, -1)
            dyn_edge = torch.cat([s_dot, s_j_s, s_j_sym_s, s_j_anti_s, js_norm, static_e], dim=-1)
        else:
            js_edge = torch.zeros((K, 0, 3), device=S.device, dtype=S.dtype)
            dyn_edge = torch.zeros((K, 0, self.EDGE_INV_DIM), device=S.device, dtype=S.dtype)

        for layer in self.layers:
            h_s, h_v = layer(S, h_s, h_v, graph, js_edge, dyn_edge)

        v_gnn = self.vec_out(h_v.transpose(-1, -2)).squeeze(-1)
        ab = self.phys_head(h_s)
        alpha = F.softplus(ab[:, :, 0:1])
        beta = ab[:, :, 1:2]
        v = project_tangent_s2(S, v_gnn + alpha * g + beta * p)

        # Smooth C^inf SO(3)-equivariant velocity saturation
        v_norm = torch.sqrt((v * v).sum(dim=-1, keepdim=True) + 1e-12)
        smooth_scale = (self.max_velocity_norm * torch.tanh(v_norm / self.max_velocity_norm)) / v_norm
        v_out = v * smooth_scale

        if is_test_mode():
            if not bool(torch.isfinite(v_out).all()):
                raise AssertionError("[test==on] Non-finite velocity produced by SpinFlowNet.forward")
            max_rad = float((v_out * S).sum(dim=-1).abs().max().item())
            if max_rad > 1e-3:
                raise AssertionError(f"[test==on] Velocity not tangent to S^2: max |S.v| = {max_rad:.3e}")

        return v_out


def integrate_spin_flow(
    model: SpinFlowNet,
    graph: TorchSpinGraph,
    s0: torch.Tensor,
    *,
    num_steps: int = 16,
    sampler_mode: str = "ode",
    sde_noise_scale: float = 0.25,
    guidance_scale: float = 0.0,
    return_trajectory: bool = False,
    sde_seeds: list[int] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    """Integrate SpinFlowNet on (S^2)^N using midpoint ODE or annealed midpoint SDE.

    `sde_noise_scale` (stochastic diffusion) and `guidance_scale` (explicit late effective-field
    drift, default 0.0) are strictly decoupled so pure learned flow vs noise vs guidance can be
    independently ablated without conflation.
    """
    if sampler_mode not in ("ode", "sde"):
        raise ValueError(f"Unsupported sampler_mode `{sampler_mode}`; expected 'ode' or 'sde'.")
    S = normalize_s2(s0)
    K = S.shape[0]
    dt = 1.0 / float(num_steps)
    sqrt_dt = math.sqrt(dt)
    traj = [S.clone()] if return_trajectory else []

    gens: list[torch.Generator] | None = None
    if sampler_mode == "sde" and sde_noise_scale > 0.0 and sde_seeds is not None:
        if len(sde_seeds) != K:
            raise ValueError(f"sde_seeds length ({len(sde_seeds)}) must equal batch size K ({K})")
        gens = []
        for sd in sde_seeds:
            g_rng = torch.Generator(device=S.device)
            g_rng.manual_seed(int(sd))
            gens.append(g_rng)

    for step in range(num_steps):
        t_val = step * dt
        t0 = torch.full((K,), t_val, device=S.device, dtype=S.dtype)
        v0 = model(S, t0, graph)
        s_mid = exp_map_s2(S, 0.5 * dt * v0)
        t_mid = torch.full((K,), (step + 0.5) * dt, device=S.device, dtype=S.dtype)
        v_mid = model(s_mid, t_mid, graph)

        drift = dt * project_tangent_s2(S, v_mid)
        if sampler_mode == "sde" and sde_noise_scale > 0.0 and t_val < 0.70:
            sigma = sde_noise_scale * math.sin(math.pi * t_val / 0.70)
            if gens is not None:
                raw_xi = torch.stack(
                    [torch.randn(S.shape[1:], generator=gens[k], device=S.device, dtype=S.dtype) for k in range(K)],
                    dim=0,
                )
            else:
                raw_xi = torch.randn_like(S)
            drift = drift + (sigma * sqrt_dt) * project_tangent_s2(S, raw_xi)

        if guidance_scale > 0.0 and t_val >= 0.50:
            g_eff = project_tangent_s2(S, torch_exact_effective_field(graph, S))
            drift = drift + (guidance_scale * (t_val - 0.45) * dt) * g_eff

        S = exp_map_s2(S, drift)
        if return_trajectory:
            traj.append(S.clone())
    return (S, traj) if return_trajectory else S


def build_flow4spin_checkpoint_payload(
    model: SpinFlowNet,
    *,
    model_id: str,
    train_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw = model.module if hasattr(model, "module") else model
    return {
        "release": RELEASE_TAG,
        "model_id": model_id,
        "so3_covariant_anisotropy": True,
        "smooth_velocity_cap": True,
        "rms_field_normalization": True,
        "model_config": {
            "hidden_s": raw.hidden_s,
            "hidden_v": raw.hidden_v,
            "num_layers": raw.num_layers,
            "time_dim": raw.time_dim,
            "max_velocity_norm": raw.max_velocity_norm,
            "use_weighted_topk": raw.use_weighted_topk,
            "topk_edges": raw.topk_edges,
        },
        "state_dict": raw.state_dict(),
        "train_meta": train_meta or {},
    }


def save_flow4spin_checkpoint(
    path: str | Path,
    model: SpinFlowNet,
    *,
    model_id: str,
    train_meta: dict[str, Any] | None = None,
    producer: str | Path | None = None,
) -> None:
    import inspect
    import os
    import uuid

    p = Path(path).resolve()
    payload = build_flow4spin_checkpoint_payload(model, model_id=model_id, train_meta=train_meta)
    from flow4spin.provenance.rw_guard import (
        VerifiedDataStore,
        _default_repo_root,
        _is_in_protected_zone,
        _load_policy,
    )

    repo_root = _default_repo_root()

    policy = _load_policy()
    if _is_in_protected_zone(p, repo_root, policy):
        if producer is None:
            this_file = Path(__file__).resolve()
            caller_path: Path | None = None
            for fi in inspect.stack()[1:]:
                fp = Path(fi.filename).resolve()
                if fp != this_file:
                    caller_path = fp
                    break
            producer_use: str | Path = caller_path if caller_path is not None else "<unknown>"
        else:
            producer_use = producer
        store = VerifiedDataStore(repo_root=repo_root)
        store.write_torch(
            p.relative_to(repo_root),
            payload,
            producer=producer_use,
            metadata={"model_id": model_id, "release": payload["release"]},
        )
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, p)


class SpinFlowProposal:
    """Official Flow4Spin `TensorProposalModel` wrapper for `Flow4SpinSolver`."""

    def __init__(
        self,
        model: SpinFlowNet,
        *,
        device: str | torch.device = "cpu",
        num_steps: int = 16,
        sampler_mode: str = "ode",
        sde_noise_scale: float = 0.25,
        guidance_scale: float = 0.0,
        gpu_polish_steps: int = 0,
        polish_method: str = "rbb",
        polish_precision: str = "auto",
        batch_size: int = 8,
        model_id: str = "Flow4Spin",
    ) -> None:
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.num_steps = int(num_steps)
        self.sampler_mode = sampler_mode
        self.sde_noise_scale = float(sde_noise_scale)
        self.guidance_scale = float(guidance_scale)
        self.gpu_polish_steps = int(gpu_polish_steps)
        self.polish_method = str(polish_method).strip().lower()
        self.polish_precision = str(polish_precision).strip().lower()
        self.batch_size = int(batch_size)
        self.model_id = model_id

    @classmethod
    def from_pretrained(
        cls,
        ckpt_path: str | Path | None = None,
        *,
        device: str | torch.device = "cpu",
        gpu_polish_steps: int = 80,
        **kwargs: Any,
    ) -> "SpinFlowProposal":
        if ckpt_path is None:
            from flow4spin.provenance.rw_guard import _default_repo_root

            root = _default_repo_root()
            v4_ckpt = root / "checkpoints/flow4spin_v4_seed42.pt"
            ckpt_path = v4_ckpt if v4_ckpt.exists() else (root / "checkpoints/flow4spin.pt")
        return cls.from_checkpoint(ckpt_path, device=device, gpu_polish_steps=gpu_polish_steps, **kwargs)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        num_steps: int = 16,
        sampler_mode: str = "ode",
        sde_noise_scale: float = 0.25,
        guidance_scale: float = 0.0,
        gpu_polish_steps: int = 0,
        polish_method: str = "rbb",
        polish_precision: str = "auto",
        batch_size: int = 8,
        verify_provenance: bool | None = None,
    ) -> "SpinFlowProposal":
        p = Path(ckpt_path).resolve()
        if verify_provenance is True:
            from flow4spin.provenance.rw_guard import VerifiedDataStore, _default_repo_root

            repo = _default_repo_root()
            store = VerifiedDataStore(repo_root=repo)
            store._verify_file(p, verify_hash=True)
        elif verify_provenance is None and is_test_mode():
            from flow4spin.provenance.rw_guard import VerifiedDataStore, _default_repo_root

            repo = _default_repo_root()
            store = VerifiedDataStore(repo_root=repo)
            if store.manifest_path.exists():
                store.verify_file_if_tracked(p)
        ckpt = torch.load(p, map_location=device, weights_only=True)
        cfg = dict(ckpt["model_config"])
        cfg.pop("use_spectral", None)
        model = SpinFlowNet(**cfg)
        model.load_state_dict(ckpt["state_dict"])
        return cls(
            model,
            device=device,
            num_steps=num_steps,
            sampler_mode=sampler_mode,
            sde_noise_scale=sde_noise_scale,
            guidance_scale=guidance_scale,
            gpu_polish_steps=gpu_polish_steps,
            polish_method=polish_method,
            polish_precision=polish_precision,
            batch_size=batch_size,
            model_id=ckpt.get("model_id", "Flow4Spin"),
        )

    def polish_candidates(self, graph: TorchSpinGraph, s_in: torch.Tensor) -> torch.Tensor:
        if self.gpu_polish_steps <= 0:
            return s_in
        if self.polish_method == "rlbfgs":
            s_out, _ = polish_rlbfgs_torch(
                graph, s_in, max_steps=self.gpu_polish_steps, precision=self.polish_precision
            )
            return s_out
        if self.polish_method == "rbb":
            s_out, _ = polish_riemannian_torch(
                graph, s_in, max_steps=self.gpu_polish_steps, precision=self.polish_precision
            )
            return s_out
        raise ValueError(f"Unsupported polish_method `{self.polish_method}`; expected 'rbb' or 'rlbfgs'.")

    @torch.no_grad()
    def propose(
        self,
        problem: TensorSpinProblem,
        *,
        num_samples: int = 8,
        seed: int = 0,
        s0_override: np.ndarray | None = None,
    ) -> TensorProposalBatch:
        t0 = time.perf_counter()
        graph = problem_to_torch_graph(
            problem,
            use_weighted_topk=self.model.use_weighted_topk,
            topk_edges=self.model.topk_edges,
            device=self.device,
        )
        rng = np.random.default_rng(seed)
        if s0_override is not None:
            raw_s0 = np.asarray(s0_override, dtype=np.float32)
            assert raw_s0.shape == (num_samples, problem.n_sites, 3)
            raw_s0 = raw_s0 / (np.linalg.norm(raw_s0, axis=-1, keepdims=True) + 1e-12)
        else:
            raw_s0 = rng.normal(size=(num_samples, problem.n_sites, 3)).astype(np.float32)
            raw_s0 /= np.linalg.norm(raw_s0, axis=-1, keepdims=True) + 1e-12

        per_sample_seeds = [int(seed) * 100003 + k * 997 + 17 for k in range(num_samples)]

        outs: list[np.ndarray] = []
        pure_flow_energies: list[float] = []
        for start in range(0, num_samples, self.batch_size):
            end = min(start + self.batch_size, num_samples)
            s0 = torch.from_numpy(raw_s0[start:end]).to(self.device)
            s_flow = integrate_spin_flow(
                self.model,
                graph,
                s0,
                num_steps=self.num_steps,
                sampler_mode=self.sampler_mode,
                sde_noise_scale=self.sde_noise_scale,
                guidance_scale=self.guidance_scale,
                sde_seeds=per_sample_seeds[start:end],
            )
            e_pure_t = torch_energy_per_site(graph, s_flow.to(torch.float64))
            pure_flow_energies.extend([float(x) for x in e_pure_t.cpu().tolist()])

            s1 = self.polish_candidates(graph, s_flow)
            s64 = s1.cpu().numpy().astype(np.float64)
            s64 /= np.maximum(np.linalg.norm(s64, axis=-1, keepdims=True), 1e-15)
            outs.append(s64)

        spins = np.concatenate(outs, axis=0)
        elapsed = time.perf_counter() - t0
        return TensorProposalBatch(
            spins=spins,
            inference_s=elapsed,
            metadata={
                "release": RELEASE_TAG,
                "device": str(self.device),
                "num_steps": self.num_steps,
                "sampler_mode": self.sampler_mode,
                "sde_noise_scale": self.sde_noise_scale,
                "guidance_scale": self.guidance_scale,
                "gpu_polish_steps": self.gpu_polish_steps,
                "polish_method": self.polish_method,
                "polish_precision": self.polish_precision,
                "topk_edges": self.model.topk_edges,
                "use_weighted_topk": self.model.use_weighted_topk,
                "pure_flow_energies_mev": pure_flow_energies,
                "pure_flow_best_mev": float(min(pure_flow_energies)) if pure_flow_energies else None,
                "pure_flow_median_mev": float(np.median(pure_flow_energies)) if pure_flow_energies else None,
                "used_sdp_spectral_prior": bool(s0_override is not None),
            },
        )
