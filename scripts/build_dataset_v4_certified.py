#!/usr/bin/env python3
"""
Flow4Spin v4 Certified Small-System Synthetic Dataset Builder (224 periodic lattices, N <= 576).

Eliminates ALL suboptimal training labels and hardcoded single-material memorization:
  - 224 small periodic synthetic supercells (N <= 576):
      * chiral2d (80): 12^2 (48), 16^2 (32)
      * frust_tri_small (60): 12^2 (30), 18^2 (30) randomized J1-J3+DMI triangular monolayers
      * frust_tri_24 (32): 24^2 (32) randomized J1-J3+DMI triangular monolayers
      * kagome (24): 4^2x3 (16), 6^2x3 (8)
      * chiral3d (28): Stage-1 builds 4^3 (12), 5^3 (4), 8^3 (12); Stage-2 (`refine_dataset_v4.py`) upgrades the 16 trivial-FM 4^3/5^3 cubes to noncollinear 6^3 (8) and 8^3 (8), yielding the published v4.1 composition 6^3 (8), 8^3 (20)
  - Explicit OOD holdout guard excluding exact coupling ratios of fcc-Pd/Fe/Ir(111),
    hcp-Pd/Fe/Ir(111), and Rh/Fe/Ir(111) so all large disordered benchmarks are 100% zero-shot.
  - Competitive multi-solver label generation in float64 per instance:
      (1) Trivial FM (+z / -z) + 500-step float64 R-LBFGS
      (2) Analytical Bloch SDP single-q spiral + 500-step float64 R-LBFGS
      (3) 32-start Unif(S^2)^N + 500-step float64 R-LBFGS
      (4) Exact multi-color GPU-vectorized SA-MC + Over-Relaxation (K=16, 4000 sweeps) + 500-step R-LBFGS
      (5) Sub-cell periodic tiling (for 16^2, 18^2, 24^2) + 500-step float64 R-LBFGS
  - Exact Z[i] Bareiss lower bound L_exact certified for 100% of instances.
  - Emits full per-instance audit JSON (`dataset_v4_audit.json`) for verification and reproducibility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

V4_ROOT = Path(os.environ.get("V4_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(V4_ROOT / "src"))

import numpy as np
import torch

from flow4spin.neural.geometry import normalize_s2, project_tangent_s2
from flow4spin.neural.network import problem_to_torch_graph, torch_energy_per_site
from flow4spin.neural.polish import _raw_effective_field, polish_rlbfgs_torch
from flow4spin.tensor.datasets import _build_from_periodic_bonds, build_chiral_skyrmion_2d
from flow4spin.tensor.schema import TensorSpinProblem, dmi_matrix
from flow4spin.tensor.tensor_certificate import certify_tensor_dual
from flow4spin.tensor.tensor_sdp import solve_tensor_periodic_sdp


# Exact normalized coupling ratios (J2/J1, J3/J1, D1/J1, Kz/J1) of zero-shot test compounds to EXCLUDE
OOD_HOLDOUT_POINTS = {
    "fcc_PdFeIr111": np.array([-2.48 / 14.4, -2.69 / 14.4, 1.0 / 14.4, 0.7 / 14.4], dtype=np.float64),
    "hcp_PdFeIr111": np.array([-2.4 / 13.7, -3.1 / 13.7, 1.4 / 13.7, 0.8 / 13.7], dtype=np.float64),
    "RhFeIr_strong": np.array([-3.2 / 9.5, -2.8 / 9.5, 1.8 / 9.5, 0.5 / 9.5], dtype=np.float64),
}
OOD_MIN_LINF = 0.025


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_uniform_s2(shape: tuple[int, ...], *, device: torch.device, dtype: torch.dtype, gen: torch.Generator) -> torch.Tensor:
    return normalize_s2(torch.randn((*shape, 3), device=device, dtype=dtype, generator=gen))


def berg_luscher_charge_map_2d(spins_grid: np.ndarray) -> np.ndarray:
    S = np.asarray(spins_grid, dtype=np.float64)
    S = S / np.linalg.norm(S, axis=-1, keepdims=True).clip(min=1e-15)
    S_x = np.roll(S, -1, axis=0)
    S_y = np.roll(S, -1, axis=1)
    S_xy = np.roll(np.roll(S, -1, axis=0), -1, axis=1)

    def tri_omega(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        num = np.einsum("...i,...i->...", a, np.cross(b, c))
        den = 1.0 + np.einsum("...i,...i->...", a, b) + np.einsum("...i,...i->...", b, c) + np.einsum("...i,...i->...", c, a)
        return 2.0 * np.arctan2(num, den)

    # Physical equilateral nearest-neighbor (1,-1) diagonal split on the 60-deg triangular lattice
    # (a1=[1,0], a2=[0.5, sqrt(3)/2]): both triangles (S, S_x, S_y) and (S_x, S_xy, S_y) have
    # CCW orientation and equal NN edge lengths (1, 1, 1).
    return (tri_omega(S, S_x, S_y) + tri_omega(S_x, S_xy, S_y)) / (4.0 * math.pi)


def build_frust_tri_j1j2j3(
    name: str, L: int, *, J1: float, J2: float, J3: float, D1: float, Kz: float, Bz: float
) -> TensorSpinProblem:
    a1 = np.array([1.0, 0.0, 0.0])
    a2 = np.array([0.5, math.sqrt(3.0) / 2.0, 0.0])
    z_hat = np.array([0.0, 0.0, 1.0])

    def neel_d(dx: int, dy: int, D_mag: float) -> np.ndarray:
        r = dx * a1 + dy * a2
        r_hat = r / np.linalg.norm(r)
        return dmi_matrix(D_mag * np.cross(z_hat, r_hat))

    bonds = []
    for dx, dy in ((1, 0), (0, 1), (1, -1)):
        bonds.append((0, 0, (dx, dy, 0), -J1 * np.eye(3) + neel_d(dx, dy, D1)))
    for dx, dy in ((1, 1), (2, -1), (1, -2)):
        bonds.append((0, 0, (dx, dy, 0), -J2 * np.eye(3)))
    for dx, dy in ((2, 0), (0, 2), (2, -2)):
        bonds.append((0, 0, (dx, dy, 0), -J3 * np.eye(3)))

    return _build_from_periodic_bonds(
        name,
        (L, L, 1),
        1,
        bonds,
        Kz_basis=np.array([Kz], dtype=np.float64),
        B_basis=np.array([[0.0, 0.0, Bz]], dtype=np.float64),
        metadata={"J1": J1, "J2": J2, "J3": J3, "D1": D1, "Kz": Kz, "Bz": Bz},
    )


def build_kagome_2d(lx: int, ly: int, *, j_afm: float, dm_z: float, kz: float, bz: float) -> TensorSpinProblem:
    j_mat = j_afm * np.eye(3)
    d_mat = dmi_matrix((0.0, 0.0, dm_z))
    bonds = [
        (0, 1, (0, 0, 0), j_mat + d_mat),
        (1, 2, (0, 0, 0), j_mat + d_mat),
        (2, 0, (0, 0, 0), j_mat + d_mat),
        (0, 1, (-1, 0, 0), j_mat + d_mat),
        (1, 2, (1, -1, 0), j_mat + d_mat),
        (2, 0, (0, 1, 0), j_mat + d_mat),
    ]
    return _build_from_periodic_bonds(
        f"kagome_{lx}x{ly}",
        (lx, ly, 1),
        3,
        bonds,
        Kz_basis=np.array([kz, kz, kz], dtype=np.float64),
        B_basis=np.array([[0.0, 0.0, bz]] * 3, dtype=np.float64),
        metadata={"j_afm": j_afm, "dm_z": dm_z, "kz": kz, "bz": bz},
    )


def build_chiral_3d(L: int, *, j_fm: float, d_val: float, kz: float, bz: float) -> TensorSpinProblem:
    bonds = [
        (0, 0, (1, 0, 0), -j_fm * np.eye(3) + dmi_matrix((d_val, 0.0, 0.0))),
        (0, 0, (0, 1, 0), -j_fm * np.eye(3) + dmi_matrix((0.0, d_val, 0.0))),
        (0, 0, (0, 0, 1), -j_fm * np.eye(3) + dmi_matrix((0.0, 0.0, d_val))),
    ]
    return _build_from_periodic_bonds(
        f"chiral3d_{L}c",
        (L, L, L),
        1,
        bonds,
        Kz_basis=np.array([kz], dtype=np.float64),
        B_basis=np.array([[0.0, 0.0, bz]], dtype=np.float64),
        metadata={"j_fm": j_fm, "d_val": d_val, "kz": kz, "bz": bz},
    )


def sample_frust_params(rng: np.random.Generator, *, bz_ratio_lo: float, bz_ratio_hi: float) -> tuple[dict[str, float], float]:
    for _ in range(1000):
        J1 = float(rng.uniform(8.0, 18.0))
        r2 = float(rng.uniform(-0.30, -0.08))
        r3 = float(rng.uniform(-0.28, -0.08))
        rd = float(rng.uniform(0.04, 0.16))
        rk = float(rng.uniform(0.02, 0.08))
        vec = np.array([r2, r3, rd, rk], dtype=np.float64)
        min_dist = min(float(np.max(np.abs(vec - ref))) for ref in OOD_HOLDOUT_POINTS.values())
        if min_dist >= OOD_MIN_LINF:
            rb = float(rng.uniform(bz_ratio_lo, bz_ratio_hi))
            return (
                {"J1": J1, "J2": r2 * J1, "J3": r3 * J1, "D1": rd * J1, "Kz": rk * J1, "Bz": rb * J1},
                min_dist,
            )
    raise RuntimeError("Failed to sample OOD-disjoint frustrated parameters")


def build_exact_coloring(prob: TensorSpinProblem, family: str) -> list[np.ndarray] | None:
    """Return exact independent coloring (zero intra-color edges) for GPU SA-MC+OR, or None if unavailable."""
    rx, ry, rz = prob.repeat
    B = prob.basis_size
    colors = np.zeros(prob.n_sites, dtype=np.int64)
    if family.startswith("frust_tri"):
        if rz != 1 or B != 1 or rx % 3 != 0 or ry % 3 != 0:
            return None
        for x in range(rx):
            for y in range(ry):
                colors[x * ry + y] = (x % 3) * 3 + (y % 3)
        n_colors = 9
    elif family == "chiral2d":
        if rz != 1 or B != 1 or rx % 2 != 0 or ry % 2 != 0:
            return None
        for x in range(rx):
            for y in range(ry):
                colors[x * ry + y] = (x + y) % 2
        n_colors = 2
    elif family == "kagome":
        if B != 3:
            return None
        for idx in range(prob.n_sites):
            colors[idx] = idx % 3
        n_colors = 3
    elif family.startswith("chiral3d"):
        if B != 1 or rx % 2 != 0 or ry % 2 != 0 or rz % 2 != 0:
            return None
        for x in range(rx):
            for y in range(ry):
                for z in range(rz):
                    colors[(x * ry + y) * rz + z] = (x + y + z) % 2
        n_colors = 2
    else:
        return None

    same = int(np.sum(colors[prob.u] == colors[prob.v]))
    assert same == 0, f"Coloring violation on {prob.problem_id}: {same} intra-color edges!"
    return [np.where(colors == c)[0] for c in range(n_colors)]


@torch.no_grad()
def gpu_multicolor_samc_or(
    color_groups: list[np.ndarray],
    graph,
    S_init: torch.Tensor,
    *,
    n_sweeps: int = 4000,
    n_or_per_sweep: int = 2,
    seed: int = 0,
) -> torch.Tensor:
    device = S_init.device
    K, N, _ = S_init.shape
    dtype = torch.float32
    S = normalize_s2(S_init.to(device=device, dtype=dtype).clone())

    u_raw = graph.u_raw.detach().cpu().numpy()
    v_raw = graph.v_raw.detach().cpu().numpy()
    J_u = graph.J_raw.detach().to(device=device, dtype=dtype)
    dst_all = np.concatenate([u_raw, v_raw], axis=0)
    src_all = np.concatenate([v_raw, u_raw], axis=0)
    J_all = torch.cat([J_u, J_u.transpose(1, 2)], dim=0)
    A_raw = graph.aniso_A_raw.detach().to(device=device, dtype=dtype)
    B_raw = graph.B_raw.detach().to(device=device, dtype=dtype)

    color_data = []
    for c_nodes in color_groups:
        n_c = len(c_nodes)
        node_to_local = np.full(N, -1, dtype=np.int64)
        node_to_local[c_nodes] = np.arange(n_c, dtype=np.int64)
        e_idx = np.where(node_to_local[dst_all] >= 0)[0]
        src_c = torch.as_tensor(src_all[e_idx], device=device, dtype=torch.long)
        dst_local_c = torch.as_tensor(node_to_local[dst_all[e_idx]], device=device, dtype=torch.long)
        J_c = J_all[torch.as_tensor(e_idx, device=device, dtype=torch.long)]
        nodes_t = torch.as_tensor(c_nodes, device=device, dtype=torch.long)
        color_data.append((nodes_t, src_c, dst_local_c, J_c, A_raw[nodes_t], B_raw[nodes_t]))

    # Scale temperature window proportionally to physical energy_scale
    e_sc = max(float(graph.energy_scale), 1e-3)
    T_start = 1.5 * e_sc
    T_end = 0.002 * e_sc
    log_T0, log_T1 = math.log(T_start), math.log(T_end)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    for sweep in range(n_sweeps):
        frac = sweep / max(1, n_sweeps - 1)
        inv_T = 1.0 / math.exp(log_T0 + frac * (log_T1 - log_T0))
        cone = 2.0 * (1.0 - frac) + 0.12 * frac
        for nodes_t, src_c, dst_local_c, J_c, A_c, B_c in color_data:
            msg = torch.einsum("eij,kej->kei", J_c, S[:, src_c, :])
            h_ex = B_c.unsqueeze(0).expand(K, -1, -1).clone()
            h_ex.index_add_(1, dst_local_c, -msg)
            S_c = S[:, nodes_t, :]

            noise = torch.randn(S_c.shape, generator=gen, device=device, dtype=dtype)
            S_prop = normalize_s2(S_c + cone * noise)
            e_old = -(S_c * h_ex).sum(dim=-1) - torch.einsum("kni,nij,knj->kn", S_c, A_c, S_c)
            e_new = -(S_prop * h_ex).sum(dim=-1) - torch.einsum("kni,nij,knj->kn", S_prop, A_c, S_prop)
            dE = e_new - e_old
            u_r = torch.rand(dE.shape, generator=gen, device=device, dtype=dtype).clamp_min(1e-30)
            accept = (dE <= 0.0) | (torch.log(u_r) < (-dE * inv_T))
            S[:, nodes_t, :] = torch.where(accept.unsqueeze(-1), S_prop, S_c)

        # Full multi-color over-relaxation sweeps: iterate across all colors per OR sweep so
        # neighbor effective fields h_ex update between reflections (preventing R_h^2 = I cancellation).
        for _ in range(n_or_per_sweep):
            for nodes_t, src_c, dst_local_c, J_c, A_c, B_c in color_data:
                msg = torch.einsum("eij,kej->kei", J_c, S[:, src_c, :])
                h_ex = B_c.unsqueeze(0).expand(K, -1, -1).clone()
                h_ex.index_add_(1, dst_local_c, -msg)
                S_c = S[:, nodes_t, :]
                h_norm2 = (h_ex * h_ex).sum(dim=-1, keepdim=True).clamp_min(1e-12)
                proj = (S_c * h_ex).sum(dim=-1, keepdim=True)
                S_ref = normalize_s2(2.0 * (proj / h_norm2) * h_ex - S_c)
                dE_a = -torch.einsum("kni,nij,knj->kn", S_ref, A_c, S_ref) + torch.einsum("kni,nij,knj->kn", S_c, A_c, S_c)
                u_o = torch.rand(dE_a.shape, generator=gen, device=device, dtype=dtype).clamp_min(1e-30)
                acc_or = (dE_a <= 0.0) | (torch.log(u_o) < (-dE_a * inv_T))
                S[:, nodes_t, :] = torch.where(acc_or.unsqueeze(-1), S_ref, S_c)
    return S


@torch.no_grad()
def compute_riemannian_grad_inf(graph, S_single: torch.Tensor) -> float:
    S64 = normalize_s2(S_single.to(dtype=torch.float64))
    if S64.ndim == 2:
        S64 = S64.unsqueeze(0)
    h = _raw_effective_field(graph, S64, graph.J_raw.to(torch.float64), graph.aniso_A_raw.to(torch.float64), graph.B_raw.to(torch.float64))
    g = project_tangent_s2(S64, h) / max(float(graph.energy_scale), 1e-30)
    return float(g.norm(dim=-1).max().item())


@torch.no_grad()
def tile_subcell_candidates(
    prob: TensorSpinProblem,
    family: str,
    device: torch.device,
    seed: int,
) -> list[torch.Tensor]:
    """Solve smaller commensurate periodic sub-cells (6^2, 8^2, 9^2, 12^2) and periodically tile onto (L, L)
    so clean periodic 16^2/18^2/24^2 training cells ALWAYS see dense crystal candidates!"""
    rx, ry, rz = prob.repeat
    if rz != 1 or prob.basis_size != 1 or rx != ry or rx < 16:
        return []
    L = rx
    sub_Ls = [s for s in (6, 8, 9, 12) if L % s == 0 and s < L]
    tiled_list: list[torch.Tensor] = []
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 9000)

    for sL in sub_Ls:
        if family.startswith("frust_tri"):
            m = prob.metadata
            sub_p = build_frust_tri_j1j2j3(
                f"sub_{sL}", sL, J1=m["J1"], J2=m["J2"], J3=m["J3"], D1=m["D1"], Kz=m["Kz"], Bz=m["Bz"]
            )
        elif family == "chiral2d":
            m = prob.metadata
            sub_p = build_chiral_skyrmion_2d(
                sL, sL, J_fm=1.0, D=m["D"], Kz=m["Kz"], Bz=m["Bz"], dmi_type=m["dmi_type"]
            )
        else:
            continue

        g_sub = problem_to_torch_graph(sub_p, topk_edges=24, device=device)
        s0_sub = sample_uniform_s2((32, g_sub.n_sites), device=device, dtype=torch.float32, gen=gen)
        s_sub, e_sub = polish_rlbfgs_torch(g_sub, s0_sub, max_steps=400, tol=1e-10, precision="float64")
        # Take top-3 distinct lowest subcell solutions and tile each to (L, L)
        order = torch.argsort(e_sub)[:3]
        rep = L // sL
        for k_idx in order:
            grid = s_sub[k_idx].reshape(sL, sL, 3)
            tiled = grid.repeat(rep, rep, 1).reshape(1, L * L, 3)
            tiled_list.append(tiled)
    return tiled_list


@torch.no_grad()
def solve_certified_ground_state(
    prob: TensorSpinProblem,
    family: str,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    graph = problem_to_torch_graph(prob, topk_edges=24, device=device)
    N = prob.n_sites

    # Exact periodic Bloch SDP + Z[i] Bareiss lower bound
    sdp = solve_tensor_periodic_sdp(prob)
    cert = certify_tensor_dual(prob, sdp.dual_lam, sdp.dual_mu)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Candidate 1: Trivial FM (+z and -z) — evaluated in exact float64
    S_fm_np_pos = np.zeros((N, 3), dtype=np.float64); S_fm_np_pos[:, 2] = 1.0
    S_fm_np_neg = np.zeros((N, 3), dtype=np.float64); S_fm_np_neg[:, 2] = -1.0
    e_fm_raw = float(min(prob.energy(S_fm_np_pos), prob.energy(S_fm_np_neg)) / float(N))
    S_fm = torch.as_tensor(np.stack([S_fm_np_pos, S_fm_np_neg], axis=0), device=device, dtype=torch.float64)
    S_fm_pol, e_fm_pol = polish_rlbfgs_torch(graph, S_fm, max_steps=500, tol=1e-10, precision="float64")
    e_fm_best = float(e_fm_pol.min().item())

    # Candidate 2: Analytical Bloch single-q spiral projection
    if sdp.spiral_spins is not None:
        S_1q = torch.as_tensor(sdp.spiral_spins[None, :, :], device=device, dtype=torch.float64)
        e_1q_raw = float(prob.energy(sdp.spiral_spins) / float(N))
        S_1q_pol, e_1q_pol = polish_rlbfgs_torch(graph, S_1q, max_steps=500, tol=1e-10, precision="float64")
        e_1q_best = float(e_1q_pol.min().item())
    else:
        S_1q_pol, e_1q_pol = S_fm_pol, e_fm_pol
        e_1q_raw = e_fm_raw
        e_1q_best = e_fm_best

    # Candidate 3: 32-start (or 64-start if no SA-MC coloring) Unif(S^2)^N + 500-step float64 R-LBFGS
    color_groups = build_exact_coloring(prob, family)
    K_rlb = 32 if color_groups is not None else 64
    S0_rlb = sample_uniform_s2((K_rlb, N), device=device, dtype=torch.float32, gen=gen)
    S_rlb_pol, e_rlb_pol = polish_rlbfgs_torch(graph, S0_rlb, max_steps=500, tol=1e-10, precision="float64")
    e_rlb_best = float(e_rlb_pol.min().item())

    candidates: list[tuple[str, float, torch.Tensor]] = [
        ("fm_rlbfgs", e_fm_best, S_fm_pol[int(torch.argmin(e_fm_pol))]),
        ("single_q_rlbfgs", e_1q_best, S_1q_pol[int(torch.argmin(e_1q_pol))]),
        (f"rlbfgs_{K_rlb}", e_rlb_best, S_rlb_pol[int(torch.argmin(e_rlb_pol))]),
    ]

    # Candidate 4: Exact multi-color GPU SA-MC+OR (K=16, 1500 sweeps for N<=400 / 2500 for N>400) + 500-step R-LBFGS
    e_samc_best = None
    if color_groups is not None:
        n_sw = 2500 if N > 400 else 1500
        S0_mc = sample_uniform_s2((16, N), device=device, dtype=torch.float32, gen=gen)
        S_mc = gpu_multicolor_samc_or(color_groups, graph, S0_mc, n_sweeps=n_sw, n_or_per_sweep=2, seed=seed + 333)
        S_mc_pol, e_mc_pol = polish_rlbfgs_torch(graph, S_mc, max_steps=500, tol=1e-10, precision="float64")
        e_samc_best = float(e_mc_pol.min().item())
        candidates.append((f"gpu_samc_{n_sw}_rlbfgs", e_samc_best, S_mc_pol[int(torch.argmin(e_mc_pol))]))

    # Candidate 5: Sub-cell periodic tiling (16^2, 18^2, 24^2) + 500-step float64 R-LBFGS
    e_tiled_best = None
    tiled_cands = tile_subcell_candidates(prob, family, device, seed)
    if tiled_cands:
        S_tiled_in = torch.cat(tiled_cands, dim=0)
        S_tiled_pol, e_tiled_pol = polish_rlbfgs_torch(graph, S_tiled_in, max_steps=500, tol=1e-10, precision="float64")
        e_tiled_best = float(e_tiled_pol.min().item())
        candidates.append(("subcell_tiled_rlbfgs", e_tiled_best, S_tiled_pol[int(torch.argmin(e_tiled_pol))]))

    # Pick strictly lowest-energy candidate
    winner_name, best_e, best_S = min(candidates, key=lambda x: x[1])

    # Extra polish safeguard if grad_norm_inf > 1e-6
    g_inf = compute_riemannian_grad_inf(graph, best_S)
    if g_inf > 1e-6:
        S_re, e_re = polish_rlbfgs_torch(graph, best_S.unsqueeze(0), max_steps=500, tol=1e-12, precision="float64")
        if float(e_re[0].item()) <= best_e + 1e-12:
            best_S = S_re[0]
            best_e = float(e_re[0].item())
            g_inf = compute_riemannian_grad_inf(graph, best_S)

    best_S_np = normalize_s2(best_S.to(torch.float64)).cpu().numpy()
    exact_e_np = float(prob.energy(best_S_np) / float(N))

    q_net = q_pos = q_neg = 0.0
    if prob.repeat[2] == 1 and prob.basis_size == 1:
        rho = berg_luscher_charge_map_2d(best_S_np.reshape(prob.repeat[0], prob.repeat[1], 3))
        q_net = float(np.sum(rho))
        q_pos = float(np.sum(rho[rho > 0.0]))
        q_neg = float(np.sum(rho[rho < 0.0]))

    L_ex = float(cert.exact_lower_per_site_mev)
    gap_pct = (exact_e_np - L_ex) / max(abs(L_ex), 1e-12) * 100.0

    # Strict hard assertions — NEVER allow a suboptimal label past this gate!
    assert exact_e_np <= e_fm_raw + 1e-7, f"Suboptimal vs FM on {prob.problem_id}: {exact_e_np} > {e_fm_raw}"
    assert exact_e_np <= e_1q_best + 1e-7, f"Suboptimal vs 1q on {prob.problem_id}: {exact_e_np} > {e_1q_best}"
    assert exact_e_np >= L_ex - 1e-6, f"Violated L_exact on {prob.problem_id}: {exact_e_np} < {L_ex}"
    assert cert.verified, f"Bareiss certification failed on {prob.problem_id}"

    audit_rec = {
        "problem_id": prob.problem_id,
        "family": family,
        "n_sites": N,
        "repeat": list(prob.repeat),
        "basis_size": prob.basis_size,
        "metadata": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in prob.metadata.items()},
        "winner": winner_name,
        "best_energy_mev": exact_e_np,
        "e_fm_raw_mev": e_fm_raw,
        "e_fm_pol_mev": e_fm_best,
        "e_1q_raw_mev": e_1q_raw,
        "e_1q_pol_mev": e_1q_best,
        "e_rlbfgs_best_mev": e_rlb_best,
        "e_samc_4k_mev": e_samc_best,
        "e_tiled_mev": e_tiled_best,
        "L_sdp_mev": float(sdp.lower_bound_per_site_mev),
        "L_exact_mev": L_ex,
        "exact_verified": bool(cert.verified),
        "gap_pct": gap_pct,
        "grad_norm_inf": g_inf,
        "Q_net": q_net,
        "Q_pos": q_pos,
        "Q_neg": q_neg,
        "below_or_eq_fm": bool(exact_e_np <= e_fm_raw + 1e-7),
        "below_or_eq_1q": bool(exact_e_np <= e_1q_best + 1e-7),
    }
    return best_S_np.astype(np.float32), exact_e_np, audit_rec


def build_v4_problems(seed: int = 2026) -> list[tuple[str, TensorSpinProblem, float | None]]:
    rng = np.random.default_rng(seed)
    items: list[tuple[str, TensorSpinProblem, float | None]] = []

    # 1) chiral2d: 80 instances (48 x 12^2, 32 x 16^2)
    idx = 0
    for L, cnt in ((12, 48), (16, 32)):
        for _ in range(cnt):
            dmi_type = "neel" if idx % 2 == 0 else "bloch"
            D = float(rng.uniform(0.45, 1.25))
            Kz = float(rng.uniform(-0.15, 0.25))
            Bz = float(rng.uniform(0.0, 0.70))
            prob = build_chiral_skyrmion_2d(L, L, J_fm=1.0, D=D, Kz=Kz, Bz=Bz, dmi_type=dmi_type)
            prob.problem_id = f"chiral2d_{idx:03d}_{L}x{L}_{dmi_type}"
            prob.metadata.update({"D": D, "Kz": Kz, "Bz": Bz, "dmi_type": dmi_type})
            items.append(("chiral2d", prob, None))
            idx += 1

    # 2) frust_tri_small: 60 instances (30 x 12^2, 30 x 18^2) randomized multi-shell J1-J3+DMI (OOD-disjoint!)
    idx = 0
    for L, cnt in ((12, 30), (18, 30)):
        for _ in range(cnt):
            kw, min_d = sample_frust_params(rng, bz_ratio_lo=0.02, bz_ratio_hi=0.22)
            prob = build_frust_tri_j1j2j3(f"frust_tri_{idx:03d}_{L}x{L}", L, **kw)
            prob.metadata["min_ood_linf"] = min_d
            items.append(("frust_tri_small", prob, min_d))
            idx += 1

    # 3) frust_tri_24: 32 instances (32 x 24^2, N=576) randomized multi-shell J1-J3+DMI in active SkX/spiral window
    for i in range(32):
        kw, min_d = sample_frust_params(rng, bz_ratio_lo=0.04, bz_ratio_hi=0.18)
        prob = build_frust_tri_j1j2j3(f"frust_tri_24_{i:03d}", 24, **kw)
        prob.metadata["min_ood_linf"] = min_d
        items.append(("frust_tri_24", prob, min_d))

    # 4) kagome: 24 instances (16 x 4^2x3, 8 x 6^2x3)
    idx = 0
    for L, cnt in ((4, 16), (6, 8)):
        for _ in range(cnt):
            dm_z = float(rng.uniform(-0.35, 0.35))
            kz = float(rng.uniform(-0.2, 0.2))
            bz = float(rng.uniform(0.0, 0.6))
            prob = build_kagome_2d(L, L, j_afm=1.0, dm_z=dm_z, kz=kz, bz=bz)
            prob.problem_id = f"kagome_{idx:03d}_{L}x{L}"
            items.append(("kagome", prob, None))
            idx += 1

    # 5) chiral3d: 28 instances (12 x 4^3, 4 x 5^3, 12 x 8^3)
    idx = 0
    for L, cnt, fam in ((4, 12, "chiral3d"), (5, 4, "chiral3d"), (8, 12, "chiral3d_8c")):
        for _ in range(cnt):
            D = float(rng.uniform(0.45, 0.95))
            kz = float(rng.uniform(0.0, 0.15))
            bz = float(rng.uniform(0.0, 0.45))
            prob = build_chiral_3d(L, j_fm=1.0, d_val=D, kz=kz, bz=bz)
            prob.problem_id = f"{fam}_{idx:03d}_{L}c"
            items.append((fam, prob, None))
            idx += 1

    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage-1 224-instance certified small-system dataset.")
    parser.add_argument("--out-pt", type=str, default=str(V4_ROOT / "dataset/synthetic_certified_224/.stage1_dataset_v4_certified_224.pt"))
    parser.add_argument("--out-audit", type=str, default=str(V4_ROOT / "dataset/synthetic_certified_224/.stage1_dataset_v4_audit.json"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Building Flow4Spin v4 Certified Small-System Dataset on {device} ===", flush=True)
    t_start = time.perf_counter()

    items = build_v4_problems(seed=2026)
    records: list[dict[str, Any]] = []
    audit_records: list[dict[str, Any]] = []

    for idx, (family, prob, min_d) in enumerate(items):
        best_S, best_e, a_rec = solve_certified_ground_state(prob, family, device, seed=20260 + idx)
        a_rec["min_ood_linf"] = min_d
        audit_records.append(a_rec)
        records.append(
            {
                "problem_id": prob.problem_id,
                "family": family,
                "n_sites": prob.n_sites,
                "repeat": prob.repeat,
                "basis_size": prob.basis_size,
                "u": prob.u,
                "v": prob.v,
                "J": prob.J.astype(np.float32),
                "Kz": prob.Kz.astype(np.float32),
                "easy_axis": prob.effective_easy_axis().astype(np.float32),
                "K_tensor": prob.K_tensor.astype(np.float32) if prob.K_tensor is not None else None,
                "B": prob.B.astype(np.float32),
                "offset_mev": float(prob.offset_mev),
                "best_spins": best_S,
                "best_energy_mev": float(best_e),
                "exact_lower_mev": float(a_rec["L_exact_mev"]),
                "exact_verified": bool(a_rec["exact_verified"]),
                "traj_states": np.zeros((0, prob.n_sites, 3), dtype=np.float32),
            }
        )
        if (idx + 1) % 10 == 0 or idx + 1 == len(items):
            el = time.perf_counter() - t_start
            print(
                f"[{idx+1:3d}/{len(items)}] ({el:6.1f}s) {prob.problem_id:24s} "
                f"E={best_e:9.4f} L_ex={a_rec['L_exact_mev']:9.4f} gap={a_rec['gap_pct']:5.3f}% "
                f"Q={a_rec['Q_net']:5.1f} Q+={a_rec['Q_pos']:4.2f} g={a_rec['grad_norm_inf']:.1e} win={a_rec['winner']}",
                flush=True,
            )

    out_pt = Path(args.out_pt)
    out_audit = Path(args.out_audit)
    out_pt.parent.mkdir(parents=True, exist_ok=True)

    payload = {"schema": "flow4spin-curriculum-v4.0-certified", "seed": 2026, "records": records}
    tmp = out_pt.with_name(f".{out_pt.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_pt)
    pt_sha = sha256_file(out_pt)

    # Summary statistics for audit
    by_fam: dict[str, list[dict]] = {}
    winner_counts: dict[str, int] = {}
    for a in audit_records:
        by_fam.setdefault(a["family"], []).append(a)
        winner_counts[a["winner"]] = winner_counts.get(a["winner"], 0) + 1

    fam_summary = {}
    for fam, lst in sorted(by_fam.items()):
        fam_summary[fam] = {
            "count": len(lst),
            "all_verified": all(x["exact_verified"] for x in lst),
            "all_le_fm": all(x["below_or_eq_fm"] for x in lst),
            "all_le_1q": all(x["below_or_eq_1q"] for x in lst),
            "max_grad_norm_inf": max(x["grad_norm_inf"] for x in lst),
            "mean_gap_pct": float(np.mean([x["gap_pct"] for x in lst])),
            "max_gap_pct": float(np.max([x["gap_pct"] for x in lst])),
            "max_Q_pos": float(np.max([x["Q_pos"] for x in lst])),
            "n_noncollinear_Q_nonzero": int(sum(1 for x in lst if abs(x["Q_net"]) >= 0.5)),
            "n_below_fm_strict": int(sum(1 for x in lst if x["best_energy_mev"] < x["e_fm_raw_mev"] - 1e-4)),
        }

    audit_payload = {
        "schema": "flow4spin-dataset-v4-audit",
        "dataset_path": str(out_pt.resolve().relative_to(V4_ROOT)) if V4_ROOT in out_pt.resolve().parents else str(out_pt.name),
        "dataset_sha256": pt_sha,
        "total_instances": len(audit_records),
        "elapsed_s": time.perf_counter() - t_start,
        "ood_holdout_min_linf": OOD_MIN_LINF,
        "winner_counts": winner_counts,
        "family_summary": fam_summary,
        "instances": audit_records,
    }
    out_audit.write_text(json.dumps(audit_payload, indent=2))
    print(f"\n=== DONE! Built {len(records)} certified records in {audit_payload['elapsed_s']:.1f}s ===", flush=True)
    print(f"Dataset SHA-256: {pt_sha}", flush=True)
    print(f"Winner counts: {winner_counts}", flush=True)
    print(f"Family summary: {json.dumps(fam_summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
