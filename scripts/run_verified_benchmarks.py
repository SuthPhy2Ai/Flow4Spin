#!/usr/bin/env python3
"""Whitelisted Single-Source Verified Benchmark & Figure Data Producer for Flow4Spin.

Produces 100% fresh, equal-K fair, cryptographically signed & OS read-only locked
JSON/NPZ data files under `data/figure_data/` via `VerifiedDataStore` using the live
retrained checkpoint:
  1. All 11 real DFT+TB2J crystals (15 supercells) with repaired `-0.`/`0.` float-token
     completion, exact 2x He et al. (2021) ordered-pair energy normalization, unbiased
     isotropic transverse `J_ani` completion (ZERO data dropping), self-image folding,
     symmetric min & median for Flow4Spin (pure flow & polished), equal-step RBB-200,
     Riemannian L-BFGS, Bloch SDP, and exact Bareiss certificate.
  2. Truly commensurate 28x32 skyrmion supercell (N=896, Q=-12, hexagonal packing) with
     strictly equal-K evaluation across Flow4Spin, RBB-200, R-LBFGS, PT+Overrelaxation,
     and fair uncrippled thermal MC (S_mc), PLUS fresh 64x64 textures (`skx_64x64`,
     `pdfe_64x64` at honest Bz=2.0, `helical_64x64`) & `pdfe_24x24` in `viz_arrays.npz`
     and `viz_meta.json` (rebuilt cleanly from scratch, zero stale keys).
  3. Fresh `overview_textures.npz` (`canted_12x12`, matched 48x48 true-SkX pure flow &
     polished) and fresh `noncoplanar_3d_viz_data.npz` (exact `CuO_S_4x4x4`, `FeP_S_4x4x4`
     matching `viz_arrays.npz`, and open-z 20x20x4 3D chiral skyrmion-tube slab).
  4. Five-mode external vector magnetic field benchmark (`external_field_summary.json` &
     `external_field_arrays.npz`) with true CrSBr A-type AFM sublattice parity
     `[+1, -1, -1, +1]`, translation-invariant percolating shape metrics, exact live
     `rhoQ_*` topological density maps, `Bz_tweezers_28x28`, equal `rbb_steps=200`, and
     live GPU timings/provenance across all 25 rows.
  5. Complete live recomputation of `benchmark_suite.json` (all 9/9 rows, equal `rbb_steps=200`),
     `ultralarge_scaling.json` (all 13/13 cases with exact `t_total = t_flow + t_pol`),
     and `boundary_scaling.json` (9 `scale_2d` sizes + 8 `ood_physics` systems).
  6. Genuine static/external DFT reference file (`MnPS3_detailed_Jij.json`) is registered with
     `is_static_auxiliary=True` (`checkpoint_sha256: null`, keeping static inputs separate from model outputs).
     All SO(3) ablations (`v3_ablations.json`) and iso-wall-clock / GPU R-LBFGS comparisons
     are computed live from the evaluated checkpoint.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from flow4spin.diagnostics import set_test_mode  # noqa: E402
from flow4spin.neural.network import (  # noqa: E402
    RELEASE_TAG,
    SpinFlowProposal,
    integrate_spin_flow,
    polish_riemannian_torch,
    polish_rlbfgs_torch,
    problem_to_torch_graph,
    torch_energy_per_site,
)
from flow4spin.provenance import VerifiedDataStore  # noqa: E402
from flow4spin.tensor.baselines import solve_pt_overrelaxation, solve_riemannian_lbfgs  # noqa: E402
from flow4spin.tensor.datasets import (  # noqa: E402
    _build_from_periodic_bonds,
    build_chiral_skyrmion_2d,
    build_commensurate_skyrmion_2d,
    build_pd_fe_ir111,
    load_tb2j_tensor,
)
from flow4spin.tensor.riemannian import berg_luscher_topological_charge  # noqa: E402
from flow4spin.tensor.schema import TensorSpinProblem, dmi_matrix  # noqa: E402
from flow4spin.tensor.tensor_certificate import certify_tensor_dual  # noqa: E402
from flow4spin.tensor.tensor_sdp import solve_tensor_periodic_sdp  # noqa: E402


# Genuine pre-existing external DFT reference data ONLY (zero pre-SO(3) stale ablations!).
# Registered with `is_static_auxiliary=True` -> `checkpoint_sha256: None` (NEVER misattributed to live checkpoint).
EXPLICIT_STATIC_AUXILIARY_DATA: tuple[str, ...] = (
    "data/inputs/MnPS3_detailed_Jij.json",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel_gap_pct(e_ps: float, lb_ps: float, offset_ps: float) -> float:
    """Shift-invariant relative gap (%) using |L_exact - E_offset/N|.

    Note: Manuscript Table II and Fig. S3(a) report (E/N - L_exact)/|L_exact|
    (e.g., 0.479% for FeP), whereas this archived JSON field uses the shift-invariant
    denominator |L_exact - E_offset/N| (0.482% on self-image-folded FeP).
    """
    denom = max(abs(lb_ps - offset_ps), 1e-9)
    return 100.0 * max(0.0, e_ps - lb_ps) / denom


def _unit_f64(arr: np.ndarray) -> np.ndarray:
    """Cast spins to float64 and renormalize strictly to S^2 so float32 drift never violates E >= L."""
    s64 = np.asarray(arr, dtype=np.float64)
    return s64 / np.maximum(np.linalg.norm(s64, axis=-1, keepdims=True), 1e-15)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _berg_luscher_density_2d(s_grid: np.ndarray) -> np.ndarray:
    """Exact per-plaquette Berg-Luscher topological charge density rho_Q(x, y) whose sum equals Q."""
    s = _unit_f64(s_grid)

    def _solid(s1: np.ndarray, s2: np.ndarray, s3: np.ndarray) -> np.ndarray:
        num = np.einsum("...i,...i->...", s1, np.cross(s2, s3))
        den = (
            1.0
            + np.einsum("...i,...i->...", s1, s2)
            + np.einsum("...i,...i->...", s2, s3)
            + np.einsum("...i,...i->...", s3, s1)
        )
        return 2.0 * np.arctan2(num, den)

    s00 = s
    s10 = np.roll(s, -1, axis=0)
    s01 = np.roll(s, -1, axis=1)
    s11 = np.roll(np.roll(s, -1, axis=0), -1, axis=1)
    return (_solid(s00, s10, s11) + _solid(s00, s11, s01)) / (4.0 * np.pi)


def _compute_order_params(prob: TensorSpinProblem, spins: np.ndarray) -> dict[str, Any]:
    s = np.asarray(spins, dtype=np.float64)
    net_m = float(np.linalg.norm(s.mean(axis=0)))
    Q_mat = (s.T @ s) / max(len(s), 1)
    q_eigs = np.sort(np.linalg.eigvalsh(Q_mat))[::-1]
    if len(prob.u) > 0:
        su = s[prob.u]
        sv = s[prob.v]
        mean_cross = float(np.mean(np.linalg.norm(np.cross(su, sv), axis=-1)))
        mean_dot = float(np.mean(np.sum(su * sv, axis=-1)))
    else:
        mean_cross = 0.0
        mean_dot = 1.0
    return {
        "net_M": round(net_m, 6),
        "mean_cross": round(mean_cross, 6),
        "mean_dot": round(mean_dot, 6),
        "Q_eigs": [round(float(x), 6) for x in q_eigs],
    }


def _build_kagome_afm_dmi(lx: int, ly: int, *, j_afm: float = 1.0, dm_z: float = 0.15, kz: float = 0.0, bz: float = 0.0) -> TensorSpinProblem:
    I3 = j_afm * np.eye(3)
    dz = dmi_matrix((0.0, 0.0, dm_z))
    bonds = [
        (0, 1, (0, 0, 0), I3 + dz),
        (1, 2, (0, 0, 0), I3 + dz),
        (2, 0, (0, 0, 0), I3 + dz),
        (0, 1, (-1, 0, 0), I3 - dz),
        (1, 2, (0, -1, 0), I3 - dz),
        (2, 0, (1, 1, 0), I3 - dz),
    ]
    return _build_from_periodic_bonds(
        f"kagome_{lx}x{ly}",
        (lx, ly, 1),
        3,
        bonds,
        Kz_basis=np.full(3, kz),
        B_basis=np.tile(np.array([[0.0, 0.0, bz]]), (3, 1)),
    )


def _build_chiral_3d(L: int, *, j_fm: float = 1.0, d_val: float = 0.65, kz: float = 0.0, bz: float = 0.25) -> TensorSpinProblem:
    J_iso = -j_fm * np.eye(3)
    bonds = [
        (0, 0, (1, 0, 0), J_iso + dmi_matrix((d_val, 0.0, 0.0))),
        (0, 0, (0, 1, 0), J_iso + dmi_matrix((0.0, d_val, 0.0))),
        (0, 0, (0, 0, 1), J_iso + dmi_matrix((0.0, 0.0, d_val))),
    ]
    return _build_from_periodic_bonds(
        f"Chiral3D_{L}c",
        (L, L, L),
        1,
        bonds,
        Kz_basis=np.array([kz]),
        B_basis=np.array([[0.0, 0.0, bz]]),
    )


def _build_ea_spinglass_2d(lx: int, ly: int, *, seed: int = 101) -> TensorSpinProblem:
    rng = np.random.default_rng(seed)
    u_l, v_l, j_l = [], [], []
    for x in range(lx):
        for y in range(ly):
            i = x * ly + y
            for dx, dy in ((1, 0), (0, 1)):
                j = ((x + dx) % lx) * ly + ((y + dy) % ly)
                a, b = (i, j) if i < j else (j, i)
                sgn = 1.0 if rng.random() < 0.5 else -1.0
                u_l.append(a)
                v_l.append(b)
                j_l.append(sgn * np.eye(3, dtype=np.float64))
    n = lx * ly
    return TensorSpinProblem(
        problem_id=f"EAGlass_{lx}x{ly}",
        n_sites=n,
        repeat=(lx, ly, 1),
        basis_size=1,
        u=np.array(u_l, dtype=np.int32),
        v=np.array(v_l, dtype=np.int32),
        J=np.array(j_l, dtype=np.float64),
        Kz=np.zeros(n, dtype=np.float64),
        B=np.zeros((n, 3), dtype=np.float64),
    )


def _build_dense_random_dft(n_sites: int, mean_deg: int, *, seed: int = 202) -> TensorSpinProblem:
    rng = np.random.default_rng(seed)
    n_edges = (n_sites * mean_deg) // 2
    pairs: set[tuple[int, int]] = set()
    while len(pairs) < n_edges:
        batch = max(1024, (n_edges - len(pairs)) * 2)
        a = rng.integers(0, n_sites, size=batch)
        b = rng.integers(0, n_sites, size=batch)
        m = a != b
        a, b = a[m], b[m]
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        for i_v, j_v in zip(lo.tolist(), hi.tolist()):
            pairs.add((i_v, j_v))
            if len(pairs) >= n_edges:
                break
    sorted_pairs = sorted(pairs)
    u = np.array([p[0] for p in sorted_pairs], dtype=np.int32)
    v = np.array([p[1] for p in sorted_pairs], dtype=np.int32)
    scale = 1.0 / math.sqrt(float(mean_deg))
    j_iso = rng.normal(0.0, scale, size=len(sorted_pairs))
    J = j_iso[:, None, None] * np.eye(3, dtype=np.float64)[None, :, :]
    return TensorSpinProblem(
        problem_id=f"DenseDFT_{n_sites}_d{mean_deg}",
        n_sites=n_sites,
        repeat=(n_sites, 1, 1),
        basis_size=1,
        u=u,
        v=v,
        J=J,
        Kz=np.zeros(n_sites, dtype=np.float64),
        B=np.zeros((n_sites, 3), dtype=np.float64),
    )


def _build_chiral_3d_slab_open_z(lx: int = 20, ly: int = 20, lz: int = 4, *, j_fm: float = 1.0, d_val: float = 0.90, bz: float = 0.52) -> TensorSpinProblem:
    """Open-z 3D chiral Bloch slab (20x20x4) exhibiting physical Rybakov-Meynell chiral surface twist."""
    n = lx * ly * lz
    J_iso = -j_fm * np.eye(3, dtype=np.float64)
    J_dx = J_iso + dmi_matrix((d_val, 0.0, 0.0))
    J_dy = J_iso + dmi_matrix((0.0, d_val, 0.0))
    J_dz = J_iso + dmi_matrix((0.0, 0.0, d_val))
    u_l, v_l, j_l = [], [], []

    def _idx(ix: int, iy: int, iz: int) -> int:
        return (ix * ly + iy) * lz + iz

    for ix in range(lx):
        for iy in range(ly):
            for iz in range(lz):
                i = _idx(ix, iy, iz)
                # Periodic in-plane x, y
                jx = _idx((ix + 1) % lx, iy, iz)
                if i < jx:
                    u_l.append(i); v_l.append(jx); j_l.append(J_dx)
                else:
                    u_l.append(jx); v_l.append(i); j_l.append(J_dx.T)
                jy = _idx(ix, (iy + 1) % ly, iz)
                if i < jy:
                    u_l.append(i); v_l.append(jy); j_l.append(J_dy)
                else:
                    u_l.append(jy); v_l.append(i); j_l.append(J_dy.T)
                # Open boundary along z (no wrap between iz=lz-1 and iz=0)
                if iz + 1 < lz:
                    jz = _idx(ix, iy, iz + 1)
                    u_l.append(i); v_l.append(jz); j_l.append(J_dz)

    B = np.zeros((n, 3), dtype=np.float64)
    B[:, 2] = bz
    return TensorSpinProblem(
        problem_id=f"Chiral3DSlab_{lx}x{ly}x{lz}",
        n_sites=n,
        repeat=(lx, ly, lz),
        basis_size=1,
        u=np.array(u_l, dtype=np.int32),
        v=np.array(v_l, dtype=np.int32),
        J=np.array(j_l, dtype=np.float64),
        Kz=np.zeros(n, dtype=np.float64),
        B=B,
    )


def _compute_slab_helicity_deg(s_slab: np.ndarray) -> np.ndarray:
    """Compute layer-resolved skyrmion helicity gamma(z) around the strongest tube core."""
    lx, ly, lz, _ = s_slab.shape
    sz_mean = s_slab[:, :, :, 2].mean(axis=2)
    cx, cy = np.unravel_index(int(np.argmin(sz_mean)), (lx, ly))
    helicities = []
    for iz in range(lz):
        sin_acc, cos_acc = 0.0, 0.0
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                r = math.hypot(dx, dy)
                if 1.0 <= r <= 3.5:
                    sv = s_slab[(cx + dx) % lx, (cy + dy) % ly, iz]
                    s_xy = math.hypot(float(sv[0]), float(sv[1]))
                    if s_xy > 0.15:
                        phi_r = math.atan2(float(dy), float(dx))
                        phi_s = math.atan2(float(sv[1]), float(sv[0]))
                        dphi = phi_s - phi_r
                        sin_acc += s_xy * math.sin(dphi)
                        cos_acc += s_xy * math.cos(dphi)
        ang = math.degrees(math.atan2(sin_acc, cos_acc)) if (abs(sin_acc) + abs(cos_acc) > 1e-12) else -90.0
        helicities.append(ang)
    return np.array(helicities, dtype=np.float64)


def _run_annealed_mc_batch(
    prob: TensorSpinProblem,
    s0_batch: np.ndarray,
    *,
    n_sweeps: int = 240,
    seed: int = 42,
) -> tuple[np.ndarray, float, list[float]]:
    """Run fair multi-seed (equal-K) annealed Metropolis MC on `prob` over `n_sweeps` sweeps.

    Returns `(best_spins, best_energy_per_site, per_sweep_best_energy_curve_len_nsweeps_plus_1)`.
    """
    n = prob.n_sites
    k_runs = int(s0_batch.shape[0])
    j_scale = float(np.mean(np.linalg.norm(prob.J.reshape(-1, 9), axis=-1))) if len(prob.J) else 1.0
    temps = np.geomspace(max(1.5, 2.5 * j_scale), max(1e-3, 1e-3 * j_scale), n_sweeps)

    adj_nbrs: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n)]
    for idx_e in range(len(prob.u)):
        ui, vi = int(prob.u[idx_e]), int(prob.v[idx_e])
        mat = prob.J[idx_e]
        adj_nbrs[ui].append((vi, mat))
        adj_nbrs[vi].append((ui, mat.T))
    A_all = prob.on_site_anisotropy_matrices()
    has_aniso = np.any(A_all != 0.0, axis=(1, 2))
    B_all = prob.B

    s_states = _unit_f64(s0_batch).copy()
    e_curs = np.array([float(prob.energy(s_states[k]) / n) for k in range(k_runs)], dtype=np.float64)
    best_k0 = int(np.argmin(e_curs))
    best_e = float(e_curs[best_k0])
    best_s = s_states[best_k0].copy()
    curve = [best_e]

    rng_mc = np.random.default_rng(seed)
    for step_idx in range(n_sweeps):
        beta = 1.0 / float(temps[step_idx])
        sigma = max(0.08, min(1.0, 0.9 * (temps[step_idx] / temps[0]) ** 0.35))
        order = rng_mc.permutation(n)
        for k in range(k_runs):
            s_mc = s_states[k]
            e_cur = float(e_curs[k])
            props = rng_mc.normal(0.0, sigma, size=(n, 3))
            u_rand = rng_mc.random(n)
            for pos, i in enumerate(order):
                s_old = s_mc[i]
                s_new = s_old + props[pos]
                s_new /= max(float(np.linalg.norm(s_new)), 1e-12)
                ds = s_new - s_old
                h_ex = np.zeros(3, dtype=np.float64)
                for nb, mat in adj_nbrs[i]:
                    h_ex += mat @ s_mc[nb]
                dE = float(np.dot(ds, h_ex)) - float(np.dot(ds, B_all[i]))
                if has_aniso[i]:
                    dE -= float(s_new @ A_all[i] @ s_new - s_old @ A_all[i] @ s_old)
                if dE <= 0.0 or u_rand[pos] < math.exp(-min(50.0, beta * dE)):
                    s_mc[i] = s_new
                    e_cur += dE / n
            e_curs[k] = e_cur
            if e_cur < best_e:
                best_e = e_cur
                best_s = s_mc.copy()
        curve.append(float(best_e))
    return _unit_f64(best_s), float(prob.energy(_unit_f64(best_s)) / n), curve


def _extract_gpu_and_iso_fields(ev: dict[str, Any]) -> dict[str, Any]:
    """Extract neutral GPU R-LBFGS, iso-wall-clock (restart & long-step), and graph timing fields."""
    keys = (
        "graph_build_s",
        "flow4spin_rlbfgs_best_mev",
        "flow4spin_rlbfgs_median_mev",
        "flow4spin_rlbfgs_polish_s",
        "flow4spin_rlbfgs_s",
        "gpu_rlbfgs_best_mev",
        "gpu_rlbfgs_median_mev",
        "gpu_rlbfgs_s",
        "iso_time_rbb_best_mev",
        "iso_time_rbb_median_mev",
        "iso_time_rbb_K",
        "iso_time_rbb_s",
        "iso_time_rbb_long_best_mev",
        "iso_time_rbb_long_median_mev",
        "iso_time_rbb_long_steps",
        "iso_time_rbb_long_s",
        "iso_time_gpu_rlbfgs_best_mev",
        "iso_time_gpu_rlbfgs_median_mev",
        "iso_time_gpu_rlbfgs_K",
        "iso_time_gpu_rlbfgs_s",
    )
    return {k: ev[k] for k in keys if k in ev}


def _eval_fair_equal_k(
    prob: TensorSpinProblem,
    proposal: SpinFlowProposal,
    *,
    num_samples: int = 8,
    rbb_steps: int = 200,
    seed: int = 42,
    run_lbfgs: bool = True,
    run_pt: bool = False,
    run_gpu_rlbfgs: bool = True,
    run_iso_time: bool = True,
) -> dict[str, Any]:
    """Run Flow4Spin, equal-K GPU RBB & GPU R-LBFGS, plus neutral iso-wall-clock baselines."""
    rng = np.random.default_rng(seed)
    shared_s0 = rng.normal(size=(num_samples, prob.n_sites, 3)).astype(np.float64)
    shared_s0 /= np.maximum(np.linalg.norm(shared_s0, axis=-1, keepdims=True), 1e-12)

    dev = proposal.device
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    use_topk = bool(getattr(proposal.model, "use_weighted_topk", True))
    topk_k = int(getattr(proposal.model, "topk_edges", 24))
    chunk_k = max(1, int(getattr(proposal, "batch_size", num_samples)))
    step_k = max(1, min(chunk_k, num_samples))

    # Build TorchSpinGraph ONCE before solver timing so all GPU solvers share identical timing boundaries
    _sync_device(dev)
    t_g0 = time.perf_counter()
    graph = problem_to_torch_graph(prob, use_weighted_topk=use_topk, topk_edges=topk_k, device=dev)
    _sync_device(dev)
    t_graph_s = time.perf_counter() - t_g0

    # 1. Flow4Spin: measure pure flow and polish cleanly & separately so t_flow + t_pol == t_total!
    _sync_device(dev)
    t0 = time.perf_counter()
    sde_seeds = [int(seed) * 100003 + k * 997 + 17 for k in range(num_samples)]
    pure_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for st_k in range(0, num_samples, chunk_k):
            en_k = min(st_k + chunk_k, num_samples)
            s0_c = torch.from_numpy(shared_s0[st_k:en_k].astype(np.float32)).to(dev)
            pure_chunks.append(
                integrate_spin_flow(
                    proposal.model,
                    graph,
                    s0_c,
                    num_steps=proposal.num_steps,
                    sampler_mode=proposal.sampler_mode,
                    sde_noise_scale=proposal.sde_noise_scale,
                    guidance_scale=proposal.guidance_scale,
                    sde_seeds=sde_seeds[st_k:en_k],
                )
            )
    _sync_device(dev)
    t_flow = time.perf_counter() - t0

    t_pol0 = time.perf_counter()
    pol_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for pc in pure_chunks:
            sp_c, _ = polish_riemannian_torch(graph, pc, max_steps=rbb_steps)
            pol_chunks.append(sp_c)
    _sync_device(dev)
    t_pol = time.perf_counter() - t_pol0
    t_f4s = t_flow + t_pol

    vram_mib = (
        float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
        if (dev.type == "cuda" and torch.cuda.is_available())
        else 0.0
    )

    s_pure_t = torch.cat(pure_chunks, dim=0)
    s_pol_t = torch.cat(pol_chunks, dim=0)
    f4s_pure_64 = _unit_f64(s_pure_t.cpu().numpy())
    f4s_pure_es = [float(prob.energy(f4s_pure_64[k]) / prob.n_sites) for k in range(num_samples)]
    f4s_spins_64 = _unit_f64(s_pol_t.cpu().numpy())
    f4s_es = [float(prob.energy(f4s_spins_64[k]) / prob.n_sites) for k in range(num_samples)]
    f4s_best_idx = int(np.argmin(f4s_es))
    f4s_best_s = f4s_spins_64[f4s_best_idx]
    f4s_pure_best_idx = int(np.argmin(f4s_pure_es))

    # 2. Equal-K GPU/Torch RBB (identical graph, identical backend, identical rbb_steps, identical shared_s0!)
    _sync_device(dev)
    t1 = time.perf_counter()
    rbb_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for st_k in range(0, num_samples, chunk_k):
            en_k = min(st_k + chunk_k, num_samples)
            r_c, _ = polish_riemannian_torch(
                graph, torch.from_numpy(shared_s0[st_k:en_k].astype(np.float32)).to(dev), max_steps=rbb_steps
            )
            rbb_chunks.append(r_c)
    _sync_device(dev)
    t_rbb = time.perf_counter() - t1
    rbb_s_t = torch.cat(rbb_chunks, dim=0)

    rbb_s_np = _unit_f64(rbb_s_t.cpu().numpy())
    rbb_es = [float(prob.energy(rbb_s_np[k]) / prob.n_sites) for k in range(num_samples)]
    rbb_best_idx = int(np.argmin(rbb_es))
    rbb_med_idx = int(np.argsort(rbb_es)[num_samples // 2])

    rx, ry, rz = prob.repeat
    q_f4s = berg_luscher_topological_charge(f4s_best_s, rx, ry, prob.basis_size) if rz == 1 else 0.0
    q_f4s_pure = berg_luscher_topological_charge(f4s_pure_64[f4s_pure_best_idx], rx, ry, prob.basis_size) if rz == 1 else 0.0
    q_rbb = berg_luscher_topological_charge(rbb_s_np[rbb_best_idx], rx, ry, prob.basis_size) if rz == 1 else 0.0
    q_rbb_med = berg_luscher_topological_charge(rbb_s_np[rbb_med_idx], rx, ry, prob.basis_size) if rz == 1 else 0.0

    out: dict[str, Any] = {
        "num_samples_K": num_samples,
        "rbb_steps": rbb_steps,
        "graph_build_s": float(t_graph_s),
        "flow4spin_best_mev": float(min(f4s_es)),
        "flow4spin_median_mev": float(np.median(f4s_es)),
        "flow4spin_pure_best_mev": float(min(f4s_pure_es)),
        "flow4spin_pure_median_mev": float(np.median(f4s_pure_es)),
        "flow_s": float(t_flow),
        "polish_s": float(t_pol),
        "flow4spin_s": float(t_f4s),
        "flow4spin_vram_mib": round(vram_mib, 2),
        "flow4spin_Q": float(q_f4s),
        "flow4spin_pure_Q": float(q_f4s_pure),
        "rbb_best_mev": float(min(rbb_es)),
        "rbb_median_mev": float(np.median(rbb_es)),
        "rbb_s": float(t_rbb),
        "rbb_Q": float(q_rbb),
        "rbb_median_Q": float(q_rbb_med),
        "best_spins": f4s_best_s,
        "best_idx": f4s_best_idx,
        "shared_s0": shared_s0,
        "pure_best_spins": f4s_pure_64[f4s_pure_best_idx],
        "rbb_best_spins": rbb_s_np[rbb_best_idx],
        "rbb_median_spins": rbb_s_np[rbb_med_idx],
    }

    # 3. Batched GPU/Torch double-precision Riemannian L-BFGS (equal-K on identical seeds)
    glb_es: list[float] = []
    t_glb = 0.0
    if run_gpu_rlbfgs and prob.n_sites <= 4096:
        rlbfgs_steps = min(120, rbb_steps)
        _sync_device(dev)
        t_flb0 = time.perf_counter()
        flb_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for pc in pure_chunks:
                sp_lb, _ = polish_rlbfgs_torch(graph, pc, max_steps=rlbfgs_steps, precision="auto")
                flb_chunks.append(sp_lb)
        _sync_device(dev)
        t_flb_pol = time.perf_counter() - t_flb0
        flb_s_np = _unit_f64(torch.cat(flb_chunks, dim=0).cpu().numpy())
        flb_es = [float(prob.energy(flb_s_np[k]) / prob.n_sites) for k in range(num_samples)]
        flb_best_idx = int(np.argmin(flb_es))

        _sync_device(dev)
        t_glb0 = time.perf_counter()
        glb_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for st_k in range(0, num_samples, chunk_k):
                en_k = min(st_k + chunk_k, num_samples)
                sp_glb, _ = polish_rlbfgs_torch(
                    graph,
                    torch.from_numpy(shared_s0[st_k:en_k].astype(np.float64)).to(dev),
                    max_steps=rlbfgs_steps,
                    precision="auto",
                )
                glb_chunks.append(sp_glb)
        _sync_device(dev)
        t_glb = time.perf_counter() - t_glb0
        glb_s_np = _unit_f64(torch.cat(glb_chunks, dim=0).cpu().numpy())
        glb_es = [float(prob.energy(glb_s_np[k]) / prob.n_sites) for k in range(num_samples)]

        out["flow4spin_rlbfgs_best_mev"] = float(min(flb_es))
        out["flow4spin_rlbfgs_median_mev"] = float(np.median(flb_es))
        out["flow4spin_rlbfgs_polish_s"] = float(t_flb_pol)
        out["flow4spin_rlbfgs_s"] = float(t_flow + t_flb_pol)
        out["gpu_rlbfgs_best_mev"] = float(min(glb_es))
        out["gpu_rlbfgs_median_mev"] = float(np.median(glb_es))
        out["gpu_rlbfgs_s"] = float(t_glb)
        out["flow4spin_rlbfgs_best_spins"] = flb_s_np[flb_best_idx]

    # 4. Neutral Iso-Wall-Clock random-init GPU baselines (ALL N, including N > 4096 for RBB!)
    if run_iso_time:
        rng_iso = np.random.default_rng(seed + 99991)
        # 4a. Iso-time extra-restart random-init GPU RBB under Flow4Spin's total wall-clock budget `t_f4s`
        iso_rbb_es = list(rbb_es)
        iso_rbb_s = float(t_rbb)
        iso_rbb_k = int(num_samples)
        while iso_rbb_s < t_f4s and iso_rbb_k < num_samples * 24:
            extra_s0 = rng_iso.normal(size=(step_k, prob.n_sites, 3)).astype(np.float64)
            extra_s0 /= np.maximum(np.linalg.norm(extra_s0, axis=-1, keepdims=True), 1e-12)
            _sync_device(dev)
            te0 = time.perf_counter()
            with torch.no_grad():
                r_ex, _ = polish_riemannian_torch(
                    graph, torch.from_numpy(extra_s0.astype(np.float32)).to(dev), max_steps=rbb_steps
                )
            _sync_device(dev)
            iso_rbb_s += time.perf_counter() - te0
            r_ex_np = _unit_f64(r_ex.cpu().numpy())
            for kk in range(len(r_ex_np)):
                iso_rbb_es.append(float(prob.energy(r_ex_np[kk]) / prob.n_sites))
            iso_rbb_k += len(r_ex_np)
        out["iso_time_rbb_best_mev"] = float(min(iso_rbb_es))
        out["iso_time_rbb_median_mev"] = float(np.median(iso_rbb_es))
        out["iso_time_rbb_K"] = int(iso_rbb_k)
        out["iso_time_rbb_s"] = float(iso_rbb_s)

        # 4b. Iso-time longer-step equal-K GPU RBB continuing from rbb_s_t on identical shared_s0 seeds
        long_chunks = [c.clone() for c in rbb_chunks]
        iso_long_s = float(t_rbb)
        iso_long_steps = int(rbb_steps)
        step_inc = max(40, rbb_steps // 2)
        while iso_long_s < t_f4s and iso_long_steps < rbb_steps * 24:
            _sync_device(dev)
            tl0 = time.perf_counter()
            next_chunks: list[torch.Tensor] = []
            with torch.no_grad():
                for lc in long_chunks:
                    lc_next, _ = polish_riemannian_torch(graph, lc, max_steps=step_inc)
                    next_chunks.append(lc_next)
            _sync_device(dev)
            iso_long_s += time.perf_counter() - tl0
            long_chunks = next_chunks
            iso_long_steps += step_inc
        long_np = _unit_f64(torch.cat(long_chunks, dim=0).cpu().numpy())
        long_es = [float(prob.energy(long_np[k]) / prob.n_sites) for k in range(num_samples)]
        out["iso_time_rbb_long_best_mev"] = float(min(long_es))
        out["iso_time_rbb_long_median_mev"] = float(np.median(long_es))
        out["iso_time_rbb_long_steps"] = int(iso_long_steps)
        out["iso_time_rbb_long_s"] = float(iso_long_s)

        # 4c. Iso-time random-init GPU R-LBFGS under Flow4Spin+R-LBFGS's total wall-clock budget
        if run_gpu_rlbfgs and prob.n_sites <= 4096 and "flow4spin_rlbfgs_s" in out:
            budget_lb = float(out["flow4spin_rlbfgs_s"])
            rlbfgs_steps = min(120, rbb_steps)
            iso_lb_es = list(glb_es)
            iso_lb_s = float(t_glb)
            iso_lb_k = int(num_samples)
            while iso_lb_s < budget_lb and iso_lb_k < num_samples * 24:
                extra_s0 = rng_iso.normal(size=(step_k, prob.n_sites, 3)).astype(np.float64)
                extra_s0 /= np.maximum(np.linalg.norm(extra_s0, axis=-1, keepdims=True), 1e-12)
                _sync_device(dev)
                te0 = time.perf_counter()
                with torch.no_grad():
                    lb_ex, _ = polish_rlbfgs_torch(
                        graph, torch.from_numpy(extra_s0).to(dev), max_steps=rlbfgs_steps, precision="auto"
                    )
                _sync_device(dev)
                iso_lb_s += time.perf_counter() - te0
                lb_ex_np = _unit_f64(lb_ex.cpu().numpy())
                for kk in range(len(lb_ex_np)):
                    iso_lb_es.append(float(prob.energy(lb_ex_np[kk]) / prob.n_sites))
                iso_lb_k += len(lb_ex_np)
            out["iso_time_gpu_rlbfgs_best_mev"] = float(min(iso_lb_es))
            out["iso_time_gpu_rlbfgs_median_mev"] = float(np.median(iso_lb_es))
            out["iso_time_gpu_rlbfgs_K"] = int(iso_lb_k)
            out["iso_time_gpu_rlbfgs_s"] = float(iso_lb_s)

    if run_lbfgs:
        res_lb = solve_riemannian_lbfgs(prob, num_samples=num_samples, max_steps=120, seed=seed, init_spins=shared_s0)
        out["rlbfgs_best_mev"] = res_lb.best_energy_per_site_mev
        out["rlbfgs_median_mev"] = res_lb.median_energy_per_site_mev
        out["rlbfgs_s"] = res_lb.solve_s
        out["rlbfgs_Q"] = res_lb.topological_charge_Q

    if run_pt:
        res_pt = solve_pt_overrelaxation(
            prob,
            num_replicas=num_samples,
            n_sweeps=25,
            overrelax_per_sweep=2,
            final_lbfgs_steps=40,
            seed=seed,
            num_runs=3,
        )
        out["pt_or_best_mev"] = res_pt.best_energy_per_site_mev
        out["pt_or_median_mev"] = res_pt.median_energy_per_site_mev
        out["pt_or_s"] = res_pt.solve_s
        out["pt_or_Q"] = res_pt.topological_charge_Q

    return out


def _fourier_anisotropy_metrics(mask_2d: np.ndarray) -> dict[str, float]:
    """Exact translation-invariant shape anisotropy via 2D periodic power spectrum |F(q)|^2.

    For percolating / torus-wrapping stripe domains (e.g., in-plane chiral soliton lattice),
    the real-space major elongation axis is perpendicular to the dominant wavevector q*
    (smallest inertia eigenvalue of the k-space covariance corresponds to elongation along real space).
    """
    lx, ly = mask_2d.shape
    f_arr = mask_2d.astype(np.float64) - float(np.mean(mask_2d))
    pwr = np.abs(np.fft.fft2(f_arr)) ** 2
    pwr[0, 0] = 0.0
    tot = float(np.sum(pwr))
    if tot < 1e-12:
        return {"aspect_ratio": 1.0, "eccentricity": 0.0, "major_angle_deg": 0.0}
    qx = np.fft.fftfreq(lx)[:, None] * (2.0 * np.pi)
    qy = np.fft.fftfreq(ly)[None, :] * (2.0 * np.pi)
    # Weight by power spectrum in k-space (strictly shift-invariant!)
    w = pwr / tot
    cxx = float(np.sum(w * qx * qx))
    cyy = float(np.sum(w * qy * qy))
    cxy = float(np.sum(w * qx * qy))
    k_cov = np.array([[cxx, cxy], [cxy, cyy]], dtype=np.float64)
    evals, evecs = np.linalg.eigh(k_cov)
    # Real-space elongation axis is perpendicular to dominant q_max -> eigenvector of smallest k-variance!
    l_min = max(float(evals[0]), 1e-9)
    l_max = max(float(evals[1]), l_min)
    ar = float(np.sqrt(l_max / l_min))
    ecc = float(np.sqrt(max(0.0, 1.0 - l_min / l_max)))
    v_real_maj = evecs[:, 0]
    ang = float(np.degrees(np.arctan2(v_real_maj[1], v_real_maj[0])))
    if ang <= -90.0:
        ang += 180.0
    elif ang > 90.0:
        ang -= 180.0
    return {"aspect_ratio": ar, "eccentricity": ecc, "major_angle_deg": ang}


def _skyrmion_shape_metrics(S_grid: np.ndarray) -> dict[str, float]:
    """Translation-invariant shape metrics (isolated cores via unwrapped PCA; percolating domains via 2D FFT)."""
    lx, ly = S_grid.shape[0], S_grid.shape[1]
    core_mask = S_grid[:, :, 2] < 0.0
    visited = np.zeros_like(core_mask, dtype=bool)
    unwrapped_coords: dict[tuple[int, int], tuple[int, int]] = {}
    ars: list[float] = []
    eccs: list[float] = []
    angles: list[float] = []
    has_percolating = False

    for x0 in range(lx):
        for y0 in range(ly):
            if not core_mask[x0, y0] or visited[x0, y0]:
                continue
            stack = [(x0, y0, 0, 0)]
            visited[x0, y0] = True
            unwrapped_coords[(x0, y0)] = (0, 0)
            pts = []
            wraps_torus = False
            while stack:
                x, y, ux, uy = stack.pop()
                pts.append((ux, uy))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = (x + dx) % lx, (y + dy) % ly
                    if core_mask[nx, ny]:
                        if not visited[nx, ny]:
                            visited[nx, ny] = True
                            unwrapped_coords[(nx, ny)] = (ux + dx, uy + dy)
                            stack.append((nx, ny, ux + dx, uy + dy))
                        elif unwrapped_coords.get((nx, ny)) != (ux + dx, uy + dy):
                            wraps_torus = True
            if wraps_torus or len(pts) > int(0.40 * lx * ly):
                has_percolating = True
                continue
            if len(pts) >= 4:
                p_arr = np.asarray(pts, dtype=np.float64)
                p_arr -= p_arr.mean(axis=0, keepdims=True)
                cov = (p_arr.T @ p_arr) / len(pts)
                evals, evecs = np.linalg.eigh(cov)
                l_min = max(float(evals[0]), 1e-9)
                l_max = max(float(evals[1]), l_min)
                ar = float(np.sqrt(l_max / l_min))
                ecc = float(np.sqrt(max(0.0, 1.0 - l_min / l_max)))
                v_maj = evecs[:, 1]
                ang = float(np.degrees(np.arctan2(v_maj[1], v_maj[0])))
                if ang <= -90.0:
                    ang += 180.0
                elif ang > 90.0:
                    ang -= 180.0
                ars.append(ar)
                eccs.append(ecc)
                angles.append(ang)

    if has_percolating or not ars:
        if has_percolating:
            return _fourier_anisotropy_metrics(core_mask)
        return {"aspect_ratio": 1.0, "eccentricity": 0.0, "major_angle_deg": 0.0}
    return {
        "aspect_ratio": float(np.median(ars)),
        "eccentricity": float(np.median(eccs)),
        "major_angle_deg": float(np.median(angles)),
    }


def _compute_staggered_neel_vec(s_best: np.ndarray, nc: int, basis_size: int, pid: str) -> np.ndarray:
    """Compute staggered Neel order vector matching the true crystallographic sublattice parity.

    - Bilayer A-type AFM CrSBr (`basis_size == 4` in `CrSBr_exchange.out`, c=17.011 A):
      Layer 1 FM = (Cr1 idx 0, Cr4 idx 3) at z=7.46/9.55 A (`sum J_iso = +17.64 meV`);
      Layer 2 FM = (Cr2 idx 1, Cr3 idx 2) at z=1.04/15.97 A (`sum J_iso = +17.64 meV`);
      Inter-layer AFM = -0.0362 meV -> true parity `[+1, -1, -1, +1]`.
    - G-type AFM BiFeO3 (`basis_size == 2`): `[+1, -1]`.
    """
    sub_means = s_best.reshape(nc, basis_size, 3).mean(axis=0)
    if pid.startswith("CrSBr") and basis_size == 4:
        signs = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
    else:
        signs = np.array([1.0 if (a % 2 == 0) else -1.0 for a in range(basis_size)], dtype=np.float64)
    return np.mean(signs[:, None] * sub_means, axis=0)


def _check_skyrmion_cores(S_grid: np.ndarray) -> tuple[int, list[int], float]:
    lx, ly = S_grid.shape[0], S_grid.shape[1]
    core_mask = S_grid[:, :, 2] < 0.0
    visited = np.zeros_like(core_mask, dtype=bool)
    areas: list[int] = []
    ars: list[float] = []
    for x0 in range(lx):
        for y0 in range(ly):
            if not core_mask[x0, y0] or visited[x0, y0]:
                continue
            stack = [(x0, y0, 0, 0)]
            visited[x0, y0] = True
            pts = []
            while stack:
                x, y, ux, uy = stack.pop()
                pts.append((ux, uy))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = (x + dx) % lx, (y + dy) % ly
                    if core_mask[nx, ny] and not visited[nx, ny]:
                        visited[nx, ny] = True
                        stack.append((nx, ny, ux + dx, uy + dy))
            areas.append(len(pts))
            if len(pts) >= 4:
                p_arr = np.asarray(pts, dtype=np.float64)
                p_arr -= p_arr.mean(axis=0, keepdims=True)
                cov = (p_arr.T @ p_arr) / len(pts)
                ev = np.sort(np.linalg.eigvalsh(cov))
                ars.append(float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))))
    return len(areas), sorted(areas), (max(ars) if ars else 0.0)


def _record_step_trajectory(
    prob: TensorSpinProblem,
    proposal: SpinFlowProposal,
    *,
    label: str,
    seed: int = 42,
    n_steps_baseline: int = 240,
    n_polish: int = 80,
) -> dict[str, Any]:
    """Compute matched equal-K=4 per-iteration trajectories with CONTINUOUS Barzilai-Borwein history!

    Implementation details:
      - Flow4Spin polish (80 steps) and RBB (240 steps) both use uninterrupted `return_history=True`
        inside `polish_riemannian_torch` (ZERO 1-step BB curvature resets!).
      - SA-MC runs over the EXACT SAME K=4 initial seeds `s0` (equal K across all 3 solvers!).
    """
    dev = proposal.device
    sdp = solve_tensor_periodic_sdp(prob)
    cert = certify_tensor_dual(prob, sdp.dual_lam, sdp.dual_mu)
    use_topk = bool(getattr(proposal.model, "use_weighted_topk", True))
    topk_k = int(getattr(proposal.model, "topk_edges", 24))
    g = problem_to_torch_graph(prob, use_weighted_topk=use_topk, topk_edges=topk_k, device=dev)

    rng = np.random.default_rng(seed)
    s0 = rng.normal(size=(4, prob.n_sites, 3)).astype(np.float32)
    s0 /= np.linalg.norm(s0, axis=-1, keepdims=True) + 1e-12
    s0_t = torch.from_numpy(s0).to(dev)

    # 1. Flow4Spin ODE (16 steps) + continuous uninterrupted BB polish (80 steps), K=4
    with torch.no_grad():
        s_flow, traj_flow = integrate_spin_flow(
            proposal.model,
            g,
            s0_t,
            num_steps=16,
            sampler_mode=proposal.sampler_mode,
            sde_noise_scale=proposal.sde_noise_scale,
            guidance_scale=proposal.guidance_scale,
            sde_seeds=[seed * 100003 + k * 997 + 17 for k in range(4)],
            return_trajectory=True,
        )
        e_ode = [
            float(torch_energy_per_site(g, traj_flow[i]).min().item())
            for i in range(len(traj_flow))
        ]
        t_ode = [float(i) / 16.0 for i in range(len(traj_flow))]

        _, _, e_polish = polish_riemannian_torch(g, s_flow, max_steps=n_polish, return_history=True)

        # 2. Continuous uninterrupted RBB (240 steps) from exact same s0_t (K=4!)
        _, _, e_rbb_curve = polish_riemannian_torch(g, s0_t, max_steps=n_steps_baseline, return_history=True)

    # 3. Equal-K=4 Annealed Metropolis MC (240 sweeps from exact same s0[0..3]!)
    _, _, e_mc_curve = _run_annealed_mc_batch(prob, s0.astype(np.float64), n_sweeps=n_steps_baseline, seed=seed + 777)

    return {
        "label": label,
        "num_samples_K": 4,
        "sdp_lb_mev": float(sdp.lower_bound_per_site_mev),
        "L_exact_mev": float(cert.exact_lower_per_site_mev),
        "exact_verified": bool(cert.verified),
        "flow4spin": {
            "t_ode": t_ode,
            "e_ode": e_ode,
            "e_polish": e_polish,
        },
        "riemannian_bb": e_rbb_curve,
        "annealed_mc": e_mc_curve,
    }


def _recompute_boundary_scaling(
    proposal: SpinFlowProposal,
    store: VerifiedDataStore,
    producer: Path,
    ckpt_path: Path,
    ckpt_sha: str,
    device_str: str,
) -> None:
    """Recompute boundary_scaling.json with strict per-iteration GPU VRAM release."""
    print("[VerifiedBenchmarks] Recomputing boundary_scaling.json (9 scale_2d + 8 ood_physics)...", flush=True)
    dev_s2 = proposal.device
    use_topk_s2 = bool(getattr(proposal.model, "use_weighted_topk", True))
    topk_k_s2 = int(getattr(proposal.model, "topk_edges", 24))

    def _flush_gpu() -> None:
        gc.collect()
        if dev_s2.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(dev_s2)
            torch.cuda.empty_cache()

    # One-shot CUDA kernel warmup on a tiny 8x8 grid so L=16 timing has zero cold-start JIT spike
    if dev_s2.type == "cuda" and torch.cuda.is_available():
        _p_wu = build_chiral_skyrmion_2d(8, 8, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel")
        _g_wu = problem_to_torch_graph(_p_wu, use_weighted_topk=use_topk_s2, topk_edges=topk_k_s2, device=dev_s2)
        _s_wu = torch.zeros((1, _p_wu.n_sites, 3), dtype=torch.float32, device=dev_s2)
        _s_wu[:, :, 2] = 1.0
        with torch.no_grad():
            _ = integrate_spin_flow(proposal.model, _g_wu, _s_wu, num_steps=2, sampler_mode=proposal.sampler_mode, sde_seeds=[1])
        del _p_wu, _g_wu, _s_wu
        _flush_gpu()

    scale_2d_rows: list[dict[str, Any]] = []
    for L_sz in (16, 32, 64, 128, 192, 256, 320, 384, 512):
        _flush_gpu()
        p_s2 = build_chiral_skyrmion_2d(L_sz, L_sz, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel")
        rng_s2 = np.random.default_rng(700 + L_sz)
        s0_np = rng_s2.normal(size=(1, p_s2.n_sites, 3)).astype(np.float32)
        s0_np /= np.linalg.norm(s0_np, axis=-1, keepdims=True) + 1e-12
        _sync_device(dev_s2)
        if dev_s2.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(dev_s2)
        t_tot0 = time.perf_counter()
        g_s2 = problem_to_torch_graph(p_s2, use_weighted_topk=use_topk_s2, topk_edges=topk_k_s2, device=dev_s2)
        s0_t = torch.from_numpy(s0_np).to(dev_s2)
        _sync_device(dev_s2)
        t_inf0 = time.perf_counter()
        with torch.no_grad():
            s_out_s2 = integrate_spin_flow(
                proposal.model,
                g_s2,
                s0_t,
                num_steps=proposal.num_steps,
                sampler_mode=proposal.sampler_mode,
                sde_noise_scale=proposal.sde_noise_scale,
                guidance_scale=proposal.guidance_scale,
                sde_seeds=[700000 + L_sz * 101 + 17],
            )
        _sync_device(dev_s2)
        t_inf = time.perf_counter() - t_inf0
        t_tot = time.perf_counter() - t_tot0
        vram_s2 = (
            float(torch.cuda.max_memory_allocated(dev_s2) / (1024.0 * 1024.0))
            if (dev_s2.type == "cuda" and torch.cuda.is_available())
            else 0.0
        )
        s_out_64 = _unit_f64(s_out_s2[0].cpu().numpy())
        e_pure_s2 = float(p_s2.energy(s_out_64) / p_s2.n_sites)
        q_s2 = float(berg_luscher_topological_charge(s_out_64, L_sz, L_sz, 1))
        scale_2d_rows.append(
            {
                "status": "OK",
                "L": L_sz,
                "n_sites": p_s2.n_sites,
                "n_edges": int(len(p_s2.u)),
                "batch_k": 1,
                "inference_s": float(t_inf),
                "total_s": float(t_tot),
                "peak_vram_mib": round(vram_s2, 2),
                "pure_ode_energy_mev": e_pure_s2,
                "Q": q_s2,
            }
        )
        print(
            f"  [Scale2D] L={L_sz:3d} N={p_s2.n_sites:7d} t_inf={t_inf:.3f}s vram={vram_s2:.1f}MiB E={e_pure_s2:.4f} Q={q_s2:.1f}",
            flush=True,
        )
        # Release large 512x512 GPU tensors immediately so peak VRAM NEVER leaks into subsequent sizes or OOD!
        del g_s2, s0_t, s_out_s2
        _flush_gpu()

    p_ep = build_chiral_skyrmion_2d(24, 24, J_fm=1.0, D=0.0, Kz=-0.5, Bz=0.0, dmi_type="neel")
    p_ep.B[:, 0] = 0.35
    ood_specs: list[tuple[str, str, TensorSpinProblem, int]] = [
        ("Skyrmion_Crystal_48x48", "Dense Skyrmion Phase 48x48 (Bz=0.45, true Q!=0)", build_chiral_skyrmion_2d(48, 48, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel"), 4),
        ("PdFeIr_64x64", "Pd/Fe/Ir(111) 64x64 (N=4,096, 36,864 edges)", build_pd_fe_ir111(64, 64, Bz=2.0), 2),
        ("EA_SpinGlass_24x24", "Edwards-Anderson +-J Spin Glass 24x24 (OOD non-periodic)", _build_ea_spinglass_2d(24, 24, seed=103), 4),
        ("EasyPlane_TransverseB_24x24", "Easy-Plane + Transverse Bx 24x24 (Kz=-0.5, Bx=0.35, OOD)", p_ep, 4),
        ("Chiral3D_16c", "3D Chiral Helimagnet 16x16x16 (N=4,096, 12,288 edges)", _build_chiral_3d(16, j_fm=1.0, d_val=0.65, kz=0.0, bz=0.25), 2),
        ("Chiral3D_24c", "3D Chiral Helimagnet 24x24x24 (N=13,824, 41,472 edges)", _build_chiral_3d(24, j_fm=1.0, d_val=0.65, kz=0.0, bz=0.25), 1),
        ("Dense_DFT_N1024_deg120", "Dense Long-Range Graph N=1,024 (deg=120, 61k edges)", _build_dense_random_dft(1024, 120, seed=201), 2),
        ("Dense_DFT_N2048_deg250", "Dense Long-Range Graph N=2,048 (deg=250, 256k edges)", _build_dense_random_dft(2048, 250, seed=202), 2),
    ]
    ood_rows: list[dict[str, Any]] = []
    for idx_o, (okey, olbl, prob_o, k_o) in enumerate(ood_specs):
        _flush_gpu()
        ev_o = _eval_fair_equal_k(prob_o, proposal, num_samples=k_o, rbb_steps=80, seed=800 + idx_o, run_lbfgs=False)
        ood_rows.append(
            {
                "key": okey,
                "label": olbl,
                "status": "OK",
                "n_sites": prob_o.n_sites,
                "n_edges": int(len(prob_o.u)),
                "batch_k": k_o,
                "inference_s": ev_o["flow_s"],
                "total_s": ev_o["flow_s"] + ev_o["polish_s"],
                "peak_vram_mib": ev_o["flow4spin_vram_mib"],
                "pure_ode_energy_mev": ev_o["flow4spin_pure_best_mev"],
                "Q": ev_o["flow4spin_Q"],
                "flow_polish_e_mev": ev_o["flow4spin_best_mev"],
                "flow_polish_s": ev_o["polish_s"],
                "riem_ref_e_mev": ev_o["rbb_best_mev"],
                "riem_ref_s": ev_o["rbb_s"],
                "delta_pure_vs_ref_mev": ev_o["flow4spin_pure_best_mev"] - ev_o["rbb_best_mev"],
                "delta_polish_vs_ref_mev": ev_o["flow4spin_best_mev"] - ev_o["rbb_best_mev"],
                **_extract_gpu_and_iso_fields(ev_o),
            }
        )
        print(
            f"  [OOD] {okey:28s} K={k_o} t_tot={ev_o['flow_s']+ev_o['polish_s']:.3f}s "
            f"vram={ev_o['flow4spin_vram_mib']:.2f}MiB dE_pol={ev_o['flow4spin_best_mev']-ev_o['rbb_best_mev']:+.4f}",
            flush=True,
        )
        del ev_o
        _flush_gpu()

    bs_doc = {
        "checkpoint_sha256": ckpt_sha,
        "device": device_str,
        "host": "cuda_single_gpu_node" if device_str.startswith("cuda") else "cpu_node",
        "scale_2d": scale_2d_rows,
        "ood_physics": ood_rows,
    }
    store.write_json("data/figure_data/boundary_scaling.json", bs_doc, producer=producer, checkpoint_path=ckpt_path)


def _run_v3_ablations(
    proposal: SpinFlowProposal,
    store: VerifiedDataStore,
    producer: Path,
    ckpt_path: Path,
    ckpt_sha: str,
    device_str: str,
    *,
    num_samples: int = 8,
    seed: int = 777,
) -> dict[str, Any]:
    """Run live Flow4Spin SO(3) ablations (sampler/guidance, k_max, polish optimizer/precision)."""
    tb_dir = REPO_ROOT / "data/tb2j_examples"
    dev = proposal.device
    use_topk = bool(getattr(proposal.model, "use_weighted_topk", True))
    topk_k = int(getattr(proposal.model, "topk_edges", 24))

    ablation_probs = [
        ("Chiral2D_28x32", build_commensurate_skyrmion_2d(28, 32, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel")),
        ("PdFeIr_24x24", build_pd_fe_ir111(24, 24, Bz=2.0)),
        ("FeP_4x4x4", load_tb2j_tensor(tb_dir / "FeP_exchange.out", repeat=(4, 4, 4), include_dmi=True, include_jani=True, complete_unmerged_anisotropy=True, problem_id="FeP_4x4x4")),
        ("CuO_4x4x4", load_tb2j_tensor(tb_dir / "CuO_exchange.out", repeat=(4, 4, 4), include_dmi=True, include_jani=True, complete_unmerged_anisotropy=True, problem_id="CuO_4x4x4")),
    ]

    # Exact certified lower bounds & normalized energy scales for scale-invariant aggregation
    ref_lbs: dict[str, float] = {}
    ref_scales: dict[str, float] = {}
    shared_seeds: dict[str, np.ndarray] = {}
    for idx_p, (pname, prob) in enumerate(ablation_probs):
        sdp = solve_tensor_periodic_sdp(prob)
        cert = certify_tensor_dual(prob, sdp.dual_lam, sdp.dual_mu)
        ref_lbs[pname] = float(cert.exact_lower_per_site_mev)
        g_ref = problem_to_torch_graph(prob, use_weighted_topk=use_topk, topk_edges=topk_k, device=dev)
        ref_scales[pname] = max(float(g_ref.energy_scale), 1e-30)
        rng = np.random.default_rng(seed + idx_p * 31)
        s0 = rng.normal(size=(num_samples, prob.n_sites, 3)).astype(np.float64)
        s0 /= np.maximum(np.linalg.norm(s0, axis=-1, keepdims=True), 1e-12)
        shared_seeds[pname] = s0

    # 1. Sampler & Guidance Ablation (pure learned ODE vs SDE vs explicit field guidance)
    sampler_specs = [
        ("ode_pure", "ODE (g=0)", "ode", 0.0, 0.0),
        ("sde_pure", "SDE (g=0)", "sde", 0.25, 0.0),
        ("ode_guided", "ODE (g=0.15)", "ode", 0.0, 0.15),
        ("sde_guided", "SDE (g=0.15)", "sde", 0.25, 0.15),
    ]
    sampler_rows: list[dict[str, Any]] = []
    for key_s, lbl_s, smode, snoise, gscale in sampler_specs:
        per_sys: dict[str, Any] = {}
        pure_norm_gaps, pol_norm_gaps, rlb_norm_gaps = [], [], []
        for idx_p, (pname, prob) in enumerate(ablation_probs):
            g = problem_to_torch_graph(prob, use_weighted_topk=use_topk, topk_edges=topk_k, device=dev)
            s0_t = torch.from_numpy(shared_seeds[pname].astype(np.float32)).to(dev)
            sde_seeds = [seed * 100003 + idx_p * 997 + k * 13 + 7 for k in range(num_samples)]
            with torch.no_grad():
                s_pure = integrate_spin_flow(
                    proposal.model, g, s0_t, num_steps=16,
                    sampler_mode=smode, sde_noise_scale=snoise, guidance_scale=gscale, sde_seeds=sde_seeds,
                )
                s_rbb, _ = polish_riemannian_torch(g, s_pure, max_steps=120, precision="auto")
                s_rlb, _ = polish_rlbfgs_torch(g, s_pure, max_steps=120, precision="auto")
            ep = [float(prob.energy(_unit_f64(s_pure[k].cpu().numpy())) / prob.n_sites) for k in range(num_samples)]
            er = [float(prob.energy(_unit_f64(s_rbb[k].cpu().numpy())) / prob.n_sites) for k in range(num_samples)]
            el = [float(prob.energy(_unit_f64(s_rlb[k].cpu().numpy())) / prob.n_sites) for k in range(num_samples)]
            lb, sc = ref_lbs[pname], ref_scales[pname]
            pure_norm_gaps.append(max(0.0, min(ep) - lb) / sc)
            pol_norm_gaps.append(max(0.0, min(er) - lb) / sc)
            rlb_norm_gaps.append(max(0.0, min(el) - lb) / sc)
            per_sys[pname] = {
                "pure_best_mev": float(min(ep)),
                "pure_median_mev": float(np.median(ep)),
                "rbb_best_mev": float(min(er)),
                "rlbfgs_best_mev": float(min(el)),
                "L_exact_mev": lb,
                "energy_scale": sc,
            }
        sampler_rows.append(
            {
                "key": key_s,
                "label": lbl_s,
                "sampler_mode": smode,
                "sde_noise_scale": snoise,
                "guidance_scale": gscale,
                "mean_norm_gap_pure": float(np.mean(pure_norm_gaps)),
                "mean_norm_gap_rbb": float(np.mean(pol_norm_gaps)),
                "mean_norm_gap_rlbfgs": float(np.mean(rlb_norm_gaps)),
                "per_system": per_sys,
            }
        )

    # 2. Dense-graph top-k truncation sweep (k_max in [8, 16, 24, 64]) on FeP_4x4x4 & CuO_4x4x4
    topk_rows: list[dict[str, Any]] = []
    for k_cap in (8, 16, 24, 64):
        per_k: dict[str, Any] = {}
        for pname, prob in ablation_probs[2:]:
            g = problem_to_torch_graph(prob, use_weighted_topk=True, topk_edges=k_cap, device=dev)
            s0_t = torch.from_numpy(shared_seeds[pname].astype(np.float32)).to(dev)
            _sync_device(dev)
            t0 = time.perf_counter()
            with torch.no_grad():
                s_pure = integrate_spin_flow(
                    proposal.model,
                    g,
                    s0_t,
                    num_steps=16,
                    sampler_mode=proposal.sampler_mode,
                    sde_noise_scale=proposal.sde_noise_scale,
                    guidance_scale=proposal.guidance_scale,
                )
            _sync_device(dev)
            t_f = time.perf_counter() - t0
            ep = [float(prob.energy(_unit_f64(s_pure[k].cpu().numpy())) / prob.n_sites) for k in range(num_samples)]
            per_k[pname] = {
                "pure_best_mev": float(min(ep)),
                "pure_median_mev": float(np.median(ep)),
                "flow_s": float(t_f),
                "directed_edges_kept": int(g.src.numel()),
            }
        topk_rows.append({"topk_edges": k_cap, "per_system": per_k})

    # 3. Polish precision & optimizer ablation (RBB-f32, RBB-f64, R-LBFGS-f32, R-LBFGS-f64)
    polish_rows: list[dict[str, Any]] = []
    for opt_name, fn_opt, prec in (
        ("RBB-f32", polish_riemannian_torch, "float32"),
        ("RBB-f64", polish_riemannian_torch, "float64"),
        ("R-LBFGS-f32", polish_rlbfgs_torch, "float32"),
        ("R-LBFGS-f64", polish_rlbfgs_torch, "float64"),
    ):
        per_o: dict[str, Any] = {}
        for pname, prob in ablation_probs:
            g = problem_to_torch_graph(prob, use_weighted_topk=use_topk, topk_edges=topk_k, device=dev)
            s0_t = torch.from_numpy(shared_seeds[pname].astype(np.float32)).to(dev)
            with torch.no_grad():
                s_pure = integrate_spin_flow(
                    proposal.model,
                    g,
                    s0_t,
                    num_steps=16,
                    sampler_mode=proposal.sampler_mode,
                    sde_noise_scale=proposal.sde_noise_scale,
                    guidance_scale=proposal.guidance_scale,
                )
                _sync_device(dev)
                t0 = time.perf_counter()
                s_pol, _ = fn_opt(g, s_pure, max_steps=120, precision=prec)
                _sync_device(dev)
                t_p = time.perf_counter() - t0
            eo = [float(prob.energy(_unit_f64(s_pol[k].cpu().numpy())) / prob.n_sites) for k in range(num_samples)]
            per_o[pname] = {
                "best_mev": float(min(eo)),
                "median_mev": float(np.median(eo)),
                "polish_s": float(t_p),
                "gap_mev": max(0.0, float(min(eo)) - ref_lbs[pname]),
            }
        polish_rows.append({"polish_variant": opt_name, "precision": prec, "per_system": per_o})

    # 4. Right-to-Left Bloch SDP spectral prior ablation (use_sdp_spectral_prior=False vs True)
    from flow4spin.neural.solver import Flow4SpinSolver

    prior_rows: list[dict[str, Any]] = []
    for use_prior in (False, True):
        solver_ab = Flow4SpinSolver(
            proposal,
            num_samples=num_samples,
            use_sdp_spectral_prior=use_prior,
            certify_right_leg=False,
        )
        per_pr: dict[str, Any] = {}
        for idx_p, (pname, prob) in enumerate(ablation_probs):
            _sync_device(dev)
            t_ab0 = time.perf_counter()
            res_ab = solver_ab.solve(prob, seed=seed + idx_p * 31)
            _sync_device(dev)
            t_ab_s = time.perf_counter() - t_ab0
            per_pr[pname] = {
                "best_mev": float(res_ab.energy_per_site_mev),
                "median_mev": float(res_ab.median_energy_per_site_mev) if res_ab.median_energy_per_site_mev is not None else None,
                "gap_mev": max(0.0, float(res_ab.energy_per_site_mev) - ref_lbs[pname]),
                "total_s": float(t_ab_s),
            }
        prior_rows.append({"use_sdp_spectral_prior": use_prior, "per_system": per_pr})

    ablation_doc = {
        "release": RELEASE_TAG,
        "checkpoint_sha256": ckpt_sha,
        "device": device_str,
        "num_samples_K": num_samples,
        "sampler_guidance_ablation": sampler_rows,
        "topk_edge_ablation": topk_rows,
        "polish_precision_ablation": polish_rows,
        "sdp_spectral_prior_ablation": prior_rows,
    }
    store.write_json("data/figure_data/v3_ablations.json", ablation_doc, producer=producer, checkpoint_path=ckpt_path)
    print("[VerifiedBenchmarks] Live SO(3) ablations written & locked to data/figure_data/v3_ablations.json", flush=True)
    return ablation_doc


def _random_so3_matrix(rng: np.random.Generator) -> np.ndarray:
    """Draw a Haar-uniform proper rotation matrix R in SO(3) (det(R) = +1)."""
    M = rng.normal(size=(3, 3))
    Q, R_tri = np.linalg.qr(M)
    signs = np.sign(np.diag(R_tri))
    signs[signs == 0.0] = 1.0
    Q = Q * signs[None, :]
    if np.linalg.det(Q) < 0.0:
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float64)


def _rotate_problem_so3(prob: TensorSpinProblem, R: np.ndarray) -> TensorSpinProblem:
    """Apply an exact global SO(3) rotation R to every tensor coupling, anisotropy, and field."""
    R64 = np.asarray(R, dtype=np.float64)
    J_rot = np.einsum("ab,ebc,cd->ead", R64, prob.J, R64.T).copy() if len(prob.J) else prob.J.copy()
    B_rot = (prob.B @ R64.T).copy()
    easy_rot = (prob.effective_easy_axis() @ R64.T).copy()
    K_rot = (
        np.einsum("ab,nbc,cd->nad", R64, prob.K_tensor, R64.T).copy()
        if prob.K_tensor is not None
        else None
    )
    pk_rot = (
        {k: (R64 @ v @ R64.T).copy() for k, v in prob.periodic_kernel.items()}
        if prob.periodic_kernel is not None
        else None
    )
    return TensorSpinProblem(
        problem_id=f"{prob.problem_id}_rotSO3",
        n_sites=prob.n_sites,
        repeat=prob.repeat,
        basis_size=prob.basis_size,
        u=prob.u.copy(),
        v=prob.v.copy(),
        J=J_rot,
        Kz=prob.Kz.copy(),
        B=B_rot,
        offset_mev=prob.offset_mev,
        periodic_kernel=pk_rot,
        metadata={**prob.metadata, "rotated_so3": True},
        easy_axis=easy_rot,
        K_tensor=K_rot,
    )


def _stats_summary(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _run_v3_training_ablations(
    store: VerifiedDataStore,
    producer: Path,
    primary_ckpt_path: Path,
    primary_ckpt_sha: str,
    device_str: str,
    ckpt_specs: list[tuple[str, Path, Path | None]],
    *,
    seed: int = 888,
) -> dict[str, Any]:
    """Evaluate multi-seed (42, 43, 44) and SO(3)-augmentation-off trainings on a matched benchmark suite."""
    tb_dir = REPO_ROOT / "data/tb2j_examples"
    dev = torch.device(device_str)

    bench_specs: list[tuple[str, TensorSpinProblem, int]] = [
        ("Chiral2D_28x32", build_commensurate_skyrmion_2d(28, 32, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel"), 8),
        ("PdFeIr_24x24", build_pd_fe_ir111(24, 24, Bz=2.0), 8),
        ("PdFeIr_36x36", build_pd_fe_ir111(36, 36, Bz=2.0), 4),
        ("Chiral2D_48x48", build_chiral_skyrmion_2d(48, 48, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel"), 4),
        ("Kagome_12x12", _build_kagome_afm_dmi(12, 12, j_afm=1.0, dm_z=0.15, kz=0.0, bz=0.0), 4),
        ("FeP_4x4x4", load_tb2j_tensor(tb_dir / "FeP_exchange.out", repeat=(4, 4, 4), include_dmi=True, include_jani=True, complete_unmerged_anisotropy=True, problem_id="FeP_4x4x4"), 8),
        ("CuO_4x4x4", load_tb2j_tensor(tb_dir / "CuO_exchange.out", repeat=(4, 4, 4), include_dmi=True, include_jani=True, complete_unmerged_anisotropy=True, problem_id="CuO_4x4x4"), 8),
        ("CrI3_16x16x1", load_tb2j_tensor(tb_dir / "CrI3_VASP_SOC_exchange.out", repeat=(16, 16, 1), include_dmi=True, include_jani=True, complete_unmerged_anisotropy=True, problem_id="CrI3_16x16x1"), 8),
    ]
    rot_names = {"Chiral2D_28x32", "PdFeIr_24x24", "FeP_4x4x4", "CuO_4x4x4"}

    # Precompute exact Bareiss lower bounds, shared uniform initial spins, and equal-K classical baselines
    sys_meta: dict[str, dict[str, Any]] = {}
    shared_seeds: dict[str, np.ndarray] = {}
    rot_mats: dict[str, np.ndarray] = {}
    rot_probs: dict[str, TensorSpinProblem] = {}
    baselines: dict[str, dict[str, Any]] = {}

    for idx_p, (pname, prob, k_samp) in enumerate(bench_specs):
        sdp = solve_tensor_periodic_sdp(prob)
        cert = certify_tensor_dual(prob, sdp.dual_lam, sdp.dual_mu)
        lb = float(cert.exact_lower_per_site_mev)
        off_ps = float(prob.offset_mev) / float(prob.n_sites)
        rng = np.random.default_rng(seed + idx_p * 53)
        s0 = rng.normal(size=(k_samp, prob.n_sites, 3)).astype(np.float64)
        s0 /= np.maximum(np.linalg.norm(s0, axis=-1, keepdims=True), 1e-12)
        shared_seeds[pname] = s0

        g_ref = problem_to_torch_graph(prob, use_weighted_topk=True, topk_edges=24, device=dev)
        s0_t = torch.from_numpy(s0.astype(np.float32)).to(dev)
        with torch.no_grad():
            s_rbb_b, _ = polish_riemannian_torch(g_ref, s0_t, max_steps=200, precision="auto")
            s_rlb_b, _ = polish_rlbfgs_torch(g_ref, s0_t, max_steps=120, precision="auto")
        e_rbb_b = [float(prob.energy(_unit_f64(s_rbb_b[k].cpu().numpy())) / prob.n_sites) for k in range(k_samp)]
        e_rlb_b = [float(prob.energy(_unit_f64(s_rlb_b[k].cpu().numpy())) / prob.n_sites) for k in range(k_samp)]
        baselines[pname] = {
            "rbb_best_mev": float(min(e_rbb_b)),
            "rbb_median_mev": float(np.median(e_rbb_b)),
            "rlbfgs_best_mev": float(min(e_rlb_b)),
            "rlbfgs_median_mev": float(np.median(e_rlb_b)),
        }
        sys_meta[pname] = {
            "n_sites": int(prob.n_sites),
            "K": int(k_samp),
            "L_exact_mev": lb,
            "offset_per_site_mev": off_ps,
            "energy_scale": max(float(g_ref.energy_scale), 1e-30),
        }
        if pname in rot_names:
            R = _random_so3_matrix(np.random.default_rng(seed * 7 + idx_p * 19 + 3))
            p_rot = _rotate_problem_so3(prob, R)
            e_orig = prob.energy(s0[0]) / prob.n_sites
            e_rot = p_rot.energy(s0[0] @ R.T) / prob.n_sites
            if abs(e_orig - e_rot) > 1e-10:
                raise RuntimeError(f"SO(3) Hamiltonian rotation identity failed on {pname}: |dE|={abs(e_orig - e_rot):.3e}")
            rot_mats[pname] = R
            rot_probs[pname] = p_rot

    model_rows: list[dict[str, Any]] = []
    for label, ckpt_p, explicit_log_p in ckpt_specs:
        ckpt_p = ckpt_p.resolve()
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Missing ablation checkpoint for {label}: {ckpt_p}")
        sha = _sha256_file(ckpt_p)
        tlog_p = explicit_log_p.resolve() if explicit_log_p is not None else ckpt_p.with_suffix(".train_log.json")
        if not tlog_p.exists():
            raise FileNotFoundError(f"Missing train_log.json for {label}: {tlog_p}")
        tlog = json.loads(tlog_p.read_text(encoding="utf-8"))
        hist = tlog.get("history", [])
        best_entry = min(
            hist,
            key=lambda h: float(h.get("val_excess_norm_ode", 1e9)) if np.isfinite(float(h.get("val_excess_norm_ode", 1e9))) else 1e9,
        ) if hist else {}
        stage_a_last = [h for h in hist if h.get("stage") == "A"][-1] if any(h.get("stage") == "A" for h in hist) else {}
        stage_b_last = [h for h in hist if h.get("stage") == "B"][-1] if any(h.get("stage") == "B" for h in hist) else {}

        prop = SpinFlowProposal.from_checkpoint(ckpt_p, device=device_str, gpu_polish_steps=200, verify_provenance=False)
        use_topk = bool(getattr(prop.model, "use_weighted_topk", True))
        topk_k = int(getattr(prop.model, "topk_edges", 24))

        per_sys: dict[str, Any] = {}
        rot_eval: dict[str, Any] = {}
        for pname, prob, k_samp in bench_specs:
            g = problem_to_torch_graph(prob, use_weighted_topk=use_topk, topk_edges=topk_k, device=dev)
            s0 = shared_seeds[pname]
            s0_t = torch.from_numpy(s0.astype(np.float32)).to(dev)
            with torch.no_grad():
                _sync_device(dev)
                t0 = time.perf_counter()
                s_pure = integrate_spin_flow(
                    prop.model, g, s0_t, num_steps=16,
                    sampler_mode="ode", sde_noise_scale=0.0, guidance_scale=0.0,
                )
                _sync_device(dev)
                t_flow = time.perf_counter() - t0
                s_rbb, _ = polish_riemannian_torch(g, s_pure, max_steps=200, precision="auto")
                s_rlb, _ = polish_rlbfgs_torch(g, s_pure, max_steps=120, precision="auto")
            ep = [float(prob.energy(_unit_f64(s_pure[k].cpu().numpy())) / prob.n_sites) for k in range(k_samp)]
            er = [float(prob.energy(_unit_f64(s_rbb[k].cpu().numpy())) / prob.n_sites) for k in range(k_samp)]
            el = [float(prob.energy(_unit_f64(s_rlb[k].cpu().numpy())) / prob.n_sites) for k in range(k_samp)]
            lb = sys_meta[pname]["L_exact_mev"]
            off_ps = sys_meta[pname]["offset_per_site_mev"]
            best_rlb = float(min(el))
            per_sys[pname] = {
                "pure_best_mev": float(min(ep)),
                "pure_median_mev": float(np.median(ep)),
                "rbb_best_mev": float(min(er)),
                "rbb_median_mev": float(np.median(er)),
                "rlbfgs_best_mev": best_rlb,
                "rlbfgs_median_mev": float(np.median(el)),
                "rlbfgs_gap_mev": max(0.0, best_rlb - lb),
                "rlbfgs_rel_gap_pct": _rel_gap_pct(best_rlb, lb, off_ps),
                "flow_s": float(t_flow),
            }

            if pname in rot_names:
                R = rot_mats[pname]
                p_rot = rot_probs[pname]
                g_rot = problem_to_torch_graph(p_rot, use_weighted_topk=use_topk, topk_edges=topk_k, device=dev)
                s0_rot_t = torch.from_numpy((s0 @ R.T).astype(np.float32)).to(dev)
                with torch.no_grad():
                    s_pure_rot = integrate_spin_flow(
                        prop.model, g_rot, s0_rot_t, num_steps=16,
                        sampler_mode="ode", sde_noise_scale=0.0, guidance_scale=0.0,
                    )
                    s_rlb_rot, _ = polish_rlbfgs_torch(g_rot, s_pure_rot, max_steps=120, precision="auto")
                s_pure_can_rot = s_pure.cpu().numpy().astype(np.float64) @ R.T
                s_pure_rot_np = s_pure_rot.cpu().numpy().astype(np.float64)
                max_spin_err = float(np.max(np.linalg.norm(s_pure_rot_np - s_pure_can_rot, axis=-1)))
                mean_spin_err = float(np.mean(np.linalg.norm(s_pure_rot_np - s_pure_can_rot, axis=-1)))
                ep_rot = [float(p_rot.energy(_unit_f64(s_pure_rot[k].cpu().numpy())) / p_rot.n_sites) for k in range(k_samp)]
                el_rot = [float(p_rot.energy(_unit_f64(s_rlb_rot[k].cpu().numpy())) / p_rot.n_sites) for k in range(k_samp)]
                rot_eval[pname] = {
                    "max_ode_spin_equiv_err": max_spin_err,
                    "mean_ode_spin_equiv_err": mean_spin_err,
                    "abs_delta_pure_best_mev": abs(float(min(ep_rot)) - float(min(ep))),
                    "abs_delta_rlbfgs_best_mev": abs(float(min(el_rot)) - best_rlb),
                    "rot_pure_best_mev": float(min(ep_rot)),
                    "rot_rlbfgs_best_mev": float(min(el_rot)),
                }

        row_doc = {
            "label": label,
            "model_id": str(tlog.get("model_id", label)),
            "checkpoint_sha256": sha,
            "dataset_sha256": str(tlog.get("dataset_sha256", "")),
            "seed": int(tlog.get("seed", -1)),
            "split_seed": int(tlog.get("split_seed", 42)),
            "so3_augment": bool(tlog.get("so3_augment", False)),
            "params": int(tlog.get("params", 0)),
            "elapsed_s": float(tlog.get("elapsed_s", 0.0)),
            "hardware": str(tlog.get("hardware", "")),
            "stage_a_final_val_excess_norm_ode": float(stage_a_last.get("val_excess_norm_ode", float("nan"))),
            "stage_a_final_val_excess_ode_mev": float(stage_a_last.get("val_excess_ode_mev", float("nan"))),
            "best_stage": str(best_entry.get("stage", "")),
            "best_epoch_in_stage": int(best_entry.get("ep", -1)),
            "best_val_excess_norm_ode": float(best_entry.get("val_excess_norm_ode", tlog.get("best_val_excess_norm", float("nan")))),
            "best_val_excess_ode_mev": float(best_entry.get("val_excess_ode_mev", float("nan"))),
            "best_val_excess_sde_mev": float(best_entry.get("val_excess_sde_mev", float("nan"))),
            "best_val_rfm_mse": float(best_entry.get("val_rfm_mse", float("nan"))),
            "stage_b_final_val_excess_ode_mev": float(stage_b_last.get("val_excess_ode_mev", float("nan"))),
            "best_val_family_norm_ode": best_entry.get("val_family_norm_ode", {}),
            "per_system": per_sys,
            "so3_rotation_stress": rot_eval,
        }
        model_rows.append(row_doc)
        print(
            f"  [TrainAblation] {label:16s} seed={row_doc['seed']} so3_aug={row_doc['so3_augment']} "
            f"val_ode={row_doc['best_val_excess_ode_mev']:.5f} meV norm={row_doc['best_val_excess_norm_ode']:.5f} "
            f"PdFe36_RLB={per_sys['PdFeIr_36x36']['rlbfgs_best_mev']:.4f} 28x32_RLB={per_sys['Chiral2D_28x32']['rlbfgs_best_mev']:.4f}",
            flush=True,
        )

    # Aggregate 3-seed SO(3)-augmented statistics (mean ± sample std, min, max)
    so3_rows = [r for r in model_rows if r["so3_augment"]]
    no_so3_rows = [r for r in model_rows if not r["so3_augment"]]

    agg_val = {
        "best_val_excess_norm_ode": _stats_summary([r["best_val_excess_norm_ode"] for r in so3_rows]),
        "best_val_excess_ode_mev": _stats_summary([r["best_val_excess_ode_mev"] for r in so3_rows]),
        "best_val_rfm_mse": _stats_summary([r["best_val_rfm_mse"] for r in so3_rows]),
        "stage_a_final_val_excess_ode_mev": _stats_summary([r["stage_a_final_val_excess_ode_mev"] for r in so3_rows]),
        "elapsed_s": _stats_summary([r["elapsed_s"] for r in so3_rows]),
    }
    agg_sys: dict[str, Any] = {}
    for pname, _, _ in bench_specs:
        entry: dict[str, Any] = {}
        for metric in ("pure_best_mev", "pure_median_mev", "rbb_best_mev", "rbb_median_mev", "rlbfgs_best_mev", "rlbfgs_median_mev", "rlbfgs_gap_mev", "rlbfgs_rel_gap_pct"):
            entry[metric] = _stats_summary([r["per_system"][pname][metric] for r in so3_rows])
        if no_so3_rows:
            ns = no_so3_rows[0]["per_system"][pname]
            s42 = next((r["per_system"][pname] for r in so3_rows if r["seed"] == 42), so3_rows[0]["per_system"][pname])
            entry["no_so3_delta_vs_seed42_pure_best_mev"] = float(ns["pure_best_mev"] - s42["pure_best_mev"])
            entry["no_so3_delta_vs_mean_pure_best_mev"] = float(ns["pure_best_mev"] - entry["pure_best_mev"]["mean"])
            entry["no_so3_delta_vs_seed42_rlbfgs_best_mev"] = float(ns["rlbfgs_best_mev"] - s42["rlbfgs_best_mev"])
            entry["no_so3_delta_vs_mean_rlbfgs_best_mev"] = float(ns["rlbfgs_best_mev"] - entry["rlbfgs_best_mev"]["mean"])
        agg_sys[pname] = entry

    doc = {
        "release": RELEASE_TAG,
        "primary_checkpoint_sha256": primary_ckpt_sha,
        "device": device_str,
        "eval_seed": seed,
        "system_meta": sys_meta,
        "equal_k_baselines": baselines,
        "models": model_rows,
        "multi_seed_so3_summary": {
            "n_seeds": len(so3_rows),
            "seeds": [r["seed"] for r in so3_rows],
            "validation": agg_val,
            "per_system": agg_sys,
        },
    }
    store.write_json(
        "data/figure_data/v3_training_ablations.json",
        doc,
        producer=producer,
        checkpoint_path=primary_ckpt_path,
        metadata={"kind": "v3_training_ablations", "n_models": len(model_rows)},
    )
    print("[VerifiedBenchmarks] Live multi-seed & SO(3)-aug training ablations written & locked to data/figure_data/v3_training_ablations.json", flush=True)
    return doc


def _run_pdfeir_size_scaling(
    proposal: SpinFlowProposal,
    store: VerifiedDataStore,
    producer: Path,
    ckpt_path: Path,
    ckpt_sha: str,
    device_str: str,
    *,
    seed: int = 909,
) -> dict[str, Any]:
    """Run continuous Pd/Fe/Ir(111) (Bz=2.0) size-scaling ladder L in {16, 24, 36, 48, 64, 96, 128}
    plus exact 16-step ODE flow-evolution snapshots on 36x36 and 64x64/128x128 texture contrasts."""
    dev = proposal.device
    use_topk = bool(getattr(proposal.model, "use_weighted_topk", True))
    topk_k = int(getattr(proposal.model, "topk_edges", 24))

    def _flush_gpu() -> None:
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

    # Warmup CUDA kernels before timing
    _pw = build_pd_fe_ir111(16, 16, Bz=2.0)
    _gw = problem_to_torch_graph(_pw, use_weighted_topk=use_topk, topk_edges=topk_k, device=dev)
    _sw = torch.randn((2, _pw.n_sites, 3), device=dev, dtype=torch.float32)
    _sw = _sw / torch.linalg.norm(_sw, dim=-1, keepdim=True).clamp_min(1e-12)
    with torch.no_grad():
        _ = integrate_spin_flow(proposal.model, _gw, _sw, num_steps=4, sampler_mode="ode", sde_noise_scale=0.0, guidance_scale=0.0)
        _ = polish_riemannian_torch(_gw, _sw, max_steps=10, precision="float64")
        _ = polish_rlbfgs_torch(_gw, _sw, max_steps=10, precision="float64")
    del _pw, _gw, _sw
    _flush_gpu()

    ladder = [
        (16, 8),
        (24, 8),
        (36, 4),
        (48, 4),
        (64, 2),
        (96, 1),
        (128, 1),
    ]
    rows: list[dict[str, Any]] = []
    npz_arrays: dict[str, np.ndarray] = {}

    for idx_l, (L, k_samp) in enumerate(ladder):
        prob = build_pd_fe_ir111(L, L, Bz=2.0)
        sdp = solve_tensor_periodic_sdp(prob)
        cert = certify_tensor_dual(prob, sdp.dual_lam, sdp.dual_mu)
        lb = float(cert.exact_lower_per_site_mev)

        rng = np.random.default_rng(seed + idx_l * 71)
        s0 = rng.normal(size=(k_samp, prob.n_sites, 3)).astype(np.float64)
        s0 /= np.maximum(np.linalg.norm(s0, axis=-1, keepdims=True), 1e-12)

        _flush_gpu()
        t_g0 = time.perf_counter()
        g = problem_to_torch_graph(prob, use_weighted_topk=use_topk, topk_edges=topk_k, device=dev)
        _sync_device(dev)
        t_graph = time.perf_counter() - t_g0

        s0_t = torch.from_numpy(s0.astype(np.float32)).to(dev)
        _flush_gpu()
        _sync_device(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            if L == 36:
                s_pure, traj_36 = integrate_spin_flow(
                    proposal.model, g, s0_t, num_steps=16,
                    sampler_mode="ode", sde_noise_scale=0.0, guidance_scale=0.0,
                    return_trajectory=True,
                )
            else:
                s_pure = integrate_spin_flow(
                    proposal.model, g, s0_t, num_steps=16,
                    sampler_mode="ode", sde_noise_scale=0.0, guidance_scale=0.0,
                )
        _sync_device(dev)
        t_flow = time.perf_counter() - t0
        vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if dev.type == "cuda" else 0.0

        # Flow4Spin + RBB (200 steps)
        _sync_device(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            s_f4s_rbb, _ = polish_riemannian_torch(g, s_pure, max_steps=200, precision="auto")
        _sync_device(dev)
        t_f4s_rbb_pol = time.perf_counter() - t0
        t_f4s_rbb_tot = t_flow + t_f4s_rbb_pol

        # Flow4Spin + GPU R-LBFGS (120 steps, float64 across all sizes!)
        _sync_device(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            s_f4s_rlb, _ = polish_rlbfgs_torch(g, s_pure, max_steps=120, precision="float64")
        _sync_device(dev)
        t_f4s_rlb_pol = time.perf_counter() - t0
        t_f4s_rlb_tot = t_flow + t_f4s_rlb_pol

        # Equal-K Random RBB (200 steps)
        _sync_device(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            s_base_rbb, _ = polish_riemannian_torch(g, s0_t, max_steps=200, precision="auto")
        _sync_device(dev)
        t_base_rbb = time.perf_counter() - t0

        # Iso-time longer-step Random RBB
        long_steps = max(300, int(math.ceil(200.0 * (t_f4s_rbb_tot / max(t_base_rbb, 1e-4)) / 50.0)) * 50)
        long_steps = min(long_steps, 1200)
        _sync_device(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            s_iso_rbb_long, _ = polish_riemannian_torch(g, s0_t, max_steps=long_steps, precision="auto")
        _sync_device(dev)
        t_iso_rbb_long = time.perf_counter() - t0

        # Equal-K Random GPU R-LBFGS (120 steps, float64)
        _sync_device(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            s_base_rlb, _ = polish_rlbfgs_torch(g, s0_t, max_steps=120, precision="float64")
        _sync_device(dev)
        t_base_rlb = time.perf_counter() - t0

        # Iso-time doubled-K Random GPU R-LBFGS (120 steps, float64; K_iso >= 2*K so wall-clock >= t_F4S+RLB)
        k_iso_rlb = max(2 * k_samp, int(math.ceil(k_samp * (t_f4s_rlb_tot / max(t_base_rlb, 1e-4)))))
        s0_extra = rng.normal(size=(k_iso_rlb - k_samp, prob.n_sites, 3)).astype(np.float64)
        s0_extra /= np.maximum(np.linalg.norm(s0_extra, axis=-1, keepdims=True), 1e-12)
        s0_iso_np = np.concatenate([s0, s0_extra], axis=0)
        s0_iso_t = torch.from_numpy(s0_iso_np.astype(np.float32)).to(dev)
        _sync_device(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            # Batch sequentially in chunks of k_samp to keep exact memory footprint and fair wall-clock scaling
            iso_chunks = []
            for start_i in range(0, k_iso_rlb, k_samp):
                ch, _ = polish_rlbfgs_torch(g, s0_iso_t[start_i:start_i + k_samp], max_steps=120, precision="float64")
                iso_chunks.append(ch)
            s_iso_rlb = torch.cat(iso_chunks, dim=0)
        _sync_device(dev)
        t_iso_rlb = time.perf_counter() - t0

        def _eval_batch(st: torch.Tensor) -> tuple[list[float], int, np.ndarray]:
            arr = st.detach().cpu().numpy().astype(np.float64)
            es = [float(prob.energy(_unit_f64(arr[k])) / prob.n_sites) for k in range(arr.shape[0])]
            bidx = int(np.argmin(es))
            return es, bidx, _unit_f64(arr[bidx])

        e_pure, idx_pure, s_pure_best = _eval_batch(s_pure)
        e_f4s_rbb, idx_f4s_rbb, s_f4s_rbb_best = _eval_batch(s_f4s_rbb)
        e_f4s_rlb, idx_f4s_rlb, s_f4s_rlb_best = _eval_batch(s_f4s_rlb)
        e_base_rbb, _, _ = _eval_batch(s_base_rbb)
        e_iso_rbb_long, _, _ = _eval_batch(s_iso_rbb_long)
        e_base_rlb, _, s_base_rlb_best = _eval_batch(s_base_rlb)
        e_iso_rlb, _, s_iso_rlb_best = _eval_batch(s_iso_rlb)

        q_f4s_rlb = float(berg_luscher_topological_charge(s_f4s_rlb_best, L, L, 1))
        q_iso_rlb = float(berg_luscher_topological_charge(s_iso_rlb_best, L, L, 1))

        row = {
            "L": L,
            "n_sites": int(prob.n_sites),
            "n_edges": int(len(prob.u)),
            "K": int(k_samp),
            "L_exact_mev": lb,
            "graph_build_s": float(t_graph),
            "peak_vram_mib": vram_mib,
            "flow_s": float(t_flow),
            "flow4spin_rbb_s": float(t_f4s_rbb_tot),
            "flow4spin_rlbfgs_s": float(t_f4s_rlb_tot),
            "base_rbb_s": float(t_base_rbb),
            "iso_rbb_long_steps": int(long_steps),
            "iso_rbb_long_s": float(t_iso_rbb_long),
            "base_rlbfgs_s": float(t_base_rlb),
            "iso_rlbfgs_K": int(k_iso_rlb),
            "iso_rlbfgs_s": float(t_iso_rlb),
            "pure_ode_best_mev": float(min(e_pure)),
            "pure_ode_median_mev": float(np.median(e_pure)),
            "f4s_rbb_best_mev": float(min(e_f4s_rbb)),
            "f4s_rbb_median_mev": float(np.median(e_f4s_rbb)),
            "f4s_rlbfgs_best_mev": float(min(e_f4s_rlb)),
            "f4s_rlbfgs_median_mev": float(np.median(e_f4s_rlb)),
            "base_rbb_best_mev": float(min(e_base_rbb)),
            "base_rbb_median_mev": float(np.median(e_base_rbb)),
            "iso_rbb_long_best_mev": float(min(e_iso_rbb_long)),
            "iso_rbb_long_median_mev": float(np.median(e_iso_rbb_long)),
            "base_rlbfgs_best_mev": float(min(e_base_rlb)),
            "base_rlbfgs_median_mev": float(np.median(e_base_rlb)),
            "iso_rlbfgs_best_mev": float(min(e_iso_rlb)),
            "iso_rlbfgs_median_mev": float(np.median(e_iso_rlb)),
            "delta_f4s_vs_base_rlb_mev": float(min(e_f4s_rlb) - min(e_base_rlb)),
            "delta_f4s_vs_iso_rlb_mev": float(min(e_f4s_rlb) - min(e_iso_rlb)),
            "delta_pure_vs_iso_rlb_mev": float(min(e_pure) - min(e_iso_rlb)),
            "q_f4s_rlbfgs": q_f4s_rlb,
            "q_iso_rlbfgs": q_iso_rlb,
        }
        rows.append(row)
        print(
            f"  [PdFeIr {L:3d}x{L:<3d}] N={prob.n_sites:5d} K={k_samp} | "
            f"Pure={row['pure_ode_best_mev']:.4f} F4S+RLB={row['f4s_rlbfgs_best_mev']:.4f} "
            f"BaseRLB={row['base_rlbfgs_best_mev']:.4f} IsoRLB(K={k_iso_rlb})={row['iso_rlbfgs_best_mev']:.4f} | "
            f"dE_iso={row['delta_f4s_vs_iso_rlb_mev']:+.4f} Q={q_f4s_rlb:+.1f}/{q_iso_rlb:+.1f}",
            flush=True,
        )

        if L == 36:
            # Record exact flow trajectory for the best Flow4Spin+RLB seed on 36x36
            step_e = []
            step_q = []
            for st_idx, st_tensor in enumerate(traj_36):
                s_k = _unit_f64(st_tensor[idx_f4s_rlb].detach().cpu().numpy().astype(np.float64))
                step_e.append(float(prob.energy(s_k) / prob.n_sites))
                step_q.append(float(berg_luscher_topological_charge(s_k, L, L, 1)))
                if st_idx in (0, 4, 8, 12, 16):
                    tag = {0: "t000", 4: "t025", 8: "t050", 12: "t075", 16: "t100"}[st_idx]
                    npz_arrays[f"L36_{tag}"] = s_k.reshape(L, L, 3).astype(np.float32)
            npz_arrays["L36_rbb"] = _unit_f64(s_f4s_rbb[idx_f4s_rlb].detach().cpu().numpy().astype(np.float64)).reshape(L, L, 3).astype(np.float32)
            npz_arrays["L36_rlb"] = s_f4s_rlb_best.reshape(L, L, 3).astype(np.float32)
            npz_arrays["L36_base_rlb"] = s_base_rlb_best.reshape(L, L, 3).astype(np.float32)
            npz_arrays["L36_iso_rlb"] = s_iso_rlb_best.reshape(L, L, 3).astype(np.float32)
            npz_arrays["L36_ode_step_e"] = np.asarray(step_e, dtype=np.float64)
            npz_arrays["L36_ode_step_q"] = np.asarray(step_q, dtype=np.float64)
            row["l36_ode_step_e"] = step_e
            row["l36_ode_step_q"] = step_q
        elif L in (64, 128):
            npz_arrays[f"L{L}_pure"] = s_pure_best.reshape(L, L, 3).astype(np.float32)
            npz_arrays[f"L{L}_rlb"] = s_f4s_rlb_best.reshape(L, L, 3).astype(np.float32)
            npz_arrays[f"L{L}_base_rlb"] = s_base_rlb_best.reshape(L, L, 3).astype(np.float32)
            npz_arrays[f"L{L}_iso_rlb"] = s_iso_rlb_best.reshape(L, L, 3).astype(np.float32)

        del g, s0_t, s_pure, s_f4s_rbb, s_f4s_rlb, s_base_rbb, s_iso_rbb_long, s_base_rlb, s_iso_rlb
        _flush_gpu()

    doc = {
        "release": RELEASE_TAG,
        "checkpoint_sha256": ckpt_sha,
        "device": device_str,
        "eval_seed": seed,
        "system": "Pd/Fe/Ir(111) (Bz=2.0 meV, J1-J3+DMI)",
        "rows": rows,
    }
    store.write_json(
        "data/figure_data/pdfeir_size_scaling.json",
        doc,
        producer=producer,
        checkpoint_path=ckpt_path,
        metadata={"kind": "pdfeir_size_scaling", "sizes": [L for L, _ in ladder]},
    )
    store.write_npz(
        "data/figure_data/pdfeir_flow_evolution.npz",
        npz_arrays,
        producer=producer,
        checkpoint_path=ckpt_path,
        metadata={"kind": "pdfeir_flow_evolution", "arrays": sorted(npz_arrays.keys())},
    )
    print("[VerifiedBenchmarks] Pd/Fe/Ir(111) 16^2-128^2 scaling & flow evolution written & locked!", flush=True)
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Flow4Spin verified benchmarks and lock figure_data via VerifiedDataStore."
    )
    parser.add_argument("--checkpoint", type=str, default="checkpoints/flow4spin_v4_seed42.pt")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--test", type=str, default="on")
    parser.add_argument("--register-train-log-only", action="store_true", help="Only verify & register flow4spin_train_log.json in manifest.")
    parser.add_argument("--boundary-scaling-only", action="store_true", help="Only recompute boundary_scaling.json with flushed GPU VRAM.")
    parser.add_argument("--ablations-only", action="store_true", help="Only run live SO(3) ablations (v3_ablations.json).")
    parser.add_argument("--training-ablations-only", action="store_true", help="Only run live multi-seed + no-SO(3)-aug training ablations (v3_training_ablations.json).")
    parser.add_argument("--pdfeir-scaling-only", action="store_true", help="Only run clean Pd/Fe/Ir(111) 16^2-128^2 scaling & 36^2 flow evolution.")
    parser.add_argument("--include-clean-pdfeir-scaling", action="store_true", help="Also emit clean Pd/Fe/Ir(111) size-scaling artifacts during full run.")
    parser.add_argument(
        "--ablation-checkpoints",
        nargs="+",
        default=None,
        help="Optional label=path entries for --training-ablations-only (e.g., seed42_so3=checkpoints/flow4spin_v4_seed42.pt ...).",
    )
    args = parser.parse_args()

    set_test_mode(args.test)
    store = VerifiedDataStore(repo_root=REPO_ROOT)
    producer = Path(__file__).resolve()

    ckpt_path = (REPO_ROOT / args.checkpoint).resolve()
    ckpt_sha = _sha256_file(ckpt_path)
    if args.register_train_log_only:
        tl_rel = "data/figure_data/flow4spin_train_log.json"
        tl_fp = REPO_ROOT / tl_rel
        live_tl = ckpt_path.with_suffix(".train_log.json")
        if live_tl.exists():
            tlog = json.loads(live_tl.read_text(encoding="utf-8"))
            tlog["checkpoint_sha256"] = ckpt_sha
            store.write_json(tl_rel, tlog, producer=producer, checkpoint_path=ckpt_path)
        elif tl_fp.exists():
            tlog = json.loads(tl_fp.read_text(encoding="utf-8"))
            if tlog.get("checkpoint_sha256") != ckpt_sha:
                raise RuntimeError(f"flow4spin_train_log.json checkpoint_sha256 mismatch: {tlog.get('checkpoint_sha256')} != {ckpt_sha}")
            store.register_existing_artifact(tl_rel, producer=producer, checkpoint_path=ckpt_path, metadata={"role": "live_checkpoint_train_log"})
        print("[VerifiedBenchmarks] flow4spin_train_log.json verified & registered.", flush=True)
        return
    try:
        rel_ckpt = ckpt_path.relative_to(REPO_ROOT)
        existing_manifest = store._load_manifest() if store.manifest_path.exists() else {"entries": {}}
        _, existing_entry = store._find_manifest_entry(existing_manifest.get("entries", {}), rel_ckpt.as_posix())
        if existing_entry is not None and existing_entry.get("sha256") == ckpt_sha:
            # Preserve original training producer (`scripts/train_flow4spin_ddp.py`) without overwriting!
            store._verify_file(ckpt_path, verify_hash=True)
        else:
            store.register_existing_artifact(
                rel_ckpt,
                producer=producer,
                checkpoint_path=ckpt_path,
                metadata={"role": "evaluated_checkpoint"},
            )
    except ValueError:
        pass
    proposal = SpinFlowProposal.from_checkpoint(ckpt_path, device=args.device, gpu_polish_steps=200, verify_provenance=False)
    host_tag = "cuda_single_gpu_node" if str(args.device).startswith("cuda") else "cpu_node"
    print(
        f"[VerifiedBenchmarks] checkpoint={ckpt_path.name} sha256={ckpt_sha[:16]}... "
        f"device={args.device} K={args.num_samples} sampler={proposal.sampler_mode} host={host_tag}",
        flush=True,
    )

    if args.boundary_scaling_only:
        _recompute_boundary_scaling(proposal, store, producer, ckpt_path, ckpt_sha, str(args.device))
        print("[VerifiedBenchmarks] boundary_scaling.json cleanly recomputed & locked!", flush=True)
        return
    if args.ablations_only:
        _run_v3_ablations(proposal, store, producer, ckpt_path, ckpt_sha, str(args.device), num_samples=args.num_samples)
        return
    if args.training_ablations_only:
        specs: list[tuple[str, Path, Path | None]] = []
        if args.ablation_checkpoints:
            for item in args.ablation_checkpoints:
                if "=" not in item:
                    raise ValueError(f"Expected label=path in --ablation-checkpoints, got: {item}")
                lbl, p_str = item.split("=", 1)
                p_obj = Path(p_str).expanduser()
                if not p_obj.is_absolute():
                    p_obj = (REPO_ROOT / p_obj).resolve()
                log_override = (REPO_ROOT / "data/figure_data/flow4spin_train_log.json") if p_obj == ckpt_path else None
                specs.append((lbl.strip(), p_obj, log_override))
        else:
            specs.append(("seed42_so3", ckpt_path, REPO_ROOT / "data/figure_data/flow4spin_train_log.json"))
        _run_v3_training_ablations(store, producer, ckpt_path, ckpt_sha, str(args.device), specs)
        return
    if args.pdfeir_scaling_only:
        _run_pdfeir_size_scaling(proposal, store, producer, ckpt_path, ckpt_sha, str(args.device))
        return

    # ------------------------------------------------------------------
    # 1. All 11 Real DFT+TB2J Materials (15 supercells) — Data-Completed TB2J!
    # ------------------------------------------------------------------
    tb_dir = REPO_ROOT / "data/tb2j_examples"
    base_specs = [
        ("BiFeO3_SOC_4x4x4", "BiFeO3_SOC_exchange.out", (4, 4, 4), "SIESTA DFT-SOC (Multiferroic G-AFM + DMI + J_ani)"),
        ("BiFeO3_SOC_8x8x8", "BiFeO3_SOC_exchange.out", (8, 8, 8), "SIESTA DFT-SOC (1024-spin 3D supercell)"),
        ("CrI3_VASP_SOC_8x8x1", "CrI3_VASP_SOC_exchange.out", (8, 8, 1), "VASP+W90 DFT-SOC (2D Honeycomb Kitaev/J_ani)"),
        ("CrI3_VASP_SOC_16x16x1", "CrI3_VASP_SOC_exchange.out", (16, 16, 1), "VASP+W90 DFT-SOC (2D 512-spin supercell)"),
        ("FeO_QE_4x4x4", "FeO_QE_exchange.out", (4, 4, 4), "QE DFT (3D Type-II AFM)"),
        ("FeO_QE_6x6x6", "FeO_QE_exchange.out", (6, 6, 6), "QE DFT (432-spin 3D supercell)"),
        ("Fe_SOC_4x4x4", "Fe_SOC_exchange.out", (4, 4, 4), "ABACUS DFT-SOC (bcc-Fe FM + completed J_ani)"),
        ("Fe_SOC_6x6x6", "Fe_SOC_exchange.out", (6, 6, 6), "ABACUS DFT-SOC (432-spin bcc-Fe supercell)"),
        ("hcpCo_4x4x4", "hcpCo_exchange.out", (4, 4, 4), "SIESTA DFT-SOC (hcp-Co FM + transverse-completed J_ani, unmerged spin-z export)"),
        ("SrMnO3_VASP_4x4x4", "SrMnO3_VASP_exchange.out", (4, 4, 4), "VASP DFT (3D G-type AFM perovskite)"),
    ]
    extra_specs = [
        ("FeP_4x4x4", "FeP_exchange.out", (4, 4, 4), "3D Orthorhombic Helical Magnet (dense long-range)"),
        ("Mn5Si3_3x3x3", "Mn5Si3_exchange.out", (3, 3, 3), "3D Hexagonal 20-Sublattice Dense Metallic Magnet (TB2J collinear FM GS)"),
        ("CuO_4x4x4", "CuO_exchange.out", (4, 4, 4), "3D Multiferroic Frustrated Spiral Magnet"),
        ("FePS3_6x6x1", "FePS3_exchange.out", (6, 6, 1), "2D Honeycomb Zigzag AFM (vdW)"),
        ("CrSBr_6x6x2", "CrSBr_exchange.out", (6, 6, 2), "2D Layered A-type AFM Semiconductor"),
    ]

    saved_crystal_spins: dict[str, np.ndarray] = {}

    def _run_dft_group(
        specs: list[tuple[str, str, tuple[int, int, int], str]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        gpu_rows, sdp_rows = [], []
        for name, fname, rep, desc in specs:
            prob = load_tb2j_tensor(
                tb_dir / fname,
                repeat=rep,
                include_dmi=True,
                include_jani=True,
                complete_unmerged_anisotropy=True,
                problem_id=name,
            )
            ev = _eval_fair_equal_k(
                prob,
                proposal,
                num_samples=args.num_samples,
                rbb_steps=200,
                seed=42,
                run_lbfgs=(prob.n_sites <= 550),
            )
            sdp = solve_tensor_periodic_sdp(prob)
            cert = certify_tensor_dual(prob, sdp.dual_lam, sdp.dual_mu)
            offset_ps = prob.offset_mev / prob.n_sites
            # Use GPU R-LBFGS spins when strictly lower than RBB-200 while reporting BOTH transparently
            use_rlb_spins = (
                "flow4spin_rlbfgs_best_mev" in ev
                and "flow4spin_rlbfgs_best_spins" in ev
                and float(ev["flow4spin_rlbfgs_best_mev"]) < float(ev["flow4spin_best_mev"])
            )
            best_dft_e = float(ev["flow4spin_rlbfgs_best_mev"]) if use_rlb_spins else float(ev["flow4spin_best_mev"])
            best_dft_spins = ev["flow4spin_rlbfgs_best_spins"] if use_rlb_spins else ev["best_spins"]
            abs_gap = max(0.0, best_dft_e - cert.exact_lower_per_site_mev)
            rel_gap = _rel_gap_pct(best_dft_e, cert.exact_lower_per_site_mev, offset_ps)
            order = _compute_order_params(prob, best_dft_spins)
            tb_audit = prob.metadata.get("tb2j_audit", {})

            gpu_rows.append(
                {
                    "name": name,
                    "file": fname,
                    "repeat": list(rep),
                    "basis": prob.basis_size,
                    "n_sites": prob.n_sites,
                    "n_edges": int(len(prob.u)),
                    "mean_deg": float(2.0 * len(prob.u) / prob.n_sites),
                    "desc": desc,
                    "device": str(args.device),
                    "num_samples_K": args.num_samples,
                    "rbb_steps": 200,
                    "checkpoint_sha256": ckpt_sha,
                    "offset_per_site_mev": offset_ps,
                    "flow_only_mev": ev["flow4spin_pure_best_mev"],
                    "flow_only_median_mev": ev["flow4spin_pure_median_mev"],
                    "flow4spin_polished_mev": ev["flow4spin_best_mev"],
                    "flow4spin_polished_median_mev": ev["flow4spin_median_mev"],
                    "flow4spin_best_overall_mev": best_dft_e,
                    "flow4spin_best_polish_method": "gpu_rlbfgs" if use_rlb_spins else "gpu_rbb",
                    "flow4spin_pure_s": ev["flow_s"],
                    "flow4spin_polish_s": ev["polish_s"],
                    "flow4spin_polished_s": ev["flow4spin_s"],
                    "flow4spin_vram_mib": ev["flow4spin_vram_mib"],
                    "rbb_200_mev": ev["rbb_best_mev"],
                    "rbb_200_median_mev": ev["rbb_median_mev"],
                    "rbb_200_s": ev["rbb_s"],
                    "delta_flow4spin_vs_rbb_mev": float(ev["flow4spin_best_mev"] - ev["rbb_best_mev"]),
                    "rlbfgs_best_mev": ev.get("rlbfgs_best_mev"),
                    "rlbfgs_median_mev": ev.get("rlbfgs_median_mev"),
                    "rlbfgs_s": ev.get("rlbfgs_s"),
                    **_extract_gpu_and_iso_fields(ev),
                    "is_unaliased": tb_audit.get("is_unaliased_supercell"),
                    "min_unaliased_repeat": tb_audit.get("min_unaliased_repeat"),
                    "self_image_bonds_folded": tb_audit.get("self_image_records_folded", 0),
                    "order": order,
                    "abs_gap_mev": abs_gap,
                    "rel_gap_pct": rel_gap,
                    "tb2j_audit": tb_audit,
                }
            )
            sdp_rows.append(
                {
                    "name": name,
                    "n_sites": prob.n_sites,
                    "basis": prob.basis_size,
                    "n_edges": int(len(prob.u)),
                    "offset_per_site_mev": offset_ps,
                    "L_sdp_mev": sdp.lower_bound_per_site_mev,
                    "L_exact_mev": cert.exact_lower_per_site_mev,
                    "spiral_mev": float(sdp.spiral_energy_mev / prob.n_sites),
                    "verified": cert.verified,
                    "modes_checked": cert.modes_checked,
                    "sdp_s": sdp.solve_s,
                    "cert_s": cert.verify_s,
                }
            )
            if name == "CuO_4x4x4":
                saved_crystal_spins["CuO_S"] = best_dft_spins
            elif name == "FeP_4x4x4":
                saved_crystal_spins["FeP_S"] = best_dft_spins
            elif name == "FePS3_6x6x1":
                saved_crystal_spins["FePS3_S"] = best_dft_spins
            elif name == "CrSBr_6x6x2":
                saved_crystal_spins["CrSBr_S"] = best_dft_spins
                saved_crystal_spins["CrSBr_repeat"] = np.array([6, 6, 2], dtype=np.int32)
            print(
                f"  [DFT] {name:24s} E_f4s={ev['flow4spin_best_mev']:10.4f} (med={ev['flow4spin_median_mev']:10.4f}) "
                f"| RBB={ev['rbb_best_mev']:10.4f} | L_ex={cert.exact_lower_per_site_mev:10.4f} "
                f"| gap={rel_gap:.4f}% verified={cert.verified}",
                flush=True,
            )
        return gpu_rows, sdp_rows

    dft_base_gpu, dft_base_sdp = _run_dft_group(base_specs)
    dft_ext_gpu, dft_ext_sdp = _run_dft_group(extra_specs)
    store.write_json("data/figure_data/dft_tb2j_gpu.json", dft_base_gpu, producer=producer, checkpoint_path=ckpt_path)
    store.write_json("data/figure_data/dft_tb2j_sdp_cert.json", dft_base_sdp, producer=producer, checkpoint_path=ckpt_path)
    store.write_json("data/figure_data/dft_tb2j_extra5_gpu.json", dft_ext_gpu, producer=producer, checkpoint_path=ckpt_path)
    store.write_json("data/figure_data/dft_tb2j_extra5_sdp.json", dft_ext_sdp, producer=producer, checkpoint_path=ckpt_path)

    # ------------------------------------------------------------------
    # 2. Truly Commensurate 28x32 Skyrmion Crystal + Fresh 64x64 Textures (NO stale keys!)
    # ------------------------------------------------------------------
    skx_lx, skx_ly = 28, 32
    prob_skx = build_commensurate_skyrmion_2d(skx_lx, skx_ly, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel")
    ev_skx = _eval_fair_equal_k(
        prob_skx,
        proposal,
        num_samples=args.num_samples,
        rbb_steps=200,
        seed=42,
        run_lbfgs=True,
        run_pt=True,
    )
    sdp_skx = solve_tensor_periodic_sdp(prob_skx)
    cert_skx = certify_tensor_dual(prob_skx, sdp_skx.dual_lam, sdp_skx.dual_mu)

    s_best_grid = ev_skx["best_spins"].reshape(skx_lx, skx_ly, 3)
    n_cores, areas, max_ar = _check_skyrmion_cores(s_best_grid)
    print(
        f"  [SkX {skx_lx}x{skx_ly}] E_f4s_best={ev_skx['flow4spin_best_mev']:.5f} (med={ev_skx['flow4spin_median_mev']:.5f}) | "
        f"RBB_best={ev_skx['rbb_best_mev']:.5f} (med={ev_skx['rbb_median_mev']:.5f}) | "
        f"RLBFGS_best={ev_skx['rlbfgs_best_mev']:.5f} | PT+OR_best={ev_skx['pt_or_best_mev']:.5f} | "
        f"cores={n_cores} areas={areas} max_ar={max_ar:.2f}",
        flush=True,
    )

    # 240-sweep annealed Metropolis MC baseline on the exact same K=8 initial seeds
    s_mc_best, e_mc_skx, _ = _run_annealed_mc_batch(prob_skx, ev_skx["shared_s0"], n_sweeps=240, seed=42)
    s_mc_grid = s_mc_best.reshape(skx_lx, skx_ly, 3)
    q_mc_skx = float(berg_luscher_topological_charge(s_mc_best, skx_lx, skx_ly, 1))

    # Evolution trajectory for Fig. 3 from the EXACT winning equal-K seed with UNINTERRUPTED BB polish (ZERO chunked resets!)
    win_k = int(ev_skx["best_idx"])
    g_skx = problem_to_torch_graph(
        prob_skx,
        use_weighted_topk=bool(getattr(proposal.model, "use_weighted_topk", True)),
        topk_edges=int(getattr(proposal.model, "topk_edges", 24)),
        device=proposal.device,
    )
    s0_evo = ev_skx["shared_s0"][win_k : win_k + 1].astype(np.float32)
    win_sde_seed = 42 * 100003 + win_k * 997 + 17
    with torch.no_grad():
        s_flow_1, traj_flow = integrate_spin_flow(
            proposal.model,
            g_skx,
            torch.from_numpy(s0_evo).to(proposal.device),
            num_steps=16,
            sampler_mode=proposal.sampler_mode,
            sde_noise_scale=proposal.sde_noise_scale,
            guidance_scale=proposal.guidance_scale,
            sde_seeds=[win_sde_seed],
            return_trajectory=True,
        )
        flow_t = [float(i) / 16.0 for i in range(len(traj_flow))]
        flow_e_curve = [
            float(prob_skx.energy(_unit_f64(traj_flow[i][0].cpu().numpy())) / prob_skx.n_sites)
            for i in range(len(traj_flow))
        ]
        # Continuous uninterrupted 80-step BB polish (ZERO resets!)
        s_pol_1, _, full_pol_hist = polish_riemannian_torch(g_skx, s_flow_1, max_steps=80, return_history=True)
        polish_steps = [0, 5, 10, 20, 40, 80]
        polish_e_curve = [float(full_pol_hist[st]) for st in polish_steps]
        polish_e_curve[0] = flow_e_curve[-1]
        polish_e_curve[-1] = float(prob_skx.energy(_unit_f64(s_pol_1[0].cpu().numpy())) / prob_skx.n_sites)
    snap_indices = [0, 4, 8, 12, 16]
    evo_frames_list = [_unit_f64(traj_flow[idx][0].cpu().numpy()).reshape(skx_lx, skx_ly, 3) for idx in snap_indices]
    evo_frames_list.append(_unit_f64(s_pol_1[0].cpu().numpy()).reshape(skx_lx, skx_ly, 3))
    evo_frames_arr = np.stack(evo_frames_list, axis=0)
    evo_energies = [float(prob_skx.energy(f.reshape(-1, 3)) / prob_skx.n_sites) for f in evo_frames_list]
    evo_qs = [float(berg_luscher_topological_charge(f.reshape(-1, 3), skx_lx, skx_ly, 1)) for f in evo_frames_list]

    # Recompute ALL 3 64x64 ultralarge texture arrays fresh on live GPU (honest Bz=2.0 for PdFeIr_64x64!)
    p_skx64 = build_chiral_skyrmion_2d(64, 64, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel")
    ev_skx64 = _eval_fair_equal_k(p_skx64, proposal, num_samples=2, rbb_steps=200, seed=640, run_lbfgs=False)

    p_pdfe64 = build_pd_fe_ir111(64, 64, Bz=2.0)
    ev_pdfe64 = _eval_fair_equal_k(p_pdfe64, proposal, num_samples=2, rbb_steps=200, seed=641, run_lbfgs=False)

    p_hel64 = build_chiral_skyrmion_2d(64, 64, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.0, dmi_type="bloch")
    ev_hel64 = _eval_fair_equal_k(p_hel64, proposal, num_samples=2, rbb_steps=200, seed=642, run_lbfgs=False)

    p_pdfe24 = build_pd_fe_ir111(24, 24, Bz=2.0)
    ev_pdfe24 = _eval_fair_equal_k(p_pdfe24, proposal, num_samples=args.num_samples, rbb_steps=200, seed=240, run_lbfgs=False)

    # Build viz_arrays.npz 100% FROM SCRATCH (zero stale arrays!)
    viz_arrays: dict[str, np.ndarray] = {
        "S_global": s_best_grid.astype(np.float64),
        "S_rbb_med": ev_skx["rbb_median_spins"].reshape(skx_lx, skx_ly, 3).astype(np.float64),
        "S_rbb_best": ev_skx["rbb_best_spins"].reshape(skx_lx, skx_ly, 3).astype(np.float64),
        "S_mc": s_mc_grid.astype(np.float64),
        "evo_frames": evo_frames_arr.astype(np.float64),
        "skx_shape": np.array([skx_lx, skx_ly], dtype=np.int32),
        "skx_64x64": ev_skx64["best_spins"].reshape(64, 64, 3).astype(np.float64),
        "pdfe_64x64": ev_pdfe64["best_spins"].reshape(64, 64, 3).astype(np.float64),
        "helical_64x64": ev_hel64["best_spins"].reshape(64, 64, 3).astype(np.float64),
    }
    for k, arr in saved_crystal_spins.items():
        viz_arrays[k] = arr
    store.write_npz("data/figure_data/viz_arrays.npz", viz_arrays, producer=producer, checkpoint_path=ckpt_path)

    # Exact energy of S_rbb_med for 100% array-to-metadata parity
    e_rbb_med_exact = float(prob_skx.energy(viz_arrays["S_rbb_med"].reshape(-1, 3)) / prob_skx.n_sites)
    # Build viz_meta.json 100% FROM SCRATCH (zero stale 24x24 keys!)
    vm = {
        "skx_24x24": {
            "commensurate_grid": [skx_lx, skx_ly],
            "Bz_mev": 0.45,
            "num_samples_K": args.num_samples,
            "rbb_steps": 200,
            "checkpoint_sha256": ckpt_sha,
            "E_global": float(ev_skx["flow4spin_best_mev"]),
            "E_flow4spin_best": float(ev_skx["flow4spin_best_mev"]),
            "E_flow4spin_med": float(ev_skx["flow4spin_median_mev"]),
            "E_flow4spin_pure_best": float(ev_skx["flow4spin_pure_best_mev"]),
            "E_flow4spin_pure_med": float(ev_skx["flow4spin_pure_median_mev"]),
            "E_rbb_best_equalK": float(ev_skx["rbb_best_mev"]),
            "E_rbb_med_equalK": float(ev_skx["rbb_median_mev"]),
            "E_rbb_med": e_rbb_med_exact,
            "E_mc": e_mc_skx,
            "Q_mc": q_mc_skx,
            "E_rlbfgs_best": float(ev_skx["rlbfgs_best_mev"]),
            "E_rlbfgs_med": float(ev_skx["rlbfgs_median_mev"]),
            "E_pt_or_best": float(ev_skx["pt_or_best_mev"]),
            "E_pt_or_med": float(ev_skx["pt_or_median_mev"]),
            "flow4spin_s": float(ev_skx["flow4spin_s"]),
            "flow_s": float(ev_skx["flow_s"]),
            "polish_s": float(ev_skx["polish_s"]),
            "rbb_s": float(ev_skx["rbb_s"]),
            "rlbfgs_s": float(ev_skx["rlbfgs_s"]),
            "pt_or_s": float(ev_skx["pt_or_s"]),
            "L_exact_mev": float(cert_skx.exact_lower_per_site_mev),
            "Q_flow4spin": float(ev_skx["flow4spin_Q"]),
            "Q_global": float(ev_skx["flow4spin_Q"]),
            "Q_rbb": float(ev_skx["rbb_Q"]),
            "Q_rbb_med": float(ev_skx["rbb_median_Q"]),
            "Q_rlbfgs": float(ev_skx["rlbfgs_Q"]),
            "Q_pt_or": float(ev_skx["pt_or_Q"]),
            **_extract_gpu_and_iso_fields(ev_skx),
            "evo_labels": ["t=0.00", "t=0.25", "t=0.50", "t=0.75", "t=1.00", "+80 steps"],
            "evo_energies": evo_energies,
            "evo_Q": evo_qs,
            "flow_t": flow_t,
            "flow_E_best": flow_e_curve,
            "polish_steps": polish_steps,
            "polish_E_best": polish_e_curve,
            "core_count": n_cores,
            "core_areas": areas,
            "max_core_aspect_ratio": max_ar,
        },
        "pdfe_24x24": {
            "Bz": 2.0,
            "num_samples_K": args.num_samples,
            "rbb_steps": 200,
            "checkpoint_sha256": ckpt_sha,
            "flow_E_min": float(ev_pdfe24["flow4spin_pure_best_mev"]),
            "polish_E_min": float(ev_pdfe24["flow4spin_best_mev"]),
            "polish_E_med": float(ev_pdfe24["flow4spin_median_mev"]),
            "rbb_E_min": float(ev_pdfe24["rbb_best_mev"]),
            "rbb_E_med": float(ev_pdfe24["rbb_median_mev"]),
            **_extract_gpu_and_iso_fields(ev_pdfe24),
        },
        "ultra": {
            "skx_64x64": {
                "Bz": 0.45,
                "num_samples": 2,
                "E_ps": float(ev_skx64["flow4spin_best_mev"]),
                "Q": float(ev_skx64["flow4spin_Q"]),
                "time_s": float(ev_skx64["flow4spin_s"]),
                "vram_mib": float(ev_skx64["flow4spin_vram_mib"]),
                "n_sites": p_skx64.n_sites,
                "n_edges": int(len(p_skx64.u)),
                "checkpoint_sha256": ckpt_sha,
            },
            "pdfe_64x64": {
                "Bz": 2.0,
                "num_samples": 2,
                "E_ps": float(ev_pdfe64["flow4spin_best_mev"]),
                "Q": float(ev_pdfe64["flow4spin_Q"]),
                "time_s": float(ev_pdfe64["flow4spin_s"]),
                "vram_mib": float(ev_pdfe64["flow4spin_vram_mib"]),
                "n_sites": p_pdfe64.n_sites,
                "n_edges": int(len(p_pdfe64.u)),
                "checkpoint_sha256": ckpt_sha,
            },
            "helical_64x64": {
                "Bz": 0.0,
                "num_samples": 2,
                "E_ps": float(ev_hel64["flow4spin_best_mev"]),
                "Q": float(ev_hel64["flow4spin_Q"]),
                "time_s": float(ev_hel64["flow4spin_s"]),
                "vram_mib": float(ev_hel64["flow4spin_vram_mib"]),
                "n_sites": p_hel64.n_sites,
                "n_edges": int(len(p_hel64.u)),
                "checkpoint_sha256": ckpt_sha,
            },
        },
    }
    store.write_json("data/figure_data/viz_meta.json", vm, producer=producer, checkpoint_path=ckpt_path)

    # ------------------------------------------------------------------
    # 3. Fresh overview_textures.npz & noncoplanar_3d_viz_data.npz (100% live!)
    # ------------------------------------------------------------------
    p_c12 = build_chiral_skyrmion_2d(12, 12, J_fm=1.0, D=0.6, Kz=0.0, Bz=0.18, dmi_type="neel")
    ev_c12 = _eval_fair_equal_k(p_c12, proposal, num_samples=4, rbb_steps=200, seed=12, run_lbfgs=False)

    prob_n48 = build_chiral_skyrmion_2d(48, 48, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel")
    g_n48 = problem_to_torch_graph(
        prob_n48,
        use_weighted_topk=bool(getattr(proposal.model, "use_weighted_topk", True)),
        topk_edges=int(getattr(proposal.model, "topk_edges", 24)),
        device=proposal.device,
    )
    rng48 = np.random.default_rng(7)
    s0_48 = rng48.normal(size=(2, prob_n48.n_sites, 3)).astype(np.float32)
    s0_48 /= np.linalg.norm(s0_48, axis=-1, keepdims=True) + 1e-12
    with torch.no_grad():
        s_pure_48 = integrate_spin_flow(
            proposal.model,
            g_n48,
            torch.from_numpy(s0_48).to(proposal.device),
            num_steps=16,
            sampler_mode=proposal.sampler_mode,
            sde_noise_scale=proposal.sde_noise_scale,
            guidance_scale=proposal.guidance_scale,
            sde_seeds=[7001, 7002],
        )
        s_pol_48, e_pol_48 = polish_riemannian_torch(g_n48, s_pure_48, max_steps=80)
    b_idx = int(torch.argmin(e_pol_48).item())
    s_pure_48_best = _unit_f64(s_pure_48[b_idx].cpu().numpy())
    s_pol_48_best = _unit_f64(s_pol_48[b_idx].cpu().numpy())
    ov_arrs: dict[str, np.ndarray] = {
        "canted_12x12": ev_c12["best_spins"].astype(np.float64),
        "pure_flow_48x48": s_pure_48_best,
        "polished_skx_48x48": s_pol_48_best,
        "matched_skx_pure_flow": s_pure_48_best,
        "matched_skx_polished": s_pol_48_best,
        "matched_skx_shape": np.array([48, 48], dtype=np.int32),
    }
    store.write_npz("data/figure_data/overview_textures.npz", ov_arrs, producer=producer, checkpoint_path=ckpt_path)

    # Fresh 3D open-z chiral skyrmion-tube slab (20x20x4) + exact synced CuO/FeP 4x4x4 arrays
    p_slab = _build_chiral_3d_slab_open_z(20, 20, 4, j_fm=1.0, d_val=1.0, bz=0.42)
    ev_slab = _eval_fair_equal_k(p_slab, proposal, num_samples=4, rbb_steps=200, seed=303, run_lbfgs=False)
    s_slab_grid = ev_slab["best_spins"].reshape(20, 20, 4, 3).astype(np.float64)
    slab_hel = _compute_slab_helicity_deg(s_slab_grid)
    noncop_arrs: dict[str, np.ndarray] = {
        "S_chiral_slab_20x20x4": s_slab_grid,
        "slab_energy_per_site": np.array(float(ev_slab["flow4spin_best_mev"]), dtype=np.float64),
        "slab_helicity_deg": slab_hel,
        "CuO_S_4x4x4": saved_crystal_spins["CuO_S"].astype(np.float64),
        "FeP_S_4x4x4": saved_crystal_spins["FeP_S"].astype(np.float64),
    }
    store.write_npz("data/figure_data/noncoplanar_3d_viz_data.npz", noncop_arrs, producer=producer, checkpoint_path=ckpt_path)
    print(
        f"  [3D Slab 20x20x4] E_f4s={ev_slab['flow4spin_best_mev']:.5f} helicity_deg={[round(float(x), 1) for x in slab_hel]}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. External Vector Field Benchmark — ALL 5 sections rebuilt 100% FRESH!
    # ------------------------------------------------------------------
    ef: dict[str, Any] = {
        "provenance": {
            "checkpoint": "checkpoints/flow4spin_v4_seed42.pt",
            "checkpoint_sha256": ckpt_sha,
            "model_id": proposal.model_id or RELEASE_TAG,
            "release": "Flow4Spin-v4.0.0",
            "training_field_distribution": (
                "Trained with uniform random 3D SO(3) augmentation on the 224-instance certified small-system synthetic dataset; "
                "all tilted, in-plane, staggered AFM, and spatially inhomogeneous external-field modes are 100% zero-shot."
            ),
            "host": "cuda_single_gpu_node" if str(args.device).startswith("cuda") else "cpu_node",
            "device": str(args.device),
            "torch_version": str(torch.__version__),
            "num_samples_K": args.num_samples,
            "rbb_steps": 200,
            "tb2j_convention": "ordered_pairs_no_half_factor_He2021_data_completed",
        }
    }
    ef_arrays: dict[str, np.ndarray] = {}

    # 4a. Mode 1 Bz sweep
    new_m1 = []
    for idx_1, bz_val in enumerate((0.0, 0.15, 0.30, 0.45, 0.60, 0.85, 1.20)):
        p1 = build_chiral_skyrmion_2d(24, 24, J_fm=1.0, D=1.0, Kz=0.0, Bz=bz_val, dmi_type="neel")
        ev1 = _eval_fair_equal_k(p1, proposal, num_samples=args.num_samples, rbb_steps=200, seed=10 + idx_1, run_lbfgs=False)
        sdp1 = solve_tensor_periodic_sdp(p1)
        cert1 = certify_tensor_dual(p1, sdp1.dual_lam, sdp1.dual_mu)
        m1 = np.mean(ev1["best_spins"], axis=0)
        new_m1.append(
            {
                "problem_id": f"Chiral2D_neel_24x24_D1.0_B0.0_B_+0.00_+0.00_{bz_val:+.2f}",
                "n_sites": p1.n_sites,
                "Bz": bz_val,
                "num_samples_K": args.num_samples,
                "rbb_steps": 200,
                "flow_s": ev1["flow_s"],
                "polish_s": ev1["polish_s"],
                "rbb_s": ev1["rbb_s"],
                "e_flow_pure_min_mev": ev1["flow4spin_pure_best_mev"],
                "e_flow_pure_median_mev": ev1["flow4spin_pure_median_mev"],
                "e_flow4spin_polished_mev": ev1["flow4spin_best_mev"],
                "e_flow4spin_median_mev": ev1["flow4spin_median_mev"],
                "e_rbb_best_mev": ev1["rbb_best_mev"],
                "e_rbb_median_mev": ev1["rbb_median_mev"],
                "mx": float(m1[0]),
                "my": float(m1[1]),
                "mz": float(m1[2]),
                "m_norm": float(np.linalg.norm(m1)),
                "L_sdp_mev": sdp1.lower_bound_per_site_mev,
                "L_exact_mev": cert1.exact_lower_per_site_mev,
                "L_exact_fraction": cert1.exact_lower_bound_fraction,
                "verified": cert1.verified,
                "gap_mev": max(0.0, ev1["flow4spin_best_mev"] - cert1.exact_lower_per_site_mev),
                "Q": ev1["flow4spin_Q"],
                **_extract_gpu_and_iso_fields(ev1),
            }
        )
    ef["mode1_bz_sweep"] = new_m1

    # 4b. Mode 2/3 showcase — ALL 4 cases with FRESH S_* AND FRESH rhoQ_*!
    m23_specs = {
        "perp_skx": ([0.0, 0.0, 0.48], "S_perp_skx", "rhoQ_perp_skx", "Perpendicular B_z=0.48 (Circular SkX)"),
        "tilted_x_skx": ([0.35, 0.0, 0.38], "S_tilted_x_skx", "rhoQ_tilted_x_skx", "Tilted B=(0.35,0,0.38) (Elliptical SkX)"),
        "tilted_diag_skx": ([0.25, 0.25, 0.38], "S_tilted_diag_skx", "rhoQ_tilted_diag_skx", "Diagonal B=(0.25,0.25,0.38) (45-deg SkX)"),
        "inplane_csl": ([0.42, 0.0, 0.0], "S_inplane_csl", "rhoQ_inplane_csl", "In-plane B_x=0.42 (Chiral Soliton Lattice)"),
    }
    ef_m23_dict: dict[str, Any] = {}
    for idx_m, (label, (b_vec, npz_s_key, npz_q_key, desc_lbl)) in enumerate(m23_specs.items()):
        p_m = build_chiral_skyrmion_2d(28, 28, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.0, dmi_type="neel")
        p_m.B[:] = np.asarray(b_vec, dtype=np.float64)
        ev_m = _eval_fair_equal_k(p_m, proposal, num_samples=args.num_samples, rbb_steps=200, seed=42 + idx_m, run_lbfgs=False)
        sdp_m = solve_tensor_periodic_sdp(p_m)
        cert_m = certify_tensor_dual(p_m, sdp_m.dual_lam, sdp_m.dual_mu)
        s_grid_m = ev_m["best_spins"].reshape(28, 28, 3).astype(np.float64)
        ef_arrays[npz_s_key] = s_grid_m
        ef_arrays[npz_q_key] = _berg_luscher_density_2d(s_grid_m).astype(np.float64)
        shape_m = _skyrmion_shape_metrics(s_grid_m)
        m_v = np.mean(ev_m["best_spins"], axis=0)
        ef_m23_dict[label] = {
            "problem_id": f"Chiral2D_neel_28x28_{label}",
            "label": desc_lbl,
            "n_sites": p_m.n_sites,
            "num_samples_K": args.num_samples,
            "rbb_steps": 200,
            "B_vec": [float(x) for x in b_vec],
            "flow_s": ev_m["flow_s"],
            "polish_s": ev_m["polish_s"],
            "rbb_s": ev_m["rbb_s"],
            "e_flow_pure_min_mev": ev_m["flow4spin_pure_best_mev"],
            "e_flow_pure_median_mev": ev_m["flow4spin_pure_median_mev"],
            "e_flow4spin_polished_mev": ev_m["flow4spin_best_mev"],
            "e_flow4spin_median_mev": ev_m["flow4spin_median_mev"],
            "e_rbb_best_mev": ev_m["rbb_best_mev"],
            "e_rbb_median_mev": ev_m["rbb_median_mev"],
            "mx": float(m_v[0]),
            "my": float(m_v[1]),
            "mz": float(m_v[2]),
            "m_norm": float(np.linalg.norm(m_v)),
            "L_sdp_mev": sdp_m.lower_bound_per_site_mev,
            "L_exact_mev": cert_m.exact_lower_per_site_mev,
            "L_exact_fraction": cert_m.exact_lower_bound_fraction,
            "verified": cert_m.verified,
            "gap_mev": max(0.0, ev_m["flow4spin_best_mev"] - cert_m.exact_lower_per_site_mev),
            "Q": ev_m["flow4spin_Q"],
            "aspect_ratio": shape_m["aspect_ratio"],
            "eccentricity": shape_m["eccentricity"],
            "major_angle_deg": shape_m["major_angle_deg"],
            **_extract_gpu_and_iso_fields(ev_m),
        }
    ef["mode23_showcase"] = ef_m23_dict

    # 4c. Mode 4 DFT+TB2J AFM external-field rows — TRUE CrSBr A-type AFM parity [+1, -1, -1, +1]!
    m4_specs = [
        {"problem_id": "CrSBr_zero_field", "b_basis": [[0.0, 0.0, 0.0]] * 4},
        {"problem_id": "CrSBr_uniform_cant_Bz3", "b_basis": [[0.0, 0.0, 3.0]] * 4},
        {
            "problem_id": "CrSBr_staggered_Neel_By1.5",
            # True A-type AFM bilayer parity in CrSBr_exchange.out: Layer 1=(Cr1 idx 0, Cr4 idx 3), Layer 2=(Cr2 idx 1, Cr3 idx 2)
            "b_basis": [[0.0, 1.5, 0.0], [0.0, -1.5, 0.0], [0.0, -1.5, 0.0], [0.0, 1.5, 0.0]],
        },
        {"problem_id": "BiFeO3_uniform_cant_Bx4", "b_basis": [[4.0, 0.0, 0.0], [4.0, 0.0, 0.0]]},
        {"problem_id": "BiFeO3_staggered_Neel_Bz3", "b_basis": [[0.0, 0.0, 3.0], [0.0, 0.0, -3.0]]},
    ]
    new_m4 = []
    for idx_4, spec4 in enumerate(m4_specs):
        pid = spec4["problem_id"]
        b_basis = np.asarray(spec4["b_basis"], dtype=np.float64)
        if pid.startswith("CrSBr"):
            p4 = load_tb2j_tensor(
                tb_dir / "CrSBr_exchange.out",
                repeat=(4, 4, 2),
                include_dmi=True,
                include_jani=True,
                complete_unmerged_anisotropy=True,
                problem_id=pid,
            )
        else:
            p4 = load_tb2j_tensor(
                tb_dir / "BiFeO3_SOC_exchange.out",
                repeat=(4, 4, 4),
                include_dmi=True,
                include_jani=True,
                complete_unmerged_anisotropy=True,
                problem_id=pid,
            )
        nc4 = int(np.prod(p4.repeat))
        p4.B[:] = np.tile(b_basis.reshape(p4.basis_size, 3), (nc4, 1))
        ev4 = _eval_fair_equal_k(p4, proposal, num_samples=args.num_samples, rbb_steps=200, seed=70 + idx_4, run_lbfgs=False)
        sdp4 = solve_tensor_periodic_sdp(p4)
        cert4 = certify_tensor_dual(p4, sdp4.dual_lam, sdp4.dual_mu)
        use_rlb4 = (
            "flow4spin_rlbfgs_best_mev" in ev4
            and "flow4spin_rlbfgs_best_spins" in ev4
            and float(ev4["flow4spin_rlbfgs_best_mev"]) < float(ev4["flow4spin_best_mev"])
        )
        best_e4 = float(ev4["flow4spin_rlbfgs_best_mev"]) if use_rlb4 else float(ev4["flow4spin_best_mev"])
        s_best = ev4["flow4spin_rlbfgs_best_spins"] if use_rlb4 else ev4["best_spins"]
        m_vec = np.mean(s_best, axis=0)
        offset_ps4 = p4.offset_mev / p4.n_sites
        neel_vec = _compute_staggered_neel_vec(s_best, nc4, p4.basis_size, pid)
        row4: dict[str, Any] = {
            "problem_id": pid,
            "b_basis": spec4["b_basis"],
            "n_sites": p4.n_sites,
            "num_samples_K": args.num_samples,
            "rbb_steps": 200,
            "flow_s": ev4["flow_s"],
            "polish_s": ev4["polish_s"],
            "rbb_s": ev4["rbb_s"],
            "offset_per_site_mev": offset_ps4,
            "e_flow_pure_min_mev": ev4["flow4spin_pure_best_mev"],
            "e_flow_pure_median_mev": ev4["flow4spin_pure_median_mev"],
            "e_flow4spin_polished_mev": best_e4,
            "e_flow4spin_rbb_mev": ev4["flow4spin_best_mev"],
            "e_flow4spin_median_mev": float(ev4["flow4spin_rlbfgs_median_mev"]) if use_rlb4 else float(ev4["flow4spin_median_mev"]),
            "best_polish_method": "gpu_rlbfgs" if use_rlb4 else "gpu_rbb",
            "e_rbb_best_mev": ev4["rbb_best_mev"],
            "e_rbb_median_mev": ev4["rbb_median_mev"],
            "mx": float(m_vec[0]),
            "my": float(m_vec[1]),
            "mz": float(m_vec[2]),
            "m_norm": float(np.linalg.norm(m_vec)),
            "L_sdp_mev": sdp4.lower_bound_per_site_mev,
            "L_exact_mev": cert4.exact_lower_per_site_mev,
            "L_exact_fraction": cert4.exact_lower_bound_fraction,
            "verified": cert4.verified,
            "gap_mev": max(0.0, best_e4 - cert4.exact_lower_per_site_mev),
            "rel_gap_pct": _rel_gap_pct(best_e4, cert4.exact_lower_per_site_mev, offset_ps4),
            **_extract_gpu_and_iso_fields(ev4),
        }
        if pid.startswith("CrSBr"):
            row4["neel_Ly"] = float(abs(neel_vec[1]))
        else:
            row4["neel_Lz"] = float(abs(neel_vec[2]))
        new_m4.append(row4)
        print(
            f"  [Mode4] {pid:28s} E_f4s={ev4['flow4spin_best_mev']:10.4f} | L_ex={cert4.exact_lower_per_site_mev:10.4f} "
            f"| neel={row4.get('neel_Ly', row4.get('neel_Lz', 0.0)):.4f} | Mz={m_vec[2]:+.4f}",
            flush=True,
        )
    ef["mode4_dft_afm"] = new_m4

    # 4d. Mode 2 tilt sweep (equal rbb_steps=200!)
    new_m2_tilt = []
    for idx_t, th_deg in enumerate((0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)):
        b_mag = 0.50
        th = np.radians(th_deg)
        b_vec_t = np.array([b_mag * np.sin(th), 0.0, b_mag * np.cos(th)], dtype=np.float64)
        pt = build_chiral_skyrmion_2d(24, 24, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.0, dmi_type="neel")
        pt.B[:] = b_vec_t
        evt = _eval_fair_equal_k(pt, proposal, num_samples=args.num_samples, rbb_steps=200, seed=90 + idx_t, run_lbfgs=False)
        sdpt = solve_tensor_periodic_sdp(pt)
        certt = certify_tensor_dual(pt, sdpt.dual_lam, sdpt.dual_mu)
        s_grid_t = evt["best_spins"].reshape(24, 24, 3)
        shape_t = _skyrmion_shape_metrics(s_grid_t)
        m_v = np.mean(evt["best_spins"], axis=0)
        new_m2_tilt.append(
            {
                "problem_id": f"Chiral2D_neel_24x24_tilt_{int(th_deg)}deg",
                "theta_deg": th_deg,
                "B_mag_mev": b_mag,
                "n_sites": pt.n_sites,
                "num_samples_K": args.num_samples,
                "rbb_steps": 200,
                "B_vec": [float(x) for x in b_vec_t],
                "flow_s": evt["flow_s"],
                "polish_s": evt["polish_s"],
                "rbb_s": evt["rbb_s"],
                "e_flow_pure_min_mev": evt["flow4spin_pure_best_mev"],
                "e_flow_pure_median_mev": evt["flow4spin_pure_median_mev"],
                "e_flow4spin_polished_mev": evt["flow4spin_best_mev"],
                "e_flow4spin_median_mev": evt["flow4spin_median_mev"],
                "e_rbb_best_mev": evt["rbb_best_mev"],
                "e_rbb_median_mev": evt["rbb_median_mev"],
                "mx": float(m_v[0]),
                "my": float(m_v[1]),
                "mz": float(m_v[2]),
                "m_norm": float(np.linalg.norm(m_v)),
                "Q": evt["flow4spin_Q"],
                "aspect_ratio": shape_t["aspect_ratio"],
                "eccentricity": shape_t["eccentricity"],
                "major_angle_deg": shape_t["major_angle_deg"],
                "L_sdp_mev": sdpt.lower_bound_per_site_mev,
                "L_exact_mev": certt.exact_lower_per_site_mev,
                "L_exact_fraction": certt.exact_lower_bound_fraction,
                "verified": certt.verified,
                "gap_mev": max(0.0, evt["flow4spin_best_mev"] - certt.exact_lower_per_site_mev),
                **_extract_gpu_and_iso_fields(evt),
            }
        )
    ef["mode2_tilt_sweep"] = new_m2_tilt

    # 4e. Mode 5 Inhomogeneous Spatial Fields (save BOTH Bz_grad_profile AND Bz_tweezers_28x28!)
    p_grad = build_chiral_skyrmion_2d(36, 24, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.0, dmi_type="neel")
    bz_prof = np.linspace(0.02, 0.92, 36, dtype=np.float64)
    ef_arrays["Bz_grad_profile"] = bz_prof
    b_grad_grid = np.zeros((36, 24, 3), dtype=np.float64)
    b_grad_grid[:, :, 2] = bz_prof[:, None]
    p_grad.B[:] = b_grad_grid.reshape(-1, 3)
    ev_grad = _eval_fair_equal_k(p_grad, proposal, num_samples=args.num_samples, rbb_steps=200, seed=120, run_lbfgs=False)
    ef_arrays["S_grad_36x24"] = ev_grad["best_spins"].reshape(36, 24, 3).astype(np.float64)
    m_grad = np.mean(ev_grad["best_spins"], axis=0)

    centers = [[9.0, 9.0], [19.0, 9.0], [14.0, 19.0]]
    p_tw = build_chiral_skyrmion_2d(28, 28, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.0, dmi_type="neel")
    xs_tw, ys_tw = np.meshgrid(np.arange(28, dtype=np.float64), np.arange(28, dtype=np.float64), indexing="ij")
    bz_tw = np.full((28, 28), 0.72, dtype=np.float64)
    for cx, cy in centers:
        dx_tw = np.minimum(np.abs(xs_tw - float(cx)), 28.0 - np.abs(xs_tw - float(cx)))
        dy_tw = np.minimum(np.abs(ys_tw - float(cy)), 28.0 - np.abs(ys_tw - float(cy)))
        bz_tw -= 0.95 * np.exp(-(dx_tw**2 + dy_tw**2) / (2.0 * 2.2**2))
    ef_arrays["Bz_tweezers_28x28"] = bz_tw.astype(np.float64)
    b_tw_grid = np.zeros((28, 28, 3), dtype=np.float64)
    b_tw_grid[:, :, 2] = bz_tw
    p_tw.B[:] = b_tw_grid.reshape(-1, 3)
    ev_tw = _eval_fair_equal_k(p_tw, proposal, num_samples=args.num_samples, rbb_steps=200, seed=121, run_lbfgs=False)
    ef_arrays["S_tweezers_28x28"] = ev_tw["best_spins"].reshape(28, 28, 3).astype(np.float64)
    m_tw = np.mean(ev_tw["best_spins"], axis=0)

    ef["mode5_inhomogeneous"] = {
        "gradient_strip_36x24": {
            "problem_id": "chiral_grad_strip_36x24",
            "n_sites": p_grad.n_sites,
            "num_samples_K": args.num_samples,
            "rbb_steps": 200,
            "flow_s": ev_grad["flow_s"],
            "polish_s": ev_grad["polish_s"],
            "rbb_s": ev_grad["rbb_s"],
            "e_flow_pure_min_mev": ev_grad["flow4spin_pure_best_mev"],
            "e_flow_pure_median_mev": ev_grad["flow4spin_pure_median_mev"],
            "e_flow4spin_polished_mev": ev_grad["flow4spin_best_mev"],
            "e_flow4spin_median_mev": ev_grad["flow4spin_median_mev"],
            "e_rbb_best_mev": ev_grad["rbb_best_mev"],
            "e_rbb_median_mev": ev_grad["rbb_median_mev"],
            "mx": float(m_grad[0]),
            "my": float(m_grad[1]),
            "mz": float(m_grad[2]),
            "m_norm": float(np.linalg.norm(m_grad)),
            "L_exact_mev": None,
            "verified": None,
            "gap_mev": None,
            **_extract_gpu_and_iso_fields(ev_grad),
        },
        "tweezers_triad_28x28": {
            "problem_id": "chiral_tweezers_triad_28x28",
            "n_sites": p_tw.n_sites,
            "num_samples_K": args.num_samples,
            "rbb_steps": 200,
            "centers": centers,
            "flow_s": ev_tw["flow_s"],
            "polish_s": ev_tw["polish_s"],
            "rbb_s": ev_tw["rbb_s"],
            "e_flow_pure_min_mev": ev_tw["flow4spin_pure_best_mev"],
            "e_flow_pure_median_mev": ev_tw["flow4spin_pure_median_mev"],
            "e_flow4spin_polished_mev": ev_tw["flow4spin_best_mev"],
            "e_flow4spin_median_mev": ev_tw["flow4spin_median_mev"],
            "e_rbb_best_mev": ev_tw["rbb_best_mev"],
            "e_rbb_median_mev": ev_tw["rbb_median_mev"],
            "mx": float(m_tw[0]),
            "my": float(m_tw[1]),
            "mz": float(m_tw[2]),
            "m_norm": float(np.linalg.norm(m_tw)),
            "Q": ev_tw["flow4spin_Q"],
            "L_exact_mev": None,
            "verified": None,
            "gap_mev": None,
            **_extract_gpu_and_iso_fields(ev_tw),
        },
    }
    store.write_npz("data/figure_data/external_field_arrays.npz", ef_arrays, producer=producer, checkpoint_path=ckpt_path)

    for sec_key in ("mode1_bz_sweep", "mode23_showcase", "mode4_dft_afm", "mode2_tilt_sweep", "mode5_inhomogeneous"):
        sec = ef.get(sec_key)
        rows = sec if isinstance(sec, list) else (list(sec.values()) if isinstance(sec, dict) else [])
        for r in rows:
            if isinstance(r, dict) and ("e_rbb_median_mev" in r or "rbb_median_mev" in r):
                if "e_flow4spin_median_mev" not in r:
                    raise RuntimeError(f"Missing computed e_flow4spin_median_mev in {sec_key}: {r.get('problem_id')}")
    store.write_json("data/figure_data/external_field_summary.json", ef, producer=producer, checkpoint_path=ckpt_path)

    # ------------------------------------------------------------------
    # 5. Fresh benchmark_suite.json (ALL 9/9 rows recomputed cleanly, equal rbb_steps=200!)
    # ------------------------------------------------------------------
    print("[VerifiedBenchmarks] Recomputing benchmark_suite.json (9/9 systems)...", flush=True)
    bs_specs = [
        ("in_dist", "Chiral2D_neel 16x16 (true SkX)", "Chiral2D_neel_16x16", build_chiral_skyrmion_2d(16, 16, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel"), 4),
        ("in_dist", "Chiral2D_bloch 16x16 (Spiral/SkX)", "Chiral2D_bloch_16x16", build_chiral_skyrmion_2d(16, 16, J_fm=1.0, D=0.6, Kz=0.15, Bz=0.10, dmi_type="bloch"), 4),
        ("in_dist", "Pd/Fe/Ir(111) 16x16 (Bz=2.0)", "PdFeIr_16x16", build_pd_fe_ir111(16, 16, Bz=2.0), 4),
        ("in_dist", "Kagome AFM+DMI 6x6 (N=108)", "kagome_6x6", _build_kagome_afm_dmi(6, 6, j_afm=1.0, dm_z=0.15), 4),
        ("ood_scale", "Chiral2D_neel 48x48 (N=2,304, true SkX)", "Chiral2D_neel_48x48", build_chiral_skyrmion_2d(48, 48, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel"), 4),
        ("ood_scale", "Chiral2D_neel 64x64 (N=4,096, true SkX)", "Chiral2D_neel_64x64", build_chiral_skyrmion_2d(64, 64, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel"), 4),
        ("ood_scale", "Chiral2D_neel 128x128 (N=16,384, true SkX)", "Chiral2D_neel_128x128", build_chiral_skyrmion_2d(128, 128, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel"), 1),
        ("ood_scale", "Pd/Fe/Ir(111) 36x36 (N=1,296)", "PdFeIr_36x36", build_pd_fe_ir111(36, 36, Bz=2.0), 4),
        ("ood_scale", "Kagome AFM+DMI 12x12 (N=432)", "kagome_12x12", _build_kagome_afm_dmi(12, 12, j_afm=1.0, dm_z=0.15), 4),
    ]
    bs_rows = []
    for idx_b, (suite_tag, lbl, pid, prob_b, k_eval) in enumerate(bs_specs):
        sdp_b = solve_tensor_periodic_sdp(prob_b)
        cert_b = certify_tensor_dual(prob_b, sdp_b.dual_lam, sdp_b.dual_mu)
        ev_b = _eval_fair_equal_k(prob_b, proposal, num_samples=k_eval, rbb_steps=200, seed=500 + idx_b, run_lbfgs=False)
        bs_rows.append(
            {
                "suite": suite_tag,
                "label": lbl,
                "problem_id": pid,
                "n_sites": prob_b.n_sites,
                "n_edges": int(len(prob_b.u)),
                "repeat": list(prob_b.repeat),
                "basis_size": prob_b.basis_size,
                "device": str(args.device),
                "checkpoint_sha256": ckpt_sha,
                "num_samples_K": k_eval,
                "rbb_steps": 200,
                "sdp_lb_mev": float(sdp_b.lower_bound_per_site_mev),
                "L_exact_mev": float(cert_b.exact_lower_per_site_mev),
                "sdp_time_s": float(sdp_b.solve_s),
                "exact_verified": bool(cert_b.verified),
                "flow4spin_pure": {
                    "energy_mev": ev_b["flow4spin_pure_best_mev"],
                    "median_mev": ev_b["flow4spin_pure_median_mev"],
                    "gap_mev": max(0.0, ev_b["flow4spin_pure_best_mev"] - cert_b.exact_lower_per_site_mev),
                    "time_s": ev_b["flow_s"],
                    "Q": ev_b["flow4spin_pure_Q"],
                },
                "flow4spin_polish": {
                    "energy_mev": ev_b["flow4spin_best_mev"],
                    "median_mev": ev_b["flow4spin_median_mev"],
                    "gap_mev": max(0.0, ev_b["flow4spin_best_mev"] - cert_b.exact_lower_per_site_mev),
                    "time_s": ev_b["flow4spin_s"],
                    "polish_s": ev_b["polish_s"],
                    "Q": ev_b["flow4spin_Q"],
                },
                "riemannian_bb": {
                    "energy_mev": ev_b["rbb_best_mev"],
                    "median_mev": ev_b["rbb_median_mev"],
                    "gap_mev": max(0.0, ev_b["rbb_best_mev"] - cert_b.exact_lower_per_site_mev),
                    "time_s": ev_b["rbb_s"],
                    "Q": ev_b["rbb_Q"],
                },
                **_extract_gpu_and_iso_fields(ev_b),
            }
        )
    store.write_json("data/figure_data/benchmark_suite.json", bs_rows, producer=producer, checkpoint_path=ckpt_path)

    # ------------------------------------------------------------------
    # 5c. Fresh ultralarge_scaling.json (ALL 13/13 cases live, exact t_flow + t_pol == t_total!)
    # ------------------------------------------------------------------
    print("[VerifiedBenchmarks] Recomputing ultralarge_scaling.json (13/13 cases)...", flush=True)
    ul_specs: list[tuple[str, TensorSpinProblem, int, int]] = [
        ("Bloch_16x16", build_chiral_skyrmion_2d(16, 16, J_fm=1.0, D=0.6, Kz=0.15, Bz=0.10, dmi_type="bloch"), 4, 80),
        ("Spiral_16x16", build_chiral_skyrmion_2d(16, 16, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.0, dmi_type="neel"), 4, 80),
        ("PdFeIr_16x16", build_pd_fe_ir111(16, 16, Bz=2.0), 4, 80),
        ("EAGlass_16x16", _build_ea_spinglass_2d(16, 16, seed=101), 4, 80),
        ("Bloch_48x48", build_chiral_skyrmion_2d(48, 48, J_fm=1.0, D=0.6, Kz=0.15, Bz=0.10, dmi_type="bloch"), 4, 80),
        ("Spiral_48x48", build_chiral_skyrmion_2d(48, 48, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.0, dmi_type="neel"), 4, 80),
        ("EAGlass_48x48", _build_ea_spinglass_2d(48, 48, seed=102), 4, 80),
        ("PdFeIr_36x36", build_pd_fe_ir111(36, 36, Bz=2.0), 4, 80),
        ("PdFeIr_64x64", build_pd_fe_ir111(64, 64, Bz=2.0), 1, 80),
        ("Chiral3D_16c", _build_chiral_3d(16, j_fm=1.0, d_val=0.65, kz=0.0, bz=0.25), 2, 80),
        ("Neel_128x128", build_chiral_skyrmion_2d(128, 128, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel"), 1, 80),
        ("Neel_512x512", build_chiral_skyrmion_2d(512, 512, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel"), 1, 80),
        ("DenseDFT_2048_d250", _build_dense_random_dft(2048, 250, seed=202), 2, 80),
    ]
    ul_cases: dict[str, Any] = {}
    wins_raw, wins_pol = 0, 0
    for idx_u, (cname, prob_u, k_u, pol_u) in enumerate(ul_specs):
        ev_u = _eval_fair_equal_k(prob_u, proposal, num_samples=k_u, rbb_steps=pol_u, seed=600 + idx_u, run_lbfgs=False)
        if ev_u["flow4spin_pure_best_mev"] <= ev_u["rbb_best_mev"]:
            wins_raw += 1
        if ev_u["flow4spin_best_mev"] <= ev_u["rbb_best_mev"]:
            wins_pol += 1
        f4s_rec: dict[str, Any] = {
            "n_sites": prob_u.n_sites,
            "n_edges": int(len(prob_u.u)),
            "num_samples": k_u,
            "polish_steps": pol_u,
            "e_raw": ev_u["flow4spin_pure_best_mev"],
            "e_pure": ev_u["flow4spin_pure_best_mev"],
            "e_pol": ev_u["flow4spin_best_mev"],
            "E_ps": ev_u["flow4spin_best_mev"],
            "e_rbb_equalK": ev_u["rbb_best_mev"],
            "t_flow": ev_u["flow_s"],
            "t_pol": ev_u["polish_s"],
            "t_total": ev_u["flow_s"] + ev_u["polish_s"],
            "time_s": ev_u["flow_s"] + ev_u["polish_s"],
            "t_rbb": ev_u["rbb_s"],
            "vram_mib": ev_u["flow4spin_vram_mib"],
            "Q": ev_u["flow4spin_Q"],
            "recomputed_with_live_ckpt": True,
            **_extract_gpu_and_iso_fields(ev_u),
        }
        if cname == "PdFeIr_64x64":
            f4s_rec["Bz"] = 2.0
        if cname == "Neel_512x512":
            f4s_rec["Bz"] = 0.45
            f4s_rec["batch_strategy"] = "single_seed_K1_fast_eval"
        ul_cases[cname] = {"flow4spin": f4s_rec}
        print(
            f"  [UL] {cname:20s} N={prob_u.n_sites:7d} t_flow={f4s_rec['t_flow']:.3f}s t_pol={f4s_rec['t_pol']:.3f}s "
            f"vram={f4s_rec['vram_mib']:.1f}MiB E_pol={f4s_rec['e_pol']:.4f} Q={f4s_rec['Q']:.1f}",
            flush=True,
        )
    ul_doc = {
        "checkpoint_sha256": ckpt_sha,
        "device": str(args.device),
        "host": "cuda_single_gpu_node" if str(args.device).startswith("cuda") else "cpu_node",
        "wins_raw": wins_raw,
        "wins_pol": wins_pol,
        "cases": ul_cases,
    }
    store.write_json("data/figure_data/ultralarge_scaling.json", ul_doc, producer=producer, checkpoint_path=ckpt_path)

    # ------------------------------------------------------------------
    # 5d. Fresh boundary_scaling.json (9 scale_2d sizes + 8 ood_physics systems, ZERO leaked VRAM!)
    # ------------------------------------------------------------------
    _recompute_boundary_scaling(proposal, store, producer, ckpt_path, ckpt_sha, str(args.device))

    # ------------------------------------------------------------------
    # 5e. Live Flow4Spin SO(3) Ablations
    # ------------------------------------------------------------------
    _run_v3_ablations(proposal, store, producer, ckpt_path, ckpt_sha, str(args.device), num_samples=args.num_samples)

    # ------------------------------------------------------------------
    # 5f. Optional Clean Pd/Fe/Ir(111) Size-Scaling Ladder (16^2 -> 128^2)
    # ------------------------------------------------------------------
    if args.include_clean_pdfeir_scaling:
        _run_pdfeir_size_scaling(proposal, store, producer, ckpt_path, ckpt_sha, str(args.device))

    # Sync newly trained checkpoint train_log.json -> data/figure_data/flow4spin_train_log.json when available
    live_train_log = ckpt_path.with_suffix(".train_log.json")
    tl_rel = "data/figure_data/flow4spin_train_log.json"
    tl_fp = REPO_ROOT / tl_rel
    if live_train_log.exists():
        tlog = json.loads(live_train_log.read_text(encoding="utf-8"))
        tlog["checkpoint_sha256"] = ckpt_sha
        store.write_json(tl_rel, tlog, producer=producer, checkpoint_path=ckpt_path)
    elif tl_fp.exists():
        tlog = json.loads(tl_fp.read_text(encoding="utf-8"))
        if tlog.get("checkpoint_sha256") == ckpt_sha:
            store.register_existing_artifact(
                tl_rel,
                producer=producer,
                checkpoint_path=ckpt_path,
                metadata={"role": "live_checkpoint_train_log"},
            )
        else:
            store.register_existing_artifact(
                tl_rel,
                producer=producer,
                checkpoint_path=None,
                metadata={"status": "static_auxiliary_preexisting_locked_readonly"},
                is_static_auxiliary=True,
            )

    # ------------------------------------------------------------------
    # 6. Register static auxiliary reference files with is_static_auxiliary=True
    #    (records checkpoint_sha256=None to keep reference inputs separate from model outputs)
    # ------------------------------------------------------------------
    for rel in EXPLICIT_STATIC_AUXILIARY_DATA:
        fp = REPO_ROOT / rel
        if fp.exists():
            store.register_existing_artifact(
                rel,
                producer=producer,
                checkpoint_path=None,
                metadata={"status": "static_auxiliary_preexisting_locked_readonly"},
                is_static_auxiliary=True,
            )

    print("[VerifiedBenchmarks] ALL verified datasets freshly recomputed, SHA256-registered, and locked OS read-only!", flush=True)


if __name__ == "__main__":
    main()
