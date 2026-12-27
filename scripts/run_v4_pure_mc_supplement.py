#!/usr/bin/env python3
"""
Flow4Spin v4 Standard Sequential SA-MC+OR Supplement (Coloring-Free, No Terminal Polish).

Supplements the Flow4Spin (16-step ODE & + R-LBFGS), GPU RBB 500, and GPU R-LBFGS 500 datasets
from identical CUDA S0 ~ Unif(S^2)^N draws:
  - Compiled-C sequential single-spin Metropolis + over-relaxation SA-MC
    (Metropolis 1953; Kirkpatrick 1983; Buhrandt & Fritz 2013):
      * Arbitrary CSR graph, zero lattice coloring
      * No appended R-LBFGS / RBB polish
      * Deep logarithmic cooling schedule T_start = 1.5 * E_scale -> T_end = 1e-4 * E_scale
      * n_sweeps in {350, 3000}, n_or_per_sweep = 2
      * wall_budget_s = 360000.0 (100% completion)
  - Also supplements GPU RBB 500 on Suite A2 (3x 48^2 vac) and extended multi-trajectory
    fcc-Pd/Fe/Ir(111) pinning (48^2 & 72^2) so every panel uses the same 5-way hierarchy
    (Flow4Spin, RBB 500, R-LBFGS 500, SA-MC 350/3k, and Flow4Spin + R-LBFGS).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

V4_ROOT = Path(os.environ.get("V4_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(V4_ROOT / "src"))
sys.path.insert(0, str(V4_ROOT / "scripts"))

import numpy as np
import torch

from build_dataset_v4_certified import (
    berg_luscher_charge_map_2d,
    build_frust_tri_j1j2j3,
    gpu_multicolor_samc_or,
    sample_uniform_s2,
    sha256_file,
)
from flow4spin.neural.network import (
    SpinFlowNet,
    integrate_spin_flow,
    problem_to_torch_graph,
    torch_energy_per_site,
)
from flow4spin.neural.polish import polish_riemannian_torch, polish_rlbfgs_torch
from flow4spin.provenance.rw_guard import VerifiedDataStore
from flow4spin.tensor.datasets import build_pd_fe_ir111
from flow4spin.tensor.schema import TensorSpinProblem
from run_v4_disordered_benchmarks import (
    apply_quenched_pinning_disorder,
    apply_quenched_vacancies,
    build_9color_tri,
)


def resolve_or_compile_c_samc_lib(so_arg: str | None) -> Path:
    if so_arg:
        p = Path(so_arg).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Shared library not found: {p}")
        return p
    c_src = V4_ROOT / "scripts/c_baselines/std_samc_or.c"
    out_so = Path(tempfile.gettempdir()) / "libstd_samc_or.so"
    if not out_so.exists() or out_so.stat().st_mtime < c_src.stat().st_mtime:
        cmd = ["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", str(c_src), "-o", str(out_so), "-lm"]
        subprocess.run(cmd, check=True)
    return out_so


def load_c_samc_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.total_energy_per_site_c.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.total_energy_per_site_c.restype = ctypes.c_double

    lib.run_standard_samc_or.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.c_double,
    ]
    lib.run_standard_samc_or.restype = ctypes.c_int
    return lib


def build_csr_from_problem(prob: TensorSpinProblem) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    N = int(prob.n_sites)
    u = np.asarray(prob.u, dtype=np.int64)
    v = np.asarray(prob.v, dtype=np.int64)
    J64 = np.asarray(prob.J, dtype=np.float64)

    dst = np.concatenate([u, v], axis=0)
    src = np.concatenate([v, u], axis=0)
    J_dir = np.concatenate([J64, np.transpose(J64, (0, 2, 1))], axis=0)

    order = np.argsort(dst, kind="mergesort")
    dst_s = dst[order]
    src_s = np.ascontiguousarray(src[order], dtype=np.int32)
    J_s = np.ascontiguousarray(J_dir[order], dtype=np.float64)

    counts = np.bincount(dst_s, minlength=N)
    row_ptr = np.zeros(N + 1, dtype=np.int64)
    row_ptr[1:] = np.cumsum(counts)
    row_ptr = np.ascontiguousarray(row_ptr, dtype=np.int64)

    K_mat = np.ascontiguousarray(prob.on_site_anisotropy_matrices(), dtype=np.float64)
    B_vec = np.ascontiguousarray(prob.B, dtype=np.float64)
    return row_ptr, src_s, J_s, K_mat, B_vec


def sync_t(dev: torch.device) -> float:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return time.perf_counter()


def reset_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def summarize_np(energies: np.ndarray, S_all: np.ndarray, L: int, vac_mask: np.ndarray | None = None) -> dict[str, Any]:
    arr = np.asarray(energies, dtype=np.float64)
    bi = int(np.argmin(arr))
    S_best = np.asarray(S_all[bi], dtype=np.float64).reshape(L, L, 3)
    rho = berg_luscher_charge_map_2d(S_best)
    if vac_mask is not None:
        vm = np.asarray(vac_mask, dtype=bool).reshape(L, L)
        active = ~(vm | np.roll(vm, -1, axis=0) | np.roll(vm, -1, axis=1) | np.roll(np.roll(vm, -1, axis=0), -1, axis=1))
        rho = np.where(active, rho, 0.0)
    q_net = float(np.sum(rho))
    q_pos = float(np.sum(rho[rho > 0.0]))
    q_neg = float(np.sum(rho[rho < 0.0]))
    N = float(L * L)
    return {
        "best_mev": float(arr[bi]),
        "median_mev": float(np.median(arr)),
        "mean_mev": float(np.mean(arr)),
        "std_mev": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "all_mev": [float(x) for x in arr],
        "Q_net": q_net,
        "Q_pos": q_pos,
        "Q_neg": q_neg,
        "rho_pos_per_1k": float(q_pos / N * 1000.0),
    }


@torch.no_grad()
def run_pure_c_samc(
    lib: ctypes.CDLL,
    prob: TensorSpinProblem,
    energy_scale: float,
    S0_gpu: torch.Tensor,
    *,
    n_sweeps: int,
    eval_seed: int,
    budget_s: float = 360000.0,
    graph_for_verify=None,
    return_spins: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], np.ndarray]:
    """Run strictly standalone compiled-C sequential SA-MC+OR (no terminal polish, 100% completion)."""
    K, N, _ = S0_gpu.shape
    L = int(prob.repeat[0])
    vac_mask = np.asarray(prob.metadata["vac_mask"], dtype=bool) if "vac_mask" in prob.metadata else None
    row_ptr, col_idx, J_dir, K_mat, B_vec = build_csr_from_problem(prob)

    e_sc = max(float(energy_scale), 1e-3)
    T_start = 1.5 * e_sc
    T_end = 1e-4 * e_sc  # Deep quench (~0.05 K) so standalone SA-MC cools cleanly without R-LBFGS post-processing

    S_np = np.ascontiguousarray(S0_gpu.detach().cpu().numpy(), dtype=np.float64)

    # Exact energy parity check when FLOW4SPIN_TEST=on
    if os.environ.get("FLOW4SPIN_TEST", "").lower() == "on" and graph_for_verify is not None:
        e_c0 = lib.total_energy_per_site_c(
            N,
            row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            col_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            J_dir.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            K_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            B_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            S_np[0].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        e_pt0 = float(torch_energy_per_site(graph_for_verify, S0_gpu[:1].to(dtype=torch.float64), include_offset=True)[0].item())
        assert abs(e_c0 - e_pt0) < 1e-9, f"C vs PyTorch init energy mismatch: {e_c0} vs {e_pt0}"

    seed_off = 101 if n_sweeps == 350 else 202
    t0 = time.perf_counter()
    done = lib.run_standard_samc_or(
        K,
        N,
        row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        col_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        J_dir.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        K_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        B_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        S_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_sweeps,
        2,
        T_start,
        T_end,
        ctypes.c_uint64(eval_seed + seed_off),
        ctypes.c_double(budget_s),
    )
    t_mc = time.perf_counter() - t0
    assert done == n_sweeps, f"Expected full completion ({n_sweeps} sweeps), got {done}!"

    # Evaluate exact double-precision terminal energy of standalone SA-MC state (no R-LBFGS post-processing)
    e_vec = np.empty(K, dtype=np.float64)
    for k in range(K):
        e_vec[k] = lib.total_energy_per_site_c(
            N,
            row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            col_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            J_dir.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            K_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            B_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            S_np[k].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )

    res = {
        "status": "completed",
        "polished": False,
        "sweeps": int(n_sweeps),
        "n_or_per_sweep": 2,
        "T_start_mev": float(T_start),
        "T_end_mev": float(T_end),
        "time_s": float(t_mc),
        **summarize_np(e_vec, S_np, L, vac_mask),
    }
    del row_ptr, col_idx, J_dir, K_mat, B_vec
    if return_spins:
        return res, S_np
    del S_np
    gc.collect()
    return res


@torch.no_grad()
def run_pure_rbb_500(graph, S0_gpu: torch.Tensor, L: int, vac_mask: np.ndarray | None = None) -> dict[str, Any]:
    reset_vram()
    dev = S0_gpu.device
    t0 = sync_t(dev)
    S_rbb, e_rbb = polish_riemannian_torch(graph, S0_gpu, max_steps=500, precision="float32")
    t_rbb = sync_t(dev) - t0
    pk = torch.cuda.max_memory_allocated() / (1024**2) if dev.type == "cuda" else 0.0
    res = {
        "time_s": float(t_rbb),
        "peak_vram_mib": float(pk),
        **summarize_np(e_rbb.detach().cpu().numpy(), S_rbb.detach().cpu().numpy(), L, vac_mask),
    }
    del S_rbb, e_rbb
    return res


def _merge_mc_into_target(target_path: Path, mc_rows: list[dict[str, Any]]) -> None:
    """Merge pure_mc_350 / pure_mc_3k rows into a v4_mesoscopic_scaling JSON to produce v2 schema."""
    doc = json.loads(target_path.read_text(encoding="utf-8"))
    by_l = {int(r["L"]): r for r in mc_rows}
    for s in doc.get("scales", []):
        l_val = int(s["L"])
        if l_val in by_l:
            s["pure_mc_350"] = by_l[l_val]["pure_mc_350"]
            s["pure_mc_3k"] = by_l[l_val]["pure_mc_3k"]
    doc["schema"] = "flow4spin-v4-mesoscopic-scaling-v2"
    target_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


@torch.no_grad()
def run_parity_supplement(
    lib: ctypes.CDLL,
    dev: torch.device,
    ckpt_path: Path,
    out_path: Path,
    scales_str: str,
    budget_s: float,
) -> None:
    """Run same-hardware GPU/CPU parity supplement:
      1. Post-processing parity: CPU SA-MC 350 + 300-step float64 GPU R-LBFGS
         on pinning scales (48^2..1500^2) and Suite A2/B (3x 48^2 vac + 48^2/72^2 pin).
      2. Same-GPU specialized baseline: 9-color GPU SA-MC+OR (iso-Flow4Spin wall-clock,
         350 sweeps, and 3000 sweeps; both standalone and + 300-step float64 R-LBFGS).
      3. Single-core reference check: 48^2 pinning with K=1 (strictly 1 CPU thread).
    """
    ckpt_sha = sha256_file(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    cfg = dict(ckpt["model_config"])
    cfg.pop("use_spectral", None)
    model = SpinFlowNet(**cfg).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Load reference Flow4Spin ODE wall-clock times from locked v4_mesoscopic_scaling.json
    meso_ref = json.loads((V4_ROOT / "data/figure_data/v4_mesoscopic_scaling.json").read_text(encoding="utf-8"))
    flow_ref_s = {int(s["L"]): float(s["f4s_pure"]["flow_s"]) for s in meso_ref["scales"]}

    # Warmup GPU model & R-LBFGS
    gw = problem_to_torch_graph(build_pd_fe_ir111(12, 12, Bz=2.0), topk_edges=24, device=dev)
    sw = sample_uniform_s2((2, gw.n_sites), device=dev, dtype=torch.float32, gen=torch.Generator(device=dev).manual_seed(0))
    _ = integrate_spin_flow(model, gw, sw, num_steps=4)
    _ = polish_rlbfgs_torch(gw, sw, max_steps=5, precision="float64")
    del gw, sw
    reset_vram()

    pairs = [(int(x.split(":")[0]), int(x.split(":")[1])) for x in scales_str.split(",")]
    meso_rows: list[dict[str, Any]] = []
    for L, K in pairs:
        print(f"\n=== [PARITY | MESO] L={L}^2 (N={L*L:,}, K={K}) ===", flush=True)
        base = build_pd_fe_ir111(L, L, Bz=2.0)
        prob = apply_quenched_pinning_disorder(base, seed=5200 + L)
        del base
        gc.collect()
        colors = build_9color_tri(prob)
        graph = problem_to_torch_graph(prob, topk_edges=24, device=dev)
        e_scale = float(graph.energy_scale)
        eval_seed = 7000 + L
        S0 = sample_uniform_s2((K, prob.n_sites), device=dev, dtype=torch.float32, gen=torch.Generator(device=dev).manual_seed(eval_seed))

        # (1) CPU SA-MC 350 + 300-step float64 GPU R-LBFGS (post-processing parity)
        mc350_raw, S_mc350_np = run_pure_c_samc(
            lib, prob, e_scale, S0, n_sweeps=350, eval_seed=eval_seed, budget_s=budget_s, graph_for_verify=None, return_spins=True
        )
        reset_vram()
        S_mc350_t = torch.from_numpy(S_mc350_np).to(device=dev, dtype=torch.float64)
        t_p0 = sync_t(dev)
        S_p, e_p = polish_rlbfgs_torch(graph, S_mc350_t, max_steps=300, precision="float64")
        t_p = sync_t(dev) - t_p0
        cpu_mc350_rlb = {
            "status": "completed",
            "sweeps": 350,
            "samc_s": float(mc350_raw["time_s"]),
            "polish_s": float(t_p),
            "total_s": float(mc350_raw["time_s"] + t_p),
            "peak_vram_mib": float(torch.cuda.max_memory_allocated() / (1024**2)),
            **summarize_np(e_p.detach().cpu().numpy(), S_p.detach().cpu().numpy(), L),
        }
        del S_mc350_np, S_mc350_t, S_p, e_p
        reset_vram()
        print(
            f"  [CPU SA-MC 350 + R-LBFGS] mean={cpu_mc350_rlb['mean_mev']:.4f} (best={cpu_mc350_rlb['best_mev']:.4f}) | "
            f"t={cpu_mc350_rlb['total_s']:.2f}s (mc={cpu_mc350_rlb['samc_s']:.2f}s + rlb={t_p:.2f}s)",
            flush=True,
        )

        # (2) Same-GPU 9-color SA-MC+OR (50, 350, 3000 sweeps) + 300-step float64 R-LBFGS
        def _eval_gpu_9c_rlb(swp: int, seed_off: int, vac_mask: np.ndarray | None = None) -> dict[str, Any]:
            reset_vram()
            t0 = sync_t(dev)
            S_g = gpu_multicolor_samc_or(colors, graph, S0, n_sweeps=swp, n_or_per_sweep=2, seed=eval_seed + seed_off)
            t_g = sync_t(dev) - t0
            t1 = sync_t(dev)
            S_gp, e_gp = polish_rlbfgs_torch(graph, S_g, max_steps=300, precision="float64")
            t_gp = sync_t(dev) - t1
            pk_mib = float(torch.cuda.max_memory_allocated() / (1024**2))
            out_d: dict[str, Any] = {
                "status": "completed",
                **summarize_np(e_gp.detach().cpu().numpy(), S_gp.detach().cpu().numpy(), L, vac_mask),
                "sweeps": int(swp),
                "samc_s": float(t_g),
                "polish_s": float(t_gp),
                "total_s": float(t_g + t_gp),
                "peak_vram_mib": pk_mib,
            }
            del S_g, S_gp, e_gp
            reset_vram()
            return out_d

        g_50 = _eval_gpu_9c_rlb(50, 51)
        g_350 = _eval_gpu_9c_rlb(350, 101)
        g_3k = _eval_gpu_9c_rlb(3000, 202)
        print(
            f"  [GPU 9c + RLB] 50={g_50['mean_mev']:.4f}({g_50['total_s']:.2f}s) | "
            f"350={g_350['mean_mev']:.4f}({g_350['total_s']:.2f}s) | "
            f"3k={g_3k['mean_mev']:.4f}({g_3k['total_s']:.2f}s)",
            flush=True,
        )

        meso_rows.append(
            {
                "L": L,
                "n_sites": L * L,
                "K": K,
                "eval_seed": eval_seed,
                "cpu_samc_350_rlbfgs": cpu_mc350_rlb,
                "gpu_9color_samc_50_rlbfgs": g_50,
                "gpu_9color_samc_350_rlbfgs": g_350,
                "gpu_9color_samc_3k_rlbfgs": g_3k,
            }
        )
        del prob, graph, S0, colors
        reset_vram()

    # Suite A2 (3x 48^2 10% vac) & Suite B (48^2 K=8, 72^2 K=4 pin) matching locked schema verbatim
    suite_a2_rows: list[dict[str, Any]] = []
    for v_seed, ev_sd in ((1048, 4000), (2048, 4001), (3048, 4002)):
        prob = apply_quenched_vacancies(build_pd_fe_ir111(48, 48, Bz=2.0), frac=0.10, seed=v_seed)
        vac_mask = np.asarray(prob.metadata["vac_mask"], dtype=bool)
        colors = build_9color_tri(prob)
        graph = problem_to_torch_graph(prob, topk_edges=24, device=dev)
        S0 = sample_uniform_s2((8, prob.n_sites), device=dev, dtype=torch.float32, gen=torch.Generator(device=dev).manual_seed(ev_sd))

        def _eval_s(swp: int, soff: int) -> dict[str, Any]:
            t0 = sync_t(dev)
            Sg = gpu_multicolor_samc_or(colors, graph, S0, n_sweeps=swp, n_or_per_sweep=2, seed=ev_sd + soff)
            tg = sync_t(dev) - t0
            t1 = sync_t(dev)
            Sp, ep = polish_rlbfgs_torch(graph, Sg, max_steps=300, precision="float64")
            tp = sync_t(dev) - t1
            res = {**summarize_np(ep.detach().cpu().numpy(), Sp.detach().cpu().numpy(), 48, vac_mask), "sweeps": swp, "samc_s": float(tg), "polish_s": float(tp), "total_s": float(tg + tp)}
            del Sg, Sp, ep
            reset_vram()
            return res

        suite_a2_rows.append({
            "name": prob.problem_id,
            "L": 48,
            "K": 8,
            "eval_seed": ev_sd,
            "gpu_9color_samc_350_rlbfgs": _eval_s(350, 101),
            "gpu_9color_samc_3k_rlbfgs": _eval_s(3000, 202),
        })
        del prob, graph, S0, colors
        reset_vram()

    suite_b_rows: list[dict[str, Any]] = []
    for idx, (nm, L_s, K_ev) in enumerate([("fcc_PdFeIr_48x48", 48, 8), ("fcc_PdFeIr_72x72", 72, 4)]):
        base = build_frust_tri_j1j2j3(nm, L_s, J1=14.4, J2=-2.48, J3=-2.69, D1=1.0, Kz=0.7, Bz=2.0)
        prob = apply_quenched_pinning_disorder(base, seed=5200 + idx)
        ev_sd = 6000 + idx
        colors = build_9color_tri(prob)
        graph = problem_to_torch_graph(prob, topk_edges=24, device=dev)
        e_scale = float(graph.energy_scale)
        S0 = sample_uniform_s2((K_ev, prob.n_sites), device=dev, dtype=torch.float32, gen=torch.Generator(device=dev).manual_seed(ev_sd))
        mc350_raw, S_mc350_np = run_pure_c_samc(lib, prob, e_scale, S0, n_sweeps=350, eval_seed=ev_sd, budget_s=budget_s, graph_for_verify=None, return_spins=True)
        S_mc350_t = torch.from_numpy(S_mc350_np).to(device=dev, dtype=torch.float64)
        t_p0 = sync_t(dev)
        S_p, e_p = polish_rlbfgs_torch(graph, S_mc350_t, max_steps=300, precision="float64")
        t_p = sync_t(dev) - t_p0
        cpu_d = {
            "status": "completed",
            "sweeps": 350,
            "samc_s": float(mc350_raw["time_s"]),
            "polish_s": float(t_p),
            "total_s": float(mc350_raw["time_s"] + t_p),
            "peak_vram_mib": float(torch.cuda.max_memory_allocated() / (1024**2)),
            **summarize_np(e_p.detach().cpu().numpy(), S_p.detach().cpu().numpy(), L_s),
        }
        del S_mc350_np, S_mc350_t, S_p, e_p
        reset_vram()

        def _eval_b(swp: int, soff: int) -> dict[str, Any]:
            t0 = sync_t(dev)
            Sg = gpu_multicolor_samc_or(colors, graph, S0, n_sweeps=swp, n_or_per_sweep=2, seed=ev_sd + soff)
            tg = sync_t(dev) - t0
            t1 = sync_t(dev)
            Sp, ep = polish_rlbfgs_torch(graph, Sg, max_steps=300, precision="float64")
            tp = sync_t(dev) - t1
            res = {**summarize_np(ep.detach().cpu().numpy(), Sp.detach().cpu().numpy(), L_s), "sweeps": swp, "samc_s": float(tg), "polish_s": float(tp), "total_s": float(tg + tp)}
            del Sg, Sp, ep
            reset_vram()
            return res

        suite_b_rows.append({
            "name": prob.problem_id,
            "L": L_s,
            "K": K_ev,
            "eval_seed": ev_sd,
            "cpu_samc_350_rlbfgs": cpu_d,
            "gpu_9color_samc_350_rlbfgs": _eval_b(350, 101),
            "gpu_9color_samc_3k_rlbfgs": _eval_b(3000, 202),
        })
        del prob, graph, S0, colors
        reset_vram()

    try:
        ckpt_label = ckpt_path.relative_to(V4_ROOT).as_posix()
    except ValueError:
        ckpt_label = str(ckpt_path)
    payload = {
        "schema": "flow4spin-v4-parity-supplement-v1",
        "device": torch.cuda.get_device_name(0),
        "checkpoint": ckpt_label,
        "checkpoint_sha256": ckpt_sha,
        "description": "Same-hardware 9-color triangular-lattice GPU SA-MC+OR (+ 300-step float64 R-LBFGS) and post-processing-matched CPU SA-MC 350 + 300-step float64 R-LBFGS parity benchmarks evaluated from identical CUDA S0 initial states and eval_seeds.",
        "meso_pinning_parity": meso_rows,
        "suite_a2_vac48_gpu9c": suite_a2_rows,
        "suite_b_pinning_parity": suite_b_rows,
    }
    try:
        rel_out = out_path.relative_to(V4_ROOT).as_posix()
    except ValueError:
        rel_out = None
    if rel_out is not None and rel_out.startswith("data/figure_data/"):
        store = VerifiedDataStore(repo_root=V4_ROOT)
        store.write_json(
            rel_out,
            payload,
            producer=Path(__file__).resolve(),
            checkpoint_path=ckpt_path,
            metadata={"kind": "parity_supplement", "scales": scales_str},
        )
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== DONE PARITY SUPPLEMENT -> {out_path} ===", flush=True)


run_p002_parity_supplement = run_parity_supplement


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--so", type=str, default=None, help="Optional precompiled libstd_samc_or.so path (auto-compiled if omitted).")
    parser.add_argument("--mode", choices=["meso", "mesoscopic", "suites", "parity_supplement", "p002_parity"], required=True)
    parser.add_argument("--scales", type=str, default="18:4,24:4,48:4,96:4,240:4,480:1,960:1,1500:1")
    parser.add_argument("--ckpt", type=str, default=str(V4_ROOT / "checkpoints/flow4spin_v4_seed42.pt"))
    parser.add_argument("--budget-s", type=float, default=360000.0)
    parser.add_argument("--merge-into", type=str, default=None, help="Optional v4_mesoscopic_scaling JSON to merge pure_mc_350/3k fields into.")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    mode = "meso" if args.mode == "mesoscopic" else args.mode
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA required to guarantee bit-for-bit identical CUDA S0 initial states!"
    lib = load_c_samc_lib(resolve_or_compile_c_samc_lib(args.so))

    out_p = Path(args.out).resolve()
    if mode in ("parity_supplement", "p002_parity"):
        run_parity_supplement(lib, dev, Path(args.ckpt).resolve(), out_p, args.scales, args.budget_s)
        return

    # CUDA warmup for exact RBB timing
    gw = problem_to_torch_graph(build_pd_fe_ir111(12, 12, Bz=2.0), topk_edges=24, device=dev)
    sw = sample_uniform_s2((2, gw.n_sites), device=dev, dtype=torch.float32, gen=torch.Generator(device=dev).manual_seed(0))
    _ = polish_riemannian_torch(gw, sw, max_steps=5, precision="float32")
    del gw, sw
    reset_vram()

    out_p.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    if mode == "meso":
        pairs = [(int(x.split(":")[0]), int(x.split(":")[1])) for x in args.scales.split(",")]
        for L, K in pairs:
            print(f"\n=== [PURE C SA-MC+OR | MESO] L={L}^2 (N={L*L:,}, K={K}) ===", flush=True)
            base = build_pd_fe_ir111(L, L, Bz=2.0)
            prob = apply_quenched_pinning_disorder(base, seed=5200 + L)
            del base; gc.collect()
            graph = problem_to_torch_graph(prob, topk_edges=24, device=dev)
            e_scale = float(graph.energy_scale)
            eval_seed = 7000 + L
            S0 = sample_uniform_s2((K, prob.n_sites), device=dev, dtype=torch.float32, gen=torch.Generator(device=dev).manual_seed(eval_seed))

            mc350 = run_pure_c_samc(lib, prob, e_scale, S0, n_sweeps=350, eval_seed=eval_seed, budget_s=args.budget_s, graph_for_verify=graph)
            print(f"  [SA-MC 350] E={mc350['best_mev']:.4f} (med={mc350['median_mev']:.4f}, t={mc350['time_s']:.2f}s) | rho+={mc350['rho_pos_per_1k']:.3f}/1k", flush=True)

            # Free GPU graph before long 3k sweep so VRAM stays clean
            del graph
            reset_vram()

            mc3k = run_pure_c_samc(lib, prob, e_scale, S0, n_sweeps=3000, eval_seed=eval_seed, budget_s=args.budget_s, graph_for_verify=None)
            print(f"  [SA-MC 3k ] E={mc3k['best_mev']:.4f} (med={mc3k['median_mev']:.4f}, t={mc3k['time_s']:.2f}s) | rho+={mc3k['rho_pos_per_1k']:.3f}/1k", flush=True)

            rows.append({"L": L, "n_sites": L * L, "K": K, "eval_seed": eval_seed, "pure_mc_350": mc350, "pure_mc_3k": mc3k})
            del prob, S0
            gc.collect()
            # Incremental checkpoint save after every scale
            out_p.write_text(json.dumps({"schema": "flow4spin-v4-pure-mc-meso-v1", "budget_s": args.budget_s, "omp_threads": int(os.environ.get("OMP_NUM_THREADS", "10")), "rows": rows}, indent=2))
        if args.merge_into:
            _merge_mc_into_target(Path(args.merge_into).resolve(), rows)
            print(f"Merged pure_mc_350/pure_mc_3k into {args.merge_into}", flush=True)
    else:
        # Suite A2 (3 independent 48^2 vac realizations; Real. 1 uses eval_seed=2048 matching Table S3 Row 4 & Fig. S3c)
        specs: list[tuple[str, TensorSpinProblem, int, int]] = []
        for v_seed, ev_sd in ((1048, 2048), (2048, 4001), (3048, 4002)):
            p = apply_quenched_vacancies(build_pd_fe_ir111(48, 48, Bz=2.0), frac=0.10, seed=v_seed)
            specs.append(("suite_a2", p, 8, ev_sd))
        ood_specs = [
            ("fcc_PdFeIr_48x48", 48, 8, dict(J1=14.4, J2=-2.48, J3=-2.69, D1=1.0, Kz=0.7, Bz=2.0), "pin"),
            ("fcc_PdFeIr_72x72", 72, 4, dict(J1=14.4, J2=-2.48, J3=-2.69, D1=1.0, Kz=0.7, Bz=2.0), "pin"),
        ]
        for idx, (nm, L, K_ev, kw, dtype) in enumerate(ood_specs):
            base = build_frust_tri_j1j2j3(nm, L, **kw)
            p = apply_quenched_vacancies(base, frac=0.10, seed=5100 + idx) if dtype == "vac" else apply_quenched_pinning_disorder(base, seed=5200 + idx)
            specs.append(("suite_b", p, K_ev, 6000 + idx))

        for suite_tag, prob, K_ev, eval_seed in specs:
            L = int(prob.repeat[0])
            vac_mask = np.asarray(prob.metadata["vac_mask"], dtype=bool) if "vac_mask" in prob.metadata else None
            graph = problem_to_torch_graph(prob, topk_edges=24, device=dev)
            e_scale = float(graph.energy_scale)
            S0 = sample_uniform_s2((K_ev, prob.n_sites), device=dev, dtype=torch.float32, gen=torch.Generator(device=dev).manual_seed(eval_seed))

            rbb = run_pure_rbb_500(graph, S0, L, vac_mask)
            mc350 = run_pure_c_samc(lib, prob, e_scale, S0, n_sweeps=350, eval_seed=eval_seed, budget_s=args.budget_s, graph_for_verify=graph)
            mc3k = run_pure_c_samc(lib, prob, e_scale, S0, n_sweeps=3000, eval_seed=eval_seed, budget_s=args.budget_s, graph_for_verify=None)
            print(
                f"  [{suite_tag:8s} | {prob.problem_id:34s}] K={K_ev} | RBB500={rbb['best_mev']:.4f}({rbb['time_s']:.2f}s) | "
                f"PureMC350={mc350['best_mev']:.4f}({mc350['time_s']:.2f}s) | PureMC3k={mc3k['best_mev']:.4f}({mc3k['time_s']:.2f}s)",
                flush=True,
            )
            rows.append({"suite": suite_tag, "name": prob.problem_id, "L": L, "K": K_ev, "eval_seed": eval_seed, "rbb_500": rbb, "pure_mc_350": mc350, "pure_mc_3k": mc3k})
            del prob, graph, S0
            reset_vram()

        out_p.write_text(json.dumps({"schema": "flow4spin-v4-pure-mc-suites-v1", "budget_s": args.budget_s, "omp_threads": int(os.environ.get("OMP_NUM_THREADS", "10")), "rows": rows}, indent=2))

    print(f"\n=== DONE! Saved {out_p} ({len(rows)} entries) ===", flush=True)


if __name__ == "__main__":
    main()
