#!/usr/bin/env python3
"""
Flow4Spin v4 Microscopic-to-Mesoscopic Multi-Algorithm Scaling Benchmark (18^2 -> 1500^2, N = 324 -> 2,250,000).

Evaluates pinning-disordered fcc-Pd/Fe/Ir(111) (J1-J3 + interfacial DMI, z=18, quenched bond/Kz/Bz disorder)
from identical Unif(S^2)^N initial draws across 7 solvers on a single 24 GB RTX 4090 D:
  1. CPU 9-color SA-MC+OR (350 sweeps, vectorized multi-core PyTorch CPU; explicit 120 s wall-clock cap)
  2. GPU RBB (500 steps, float32)
  3. GPU R-LBFGS (500 steps, float64)
  4. GPU 9-color SA-MC+OR (50 sweeps + 300-step float64 R-LBFGS)
  5. GPU 9-color SA-MC+OR (350 sweeps + 300-step float64 R-LBFGS)
  6. GPU 9-color SA-MC+OR (3000 sweeps + 300-step float64 R-LBFGS; explicit 180 s wall-clock cap)
  7. Flow4Spin v4 (16-step pure ODE, + 200-step RBB f32, + 300-step R-LBFGS f64) using frozen checkpoint.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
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
from flow4spin.tensor.datasets import build_pd_fe_ir111
from run_v4_disordered_benchmarks import apply_quenched_pinning_disorder, build_9color_tri


def sync_t(dev: torch.device) -> float:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return time.perf_counter()


def reset_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def summarize_gpu(e_vec: torch.Tensor, S_batch: torch.Tensor, L: int) -> dict[str, Any]:
    arr = e_vec.detach().cpu().numpy().astype(np.float64)
    bi = int(np.argmin(arr))
    S_best = S_batch[bi].detach().cpu().numpy().astype(np.float64).reshape(L, L, 3)
    rho = berg_luscher_charge_map_2d(S_best)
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


def cpu_samc_or_timed(
    colors: list[np.ndarray],
    graph_cpu,
    S0_cpu: torch.Tensor,
    *,
    n_sweeps: int = 350,
    n_or_per_sweep: int = 2,
    seed: int = 0,
    budget_s: float = 120.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    _ = gpu_multicolor_samc_or(colors, graph_cpu, S0_cpu, n_sweeps=5, n_or_per_sweep=n_or_per_sweep, seed=seed)
    t5 = time.perf_counter() - t0
    est_full_s = t5 * (n_sweeps / 5.0)
    if est_full_s > budget_s:
        return {
            "status": "timeout_exceeded",
            "budget_s": budget_s,
            "probe_5sweeps_s": float(t5),
            "estimated_350sweeps_s": float(est_full_s),
        }
    t1 = time.perf_counter()
    S_mc = gpu_multicolor_samc_or(colors, graph_cpu, S0_cpu, n_sweeps=n_sweeps, n_or_per_sweep=n_or_per_sweep, seed=seed)
    t_mc = time.perf_counter() - t1
    e_raw = torch_energy_per_site(graph_cpu, S_mc, include_offset=True)
    L = int(graph_cpu.repeat[0])
    return {
        "status": "completed",
        "sweeps": n_sweeps,
        "samc_cpu_s": float(t_mc),
        **summarize_gpu(e_raw, S_mc, L),
    }


@torch.no_grad()
def eval_scale(
    L: int,
    K: int,
    model: SpinFlowNet,
    dev: torch.device,
    *,
    budget_s: float = 120.0,
    run_cpu_samc: bool = True,
) -> dict[str, Any]:
    print(f"\n=== Scale L={L}^2 (N={L*L:,}, K={K}) ===", flush=True)
    base = build_pd_fe_ir111(L, L, Bz=2.0)
    prob = apply_quenched_pinning_disorder(base, seed=5200 + L)
    del base
    gc.collect()
    n_edges = int(len(prob.u))
    colors = build_9color_tri(prob)

    t_gb0 = sync_t(dev)
    graph = problem_to_torch_graph(prob, topk_edges=24, device=dev)
    gb_s = sync_t(dev) - t_gb0
    graph_vram_mib = (torch.cuda.memory_allocated() / (1024**2)) if dev.type == "cuda" else 0.0
    print(f"  Built graph: N={L*L:,}, E={n_edges:,}, gb={gb_s:.2f}s, graph_vram={graph_vram_mib:.1f} MiB", flush=True)

    eval_seed = 7000 + L
    gen = torch.Generator(device=dev).manual_seed(eval_seed)
    S0 = sample_uniform_s2((K, prob.n_sites), device=dev, dtype=torch.float32, gen=gen)

    rec: dict[str, Any] = {
        "L": L,
        "n_sites": L * L,
        "n_edges": n_edges,
        "K": K,
        "eval_seed": eval_seed,
        "graph_build_s": float(gb_s),
        "graph_vram_mib": float(graph_vram_mib),
        "budget_s": float(budget_s),
    }

    # 0) CPU 9-color SA-MC+OR (350 sweeps) on CPU for L <= 480
    if run_cpu_samc and L <= 480:
        g_cpu = problem_to_torch_graph(prob, topk_edges=24, device=torch.device("cpu"))
        S0_cpu = S0.detach().cpu()
        cpu_res = cpu_samc_or_timed(
            colors, g_cpu, S0_cpu, n_sweeps=350, n_or_per_sweep=2, seed=eval_seed + 101, budget_s=budget_s
        )
        rec["cpu_samc_350"] = cpu_res
        del g_cpu, S0_cpu
        gc.collect()
        t_rep = cpu_res.get("samc_cpu_s", cpu_res.get("estimated_350sweeps_s", -1.0))
        print(f"  [CPU SA-MC 350] {cpu_res['status']} | t={t_rep:.2f}s", flush=True)
    else:
        rec["cpu_samc_350"] = {"status": "skipped_above_cpu_budget"}

    del prob
    gc.collect()

    # 1) Flow4Spin v4: 16-step pure ODE + 200-step RBB (f32) & + 300-step R-LBFGS (f64)
    reset_vram()
    t0 = sync_t(dev)
    S_ode = integrate_spin_flow(model, graph, S0, num_steps=16, sampler_mode="ode", guidance_scale=0.0)
    t_flow = sync_t(dev) - t0
    pk_ode = (torch.cuda.max_memory_allocated() / (1024**2)) if dev.type == "cuda" else 0.0
    res_ode = (torch.cuda.max_memory_reserved() / (1024**2)) if dev.type == "cuda" else 0.0
    e_ode = torch_energy_per_site(graph, S_ode, include_offset=True)
    rec["f4s_pure"] = {
        **summarize_gpu(e_ode, S_ode, L),
        "flow_s": float(t_flow),
        "peak_vram_mib": float(pk_ode),
        "reserved_vram_mib": float(res_ode),
    }

    reset_vram()
    t0 = sync_t(dev)
    S_f4s_rbb, e_f4s_rbb = polish_riemannian_torch(graph, S_ode, max_steps=200, precision="float32")
    t_f4s_rbb = sync_t(dev) - t0
    pk_f4s_rbb = torch.cuda.max_memory_allocated() / (1024**2)
    rec["f4s_rbb"] = {
        **summarize_gpu(e_f4s_rbb, S_f4s_rbb, L),
        "flow_s": float(t_flow),
        "polish_s": float(t_f4s_rbb),
        "total_s": float(t_flow + t_f4s_rbb),
        "total_with_gb_s": float(gb_s + t_flow + t_f4s_rbb),
        "peak_vram_mib": float(max(pk_ode, pk_f4s_rbb)),
    }
    del S_f4s_rbb, e_f4s_rbb

    reset_vram()
    t0 = sync_t(dev)
    S_f4s_rlb, e_f4s_rlb = polish_rlbfgs_torch(graph, S_ode, max_steps=300, precision="float64")
    t_f4s_rlb = sync_t(dev) - t0
    pk_f4s_rlb = torch.cuda.max_memory_allocated() / (1024**2)
    rec["f4s_rlbfgs"] = {
        **summarize_gpu(e_f4s_rlb, S_f4s_rlb, L),
        "flow_s": float(t_flow),
        "polish_s": float(t_f4s_rlb),
        "total_s": float(t_flow + t_f4s_rlb),
        "total_with_gb_s": float(gb_s + t_flow + t_f4s_rlb),
        "peak_vram_mib": float(max(pk_ode, pk_f4s_rlb)),
    }
    del S_ode, e_ode, S_f4s_rlb, e_f4s_rlb
    fp_b = rec["f4s_pure"]["best_mev"]
    frbb_b, frbb_t = rec["f4s_rbb"]["best_mev"], rec["f4s_rbb"]["total_s"]
    frlb_b, frlb_t, frlb_rp = rec["f4s_rlbfgs"]["best_mev"], rec["f4s_rlbfgs"]["total_s"], rec["f4s_rlbfgs"]["rho_pos_per_1k"]
    print(
        f"  [Flow4Spin    ] pure={fp_b:.4f}({t_flow:.2f}s) | +RBB={frbb_b:.4f}({frbb_t:.2f}s) | "
        f"+RLB={frlb_b:.4f}({frlb_t:.2f}s) | rho+={frlb_rp:.3f}/1k | peak={pk_ode:.0f}MiB",
        flush=True,
    )

    # 2) GPU RBB 500 (float32)
    reset_vram()
    t0 = sync_t(dev)
    S_rbb, e_rbb = polish_riemannian_torch(graph, S0, max_steps=500, precision="float32")
    t_rbb = sync_t(dev) - t0
    pk_rbb = torch.cuda.max_memory_allocated() / (1024**2)
    rec["rbb_500"] = {**summarize_gpu(e_rbb, S_rbb, L), "time_s": float(t_rbb), "peak_vram_mib": float(pk_rbb)}
    del S_rbb, e_rbb
    print(
        f"  [GPU RBB 500  ] E={rec['rbb_500']['best_mev']:.4f}({t_rbb:.2f}s) | "
        f"rho+={rec['rbb_500']['rho_pos_per_1k']:.3f}/1k | peak={pk_rbb:.0f}MiB",
        flush=True,
    )

    # 3) GPU R-LBFGS 500 (float64)
    reset_vram()
    t0 = sync_t(dev)
    S_rlb, e_rlb = polish_rlbfgs_torch(graph, S0, max_steps=500, precision="float64")
    t_rlb = sync_t(dev) - t0
    pk_rlb = torch.cuda.max_memory_allocated() / (1024**2)
    rec["rlbfgs_500"] = {**summarize_gpu(e_rlb, S_rlb, L), "time_s": float(t_rlb), "peak_vram_mib": float(pk_rlb)}
    del S_rlb, e_rlb
    print(
        f"  [GPU RLB 500  ] E={rec['rlbfgs_500']['best_mev']:.4f}({t_rlb:.2f}s) | "
        f"rho+={rec['rlbfgs_500']['rho_pos_per_1k']:.3f}/1k | peak={pk_rlb:.0f}MiB",
        flush=True,
    )

    # 4) GPU 9-color SA-MC+OR (50, 350, 3000 sweeps) + 300-step R-LBFGS
    for tag, swp, sd_off in [("gpu_samc_50", 50, 101), ("gpu_samc_350", 350, 202), ("gpu_samc_3k", 3000, 303)]:
        if tag == "gpu_samc_3k":
            est_mc_3k = rec["gpu_samc_350"]["samc_s"] * (3000.0 / 350.0)
            est_tot_3k = est_mc_3k + rec["gpu_samc_350"]["polish_s"]
            if est_tot_3k > budget_s * 1.5:
                rec[tag] = {
                    "status": "timeout_exceeded",
                    "sweeps": swp,
                    "budget_s": float(budget_s),
                    "estimated_samc_s": float(est_mc_3k),
                    "estimated_total_s": float(est_tot_3k),
                }
                print(f"  [GPU SA-MC 3k ] TIMEOUT_EXCEEDED (est {est_tot_3k:.1f}s > {budget_s * 1.5:.0f}s)", flush=True)
                continue
        reset_vram()
        t0 = sync_t(dev)
        S_mc = gpu_multicolor_samc_or(colors, graph, S0, n_sweeps=swp, n_or_per_sweep=2, seed=eval_seed + sd_off)
        t_mc = sync_t(dev) - t0
        pk_mc = torch.cuda.max_memory_allocated() / (1024**2)
        t1 = sync_t(dev)
        S_mp, e_mp = polish_rlbfgs_torch(graph, S_mc, max_steps=300, precision="float64")
        t_mp = sync_t(dev) - t1
        pk_mp = torch.cuda.max_memory_allocated() / (1024**2)
        mc_res = {
            "status": "completed",
            **summarize_gpu(e_mp, S_mp, L),
            "sweeps": swp,
            "samc_s": float(t_mc),
            "polish_s": float(t_mp),
            "total_s": float(t_mc + t_mp),
            "peak_vram_mib": float(max(pk_mc, pk_mp)),
        }
        rec[tag] = mc_res
        del S_mc, S_mp, e_mp
        print(
            f"  [GPU {tag:11s}] E={mc_res['best_mev']:.4f}({mc_res['total_s']:.2f}s, mc={t_mc:.2f}s) | "
            f"rho+={mc_res['rho_pos_per_1k']:.3f}/1k | peak={mc_res['peak_vram_mib']:.0f}MiB",
            flush=True,
        )

    del graph, S0, colors
    reset_vram()
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(V4_ROOT / "checkpoints/flow4spin_v4_seed42.pt"))
    parser.add_argument(
        "--scales",
        type=str,
        default="18:4,24:4,48:4,96:4,240:4,480:1,960:1,1500:1",
        help="Comma-separated L:K pairs, e.g. 18:4,24:4,48:4,96:4,240:4,480:1,960:1,1500:1",
    )
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = Path(args.ckpt).resolve()
    ckpt_sha = sha256_file(ckpt_p)
    ckpt = torch.load(ckpt_p, map_location=dev, weights_only=True)
    cfg = dict(ckpt["model_config"])
    cfg.pop("use_spectral", None)
    model = SpinFlowNet(**cfg).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    gw = problem_to_torch_graph(build_pd_fe_ir111(12, 12, Bz=2.0), topk_edges=24, device=dev)
    sw = sample_uniform_s2((2, gw.n_sites), device=dev, dtype=torch.float32, gen=torch.Generator(device=dev).manual_seed(0))
    _ = integrate_spin_flow(model, gw, sw, num_steps=4)
    _ = polish_rlbfgs_torch(gw, sw, max_steps=5, precision="float64")
    _ = polish_riemannian_torch(gw, sw, max_steps=5, precision="float32")
    del gw, sw
    reset_vram()

    pairs = [(int(x.split(":")[0]), int(x.split(":")[1])) for x in args.scales.split(",")]
    rows = [eval_scale(L, K, model, dev, budget_s=120.0, run_cpu_samc=True) for L, K in pairs]

    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        ckpt_label = ckpt_p.relative_to(V4_ROOT).as_posix()
    except ValueError:
        ckpt_label = str(ckpt_p)
    payload = {
        "schema": "flow4spin-v4-mesoscopic-scaling-v1",
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "total_vram_mib": float(torch.cuda.get_device_properties(0).total_memory / (1024**2)) if dev.type == "cuda" else 0.0,
        "checkpoint": ckpt_label,
        "checkpoint_sha256": ckpt_sha,
        "system": "pinning_disordered_fcc_PdFeIr111_J1J2J3_DMI",
        "scales": rows,
    }
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\n=== DONE! Wrote {out_p} ({len(rows)} scales) ===", flush=True)


if __name__ == "__main__":
    main()
