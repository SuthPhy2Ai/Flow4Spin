#!/usr/bin/env python3
"""Record exact step-by-step energy relaxation trajectories on pinning-disordered 72^2 fcc-Pd/Fe/Ir(111)
from identical S0 (eval_seed=6001, matching Fig. 3b-d):
  - RBB 500 (capped at 500 iterations, every step recorded — captures BB spikes and plateau arrest)
  - R-LBFGS 500 (capped at 500 iterations, every step recorded — captures curvature stall plateau)
  - Compiled-C sequential SA-MC+OR (3000 sweeps, sampled every 5 sweeps — slow noisy thermal descent)
  - Flow4Spin (16 ODE steps) and Flow4Spin + R-LBFGS (up to 300 R-LBFGS iterations)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(os.environ.get("FLOW4SPIN_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np
import torch

from build_dataset_v4_certified import build_frust_tri_j1j2j3, sample_uniform_s2, sha256_file
from flow4spin.neural.geometry import exp_map_s2, normalize_s2, project_tangent_s2
from flow4spin.neural.network import SpinFlowNet, problem_to_torch_graph, torch_energy_per_site
from flow4spin.neural.polish import polish_riemannian_torch, polish_rlbfgs_torch
from run_v4_disordered_benchmarks import apply_quenched_pinning_disorder
from run_v4_pure_mc_supplement import build_csr_from_problem, load_c_samc_lib


def _resolve_c_lib(c_lib_arg: Path | None) -> Path:
    if c_lib_arg is not None and c_lib_arg.exists():
        return c_lib_arg
    import tempfile
    c_src = REPO_ROOT / "scripts/c_baselines/std_samc_or.c"
    so_path = Path(tempfile.gettempdir()) / f"libstd_samc_or_{os.getpid()}.so"
    if not so_path.exists():
        subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", "-fopenmp", str(c_src), "-lm", "-o", str(so_path)],
            check=True,
        )
    return so_path


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Record 72^2 pinning-disordered relaxation trajectories (Fig. 3b).")
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "checkpoints/flow4spin_v4_seed42.pt")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data/figure_data/v4_relaxation_trajectories.json")
    parser.add_argument("--c-lib", type=Path, default=None, help="Optional precompiled libstd_samc_or.so path.")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dev = torch.device(args.device)
    ckpt_p = args.ckpt.resolve()
    ckpt = torch.load(ckpt_p, map_location=dev, weights_only=True)
    cfg = dict(ckpt["model_config"])
    cfg.pop("use_spectral", None)
    model = SpinFlowNet(**cfg).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    prob = apply_quenched_pinning_disorder(
        build_frust_tri_j1j2j3("fcc_PdFeIr_72x72", 72, J1=14.4, J2=-2.48, J3=-2.69, D1=1.0, Kz=0.7, Bz=2.0),
        seed=5201,
    )
    graph = problem_to_torch_graph(prob, topk_edges=24, device=dev)
    eval_seed = 6001
    S0_all = sample_uniform_s2((4, prob.n_sites), device=dev, dtype=torch.float32, gen=torch.Generator(device=dev).manual_seed(eval_seed))

    # 1) RBB 500 (exact benchmarked polish_riemannian_torch on k=0 and all K=4)
    _, e_rbb_f, hist_rbb_best = polish_riemannian_torch(graph, S0_all, max_steps=500, precision="float32", return_history=True)
    _, _, hist_rbb_k0 = polish_riemannian_torch(graph, S0_all[:1], max_steps=500, precision="float32", return_history=True)

    # 2) R-LBFGS 500 (exact history)
    _, e_rlb_f, hist_rlb_best = polish_rlbfgs_torch(graph, S0_all, max_steps=500, precision="float64", return_history=True)
    _, _, hist_rlb_k0 = polish_rlbfgs_torch(graph, S0_all[:1], max_steps=500, precision="float64", return_history=True)

    # 3) Flow4Spin (16 ODE steps) + 300-iteration R-LBFGS
    S = normalize_s2(S0_all.clone())
    dt = 1.0 / 16.0
    hist_f4s_ode_best = [float(torch_energy_per_site(graph, S, include_offset=True).min().item())]
    hist_f4s_ode_k0 = [float(torch_energy_per_site(graph, S[:1], include_offset=True)[0].item())]
    for step in range(16):
        t0 = torch.full((4,), float(step) / 16.0, device=dev, dtype=S.dtype)
        tm = torch.full((4,), (float(step) + 0.5) / 16.0, device=dev, dtype=S.dtype)
        v0 = project_tangent_s2(S, model(S, t0, graph))
        Sm = exp_map_s2(S, 0.5 * dt * v0)
        v1 = project_tangent_s2(Sm, model(Sm, tm, graph))
        S = exp_map_s2(S, dt * project_tangent_s2(S, v1))
        e_step = torch_energy_per_site(graph, S, include_offset=True)
        hist_f4s_ode_best.append(float(e_step.min().item()))
        hist_f4s_ode_k0.append(float(e_step[0].item()))

    _, e_f4s_pol, hist_f4s_pol_best = polish_rlbfgs_torch(graph, S, max_steps=300, precision="float64", return_history=True)
    _, _, hist_f4s_pol_k0 = polish_rlbfgs_torch(graph, S[:1], max_steps=300, precision="float64", return_history=True)

    # 4) Compiled-C sequential SA-MC+OR (single uninterrupted 3000-sweep call matching k=0 bit-for-bit)
    lib = load_c_samc_lib(_resolve_c_lib(args.c_lib))
    lib.run_standard_samc_or_hist.argtypes = [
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
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_standard_samc_or_hist.restype = ctypes.c_int
    rp, ci, Jd, Km, Bv = build_csr_from_problem(prob)
    N = prob.n_sites
    e_sc = float(graph.energy_scale)
    T_start = 1.5 * e_sc
    T_end = 1e-4 * e_sc

    S_mc = np.ascontiguousarray(S0_all[0].detach().cpu().numpy(), dtype=np.float64)
    n_tot = 3000
    hist_stride = 5
    n_pts = 1 + n_tot // hist_stride
    hist_buf = np.zeros(n_pts, dtype=np.float64)
    n_written = lib.run_standard_samc_or_hist(
        N,
        rp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        Jd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Km.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Bv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        S_mc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_tot, 2, T_start, T_end, ctypes.c_uint64(eval_seed + 202), hist_stride,
        hist_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert n_written == n_pts, f"Expected {n_pts} hist entries, got {n_written}"
    mc_steps = [i * hist_stride for i in range(n_pts)]
    mc_e = [float(x) for x in hist_buf]
    assert np.isfinite(mc_e[-1]) and mc_e[-1] < -25.0, f"Unexpected MC final energy: {mc_e[-1]}"

    out_payload = {
        "schema": "flow4spin-v4-relaxation-trajectories-v2-exact-parity",
        "system": "fcc_PdFeIr_72x72_pinDisorder_s5201",
        "eval_seed": eval_seed,
        "checkpoint_sha256": sha256_file(ckpt_p),
        "rbb_500_best_hist": [float(x) for x in hist_rbb_best],
        "rbb_500_k0_hist": [float(x) for x in hist_rbb_k0],
        "rlbfgs_500_best_hist": [float(x) for x in hist_rlb_best],
        "rlbfgs_500_k0_hist": [float(x) for x in hist_rlb_k0],
        "f4s_ode16_best_hist": hist_f4s_ode_best,
        "f4s_ode16_k0_hist": hist_f4s_ode_k0,
        "f4s_pol300_best_hist": [float(x) for x in hist_f4s_pol_best],
        "f4s_pol300_k0_hist": [float(x) for x in hist_f4s_pol_k0],
        "pure_mc_3k_steps": mc_steps,
        "pure_mc_3k_k0_hist": mc_e,
    }
    out_p = args.out.resolve()
    try:
        rel_out = out_p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel_out = None
    if rel_out is not None and rel_out.startswith("data/figure_data/"):
        from flow4spin.provenance import VerifiedDataStore
        VerifiedDataStore(repo_root=REPO_ROOT).write_json(
            rel_out,
            out_payload,
            producer=Path(__file__).resolve(),
            checkpoint_path=ckpt_p,
            metadata={"kind": "relaxation_trajectories"},
        )
    else:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"Saved {out_p}")
    print(f"  RBB 500 final (k0/best): {hist_rbb_k0[-1]:.6f} / {hist_rbb_best[-1]:.6f}")
    print(f"  R-LBFGS 500 final (k0/best): {hist_rlb_k0[-1]:.6f} / {hist_rlb_best[-1]:.6f}")
    print(f"  Flow4Spin ODE16 (k0/best): {hist_f4s_ode_k0[-1]:.6f} / {hist_f4s_ode_best[-1]:.6f}")
    print(f"  Flow4Spin + R-LBFGS final (k0/best): {hist_f4s_pol_k0[-1]:.6f} / {hist_f4s_pol_best[-1]:.6f}")
    print(f"  SA-MC 3k final (k0): {mc_e[-1]:.6f} (at sweep 350: {mc_e[350 // hist_stride]:.6f})")


if __name__ == "__main__":
    main()
