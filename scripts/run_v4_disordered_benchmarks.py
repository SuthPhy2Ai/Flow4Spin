#!/usr/bin/env python3
"""
Flow4Spin v4 Zero-Shot Random-Defect Large-System Benchmark Suite.

Active symmetry-breaking benchmarks where small-cell periodic tiling is MATHEMATICALLY IMPOSSIBLE
and trivial FM is strongly lifted:
  Suite A: 8-size ladder of 10%-vacancy-disordered fcc-Pd/Fe/Ir(111) (L in {18,24,36,48,60,72,96,120},
           all divisible by 3 for exact 9-color detailed-balance GPU SA-MC+OR; ZERO K=1 headline draws:
           K=8 for L<=60, K=4 for L in {72,96,120}; plus 3 independent vacancy realizations at 48^2).
  Suite B: Quenched pinning-disorder fcc-Pd/Fe/Ir(111) monolayers at 48^2 and 72^2
           (held-out from v4 training):
             - fcc-Pd/Fe/Ir(111) 48^2 and 72^2 pinning disorder

Every instance is evaluated from identical Unif(S^2)^N draws against FOUR genuinely strong GPU baselines:
  1. Trivial FM (+z) + 500-step float64 GPU R-LBFGS
  2. Unconstrained 500-step float64 GPU R-LBFGS (equal K, NO 120-step cap)
  3. Equal-wall-clock (~3-4 s) GPU-vectorized 9-color SA-MC + OR (350 sweeps) + 300-step float64 R-LBFGS
  4. High-budget (~30 s, ~8x time) GPU-vectorized 9-color SA-MC + OR (3000 sweeps) + 300-step float64 R-LBFGS
  5. Flow4Spin v4 (16-step pure ODE + 300-step float64 R-LBFGS), reporting full graph_build_s + flow_s + polish_s.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

V4_ROOT = Path(os.environ.get("V4_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(V4_ROOT / "src"))
sys.path.insert(0, str(V4_ROOT / "scripts"))

import numpy as np
from scipy.stats import wilcoxon
import torch

from build_dataset_v4_certified import (
    berg_luscher_charge_map_2d,
    build_frust_tri_j1j2j3,
    gpu_multicolor_samc_or,
    sample_uniform_s2,
    sha256_file,
)
from flow4spin.neural.geometry import normalize_s2
from flow4spin.neural.network import (
    SpinFlowNet,
    integrate_spin_flow,
    problem_to_torch_graph,
    torch_energy_per_site,
)
from flow4spin.neural.polish import polish_rlbfgs_torch
from flow4spin.tensor.datasets import build_pd_fe_ir111
from flow4spin.tensor.schema import TensorSpinProblem


def sync_time(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def apply_quenched_vacancies(prob: TensorSpinProblem, frac: float, seed: int) -> TensorSpinProblem:
    rng = np.random.default_rng(seed)
    N = prob.n_sites
    n_vac = int(round(frac * N))
    vac_mask = np.zeros(N, dtype=bool)
    vac_mask[rng.choice(N, size=n_vac, replace=False)] = True
    keep = (~vac_mask[prob.u]) & (~vac_mask[prob.v])
    Kz_new = prob.Kz.copy()
    B_new = prob.B.copy()
    Kz_new[vac_mask] = 0.0
    B_new[vac_mask] = 0.0
    return TensorSpinProblem(
        problem_id=f"{prob.problem_id}_vac{int(round(frac*100))}_s{seed}",
        n_sites=N,
        repeat=prob.repeat,
        basis_size=prob.basis_size,
        u=prob.u[keep].copy(),
        v=prob.v[keep].copy(),
        J=prob.J[keep].copy(),
        Kz=Kz_new,
        B=B_new,
        offset_mev=0.0,
        periodic_kernel=None,
        metadata={**prob.metadata, "disorder": "quenched_vacancies", "vac_frac": frac, "vac_seed": seed, "n_active": N - n_vac, "vac_mask": vac_mask.tolist()},
    )


def apply_quenched_pinning_disorder(
    prob: TensorSpinProblem, *, bond_rel_std: float = 0.15, kz_std: float = 0.35, bz_std: float = 0.40, seed: int = 101
) -> TensorSpinProblem:
    rng = np.random.default_rng(seed)
    N = prob.n_sites
    scale_j = np.clip(1.0 + rng.normal(0.0, bond_rel_std, size=(len(prob.u), 1, 1)), 0.4, 1.6)
    J_new = prob.J * scale_j
    Kz_new = prob.Kz + rng.normal(0.0, kz_std, size=N)
    B_new = prob.B.copy()
    B_new[:, 2] += rng.normal(0.0, bz_std, size=N)
    return TensorSpinProblem(
        problem_id=f"{prob.problem_id}_pinDisorder_s{seed}",
        n_sites=N,
        repeat=prob.repeat,
        basis_size=prob.basis_size,
        u=prob.u.copy(),
        v=prob.v.copy(),
        J=J_new,
        Kz=Kz_new,
        B=B_new,
        offset_mev=0.0,
        periodic_kernel=None,
        metadata={**prob.metadata, "disorder": "quenched_pinning_and_bond", "seed": seed},
    )


def build_9color_tri(prob: TensorSpinProblem) -> list[np.ndarray]:
    rx, ry, rz = prob.repeat
    assert rz == 1 and prob.basis_size == 1 and rx % 3 == 0 and ry % 3 == 0
    colors = np.zeros(prob.n_sites, dtype=np.int64)
    for x in range(rx):
        for y in range(ry):
            colors[x * ry + y] = (x % 3) * 3 + (y % 3)
    assert int(np.sum(colors[prob.u] == colors[prob.v])) == 0
    return [np.where(colors == c)[0] for c in range(9)]


def summarize(
    e_vec: torch.Tensor,
    S_batch: torch.Tensor,
    repeat: tuple[int, int, int],
    vac_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    arr = e_vec.detach().cpu().numpy().astype(np.float64)
    bi = int(np.argmin(arr))
    rx, ry, rz = repeat
    q_net = q_pos = q_neg = 0.0
    if rz == 1:
        rho = berg_luscher_charge_map_2d(S_batch[bi].detach().cpu().numpy().reshape(rx, ry, 3))
        if vac_mask is not None:
            vm = np.asarray(vac_mask, dtype=bool).reshape(rx, ry)
            active_plaq = ~(vm | np.roll(vm, -1, axis=0) | np.roll(vm, -1, axis=1) | np.roll(np.roll(vm, -1, axis=0), -1, axis=1))
            rho = np.where(active_plaq, rho, 0.0)
        q_net = float(np.sum(rho))
        q_pos = float(np.sum(rho[rho > 0.0]))
        q_neg = float(np.sum(rho[rho < 0.0]))
    q25, q75 = np.percentile(arr, [25, 75])
    return {
        "best_mev": float(arr[bi]),
        "median_mev": float(np.median(arr)),
        "mean_mev": float(np.mean(arr)),
        "std_mev": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "iqr_mev": float(q75 - q25),
        "all_mev": [float(x) for x in arr],
        "Q_net": q_net,
        "Q_pos": q_pos,
        "Q_neg": q_neg,
    }


def paired_wilcoxon_p(a: list[float], b: list[float]) -> float | None:
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if len(diffs) < 4 or np.all(np.abs(diffs) < 1e-12):
        return None
    try:
        _, p = wilcoxon(diffs, alternative="two-sided")
        return float(p)
    except Exception:
        return None


@torch.no_grad()
def eval_instance(
    prob: TensorSpinProblem,
    model: SpinFlowNet,
    device: torch.device,
    *,
    K: int,
    eval_seed: int,
    iso_sweeps: int = 350,
    high_sweeps: int = 3000,
    run_high_samc: bool = True,
) -> dict[str, Any]:
    t_gb0 = sync_time(device)
    graph = problem_to_torch_graph(prob, topk_edges=24, device=device)
    graph_build_s = sync_time(device) - t_gb0

    gen = torch.Generator(device=device)
    gen.manual_seed(eval_seed)
    S0 = sample_uniform_s2((K, prob.n_sites), device=device, dtype=torch.float32, gen=gen)
    colors = build_9color_tri(prob)

    out: dict[str, Any] = {
        "name": prob.problem_id,
        "L": prob.repeat[0],
        "n_sites": prob.n_sites,
        "n_edges": int(len(prob.u)),
        "K": K,
        "eval_seed": eval_seed,
        "graph_build_s": graph_build_s,
    }

    # 1) Trivial FM (+z) + 500-step float64 R-LBFGS
    S_fm_np = np.zeros((prob.n_sites, 3), dtype=np.float64)
    S_fm_np[:, 2] = 1.0
    out["fm_raw_mev"] = float(prob.energy(S_fm_np) / float(prob.n_sites))
    t0 = sync_time(device)
    S_fm_pol, e_fm_pol = polish_rlbfgs_torch(
        graph, torch.as_tensor(S_fm_np[None], device=device, dtype=torch.float64), max_steps=500, precision="float64"
    )
    vac_mask = np.asarray(prob.metadata["vac_mask"], dtype=bool) if "vac_mask" in prob.metadata else None
    out["fm_rlbfgs"] = {**summarize(e_fm_pol, S_fm_pol, prob.repeat, vac_mask), "time_s": sync_time(device) - t0}

    # 2) Unconstrained 500-step float64 GPU R-LBFGS
    t0 = sync_time(device)
    S_rlb, e_rlb = polish_rlbfgs_torch(graph, S0, max_steps=500, precision="float64")
    out["rlbfgs_500"] = {**summarize(e_rlb, S_rlb, prob.repeat, vac_mask), "time_s": sync_time(device) - t0}

    # 3) Equal-wall-clock GPU SA-MC+OR (iso_sweeps) + 300-step float64 R-LBFGS
    t0 = sync_time(device)
    S_mc_iso = gpu_multicolor_samc_or(colors, graph, S0, n_sweeps=iso_sweeps, n_or_per_sweep=2, seed=eval_seed + 101)
    t_mc_iso = sync_time(device) - t0
    t0 = sync_time(device)
    S_mc_iso_pol, e_mc_iso_pol = polish_rlbfgs_torch(graph, S_mc_iso, max_steps=300, precision="float64")
    t_pol_iso = sync_time(device) - t0
    out["gpu_samc_iso"] = {
        **summarize(e_mc_iso_pol, S_mc_iso_pol, prob.repeat, vac_mask),
        "sweeps": iso_sweeps,
        "samc_s": t_mc_iso,
        "polish_s": t_pol_iso,
        "total_s": t_mc_iso + t_pol_iso,
    }

    # 4) High-budget GPU SA-MC+OR (high_sweeps) + 300-step float64 R-LBFGS
    if run_high_samc:
        t0 = sync_time(device)
        S_mc_hi = gpu_multicolor_samc_or(colors, graph, S0, n_sweeps=high_sweeps, n_or_per_sweep=2, seed=eval_seed + 202)
        t_mc_hi = sync_time(device) - t0
        t0 = sync_time(device)
        S_mc_hi_pol, e_mc_hi_pol = polish_rlbfgs_torch(graph, S_mc_hi, max_steps=300, precision="float64")
        t_pol_hi = sync_time(device) - t0
        out["gpu_samc_3k"] = {
            **summarize(e_mc_hi_pol, S_mc_hi_pol, prob.repeat, vac_mask),
            "sweeps": high_sweeps,
            "samc_s": t_mc_hi,
            "polish_s": t_pol_hi,
            "total_s": t_mc_hi + t_pol_hi,
        }

    # 5) Flow4Spin v4 (16-step pure ODE + 300-step float64 R-LBFGS)
    model.eval()
    t0 = sync_time(device)
    S_ode = integrate_spin_flow(model, graph, S0, num_steps=16, sampler_mode="ode", guidance_scale=0.0)
    t_flow = sync_time(device) - t0
    e_ode = torch_energy_per_site(graph, S_ode, include_offset=True)
    t0 = sync_time(device)
    S_f4s, e_f4s = polish_rlbfgs_torch(graph, S_ode, max_steps=300, precision="float64")
    t_pol = sync_time(device) - t0

    out["f4s_pure"] = {**summarize(e_ode, S_ode, prob.repeat, vac_mask), "time_s": t_flow}
    out["f4s_rlbfgs"] = {
        **summarize(e_f4s, S_f4s, prob.repeat, vac_mask),
        "flow_s": t_flow,
        "polish_s": t_pol,
        "total_no_gb_s": t_flow + t_pol,
        "total_with_gb_s": graph_build_s + t_flow + t_pol,
    }
    out["p_f4s_vs_rlb500"] = paired_wilcoxon_p(out["f4s_rlbfgs"]["all_mev"], out["rlbfgs_500"]["all_mev"])
    out["p_f4s_vs_samc_iso"] = paired_wilcoxon_p(out["f4s_rlbfgs"]["all_mev"], out["gpu_samc_iso"]["all_mev"])

    hi_s = f"{out['gpu_samc_3k']['best_mev']:.4f}({out['gpu_samc_3k']['total_s']:.1f}s)" if run_high_samc else "N/A"
    print(
        f"  [{prob.problem_id:34s}] K={K} | RLB500={out['rlbfgs_500']['best_mev']:.4f}({out['rlbfgs_500']['median_mev']:.4f}, {out['rlbfgs_500']['time_s']:.1f}s) | "
        f"SA_iso={out['gpu_samc_iso']['best_mev']:.4f}({out['gpu_samc_iso']['median_mev']:.4f}, {out['gpu_samc_iso']['total_s']:.1f}s) | "
        f"SA_3k={hi_s} | F4S_v4={out['f4s_rlbfgs']['best_mev']:.4f}({out['f4s_rlbfgs']['median_mev']:.4f}, {out['f4s_rlbfgs']['total_with_gb_s']:.1f}s)",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = Path(args.ckpt).resolve()
    ckpt_sha = sha256_file(ckpt_p)
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=True)
    cfg = dict(ckpt["model_config"])
    cfg.pop("use_spectral", None)
    model = SpinFlowNet(**cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Proper CUDA warmup before any timing!
    g_w = problem_to_torch_graph(build_pd_fe_ir111(12, 12, Bz=2.0), topk_edges=24, device=device)
    s_w = sample_uniform_s2((2, g_w.n_sites), device=device, dtype=torch.float32, gen=torch.Generator(device=device).manual_seed(0))
    _ = integrate_spin_flow(model, g_w, s_w, num_steps=4)
    _ = polish_rlbfgs_torch(g_w, s_w, max_steps=5, precision="float64")
    sync_time(device)

    results: dict[str, Any] = {
        "schema": "flow4spin-v4-disordered-zeroshot-v1",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "checkpoint": str(ckpt_p.relative_to(V4_ROOT)) if V4_ROOT in ckpt_p.parents else ckpt_p.name,
        "checkpoint_sha256": ckpt_sha,
        "suite_a_vacancy_ladder": [],
        "suite_a_48_multi_realization": [],
        "suite_b_ood_disordered": [],
    }

    print(f"=== Suite A: Zero-Shot 10%-Vacancy fcc-Pd/Fe/Ir(111) Size Ladder (18^2..120^2) ===", flush=True)
    for L in (18, 24, 36, 48, 60, 72, 96, 120):
        K_ev = 8 if L <= 60 else 4
        prob = apply_quenched_vacancies(build_pd_fe_ir111(L, L, Bz=2.0), frac=0.10, seed=1000 + L)
        results["suite_a_vacancy_ladder"].append(
            eval_instance(prob, model, device, K=K_ev, eval_seed=2000 + L, iso_sweeps=350, high_sweeps=3000, run_high_samc=(L <= 96))
        )

    print(f"\n=== Suite A2: 3 Independent Vacancy Realizations at 48^2 (K=8) ===", flush=True)
    for r_i, v_seed in enumerate((1048, 2048, 3048)):
        prob = apply_quenched_vacancies(build_pd_fe_ir111(48, 48, Bz=2.0), frac=0.10, seed=v_seed)
        results["suite_a_48_multi_realization"].append(
            eval_instance(prob, model, device, K=8, eval_seed=4000 + r_i, iso_sweeps=350, high_sweeps=3000, run_high_samc=True)
        )

    print(f"\n=== Extended Multi-Trajectory Pinning Benchmarks: fcc-Pd/Fe/Ir(111) (48^2 & 72^2) ===", flush=True)
    ood_specs = [
        ("fcc_PdFeIr_48x48", 48, 8, dict(J1=14.4, J2=-2.48, J3=-2.69, D1=1.0, Kz=0.7, Bz=2.0), "pin"),
        ("fcc_PdFeIr_72x72", 72, 4, dict(J1=14.4, J2=-2.48, J3=-2.69, D1=1.0, Kz=0.7, Bz=2.0), "pin"),
    ]
    for idx, (nm, L, K_ev, kw, dtype) in enumerate(ood_specs):
        base = build_frust_tri_j1j2j3(nm, L, **kw)
        prob = apply_quenched_vacancies(base, frac=0.10, seed=5100 + idx) if dtype == "vac" else apply_quenched_pinning_disorder(base, seed=5200 + idx)
        results["suite_b_ood_disordered"].append(
            eval_instance(prob, model, device, K=K_ev, eval_seed=6000 + idx, iso_sweeps=350, high_sweeps=3000, run_high_samc=True)
        )

    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\n=== DONE! Saved {out_p} ===", flush=True)



def _register_manifest_only():
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from flow4spin.provenance.rw_guard import VerifiedDataStore
    store = VerifiedDataStore(root)
    ckpt = root / "checkpoints/flow4spin_v4_seed42.pt"
    rec = store.register_existing_artifact(
        root / "data/figure_data/v4_disordered_zeroshot.json",
        producer=Path(__file__).resolve(),
        checkpoint_path=ckpt,
        metadata={"tag": "v4_disordered_zeroshot"},
    )
    print("REGISTERED:", rec["sha256"][:16])

if __name__ == "__main__":
    import sys as _sys
    if "--register-only" in _sys.argv:
        _register_manifest_only()
        raise SystemExit(0)

    main()
