#!/usr/bin/env python3
"""
Save real-space disordered spin textures and ODE flow-evolution snapshots for Flow4Spin v4 figures
(Fig. 3 & Fig. S3), using the EXACT same problem constructors and eval_seeds as v4_disordered_zeroshot.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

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
from flow4spin.neural.geometry import exp_map_s2, normalize_s2, project_tangent_s2
from flow4spin.neural.network import SpinFlowNet, integrate_spin_flow, problem_to_torch_graph, torch_energy_per_site
from flow4spin.neural.polish import polish_rlbfgs_torch
from flow4spin.tensor.datasets import build_pd_fe_ir111
from run_v4_disordered_benchmarks import (
    apply_quenched_pinning_disorder,
    apply_quenched_vacancies,
    build_9color_tri,
)


def masked_charge_stats(S_grid: np.ndarray, vac_mask_2d: np.ndarray | None = None) -> tuple[float, float, float]:
    rho = berg_luscher_charge_map_2d(S_grid)
    if vac_mask_2d is not None:
        # Exclude any plaquette touching a vacant site (exact physical active-only charge)
        Lx, Ly = vac_mask_2d.shape
        v00 = vac_mask_2d
        v10 = np.roll(vac_mask_2d, -1, axis=0)
        v01 = np.roll(vac_mask_2d, -1, axis=1)
        v11 = np.roll(np.roll(vac_mask_2d, -1, axis=0), -1, axis=1)
        active_plaq = ~(v00 | v10 | v01 | v11)
        rho = np.where(active_plaq, rho, 0.0)
    return float(np.sum(rho)), float(np.sum(rho[rho > 0.0])), float(np.sum(rho[rho < 0.0]))


@torch.no_grad()
def ode_trajectory_heun(model: SpinFlowNet, graph, S0: torch.Tensor, num_steps: int = 16):
    """Exact 16-step Heun ODE matching integrate_spin_flow, returning all 17 intermediate states."""
    S = normalize_s2(S0.clone())
    dt = 1.0 / float(num_steps)
    states = [S.detach().cpu().numpy().astype(np.float32)]
    energies = [torch_energy_per_site(graph, S, include_offset=True).detach().cpu().numpy().astype(np.float64)]
    K = S.shape[0]
    for step in range(num_steps):
        t0 = torch.full((K,), float(step) / float(num_steps), device=S.device, dtype=S.dtype)
        t_mid = torch.full((K,), (float(step) + 0.5) / float(num_steps), device=S.device, dtype=S.dtype)
        v0 = project_tangent_s2(S, model(S, t0, graph))
        S_mid = exp_map_s2(S, 0.5 * dt * v0)
        v1 = project_tangent_s2(S_mid, model(S_mid, t_mid, graph))
        v1_back = project_tangent_s2(S, v1)
        S = exp_map_s2(S, dt * v1_back)
        states.append(S.detach().cpu().numpy().astype(np.float32))
        energies.append(torch_energy_per_site(graph, S, include_offset=True).detach().cpu().numpy().astype(np.float64))
    return S, states, energies


def get_vac_mask(n_sites: int, frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_vac = int(round(frac * n_sites))
    m = np.zeros(n_sites, dtype=bool)
    m[rng.choice(n_sites, size=n_vac, replace=False)] = True
    return m


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out-npz", type=str, required=True)
    parser.add_argument("--out-meta", type=str, required=True)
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

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, object] = {
        "schema": "flow4spin-v4-disordered-viz-v1",
        "checkpoint": str(ckpt_p.relative_to(V4_ROOT)) if V4_ROOT in ckpt_p.parents else ckpt_p.name,
        "checkpoint_sha256": ckpt_sha,
    }

    # 1) fcc_PdFeIr 72x72 pinning disorder (eval_seed=6001, K=4)
    print("[Viz] 1. fcc_PdFeIr 72x72 pinDisorder (K=4)...", flush=True)
    p72 = apply_quenched_pinning_disorder(
        build_frust_tri_j1j2j3("fcc_PdFeIr_72x72", 72, J1=14.4, J2=-2.48, J3=-2.69, D1=1.0, Kz=0.7, Bz=2.0),
        seed=5201,
    )
    g72 = problem_to_torch_graph(p72, topk_edges=24, device=device)
    gen = torch.Generator(device=device).manual_seed(6001)
    S0_72 = sample_uniform_s2((4, p72.n_sites), device=device, dtype=torch.float32, gen=gen)
    colors72 = build_9color_tri(p72)

    S_rlb72, e_rlb72 = polish_rlbfgs_torch(g72, S0_72, max_steps=500, precision="float64")
    S_iso72, e_iso72 = polish_rlbfgs_torch(
        g72, gpu_multicolor_samc_or(colors72, g72, S0_72, n_sweeps=350, n_or_per_sweep=2, seed=6001 + 101), max_steps=300, precision="float64"
    )
    S_ode72 = integrate_spin_flow(model, g72, S0_72, num_steps=16, sampler_mode="ode", guidance_scale=0.0)
    S_f4s72, e_f4s72 = polish_rlbfgs_torch(g72, S_ode72, max_steps=300, precision="float64")

    bi_rlb72 = int(torch.argmin(e_rlb72).item())
    bi_iso72 = int(torch.argmin(e_iso72).item())
    bi_f4s72 = int(torch.argmin(e_f4s72).item())
    s_f4s72_f64 = S_f4s72[bi_f4s72].detach().cpu().numpy().reshape(72, 72, 3)
    s_rlb72_f64 = S_rlb72[bi_rlb72].detach().cpu().numpy().reshape(72, 72, 3)
    s_iso72_f64 = S_iso72[bi_iso72].detach().cpu().numpy().reshape(72, 72, 3)
    arrays["fcc72_pin_S_f4s"] = s_f4s72_f64.astype(np.float32)
    arrays["fcc72_pin_S_rlb500"] = s_rlb72_f64.astype(np.float32)
    arrays["fcc72_pin_S_samc_iso"] = s_iso72_f64.astype(np.float32)
    arrays["fcc72_pin_Bz"] = p72.B[:, 2].reshape(72, 72).astype(np.float32)
    meta["fcc72_pin"] = {
        "e_f4s_best_mev": float(e_f4s72[bi_f4s72].item()),
        "e_rlb500_best_mev": float(e_rlb72[bi_rlb72].item()),
        "e_samc_iso_best_mev": float(e_iso72[bi_iso72].item()),
        "Q_f4s": masked_charge_stats(s_f4s72_f64),
        "Q_rlb500": masked_charge_stats(s_rlb72_f64),
        "Q_samc_iso": masked_charge_stats(s_iso72_f64),
    }
    print("  fcc72_pin:", meta["fcc72_pin"], flush=True)

    # 2) fcc_PdFeIr 48x48 pinning disorder + FULL ODE flow trajectory (eval_seed=6000, K=8)
    print("[Viz] 2. fcc_PdFeIr 48x48 pinDisorder ODE evolution (K=8)...", flush=True)
    p48 = apply_quenched_pinning_disorder(
        build_frust_tri_j1j2j3("fcc_PdFeIr_48x48", 48, J1=14.4, J2=-2.48, J3=-2.69, D1=1.0, Kz=0.7, Bz=2.0),
        seed=5200,
    )
    g48 = problem_to_torch_graph(p48, topk_edges=24, device=device)
    gen48 = torch.Generator(device=device).manual_seed(6000)
    S0_48 = sample_uniform_s2((8, p48.n_sites), device=device, dtype=torch.float32, gen=gen48)
    S_rlb48, e_rlb48 = polish_rlbfgs_torch(g48, S0_48, max_steps=500, precision="float64")
    S_ode48, states48, energies48 = ode_trajectory_heun(model, g48, S0_48, num_steps=16)
    S_f4s48, e_f4s48 = polish_rlbfgs_torch(g48, S_ode48, max_steps=300, precision="float64")
    bi_f4s48 = int(torch.argmin(e_f4s48).item())
    bi_rlb48 = int(torch.argmin(e_rlb48).item())

    snap_idx = [0, 4, 8, 12, 16]
    snaps = np.stack([states48[i][bi_f4s48].reshape(48, 48, 3) for i in snap_idx], axis=0)
    arrays["fcc48_pin_evo_snaps"] = snaps.astype(np.float32)  # (5, 48, 48, 3) for t=0,0.25,0.5,0.75,1.0
    s_f4s48_f64 = S_f4s48[bi_f4s48].detach().cpu().numpy().reshape(48, 48, 3)
    s_rlb48_f64 = S_rlb48[bi_rlb48].detach().cpu().numpy().reshape(48, 48, 3)
    arrays["fcc48_pin_S_f4s"] = s_f4s48_f64.astype(np.float32)
    arrays["fcc48_pin_S_rlb500"] = s_rlb48_f64.astype(np.float32)
    arrays["fcc48_pin_Bz"] = p48.B[:, 2].reshape(48, 48).astype(np.float32)

    evo_e_best = [float(energies48[i][bi_f4s48]) for i in range(17)]
    evo_e_med = [float(np.median(energies48[i])) for i in range(17)]
    evo_q_stats = [masked_charge_stats(states48[i][bi_f4s48].reshape(48, 48, 3)) for i in range(17)]
    meta["fcc48_pin_evo"] = {
        "best_sample_idx": bi_f4s48,
        "t_grid": [i / 16.0 for i in range(17)],
        "snap_t": [i / 16.0 for i in snap_idx],
        "e_best_traj_mev": evo_e_best,
        "e_median_traj_mev": evo_e_med,
        "q_traj_net_pos_neg": evo_q_stats,
        "e_polished_best_mev": float(e_f4s48[bi_f4s48].item()),
        "e_rlb500_best_mev": float(e_rlb48[bi_rlb48].item()),
        "Q_polished": masked_charge_stats(s_f4s48_f64),
        "Q_rlb500": masked_charge_stats(s_rlb48_f64),
    }
    print("  fcc48_pin_evo: e_ode1=", evo_e_best[-1], "e_pol=", meta["fcc48_pin_evo"]["e_polished_best_mev"], "Q_pol=", meta["fcc48_pin_evo"]["Q_polished"], flush=True)

    # 3) fcc_PdFeIr 96x96 10% vacancies (eval_seed=2096, K=4)
    print("[Viz] 3. fcc_PdFeIr 96x96 vac10 (K=4)...", flush=True)
    p96 = apply_quenched_vacancies(build_pd_fe_ir111(96, 96, Bz=2.0), frac=0.10, seed=1096)
    vm96 = get_vac_mask(96 * 96, 0.10, 1096).reshape(96, 96)
    g96 = problem_to_torch_graph(p96, topk_edges=24, device=device)
    gen96 = torch.Generator(device=device).manual_seed(2096)
    S0_96 = sample_uniform_s2((4, p96.n_sites), device=device, dtype=torch.float32, gen=gen96)
    S_rlb96, e_rlb96 = polish_rlbfgs_torch(g96, S0_96, max_steps=500, precision="float64")
    S_ode96 = integrate_spin_flow(model, g96, S0_96, num_steps=16, sampler_mode="ode", guidance_scale=0.0)
    S_f4s96, e_f4s96 = polish_rlbfgs_torch(g96, S_ode96, max_steps=300, precision="float64")
    bi_f4s96 = int(torch.argmin(e_f4s96).item())
    bi_rlb96 = int(torch.argmin(e_rlb96).item())
    s_f4s96_f64 = S_f4s96[bi_f4s96].detach().cpu().numpy().reshape(96, 96, 3)
    s_rlb96_f64 = S_rlb96[bi_rlb96].detach().cpu().numpy().reshape(96, 96, 3)
    arrays["fcc96_vac10_S_f4s"] = s_f4s96_f64.astype(np.float32)
    arrays["fcc96_vac10_S_rlb500"] = s_rlb96_f64.astype(np.float32)
    arrays["fcc96_vac10_mask"] = vm96
    meta["fcc96_vac10"] = {
        "e_f4s_best_mev": float(e_f4s96[bi_f4s96].item()),
        "e_rlb500_best_mev": float(e_rlb96[bi_rlb96].item()),
        "Q_f4s_active": masked_charge_stats(s_f4s96_f64, vm96),
        "Q_rlb500_active": masked_charge_stats(s_rlb96_f64, vm96),
    }
    print("  fcc96_vac10:", meta["fcc96_vac10"], flush=True)

    out_npz = Path(args.out_npz).resolve()
    out_meta = Path(args.out_meta).resolve()
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **arrays)
    out_meta.write_text(json.dumps(meta, indent=2))
    print(f"[Viz] DONE! Saved {out_npz} and {out_meta}", flush=True)



def _register_manifest_only():
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from flow4spin.provenance.rw_guard import VerifiedDataStore
    store = VerifiedDataStore(root)
    ckpt = root / "checkpoints/flow4spin_v4_seed42.pt"
    for name in ("v4_disordered_viz.npz", "v4_disordered_viz_meta.json"):
        rec = store.register_existing_artifact(
            root / "data/figure_data" / name,
            producer=Path(__file__).resolve(),
            checkpoint_path=ckpt,
            metadata={"tag": name.split(".")[0]},
        )
        print("REGISTERED:", name, rec["sha256"][:16])

if __name__ == "__main__":
    import sys as _sys
    if "--register-only" in _sys.argv:
        _register_manifest_only()
        raise SystemExit(0)

    main()
