#!/usr/bin/env python3
"""
Live Haar-random 3D SO(3) equivariance stress test for Flow4Spin v4 (seed=42)
across 4 periodic benchmarks (Chiral2D 28x32, Kagome 12x12, FeP 4^3, CuO 4^3)
and 1 quenched-disorder OOD monolayer (fcc-Pd/Fe/Ir 48^2 pinDisorder, Kz=0).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

V4_ROOT = Path(os.environ.get("V4_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(V4_ROOT / "src"))
sys.path.insert(0, str(V4_ROOT / "scripts"))

import numpy as np
import torch

from build_dataset_v4_certified import build_frust_tri_j1j2j3, build_kagome_2d, sample_uniform_s2, sha256_file
from flow4spin.neural.network import SpinFlowNet, integrate_spin_flow, problem_to_torch_graph, torch_energy_per_site
from flow4spin.tensor.datasets import build_chiral_skyrmion_2d, load_tb2j_tensor
from flow4spin.tensor.schema import TensorSpinProblem
from run_v4_disordered_benchmarks import apply_quenched_pinning_disorder


def random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float64)


def rotate_problem_so3(prob: TensorSpinProblem, R: np.ndarray) -> TensorSpinProblem:
    J_rot = np.einsum("ab,ebc,dc->ead", R, prob.J, R)
    B_rot = prob.B @ R.T
    # For general uniaxial Kz (n_sites,), construct covariant K_tensor = Kz * (R e_z)(R e_z)^T
    # Note: SpinFlowNet supports full 3x3 K_tensor via prob.K_tensor if present, else Kz=0 for exact SO(3) test.
    K_t = None
    if getattr(prob, "K_tensor", None) is not None:
        K_t = np.einsum("ab,nbc,dc->nad", R, prob.K_tensor, R)
    elif np.any(np.abs(prob.Kz) > 0):
        ez = R[:, 2]
        K_t = prob.Kz[:, None, None] * np.outer(ez, ez)[None, :, :]
    return TensorSpinProblem(
        problem_id=f"{prob.problem_id}_SO3rot",
        n_sites=prob.n_sites,
        repeat=prob.repeat,
        basis_size=prob.basis_size,
        u=prob.u.copy(),
        v=prob.v.copy(),
        J=J_rot,
        Kz=np.zeros_like(prob.Kz),
        K_tensor=K_t,
        B=B_rot,
        offset_mev=prob.offset_mev,
        periodic_kernel=None,
        metadata={**prob.metadata, "so3_rotated": True},
    )


@torch.no_grad()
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

    tb_dir = V4_ROOT / "data" / "tb2j_examples"
    p_dis = apply_quenched_pinning_disorder(
        build_frust_tri_j1j2j3("fcc_PdFeIr_48x48", 48, J1=14.4, J2=-2.48, J3=-2.69, D1=1.0, Kz=0.7, Bz=2.0),
        seed=5200,
    )
    systems = [
        ("Chiral2D_28x32", build_chiral_skyrmion_2d(28, 32, J_fm=1.0, D=1.0, Kz=0.0, Bz=0.45, dmi_type="neel")),
        ("Kagome_12x12", build_kagome_2d(12, 12, j_afm=1.0, dm_z=0.25, kz=0.0, bz=0.0)),
        ("FeP_4x4x4", load_tb2j_tensor(tb_dir / "FeP_exchange.out", repeat=(4, 4, 4), problem_id="FeP_4x4x4")),
        ("CuO_4x4x4", load_tb2j_tensor(tb_dir / "CuO_exchange.out", repeat=(4, 4, 4), problem_id="CuO_4x4x4")),
        ("fcc48_pinDisorder", p_dis),
    ]

    rot_mats = [random_so3(900 + i) for i in range(4)]
    out_sys: dict[str, Any] = {}
    for idx, (label, prob) in enumerate(systems):
        # Convert scalar Kz into K_tensor on base problem too so base & rotated follow identical codepath
        if np.any(np.abs(prob.Kz) > 0) and getattr(prob, "K_tensor", None) is None:
            K_base = np.zeros((prob.n_sites, 3, 3), dtype=np.float64)
            K_base[:, 2, 2] = prob.Kz
            prob = TensorSpinProblem(
                problem_id=prob.problem_id,
                n_sites=prob.n_sites,
                repeat=prob.repeat,
                basis_size=prob.basis_size,
                u=prob.u,
                v=prob.v,
                J=prob.J,
                Kz=np.zeros_like(prob.Kz),
                K_tensor=K_base,
                B=prob.B,
                offset_mev=prob.offset_mev,
                periodic_kernel=prob.periodic_kernel,
                metadata=prob.metadata,
            )
        g_base = problem_to_torch_graph(prob, topk_edges=24, device=device)
        S0 = sample_uniform_s2((4, prob.n_sites), device=device, dtype=torch.float32, gen=torch.Generator(device=device).manual_seed(7000 + idx))
        S_base = integrate_spin_flow(model, g_base, S0, num_steps=16, sampler_mode="ode", guidance_scale=0.0)
        e_base = torch_energy_per_site(g_base, S_base, include_offset=True).detach().cpu().numpy()

        mean_errs, max_errs, e_drifts = [], [], []
        for R in rot_mats:
            gr = problem_to_torch_graph(rotate_problem_so3(prob, R), topk_edges=24, device=device)
            R_t = torch.as_tensor(R, device=device, dtype=torch.float32)
            S0_r = torch.einsum("ab,knb->kna", R_t, S0)
            S_rot = integrate_spin_flow(model, gr, S0_r, num_steps=16, sampler_mode="ode", guidance_scale=0.0)
            e_rot = torch_energy_per_site(gr, S_rot, include_offset=True).detach().cpu().numpy()
            S_exp = torch.einsum("ab,knb->kna", R_t, S_base)
            diff = (S_rot - S_exp).norm(dim=-1)
            mean_errs.append(float(diff.mean().item()))
            max_errs.append(float(diff.max().item()))
            e_drifts.append(float(np.max(np.abs(e_rot - e_base))))

        out_sys[label] = {
            "n_sites": prob.n_sites,
            "n_rotations": len(rot_mats),
            "mean_ode_spin_equiv_err": float(np.mean(mean_errs)),
            "max_ode_spin_equiv_err": float(np.max(max_errs)),
            "max_abs_delta_pure_mev": float(np.max(e_drifts)),
            "base_pure_best_mev": float(np.min(e_base)),
        }
        print(
            f"  [SO3] {label:20s}: mean_dS={out_sys[label]['mean_ode_spin_equiv_err']:.3e} | "
            f"max_dS={out_sys[label]['max_ode_spin_equiv_err']:.3e} | max_|dE|={out_sys[label]['max_abs_delta_pure_mev']:.3e}",
            flush=True,
        )

    doc = {
        "schema": "flow4spin-v4-so3-stress-v1",
        "checkpoint": str(ckpt_p.relative_to(V4_ROOT)) if V4_ROOT in ckpt_p.parents else ckpt_p.name,
        "checkpoint_sha256": ckpt_sha,
        "systems": out_sys,
    }
    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2))
    print(f"[SO3] DONE! Saved {out_p}", flush=True)



def _register_manifest_only():
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from flow4spin.provenance.rw_guard import VerifiedDataStore
    store = VerifiedDataStore(root)
    ckpt = root / "checkpoints/flow4spin_v4_seed42.pt"
    rec = store.register_existing_artifact(
        root / "data/figure_data/v4_so3_stress.json",
        producer=Path(__file__).resolve(),
        checkpoint_path=ckpt,
        metadata={"tag": "v4_so3_stress"},
    )
    print("REGISTERED:", rec["sha256"][:16])

if __name__ == "__main__":
    import sys as _sys
    if "--register-only" in _sys.argv:
        _register_manifest_only()
        raise SystemExit(0)

    main()
