#!/usr/bin/env python3
"""Render all 13 Flow4Spin publication figures (6 Main + 7 SI; vector PDF + 450 DPI PNG)."""

from __future__ import annotations

# --- Flow4Spin Read-Only Provenance Guard (plotting scripts have ZERO write permission to data) ---
import sys as _sys_guard
from pathlib import Path as _Path_guard
_REPO_SRC = str(_Path_guard(__file__).resolve().parents[2] / "src")
if _REPO_SRC not in _sys_guard.path:
    _sys_guard.path.insert(0, _REPO_SRC)
from flow4spin.provenance.rw_guard import install_readonly_guard as _install_ro_guard
_install_ro_guard(__file__, allow_figure_subprocesses=True)

import argparse
from pathlib import Path
import subprocess
import sys

ACTIVE_SCRIPTS = [
    "generate_fig01_primal_dual_framework.py",          # Main Fig. 1 (Primal-dual theoretical framework)
    "generate_fig02_flow4spin_architecture.py",         # Main Fig. 2 (SO(3)-equivariant velocity architecture & training curve)
    "generate_fig03_frustrated_chiral_glass.py",        # Main Fig. 3 (Zero-shot quenched-disorder frustrated monolayers)
    "generate_fig04_field_controlled_textures.py",      # Main Fig. 4 (Inhomogeneous & tilted-field spin textures & phase diagram)
    "generate_fig05_dft_crystal_textures_and_cert.py",  # Main Fig. 5 (3D DFT crystal magnetic structures & exact Bareiss certification)
    "generate_fig06_mesoscopic_textures_and_regimes.py",# Main Fig. 6 (Extended 2D/3D textures & 15-system operational regime map)
    "generate_fig11_si_downfolding_reconstruction.py",  # SI Fig. S1 (Crystal-to-graph downfolding & 1:1 3D reconstruction)
    "generate_fig03_skyrmion_evolution.py",             # SI Fig. S2 (Geodesic flow t-evolution on 28x32 chiral magnet)
    "generate_figS3_pdfeir_extended.py",                # SI Fig. S3 (Disordered 96^2 textures, ODE evolution & 48^2 realizations)
    "generate_fig06_local_vs_global_order.py",          # SI Fig. S4 (28x32 multi-solver real- & reciprocal-space comparison)
    "generate_figS5_field_25cases.py",                  # SI Fig. S5 (16-case non-oblique external-field energy comparison)
    "generate_figS6_inference_ablations.py",            # SI Fig. S6 (Controlled inference ablations)
    "generate_figS8_so3_and_scaling_diagnostics.py",    # SI Fig. S7 (Haar SO(3) equivariance, DFT runtime & 16^2-512^2 GPU scaling)
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render all 13 Flow4Spin publication figures (6 Main + 7 SI) from verified data."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory forwarded to every figure script.",
    )
    args = parser.parse_args()
    forward_args = ["--out-dir", str(args.out_dir)] if args.out_dir is not None else []
    fig_dir = Path(__file__).resolve().parent
    for name in ACTIVE_SCRIPTS:
        script = fig_dir / name
        subprocess.run([sys.executable, str(script), *forward_args], check=True)


if __name__ == "__main__":
    main()
