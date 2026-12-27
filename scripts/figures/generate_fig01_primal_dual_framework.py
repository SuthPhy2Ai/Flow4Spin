#!/usr/bin/env python3
"""Generate Main Figure 1 (fig01_primal_dual_framework): Conceptual Primal-Dual Framework.

Single-tier overview schematic rendered from locked disk data:
  - Primal leg: exact full-graph effective fields h_i + sparse SO(3) message passing over N_{k_max},
    deterministic geodesic ODE transport on (S^2)^N + manifold refinement -> variational upper bound E(S*)/N.
  - Dual leg: unitary Bloch q-space block-diagonalization into N_c decoupled 3B x 3B Hermitian cones,
    outward rational pi intervals + division-free Bareiss elimination over Z[i] -> exact lower bound L_exact <= E*/N.
"""

from __future__ import annotations

import sys as _sys_guard
from pathlib import Path as _Path_guard
_REPO_SRC = str(_Path_guard(__file__).resolve().parents[2] / "src")
if _REPO_SRC not in _sys_guard.path:
    _sys_guard.path.insert(0, _REPO_SRC)
_FIG_DIR = str(_Path_guard(__file__).resolve().parent)
if _FIG_DIR not in _sys_guard.path:
    _sys_guard.path.insert(0, _FIG_DIR)
from flow4spin.provenance.rw_guard import VerifiedDataStore, install_readonly_guard as _install_ro_guard
_install_ro_guard(__file__)

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import _fig01_framework_helpers as f01


def resolve_out_dir() -> Path:
    parser = argparse.ArgumentParser(description="Generate Main Figure 1 (Primal-Dual Framework).")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    code_root = Path(__file__).resolve().parents[2]
    out_dir = args.out_dir if args.out_dir is not None else (code_root / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def main() -> None:
    out_dir = resolve_out_dir()
    code_root = Path(__file__).resolve().parents[2]
    store = VerifiedDataStore(repo_root=code_root)

    jij_doc = json.loads((code_root / "data/inputs/MnPS3_detailed_Jij.json").read_text(encoding="utf-8"))
    ov_tex = store.read_npz("data/figure_data/overview_textures.npz")
    canted_spins = np.asarray(ov_tex["canted_12x12"], dtype=float)
    pure_spins = np.asarray(ov_tex["matched_skx_pure_flow"], dtype=float)
    sky_spins = np.asarray(ov_tex["matched_skx_polished"], dtype=float)
    sky_shape = tuple(int(x) for x in ov_tex["matched_skx_shape"]) if "matched_skx_shape" in ov_tex else (48, 48)
    sky_grid = sky_spins.reshape(sky_shape[0], sky_shape[1], 3)
    train_meta = store.read_json("data/figure_data/flow4spin_train_log.json")

    q_charge = round(f01.compute_berg_luscher_q(sky_grid))
    psd_mat = f01.assemble_mnps3_psd_block(jij_doc)

    fig_w = f01.FIG_W  # 7.20 in
    fig_h = 2.60       # original y in [2.30, 4.90]

    matplotlib.rcParams.update(f01.STYLE_RCPARAMS)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor="white")

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, fig_w)
    ax.set_ylim(2.30, 4.90)
    ax.set_aspect("equal")
    ax.axis("off")

    cmap_sky = mcolors.LinearSegmentedColormap.from_list(
        "sky_div", ["#00468B", "#6BA3D6", "#F8FAFC", "#E58A54", "#A61C1C"]
    )

    f01.draw_col0_input_crystal(ax, jij_doc, canted_spins, cmap_sky)
    f01.draw_curved_arrow(ax, (1.30, 3.74), (1.84, 4.10), color=f01.C_NAVY, lw=1.35, rad=-0.16)
    f01.draw_curved_arrow(ax, (1.30, 3.48), (1.86, 2.94), color=f01.C_TEAL, lw=1.35, rad=0.16)
    ax.plot([1.84, 5.26], [3.53, 3.53], ls=":", lw=0.65, color="#CBD5E1", zorder=2.0)

    f01.draw_left_leg(ax, train_meta, canted_spins, pure_spins, sky_spins)
    f01.draw_right_leg(ax, sky_grid, psd_mat)
    f01.draw_col3_certified_skyrmion(ax, sky_grid, q_charge, cmap_sky)

    out_pdf = out_dir / "fig01_primal_dual_framework.pdf"
    out_png = out_dir / "fig01_primal_dual_framework.png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png} (Q={q_charge})")


if __name__ == "__main__":
    main()
