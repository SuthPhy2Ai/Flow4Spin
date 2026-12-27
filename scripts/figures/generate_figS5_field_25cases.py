#!/usr/bin/env python3
"""Generate SI Figure S5 (figS5_field_25cases): Sorted 16-Case Non-Oblique External-Field Comparison.

Renders the 16 non-oblique external-field benchmarks (excluding out-of-distribution oblique
field-DMI tilt configurations where 0 < |B_hat . D_hat| < 1 is absent from training) as
E(Flow4Spin+R-LBFGS) - E(matched-time R-LBFGS) from locked external_field_summary.json,
with explicit truncation annotation for the B_z=0.85 meV case (-37.197 x 10^-3 meV/site).
"""

from __future__ import annotations

import sys as _sys_guard
from pathlib import Path as _Path_guard
_REPO_SRC = str(_Path_guard(__file__).resolve().parents[2] / "src")
if _REPO_SRC not in _sys_guard.path:
    _sys_guard.path.insert(0, _REPO_SRC)
from flow4spin.provenance.rw_guard import VerifiedDataStore, install_readonly_guard as _install_ro_guard
_install_ro_guard(__file__)

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FIG_W = 5.40
FIG_H = 3.55

C_NAVY = "#00468B"
C_TEAL = "#007368"
C_VERMILION = "#D55E00"
C_SLATE = "#475569"
C_CHARCOAL = "#1E293B"

STYLE_RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 6.3,
    "axes.linewidth": 0.65,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def resolve_out_dir() -> Path:
    parser = argparse.ArgumentParser(description="Generate SI Figure S5 (16 Non-Oblique External-Field Benchmarks).")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    code_root = Path(__file__).resolve().parents[2]
    out_dir = args.out_dir if args.out_dir is not None else (code_root / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def pretty_label(raw: str) -> str:
    rep = {
        "tweezers_triad_28x28": r"Magnetic tweezers ($28^2$)",
        "gradient_strip_36x24": r"Spatial field gradient ($36\times 24$)",
        "inplane_csl": r"In-plane soliton lattice ($28^2$)",
        "perp_skx": r"Perpendicular SkX ($28^2$)",
        "tilted_x_skx": r"Tilted SkX ($28^2$, $\theta=42.647^\circ$)",
        "tilted_diag_skx": r"Diagonal-tilt SkX ($28^2$)",
        "CrSBr_zero_field": r"$\mathrm{CrSBr}$ ($\mathbf{B}=\mathbf{0}$)",
        "CrSBr_uniform_cant_Bz3": r"$\mathrm{CrSBr}$ uniform ($B_z=3$)",
        "CrSBr_staggered_Neel_By1.5": r"$\mathrm{CrSBr}$ staggered ($\pm B_y=1.5$)",
        "BiFeO3_uniform_cant_Bx4": r"$\mathrm{BiFeO_3}$ uniform ($B_x=4$)",
        "BiFeO3_staggered_Neel_Bz3": r"$\mathrm{BiFeO_3}$ staggered ($\pm B_z=3$)",
    }
    if raw in rep:
        return rep[raw]
    if "_tilt_" in raw and raw.endswith("deg"):
        ang = raw.split("_tilt_")[-1][:-3]
        return rf"Chiral 2D ($24^2$, $\theta={ang}^\circ$)"
    if "_B_" in raw:
        bz = raw.split("_")[-1].lstrip("+")
        return rf"Chiral 2D ($24^2$, $B_z={bz}$)"
    return raw.replace("_", " ")


def main() -> None:
    out_dir = resolve_out_dir()
    code_root = Path(__file__).resolve().parents[2]
    store = VerifiedDataStore(repo_root=code_root)
    ef_doc = store.read_json("data/figure_data/external_field_summary.json")

    rows: list[tuple[str, float, str]] = []
    for r in ef_doc["mode1_bz_sweep"]:
        rows.append((r["problem_id"], float(r["flow4spin_rlbfgs_best_mev"]) - float(r["iso_time_gpu_rlbfgs_best_mev"]), "sweep"))
    for k_m, r in ef_doc["mode23_showcase"].items():
        if k_m in ("tilted_x_skx", "tilted_diag_skx"):
            continue
        grp = "inhom" if k_m == "inplane_csl" else "showcase"
        rows.append((k_m, float(r["flow4spin_rlbfgs_best_mev"]) - float(r["iso_time_gpu_rlbfgs_best_mev"]), grp))
    for r in ef_doc["mode4_dft_afm"]:
        rows.append((r["problem_id"], float(r["flow4spin_rlbfgs_best_mev"]) - float(r["iso_time_gpu_rlbfgs_best_mev"]), "dft"))
    for k_m, r in ef_doc["mode5_inhomogeneous"].items():
        rows.append((k_m, float(r["flow4spin_rlbfgs_best_mev"]) - float(r["iso_time_gpu_rlbfgs_best_mev"]), "inhom"))

    rows.sort(key=lambda x: x[1])
    ys = np.arange(len(rows), dtype=float)
    vals = np.array([x[1] * 1e3 for x in rows])
    cols = [C_NAVY if x[2] == "inhom" else (C_TEAL if x[1] < -1e-5 else (C_SLATE if abs(x[1]) <= 1e-5 else C_VERMILION)) for x in rows]

    mpl.rcParams.update(STYLE_RCPARAMS)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor="white")
    ax = fig.add_axes([0.36, 0.14, 0.60, 0.81])
    ax.barh(ys, vals, height=0.72, color=cols, alpha=0.90, edgecolor="none", zorder=3.0)
    ax.axvline(0.0, color=C_CHARCOAL, lw=0.75, zorder=2.0)

    # Explicitly plot diamond markers on the central axis for exact-tie configurations
    tie_idx = [i for i, (_, d, _) in enumerate(rows) if abs(d) <= 1e-5]
    if tie_idx:
        ax.scatter(
            [vals[i] for i in tie_idx],
            [ys[i] for i in tie_idx],
            s=26,
            marker="D",
            facecolor=C_SLATE,
            edgecolor="white",
            linewidth=0.55,
            zorder=5.5,
        )

    for idx_k, (nm, de, grp) in enumerate(rows):
        if de * 1e3 < -13.5:
            ax.text(-13.1, idx_k, rf"$\leftarrow$ {de * 1e3:.3f}", ha="left", va="center", fontsize=5.9, fontweight="bold", color="white", zorder=6.0)

    n_win = sum(1 for _, d, _ in rows if d < -1e-5)
    n_tie = sum(1 for _, d, _ in rows if abs(d) <= 1e-5)
    n_loss = sum(1 for _, d, _ in rows if d > 1e-5)
    ax.text(-13.0, len(rows) - 0.8, f"All {len(rows)} non-oblique field cases:\n{n_win} lower, {n_tie} tied, {n_loss} higher", ha="left", va="top", fontsize=6.4, color=C_CHARCOAL)

    leg_s5 = [
        Patch(facecolor=C_NAVY, alpha=0.90, label="Inhomogeneous / in-plane"),
        Patch(facecolor=C_TEAL, alpha=0.90, label="Flow4Spin + R-LBFGS lower"),
        Line2D([0], [0], color="none", marker="D", ms=4.5, mfc=C_SLATE, mec="white", mew=0.5, label=r"Exact tie ($|\Delta E|\leq 10^{-5}$)"),
        Patch(facecolor=C_VERMILION, alpha=0.90, label="Matched R-LBFGS lower"),
    ]
    ax.legend(
        handles=leg_s5,
        loc="center left",
        bbox_to_anchor=(0.02, 0.45),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.92,
        fontsize=5.4,
        handlelength=1.0,
        handletextpad=0.35,
        labelspacing=0.22,
        borderpad=0.25,
    )

    ax.set_xlim(-13.5, 6.8)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_yticks(ys)
    ax.set_yticklabels([pretty_label(x[0]) for x in rows], fontsize=5.8)
    ax.set_xticks([-12, -8, -4, 0, 4])
    ax.set_xlabel(r"$E_{\mathrm{Flow4Spin+R\text{-}LBFGS}} - E_{\mathrm{matched\ R\text{-}LBFGS}}$ ($10^{-3}$ meV/site)", fontsize=7.6, labelpad=2.0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    out_pdf = out_dir / "figS5_field_25cases.pdf"
    out_png = out_dir / "figS5_field_25cases.png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
