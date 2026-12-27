#!/usr/bin/env python3
"""Generate SI Figure S7 (figS8_so3_and_scaling_diagnostics): Algorithmic Equivariance,
First-Principles Runtime Parity, and Quarter-Million-Spin GPU Scaling.

Clean 3-panel diagnostics figure in SI from 100% locked v4 data
(v4_so3_stress.json, dft_tb2j_*json, boundary_scaling.json):
  - Panel a: Haar-random global SO(3) rotation equivariance across 5 diverse benchmarks
    (Chiral 2D 28x32, Kagome 12^2, FeP 4^3, CuO 4^3, and disordered fcc-Pd/Fe/Ir 48^2 pinDisorder).
  - Panel b: Wall-clock runtime parity across all 15 DFT+TB2J crystal supercells colored by log10(d_bar).
  - Panel c: Single-GPU runtime (16-step pure ODE & graph+ODE total) and linear peak memory per seed
    from 16^2 (N=256) to 512^2 (N=262,144).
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

FIG_W = 7.20
FIG_H = 3.05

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
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "axes.linewidth": 0.65,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def resolve_out_dir() -> Path:
    parser = argparse.ArgumentParser(description="Generate SI Figure S7 (SO(3) Equivariance & GPU Scaling).")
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

    so3_doc = store.read_json("data/figure_data/v4_so3_stress.json")
    gpu_all = store.read_json("data/figure_data/dft_tb2j_gpu.json") + store.read_json("data/figure_data/dft_tb2j_extra5_gpu.json")
    bnd = store.read_json("data/figure_data/boundary_scaling.json")

    mpl.rcParams.update(STYLE_RCPARAMS)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor="white")
    ax_m = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_m.set_xlim(0.0, FIG_W)
    ax_m.set_ylim(0.0, FIG_H)
    ax_m.set_aspect("equal")
    ax_m.axis("off")

    def add_tag(x: float, y: float, tag: str) -> None:
        fig.text(x / FIG_W, y / FIG_H, tag, ha="left", va="top", fontsize=11.0, fontweight="bold", fontfamily="sans-serif", color="#111827", zorder=50.0)

    y0 = 0.48
    h0 = 2.26

    # Panel a: Haar SO(3) rotation equivariance across 5 diverse benchmarks (including disordered fcc 48^2)
    add_tag(0.08, y0 + h0 + 0.24, "a")
    ax_a = fig.add_axes([0.62 / FIG_W, y0 / FIG_H, 1.62 / FIG_W, h0 / FIG_H])
    sys_order = [
        ("Chiral2D_28x32", "Chiral\n$28\\times 32$"),
        ("Kagome_12x12", "Kag.\n$12^2$"),
        ("FeP_4x4x4", "FeP\n$4^3$"),
        ("CuO_4x4x4", "CuO\n$4^3$"),
        ("fcc48_pinDisorder", "Disord.\n$48^2$"),
    ]
    xs_a = np.arange(len(sys_order), dtype=float)
    mean_e = [max(float(so3_doc["systems"][k]["mean_ode_spin_equiv_err"]), 1e-8) for k, _ in sys_order]
    max_e = [max(float(so3_doc["systems"][k]["max_ode_spin_equiv_err"]), 1e-8) for k, _ in sys_order]
    de_e = [max(float(so3_doc["systems"][k]["max_abs_delta_pure_mev"]), 1e-8) for k, _ in sys_order]
    w = 0.25
    ax_a.bar(xs_a - w, mean_e, width=w, color=C_NAVY, alpha=0.90, label=r"Mean $\delta S$")
    ax_a.bar(xs_a, max_e, width=w, color=C_TEAL, alpha=0.85, label=r"Max $\delta S$")
    ax_a.bar(xs_a + w, de_e, width=w, color=C_VERMILION, alpha=0.85, label=r"Max $|\Delta E|$ (meV/site)")
    ax_a.set_yscale("log")
    ax_a.set_ylim(2e-8, 5e-3)
    ax_a.set_xticks(xs_a)
    ax_a.set_xticklabels([lbl for _, lbl in sys_order], fontsize=5.6)
    ax_a.set_yticks([1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
    ax_a.set_ylabel(r"Haar $\mathrm{SO}(3)$ equivariance error", fontsize=7.2, labelpad=1.5)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, fontsize=5.4, handlelength=0.9, labelspacing=0.14, borderpad=0.06)
    for sp in ("top", "right"):
        ax_a.spines[sp].set_visible(False)

    # Panel b: 15-crystal wall-clock runtime parity scatter with log10(d_bar) colorbar
    add_tag(2.40, y0 + h0 + 0.24, "b")
    ax_b = fig.add_axes([2.86 / FIG_W, y0 / FIG_H, 1.54 / FIG_W, h0 / FIG_H])
    tf = np.array([float(r["flow4spin_rlbfgs_s"]) for r in gpu_all])
    tr = np.array([float(r["gpu_rlbfgs_s"]) for r in gpu_all])
    degs = np.array([float(r["mean_deg"]) for r in gpu_all])
    t_lim = max(float(tf.max()), float(tr.max())) * 1.12
    ax_b.plot([0.0, t_lim], [0.0, t_lim], color=C_SLATE, ls="--", lw=0.80, zorder=1.5)
    sc_b = ax_b.scatter(tr, tf, c=np.log10(np.maximum(degs, 1.0)), cmap="viridis", vmin=1.0, vmax=2.8, s=34, edgecolor="#111827", lw=0.45, zorder=4.5)
    n_fast = int(np.sum(tf < tr))
    ax_b.text(0.08, t_lim * 0.94, f"Flow4Spin faster:\n{n_fast} of 15 supercells", ha="left", va="top", fontsize=6.2, color=C_NAVY, fontweight="bold")
    ax_b.text(t_lim * 0.94, 0.14, "All 15 parity\n" + r"($\Delta E=0.000$)", ha="right", va="bottom", fontsize=6.0, color=C_TEAL)
    ax_b.set_xlim(0.0, t_lim)
    ax_b.set_ylim(0.0, t_lim)
    ax_b.set_xticks([0, 1, 2, 3])
    ax_b.set_yticks([0, 1, 2, 3])
    ax_b.set_xlabel("Random-start R-LBFGS (s)", fontsize=7.2, labelpad=1.8)
    ax_b.set_ylabel("Flow4Spin + R-LBFGS (s)", fontsize=7.2, labelpad=1.6)
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)
    cax_b = fig.add_axes([4.44 / FIG_W, (y0 + 0.34) / FIG_H, 0.065 / FIG_W, 1.38 / FIG_H])
    cb_b = fig.colorbar(sc_b, cax=cax_b, ticks=[1.0, 1.5, 2.0, 2.5])
    cb_b.ax.tick_params(labelsize=5.7, length=2.0, pad=1.4)
    cb_b.outline.set_linewidth(0.45)
    cax_b.set_title(r"$\log_{10}\bar{d}$", fontsize=6.2, pad=3.0, color=C_CHARCOAL)

    # Panel c: Quarter-million-spin GPU runtime & linear peak memory scaling
    add_tag(4.84, y0 + h0 + 0.24, "c")
    ax_c = fig.add_axes([5.30 / FIG_W, y0 / FIG_H, 1.48 / FIG_W, h0 / FIG_H])
    sc2 = bnd["scale_2d"]
    ns = np.array([float(r["n_sites"]) for r in sc2])
    t_inf = np.array([float(r["inference_s"]) for r in sc2])
    t_tot = np.array([float(r["total_s"]) for r in sc2])
    vram_k = np.array([float(r["peak_vram_mib"]) / max(float(r["batch_k"]), 1.0) for r in sc2])

    ax_c.loglog(ns, t_tot, color=C_NAVY, lw=1.75, marker="o", ms=3.8, label="Total (graph + ODE)", zorder=5.0)
    ax_c.loglog(ns, t_inf, color=C_TEAL, lw=1.35, ls="--", marker="s", ms=3.2, label="16-step ODE only", zorder=4.5)
    ax_c.set_ylim(0.08, 18.0)
    ax_c.set_yticks([0.1, 0.3, 1.0, 3.0, 10.0])
    ax_c.set_yticklabels([r"$0.1$", r"$0.3$", r"$1.0$", r"$3.0$", r"$10$"], fontsize=6.6)
    ax_c.set_xlabel(r"Supercell size $N = L^2$", fontsize=7.2, labelpad=1.8)
    ax_c.set_ylabel("GPU runtime (s)", fontsize=7.2, color=C_NAVY, labelpad=1.5)
    ax_c.tick_params(axis="y", colors=C_NAVY)

    ax_c2 = ax_c.twinx()
    ax_c2.loglog(ns, vram_k, color=C_VERMILION, lw=1.35, ls="-.", marker="^", ms=3.4, label="Peak memory per trajectory", zorder=4.0)
    ax_c2.loglog(ns[-4:], vram_k[-1] * (ns[-4:] / ns[-1]), color=C_SLATE, ls=":", lw=0.80, label=r"$\mathcal{O}(N)$ slope")
    ax_c2.set_ylim(10.0, 120000.0)
    ax_c2.set_yticks([100, 1000, 10000])
    ax_c2.set_yticklabels([r"$10^2$", r"$10^3$", r"$10^4$"], fontsize=6.4)
    ax_c2.minorticks_off()
    ax_c2.set_ylabel("Peak memory (MiB)", fontsize=7.0, color=C_VERMILION, labelpad=1.5)
    ax_c2.tick_params(axis="y", colors=C_VERMILION)

    ax_c.set_xlim(180.0, 380000.0)
    ax_c.set_xticks([256, 4096, 16384, 65536, 262144])
    ax_c.set_xticklabels([r"$16^2$", r"$64^2$", r"$128^2$", r"$256^2$", r"$512^2$"], fontsize=6.2)
    ax_c.minorticks_off()
    ax_c.spines["top"].set_visible(False)
    ax_c2.spines["top"].set_visible(False)

    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, fontsize=6.3, handlelength=1.05, labelspacing=0.14, borderpad=0.06)

    out_pdf = out_dir / "figS8_so3_and_scaling_diagnostics.pdf"
    out_png = out_dir / "figS8_so3_and_scaling_diagnostics.png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
