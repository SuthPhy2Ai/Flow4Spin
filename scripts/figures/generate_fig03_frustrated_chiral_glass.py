#!/usr/bin/env python3
"""Generate Main Figure 3 (fig03_frustrated_chiral_glass): Microscopic-to-Mesoscopic
Zero-Shot Quenched-Disorder Frustrated Monolayers (18^2 -> 1500^2, up to 2.25M Spins).

Renders from 100% locked v4 disk data
(v4_mesoscopic_scaling.json, v4_disordered_zeroshot.json, v4_disordered_viz.npz):
  - Panel a: Shared-x two-subpanel microscopic-to-mesoscopic scaling ladder on pinning-disordered
    fcc-Pd/Fe/Ir(111) from 18^2 (N=324) to 1500^2 (N=2,250,000, single 24 GB RTX 4090 D ceiling):
      Top: Delta E = E_method - E_RLB500^mean (meV/site) comparing 4 standalone baselines
           (Flow4Spin 16-step ODE, GPU RBB 500, GPU R-LBFGS 500, compiled-C
           standard sequential SA-MC+OR 350 & 3k sweeps) plus Flow4Spin + R-LBFGS.
      Bottom: Shared-x log-scale wall-clock runtime (s), showing Flow4Spin and
           Flow4Spin + R-LBFGS outpacing SA-MC 350 (3x-4.5x) and SA-MC 3k (25x-39x)
           at mesoscopic scales while avoiding RBB/R-LBFGS topological-glass arrest.
  - Panel b: Step-by-step energy relaxation dynamics on pinning-disordered 72^2 fcc-Pd/Fe/Ir(111)
    from identical paramagnetic S0 (eval_seed=6001, v4_relaxation_trajectories.json):
      Top: Full descent from S0 (steps / MC sweeps 1 -> 3000) showing fast local-descent drop,
           smooth 16-step Flow4Spin descent, and slow noisy thermal cooling of SA-MC 3k.
      Bottom: Zoomed plateau breakthrough ([-30.585, -30.18] meV/site) exposing flat metastable
           plateaus of RBB 500 (-30.356) and R-LBFGS 500 (-30.369), Flow4Spin
           clearing the plateau at step 16 (-30.405), Flow4Spin + R-LBFGS (-30.480),
           and SA-MC 3k crossing the plateau only after ~1790 sweeps (final -30.552).
  - Panel c: Real-space S_z(r) in true isotropic fcc(111) triangular coordinates on disordered
    fcc-Pd/Fe/Ir(111) 72^2 pinning (Flow4Spin + R-LBFGS vs 500-step R-LBFGS).
  - Panel d: Local Berg-Luscher topological charge density rho_Q(r) on the exact same disordered
    72^2 lattice (equilateral NN (1,-1) triangulation), showing 18.228x suppression of
    opposite-vorticity (q=+1) antiskyrmion jamming.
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
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import hofmann_magnetism_utils as hmu

FIG_W = 7.20
FIG_H = 5.02

C_NAVY = "#00468B"       # Flow4Spin + R-LBFGS
C_AZURE = "#0284C7"      # Flow4Spin (16-step ODE)
C_AMBER = "#D97706"      # RBB 500
C_VERMILION = "#D95F02"  # R-LBFGS 500
C_CRIMSON = "#B91C1C"    # SA-MC 350
C_TEAL = "#0F766E"       # SA-MC 3k
C_SLATE = "#475569"
C_CHARCOAL = "#1E293B"

STYLE_RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.58,
    "ytick.major.width": 0.58,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def resolve_out_dir() -> Path:
    parser = argparse.ArgumentParser(description="Generate Main Figure 3 (Microscopic-to-Mesoscopic Disordered Monolayers).")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    code_root = Path(__file__).resolve().parents[2]
    out_dir = args.out_dir if args.out_dir is not None else (code_root / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def compute_berg_luscher_density(spins: np.ndarray) -> np.ndarray:
    s = np.asarray(spins, dtype=np.float64)
    s = s / np.maximum(np.linalg.norm(s, axis=-1, keepdims=True), 1e-12)
    s00 = s
    s10 = np.roll(s, -1, axis=0)
    s01 = np.roll(s, -1, axis=1)
    s11 = np.roll(np.roll(s, -1, axis=0), -1, axis=1)

    def _tri_omega(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        num = np.sum(a * np.cross(b, c), axis=-1)
        den = 1.0 + np.sum(a * b, axis=-1) + np.sum(b * c, axis=-1) + np.sum(c * a, axis=-1)
        return 2.0 * np.arctan2(num, den)

    # Physical equilateral nearest-neighbor (1,-1) diagonal split on 60-deg triangular lattice
    return (_tri_omega(s00, s10, s01) + _tri_omega(s10, s11, s01)) / (4.0 * np.pi)


def rasterize_fcc111_scalar(field_2d: np.ndarray, res_per_site: int = 4, smooth_sigma_px: float = 0.0) -> tuple[np.ndarray, list[float]]:
    arr = np.asarray(field_2d, dtype=np.float64)
    L = int(arr.shape[0])
    s3_2 = float(np.sqrt(3.0) / 2.0)
    w_phys, h_phys = float(L), float(L) * s3_2
    nx_p = max(256, L * res_per_site)
    ny_p = max(222, int(round(nx_p * s3_2)))

    xs = np.linspace(0.0, w_phys, nx_p, endpoint=False)
    ys = np.linspace(0.0, h_phys, ny_p, endpoint=False)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    v = yy / s3_2
    u = xx - 0.5 * v
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    du = u - u0
    dv = v - v0
    i0, i1 = np.mod(u0, L), np.mod(u0 + 1, L)
    j0, j1 = np.mod(v0, L), np.mod(v0 + 1, L)
    img = (
        (1.0 - du) * (1.0 - dv) * arr[i0, j0]
        + du * (1.0 - dv) * arr[i1, j0]
        + (1.0 - du) * dv * arr[i0, j1]
        + du * dv * arr[i1, j1]
    )
    if smooth_sigma_px > 0.0:
        rad = max(1, int(round(3.0 * smooth_sigma_px)))
        kx = np.arange(-rad, rad + 1, dtype=np.float64)
        ker = np.exp(-0.5 * (kx / smooth_sigma_px) ** 2)
        ker /= ker.sum()
        tmp = np.apply_along_axis(lambda r: np.convolve(r, ker, mode="same"), 1, img)
        img = np.apply_along_axis(lambda c: np.convolve(c, ker, mode="same"), 0, tmp)
    return img, [0.0, w_phys, 0.0, h_phys]


def main() -> None:
    out_dir = resolve_out_dir()
    code_root = Path(__file__).resolve().parents[2]
    store = VerifiedDataStore(repo_root=code_root)

    meso_doc = store.read_json("data/figure_data/v4_mesoscopic_scaling.json")
    dis_doc = store.read_json("data/figure_data/v4_disordered_zeroshot.json")
    traj_doc = store.read_json("data/figure_data/v4_relaxation_trajectories.json")
    viz_npz = store.read_npz("data/figure_data/v4_disordered_viz.npz")

    scales = meso_doc["scales"]
    ood_rows = dis_doc["suite_b_ood_disordered"]

    mpl.rcParams.update(STYLE_RCPARAMS)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor="white")
    ax_m = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_m.set_xlim(0.0, FIG_W)
    ax_m.set_ylim(0.0, FIG_H)
    ax_m.set_aspect("equal")
    ax_m.axis("off")

    def add_tag(x: float, y: float, tag: str) -> None:
        fig.text(
            x / FIG_W, y / FIG_H, tag,
            ha="left", va="top", fontsize=11.0, fontweight="bold",
            fontfamily="sans-serif", color="#111827", zorder=50.0,
        )

    cmap_sz = mcolors.LinearSegmentedColormap.from_list(
        "sz_div", ["#00468B", "#6BA3D6", "#F8FAFC", "#E58A54", "#A61C1C"]
    )
    cmap_rho = mcolors.LinearSegmentedColormap.from_list(
        "rho_div", ["#00468B", "#6BA3D6", "#FFFFFF", "#F4A261", "#C1121F"]
    )

    # =========================================================================
    # ROW 1 (a, b): Microscopic-to-Mesoscopic Scaling (18^2 -> 1500^2) & 72^2 Relaxation Dynamics
    # =========================================================================
    y_bot_r1 = 2.54
    h_a_bot = 0.66
    gap_ab = 0.06
    y_a_top = y_bot_r1 + h_a_bot + gap_ab  # 3.26
    h_a_top = 1.28                          # top = 4.54
    h_b_tot = h_a_bot + gap_ab + h_a_top    # 2.00

    # Shared compact two-row legend separating standalone solvers and Flow4Spin + R-LBFGS
    leg_handles = [
        Line2D([0], [0], color=C_AZURE, lw=1.6, ls="-", marker="o", ms=3.8, mfc=C_AZURE, mec="white", mew=0.4, label="Flow4Spin (16-step ODE)"),
        Line2D([0], [0], color=C_AMBER, lw=1.05, ls=":", marker="v", ms=3.5, mfc=C_AMBER, mec="white", mew=0.35, label="RBB 500"),
        Line2D([0], [0], color=C_VERMILION, lw=1.1, ls="--", marker="^", ms=3.6, mfc=C_VERMILION, mec="white", mew=0.35, label="R-LBFGS 500"),
        Line2D([0], [0], color=C_CRIMSON, lw=1.1, ls="-.", marker="s", ms=3.3, mfc=C_CRIMSON, mec="white", mew=0.35, label="SA-MC 350"),
        Line2D([0], [0], color=C_TEAL, lw=1.15, ls=":", marker="D", ms=3.2, mfc=C_TEAL, mec="white", mew=0.35, label="SA-MC 3k"),
        Line2D([0], [0], color=C_NAVY, lw=1.65, ls="-", marker="*", ms=5.6, mfc=C_NAVY, mec="white", mew=0.35, label="Flow4Spin + R-LBFGS"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.998),
        ncol=3,
        frameon=False,
        fontsize=6.4,
        columnspacing=1.00,
        handlelength=1.50,
        handletextpad=0.34,
        labelspacing=0.18,
        borderpad=0.04,
    )

    # Panel a: Shared-x stack (pinning-disordered fcc-Pd/Fe/Ir, 18^2 -> 1500^2)
    add_tag(0.06, y_a_top + h_a_top + 0.14, "a")
    ax_at = fig.add_axes([0.64 / FIG_W, y_a_top / FIG_H, 2.86 / FIG_W, h_a_top / FIG_H])
    ax_ab = fig.add_axes([0.64 / FIG_W, y_bot_r1 / FIG_H, 2.86 / FIG_W, h_a_bot / FIG_H])

    ns = np.array([float(r["n_sites"]) for r in scales])
    ref_a = np.array([float(r["rlbfgs_500"]["mean_mev"]) for r in scales])
    de_rbb = np.array([float(r["rbb_500"]["mean_mev"]) for r in scales]) - ref_a
    de_fpure = np.array([float(r["f4s_pure"]["mean_mev"]) for r in scales]) - ref_a
    de_fref = np.array([float(r["f4s_rlbfgs"]["mean_mev"]) for r in scales]) - ref_a
    de_mc350 = np.array([float(r["pure_mc_350"]["mean_mev"]) for r in scales]) - ref_a
    de_mc3k = np.array([float(r["pure_mc_3k"]["mean_mev"]) for r in scales]) - ref_a

    t_rbb = np.array([float(r["rbb_500"]["time_s"]) for r in scales])
    t_rlb = np.array([float(r["rlbfgs_500"]["time_s"]) for r in scales])
    t_fpure = np.array([float(r["f4s_pure"]["flow_s"]) for r in scales])
    t_fref = np.array([float(r["f4s_rlbfgs"]["total_with_gb_s"]) for r in scales])
    t_mc350 = np.array([float(r["pure_mc_350"]["time_s"]) for r in scales])
    t_mc3k = np.array([float(r["pure_mc_3k"]["time_s"]) for r in scales])

    for ax_sub in (ax_at, ax_ab):
        ax_sub.set_xscale("log")
        ax_sub.set_xlim(220.0, 3.6e6)
        ax_sub.axvspan(576.0, 3.6e6, color="#EFF6FF", alpha=0.62, zorder=0.3)
        ax_sub.axvline(576.0, color=C_SLATE, ls="--", lw=0.60, alpha=0.70, zorder=1.0)
        ax_sub.axvline(2250000.0, color="#64748B", ls=":", lw=0.65, alpha=0.75, zorder=1.0)
        ax_sub.grid(axis="y", color="#E2E8F0", lw=0.45, ls="-", zorder=0.5)
        for sp in ("top", "right"):
            ax_sub.spines[sp].set_visible(False)

    # Top subpanel: Energy Delta E relative to R-LBFGS 500 mean
    ax_at.axhline(0.0, color=C_VERMILION, ls="--", lw=0.95, zorder=2.2)
    ax_at.plot(ns, de_rbb, color=C_AMBER, ls=":", lw=1.05, marker="v", ms=3.0, mfc=C_AMBER, mec="white", mew=0.3, zorder=2.8)
    ax_at.plot(ns, de_mc350, color=C_CRIMSON, ls="-.", lw=1.05, marker="s", ms=2.8, mfc=C_CRIMSON, mec="white", mew=0.3, zorder=3.3)
    ax_at.plot(ns, de_mc3k, color=C_TEAL, ls=":", lw=1.10, marker="D", ms=2.8, mfc=C_TEAL, mec="white", mew=0.3, zorder=3.5)
    ax_at.plot(ns, de_fpure, color=C_AZURE, ls="-", lw=1.55, marker="o", ms=3.5, mfc=C_AZURE, mec="white", mew=0.4, zorder=4.8)
    ax_at.plot(ns, de_fref, color=C_NAVY, ls="-", lw=1.55, marker="*", ms=5.0, mfc=C_NAVY, mec="white", mew=0.3, zorder=5.2)

    ax_at.text(720.0, 0.118, r"Zero-shot ($N>576$)", fontsize=6.4, color=C_NAVY, ha="left", va="top", zorder=6.0)
    ax_at.text(2.05e6, 0.118, r"Mesoscopic ($2.25\times 10^6$)", fontsize=6.4, color=C_SLATE, ha="right", va="top", zorder=6.0)
    ax_at.set_ylim(-0.36, 0.13)
    ax_at.set_yticks([-0.30, -0.20, -0.10, 0.00, 0.10])
    ax_at.set_xticks([324, 576, 2304, 9216, 57600, 230400, 921600, 2250000])
    ax_at.set_xticklabels([])
    ax_at.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_at.set_ylabel(r"$\Delta E$ (meV/site)", labelpad=1.8)

    # Bottom subpanel: Wall-clock runtime (log scale spanning 0.03s -> 4000s)
    ax_ab.set_yscale("log")
    ax_ab.plot(ns, t_rbb, color=C_AMBER, ls=":", lw=0.95, marker="v", ms=2.5, mfc=C_AMBER, mec="white", mew=0.25, zorder=2.8)
    ax_ab.plot(ns, t_rlb, color=C_VERMILION, ls="--", lw=0.95, marker="^", ms=2.6, mfc=C_VERMILION, mec="white", mew=0.25, zorder=3.0)
    ax_ab.plot(ns, t_mc350, color=C_CRIMSON, ls="-.", lw=1.00, marker="s", ms=2.4, mfc=C_CRIMSON, mec="white", mew=0.25, zorder=3.3)
    ax_ab.plot(ns, t_mc3k, color=C_TEAL, ls=":", lw=1.05, marker="D", ms=2.4, mfc=C_TEAL, mec="white", mew=0.25, zorder=3.5)
    ax_ab.plot(ns, t_fpure, color=C_AZURE, ls="-", lw=1.45, marker="o", ms=3.0, mfc=C_AZURE, mec="white", mew=0.35, zorder=4.8)
    ax_ab.plot(ns, t_fref, color=C_NAVY, ls="-", lw=1.40, marker="*", ms=4.4, mfc=C_NAVY, mec="white", mew=0.25, zorder=5.0)

    ax_ab.axvline(115000.0, color="#94A3B8", ls=":", lw=0.55, alpha=0.80, zorder=1.0)
    ax_ab.text(90000.0, 0.038, r"$K{=}4$", fontsize=6.4, color=C_SLATE, ha="right", va="bottom", zorder=6.0)
    ax_ab.text(145000.0, 0.038, r"$K{=}1$", fontsize=6.4, color=C_SLATE, ha="left", va="bottom", zorder=6.0)
    ax_ab.set_ylim(0.025, 6500.0)
    ax_ab.set_yticks([0.1, 1.0, 10.0, 100.0, 1000.0])
    ax_ab.set_yticklabels([r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$", r"$10^{2}$", r"$10^{3}$"], fontsize=6.4)
    ax_ab.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_ab.set_xticks([324, 576, 2304, 9216, 57600, 230400, 921600, 2250000])
    ax_ab.set_xticklabels([r"$18^2$", r"$24^2$", r"$48^2$", r"$96^2$", r"$240^2$", r"$480^2$", r"$960^2$", r"$1500^2$"], fontsize=6.4)
    ax_ab.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_ab.set_xlabel(r"Pinning-disordered lattice size $N=L^2$", labelpad=1.6)
    ax_ab.set_ylabel(r"Time (s)", fontsize=6.8, labelpad=2.5)

    # Panel b: Step-by-step energy relaxation on pinning-disordered 72^2 fcc-Pd/Fe/Ir(111)
    #   Top: Full descent from paramagnetic S0 (1 -> 3000 steps/sweeps)
    #   Bottom: High-resolution plateau breakthrough zoom ([-30.585, -30.18] meV/site)
    add_tag(3.66, y_a_top + h_a_top + 0.14, "b")
    h_b_bot = 1.15
    gap_b = 0.23
    h_b_top = h_b_tot - h_b_bot - gap_b  # 0.62
    y_b_top = y_bot_r1 + h_b_bot + gap_b

    ax_bt = fig.add_axes([4.26 / FIG_W, y_b_top / FIG_H, 2.84 / FIG_W, h_b_top / FIG_H])
    ax_bb = fig.add_axes([4.26 / FIG_W, y_bot_r1 / FIG_H, 2.84 / FIG_W, h_b_bot / FIG_H])

    rbb_h = np.asarray(traj_doc["rbb_500_k0_hist"], dtype=float)
    rlb_h = np.asarray(traj_doc["rlbfgs_500_k0_hist"], dtype=float)
    f4s_ode = np.asarray(traj_doc["f4s_ode16_k0_hist"], dtype=float)
    f4s_pol = np.asarray(traj_doc["f4s_pol300_k0_hist"], dtype=float)
    mc_s = np.asarray(traj_doc["pure_mc_3k_steps"], dtype=float)
    mc_h = np.asarray(traj_doc["pure_mc_3k_k0_hist"], dtype=float)

    # Exact step indices (top subpanel uses step+1 for log axis at step=0; bottom zoom uses exact step!)
    x_rbb_t = np.arange(len(rbb_h), dtype=float) + 1.0
    x_rlb_t = np.arange(len(rlb_h), dtype=float) + 1.0
    x_ode_t = np.arange(len(f4s_ode), dtype=float) + 1.0
    x_pol_t = np.arange(len(f4s_pol), dtype=float) + float(len(f4s_ode))
    x_mc_t = mc_s + 1.0

    x_rbb_b = np.arange(len(rbb_h), dtype=float)
    x_rlb_b = np.arange(len(rlb_h), dtype=float)
    x_ode_b = np.arange(len(f4s_ode), dtype=float)
    x_pol_b = np.arange(len(f4s_pol), dtype=float) + float(len(f4s_ode) - 1)
    x_mc_b = mc_s.copy()

    # Top subpanel of Panel b: Full descent from paramagnetic S0
    ax_bt.plot(x_rbb_t, rbb_h, color=C_AMBER, lw=0.95, alpha=0.90, zorder=2.5)
    ax_bt.plot(x_rlb_t, rlb_h, color=C_VERMILION, ls="--", lw=1.10, zorder=3.0)
    ax_bt.plot(x_mc_t, mc_h, color=C_TEAL, lw=1.00, alpha=0.92, zorder=2.8)
    ax_bt.plot(x_ode_t, f4s_ode, color=C_AZURE, lw=1.65, zorder=4.8)
    ax_bt.scatter([x_ode_t[-1]], [f4s_ode[-1]], s=18, color=C_AZURE, edgecolor="white", lw=0.35, zorder=5.2)
    ax_bt.plot(x_pol_t, f4s_pol, color=C_NAVY, lw=1.35, zorder=4.5)
    ax_bt.scatter([x_pol_t[-1]], [f4s_pol[-1]], s=28, marker="*", color=C_NAVY, edgecolor="white", lw=0.28, zorder=5.4)
    ax_bt.add_patch(Rectangle((12.0, -31.2), 3400.0, 2.2, facecolor="#EFF6FF", edgecolor="#64748B", lw=0.50, ls="--", zorder=1.0))
    ax_bt.text(22.0, -23.5, r"Plateau zoom below ($72^2$ pin.)", fontsize=6.4, color=C_SLATE, ha="left", va="bottom",
               bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.6))

    ax_bt.set_xscale("log")
    ax_bt.set_xlim(1.0, 3600.0)
    ax_bt.set_ylim(-32.2, 2.0)
    ax_bt.set_xticks([1, 10, 100, 1000])
    ax_bt.set_xticklabels([r"$1$", r"$10$", r"$10^2$", r"$10^3$"], fontsize=6.4)
    ax_bt.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_bt.set_yticks([0, -15, -30])
    ax_bt.tick_params(axis="y", labelsize=6.4)
    ax_bt.tick_params(axis="x", pad=1.2)
    ax_bt.set_ylabel(r"$E/N$ (meV/site)", fontsize=6.4, labelpad=1.5)
    ax_bt.grid(axis="y", color="#E2E8F0", lw=0.45, ls="-", zorder=0.4)
    for sp in ("top", "right"):
        ax_bt.spines[sp].set_visible(False)

    # Bottom subpanel of Panel b: High-resolution plateau breakthrough zoom (exact step x, no +1 shift)
    ax_bb.axhspan(float(rlb_h[-1]) - 0.008, float(rbb_h[-1]) + 0.015, color="#FEF3C7", alpha=0.55, zorder=0.6)
    ax_bb.axhline(float(rlb_h[-1]), color=C_VERMILION, ls=":", lw=0.70, alpha=0.85, zorder=1.2)
    ax_bb.plot(x_rbb_b[1:], rbb_h[1:], color=C_AMBER, lw=1.00, alpha=0.92, zorder=2.5)
    ax_bb.plot(x_rlb_b[1:], rlb_h[1:], color=C_VERMILION, ls="--", lw=1.10, zorder=3.0)
    m_pos = x_mc_b > 0
    ax_bb.plot(x_mc_b[m_pos], mc_h[m_pos], color=C_TEAL, lw=1.00, alpha=0.92, zorder=2.8)
    ax_bb.plot(x_ode_b[1:], f4s_ode[1:], color=C_AZURE, lw=1.70, zorder=4.8)
    ax_bb.scatter([x_ode_b[-1]], [f4s_ode[-1]], s=24, color=C_AZURE, edgecolor="white", lw=0.35, zorder=5.2)
    ax_bb.plot(x_pol_b, f4s_pol, color=C_NAVY, lw=1.40, zorder=4.6)
    ax_bb.scatter([x_pol_b[-1]], [f4s_pol[-1]], s=34, marker="*", color=C_NAVY, edgecolor="white", lw=0.28, zorder=5.4)

    ax_bb.annotate(
        r"Local-descent plateau" + "\n" + rf"(RBB ${rbb_h[-1]:.3f}$ / R-LBFGS ${rlb_h[-1]:.3f}$)",
        xy=(150.0, float(rbb_h[150])), xytext=(78.0, -30.222),
        fontsize=6.4, color=C_VERMILION, fontweight="bold", ha="left", va="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.7),
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=0.65, shrinkA=1, shrinkB=2),
    )
    ax_bb.annotate(
        "Flow4Spin\n" + rf"step 16: ${f4s_ode[-1]:.3f}$",
        xy=(float(x_ode_b[-1]), float(f4s_ode[-1])), xytext=(18.5, -30.505),
        fontsize=6.4, color=C_AZURE, fontweight="bold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_AZURE, lw=0.65, shrinkA=1, shrinkB=2),
    )
    ax_bb.annotate(
        rf"+ R-LBFGS (${f4s_pol[-1]:.3f}$)",
        xy=(float(x_pol_b[-1]), float(f4s_pol[-1])), xytext=(110.0, -30.556),
        fontsize=6.4, color=C_NAVY, fontweight="bold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.65, shrinkA=1, shrinkB=2),
    )
    cross_idx = int(np.where(mc_h < float(rlb_h[-1]))[0][0])
    ax_bb.annotate(
        f"SA-MC 3k (~{int(mc_s[cross_idx])};" + "\n" + rf"final ${mc_h[-1]:.3f}$)",
        xy=(float(x_mc_b[cross_idx]), float(mc_h[cross_idx])), xytext=(390.0, -30.432),
        fontsize=6.4, color=C_TEAL, fontweight="bold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.65, shrinkA=1, shrinkB=2),
    )

    ax_bb.set_xscale("log")
    ax_bb.set_xlim(12.0, 3600.0)
    ax_bb.set_ylim(-30.588, -30.18)
    ax_bb.set_xticks([16, 50, 100, 500, 1000, 3000])
    ax_bb.set_xticklabels([r"$16$", r"$50$", r"$10^2$", r"$500$", r"$10^3$", r"$3{\times}10^3$"], fontsize=6.4)
    ax_bb.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_bb.set_yticks([-30.56, -30.48, -30.40, -30.32, -30.24])
    ax_bb.tick_params(axis="y", labelsize=6.4)
    ax_bb.set_xlabel(r"Iteration / MC sweep ($72^2$ pinning)", labelpad=1.6)
    ax_bb.set_ylabel(r"$E/N$ (meV/site)", fontsize=6.6, labelpad=1.5)
    ax_bb.grid(axis="y", color="#E2E8F0", lw=0.45, ls="-", zorder=0.4)
    for sp in ("top", "right"):
        ax_bb.spines[sp].set_visible(False)

    # =========================================================================
    # ROW 2 (c, d): Real-Space S_z(r) & Topological Charge rho_Q(r) on Disordered
    #               fcc-Pd/Fe/Ir(111) 72^2 Pinning (Flow4Spin + R-LBFGS vs R-LBFGS 500)
    # =========================================================================
    y_bot = 0.14
    w_img = 1.46
    h_img = w_img * float(np.sqrt(3.0) / 2.0)
    gap_pair = 0.08

    s_f4s = np.asarray(viz_npz["fcc72_pin_S_f4s"], dtype=np.float64)
    s_rlb = np.asarray(viz_npz["fcc72_pin_S_rlb500"], dtype=np.float64)
    rho_f4s = compute_berg_luscher_density(s_f4s)
    rho_rlb = compute_berg_luscher_density(s_rlb)

    r72 = [r for r in ood_rows if "72x72" in r["name"]][0]
    ef_72 = float(r72["f4s_rlbfgs"]["best_mev"])
    er_72 = float(r72["rlbfgs_500"]["best_mev"])
    qf_net, qf_pos = float(r72["f4s_rlbfgs"]["Q_net"]), float(r72["f4s_rlbfgs"]["Q_pos"])
    qr_net, qr_pos = float(r72["rlbfgs_500"]["Q_net"]), float(r72["rlbfgs_500"]["Q_pos"])

    add_tag(0.06, y_bot + h_img + 0.52, "c")
    ax_m.text(0.14 + w_img + 0.5 * gap_pair, y_bot + h_img + 0.36, r"Disordered fcc-Pd/Fe/Ir(111) $72^2$ pinning ($S_z$)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_CHARCOAL)
    im_sz_ref = None
    for idx_p, (arr, title, col) in enumerate([
        (s_f4s, rf"Flow4Spin + R-LBFGS ($E={ef_72:.3f}$)" + "\n" + rf"$Q={int(round(qf_net)):+d},\ Q_+={qf_pos:+.3f}$", C_NAVY),
        (s_rlb, rf"R-LBFGS 500 ($E={er_72:.3f}$)" + "\n" + rf"$Q={int(round(qr_net)):+d},\ Q_+={qr_pos:+.3f}$", C_VERMILION),
    ]):
        img, ext = hmu.rasterize_triangular_continuous(arr, nx_pix=320, ny_pix=278)
        ax_s = fig.add_axes([(0.14 + idx_p * (w_img + gap_pair)) / FIG_W, y_bot / FIG_H, w_img / FIG_W, h_img / FIG_H])
        im_sz_ref = ax_s.imshow(img, origin="lower", extent=ext, cmap=cmap_sz, vmin=-1.0, vmax=1.0, interpolation="bilinear", aspect="equal")
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        ax_s.set_title(title, fontsize=6.4, fontweight="bold", color=col, pad=3.0)

    cax_sz = fig.add_axes([3.21 / FIG_W, y_bot / FIG_H, 0.08 / FIG_W, h_img / FIG_H])
    cb1 = fig.colorbar(im_sz_ref, cax=cax_sz, ticks=[-1.0, 0.0, 1.0])
    cb1.set_ticklabels([r"$-1$", r"$0$", r"$+1$"])
    cax_sz.tick_params(labelsize=6.4, length=1.8, pad=1.2)
    cb1.outline.set_linewidth(0.45)
    ax_m.text(3.25, y_bot + h_img + 0.04, r"$S_z$", ha="center", va="bottom", fontsize=6.8, color=C_CHARCOAL)

    add_tag(3.60, y_bot + h_img + 0.52, "d")
    ratio_qpos = qr_pos / max(qf_pos, 1e-6)
    ax_m.text(3.70 + w_img + 0.5 * gap_pair, y_bot + h_img + 0.36, rf"Topological charge density $\rho_Q(\mathbf{{r}})$ ($Q_+$ reduced ${ratio_qpos:.1f}\times$)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_CHARCOAL)
    im_rho_ref = None
    vmax_rho = 0.085
    for idx_p, (rho_arr, title, col) in enumerate([
        (rho_f4s, r"Flow4Spin + R-LBFGS ($q=-1$)" + "\n" + r"minimal $q=+1$ jamming", C_NAVY),
        (rho_rlb, r"R-LBFGS 500 (jammed)" + "\n" + r"dense $q=+1$ cores", C_VERMILION),
    ]):
        img_r, ext_r = rasterize_fcc111_scalar(rho_arr, res_per_site=4, smooth_sigma_px=1.1)
        ax_r = fig.add_axes([(3.70 + idx_p * (w_img + gap_pair)) / FIG_W, y_bot / FIG_H, w_img / FIG_W, h_img / FIG_H])
        im_rho_ref = ax_r.imshow(img_r, origin="lower", extent=ext_r, cmap=cmap_rho, vmin=-vmax_rho, vmax=vmax_rho, interpolation="bilinear", aspect="equal")
        ax_r.set_xticks([])
        ax_r.set_yticks([])
        ax_r.set_title(title, fontsize=6.4, fontweight="bold", color=col, pad=3.0)

    cax_rho = fig.add_axes([6.76 / FIG_W, y_bot / FIG_H, 0.08 / FIG_W, h_img / FIG_H])
    cb2 = fig.colorbar(im_rho_ref, cax=cax_rho, ticks=[-0.08, 0.0, 0.08])
    cb2.set_ticklabels([r"$-0.08$", r"$0$", r"$+0.08$"])
    cax_rho.tick_params(labelsize=6.4, length=1.8, pad=1.2)
    cb2.outline.set_linewidth(0.45)
    ax_m.text(6.80, y_bot + h_img + 0.04, r"$\rho_Q$", ha="center", va="bottom", fontsize=6.8, color=C_CHARCOAL)

    out_pdf = out_dir / "fig03_frustrated_chiral_glass.pdf"
    out_png = out_dir / "fig03_frustrated_chiral_glass.png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
