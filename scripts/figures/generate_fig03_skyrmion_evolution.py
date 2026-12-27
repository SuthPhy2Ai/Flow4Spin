#!/usr/bin/env python3
"""Generate SI Figure S2 (fig03_skyrmion_evolution): Continuous Geodesic Flow Evolution & Convergence Trajectory.

- Panel a: 6 smooth continuous S_z(r) heatmaps (periodic Fourier interpolation) along t=0.00 -> +80 RBB.
- Panel b: Synchronized per-site energy E(t)/N and quantized Berg-Luscher topological charge Q(t).
- Panel c: Smooth continuous topological charge density heatmap rho_Q(r) (Q = -10).
(Sublattice downfolding and 3D crystal reconstructions are presented separately in Supporting Information.)
"""

from __future__ import annotations

# --- Flow4Spin Read-Only Provenance Guard (plotting scripts have ZERO write permission to data) ---
import sys as _sys_guard
from pathlib import Path as _Path_guard
_REPO_SRC = str(_Path_guard(__file__).resolve().parents[2] / "src")
if _REPO_SRC not in _sys_guard.path:
    _sys_guard.path.insert(0, _REPO_SRC)
from flow4spin.provenance.rw_guard import install_readonly_guard as _install_ro_guard
_install_ro_guard(__file__)

import json
import math
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np

from flow4spin.provenance.rw_guard import VerifiedDataStore

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hofmann_magnetism_utils as hmu

FIG_W, FIG_H = 7.20, 4.10

C_NAVY = "#00468B"
C_TEAL = "#007368"
C_VERMILION = "#D55E00"
C_CHARCOAL = "#1F2933"
C_SLATE = "#64748B"

STYLE_RCPARAMS = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 8.2,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.60,
    "ytick.major.width": 0.60,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.minor.size": 0.0,
    "ytick.minor.size": 0.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def topo_charge_density(spins: np.ndarray) -> np.ndarray:
    lx, ly, _ = spins.shape
    rho = np.zeros((lx, ly), dtype=np.float64)
    for ix in range(lx):
        ixp = (ix + 1) % lx
        for iy in range(ly):
            iyp = (iy + 1) % ly
            s00, s10 = spins[ix, iy], spins[ixp, iy]
            s11, s01 = spins[ixp, iyp], spins[ix, iyp]
            for a, b, c in ((s00, s10, s11), (s00, s11, s01)):
                num = float(np.dot(a, np.cross(b, c)))
                den = 1.0 + float(np.dot(a, b) + np.dot(b, c) + np.dot(c, a))
                rho[ix, iy] += 2.0 * math.atan2(num, den) / (4.0 * math.pi)
    return rho


def render_continuous_snapshot(
    ax: plt.Axes,
    s_grid: np.ndarray,
    cmap_sky: mcolors.Colormap,
    *,
    show_ylabel: bool,
    show_max_xtick: bool = True,
) -> mpl.image.AxesImage:
    lx, ly, _ = s_grid.shape
    s_up = hmu.upsample_periodic_field(s_grid, factor=6, normalize_vec=True)
    im = ax.imshow(
        s_up[:, :, 2].T,
        origin="lower",
        cmap=cmap_sky,
        vmin=-1.0,
        vmax=1.0,
        extent=[0.0, float(lx), 0.0, float(ly)],
        interpolation="bicubic",
        aspect="equal",
    )

    step = max(3, lx // 6)
    xs = np.arange(2, lx, step)
    ys = np.arange(2, ly, step)
    xx, yy = np.meshgrid(xs + 0.5, ys + 0.5, indexing="xy")
    u_ip = s_grid[xs[:, None], ys[None, :], 0].T
    v_ip = s_grid[xs[:, None], ys[None, :], 1].T
    ax.quiver(
        xx, yy, u_ip, v_ip,
        color=C_CHARCOAL, pivot="mid", scale=12.5,
        width=0.0085, headwidth=3.3, headlength=3.8, alpha=0.80, zorder=3.5,
    )

    ax.set_xlim(0.0, float(lx))
    ax.set_ylim(0.0, float(ly))
    if show_max_xtick:
        ax.set_xticks([0, lx // 2, lx])
        ax.set_xticklabels([r"$0$", rf"${lx // 2}$", rf"${lx}$"], fontsize=7.4)
    else:
        ax.set_xticks([0, lx // 2])
        ax.set_xticklabels([r"$0$", rf"${lx // 2}$"], fontsize=7.4)
    ax.set_yticks([0, ly // 2, ly])
    if show_ylabel:
        ax.set_yticklabels([r"$0$", rf"${ly // 2}$", rf"${ly}$"], fontsize=7.4)
        ax.set_ylabel(r"$y/a\;[010]$", fontsize=7.8, labelpad=2.0)
    else:
        ax.set_yticklabels([])

    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.60)
    return im


def resolve_dirs() -> tuple[Path, Path]:
    import argparse
    parser = argparse.ArgumentParser(description="Generate Flow4Spin publication figure from verified data.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for rendered PDF/PNG files.")
    args = parser.parse_args()
    code_root = Path(__file__).resolve().parents[2]
    data_dir = code_root / "data/figure_data"
    out_dir = args.out_dir if args.out_dir is not None else (code_root / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def main() -> None:
    data_dir, out_dir = resolve_dirs()
    code_root = Path(__file__).resolve().parents[2]
    store = VerifiedDataStore(repo_root=code_root)
    viz_arr = store.read_npz("data/figure_data/viz_arrays.npz")
    evo_frames = np.asarray(viz_arr["evo_frames"], dtype=float)
    viz_meta = store.read_json("data/figure_data/viz_meta.json")
    skx_meta = viz_meta["skx_24x24"]

    mpl.rcParams.update(STYLE_RCPARAMS)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor="white")
    ax_m = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_m.set_xlim(0.0, FIG_W)
    ax_m.set_ylim(0.0, FIG_H)
    ax_m.set_aspect("equal")
    ax_m.axis("off")

    def add_panel_tag(x: float, y: float, tag: str) -> None:
        fig.text(
            x / FIG_W, y / FIG_H, tag,
            ha="left", va="top",
            fontsize=11.0, fontweight="bold", fontfamily="sans-serif",
            color="#111827", zorder=50.0,
        )

    cmap_sky = mcolors.LinearSegmentedColormap.from_list(
        "sky_div", ["#00468B", "#6BA3D6", "#F8FAFC", "#E58A54", "#A61C1C"]
    )

    # =========================================================================
    # Panel a: 6 continuous S_z heatmap snapshots (X_LEFT=0.56, X_RIGHT=6.65)
    # =========================================================================
    add_panel_tag(0.14, 3.98, "a")
    time_stamps = [r"$t = 0.00$", r"$t = 0.25$", r"$t = 0.50$", r"$t = 0.75$", r"$t = 1.00$", r"$+80\;\mathrm{steps}$"]
    evo_e = skx_meta["evo_energies"]
    evo_q = skx_meta["evo_Q"]

    w_f, h_f, y0_f = 0.88, 0.88, 2.88
    im_last = None
    for i in range(6):
        x0_f = 0.56 + i * 1.00
        xc = x0_f + 0.5 * w_f
        ax_f = fig.add_axes([x0_f / FIG_W, y0_f / FIG_H, w_f / FIG_W, h_f / FIG_H])
        im_last = render_continuous_snapshot(
            ax_f, evo_frames[i], cmap_sky, show_ylabel=(i == 0), show_max_xtick=(i == 5)
        )
        if i == 0:
            ax_m.text(x0_f + w_f - 0.01, y0_f + h_f + 0.04, r"$\odot\,[001]$", ha="right", va="bottom", fontsize=7.5, color=C_CHARCOAL)
        ax_m.text(
            xc, 2.64, time_stamps[i],
            ha="center", va="top", fontsize=7.5,
            fontweight="bold" if i == 5 else "normal",
            color=C_NAVY if i == 5 else C_CHARCOAL,
        )
        ax_m.text(
            xc, 2.48, (rf"$e={float(evo_e[i]):.3f},\;Q=0$" if abs(float(evo_q[i])) < 0.5 else rf"$e={float(evo_e[i]):.3f},\;Q={float(evo_q[i]):+.0f}$"),
            ha="center", va="top", fontsize=6.8,
            color=C_NAVY if i == 5 else C_SLATE,
        )

    ax_m.text(3.50, 2.28, r"Crystal coordinate $x/a\;[100]$", ha="center", va="top", fontsize=7.8, color=C_CHARCOAL)

    cax_a = fig.add_axes([6.56 / FIG_W, y0_f / FIG_H, 0.09 / FIG_W, h_f / FIG_H])
    cb_a = fig.colorbar(im_last, cax=cax_a)
    cb_a.set_ticks([-1.0, 0.0, 1.0])
    cb_a.set_ticklabels([r"$-1$", r"$0$", r"$+1$"])
    cb_a.ax.tick_params(labelsize=7.5, length=2.2, width=0.55)
    cb_a.outline.set_linewidth(0.60)
    cb_a.outline.set_edgecolor("#334155")
    ax_m.text(6.605, y0_f + h_f + 0.05, r"$S_z$", ha="center", va="bottom", fontsize=8.0, color=C_CHARCOAL)

    # =========================================================================
    # Panel b: Synchronized E/N and quantized Q (left spine aligned to X_LEFT=0.56)
    # =========================================================================
    add_panel_tag(0.14, 2.04, "b")
    ax_b = fig.add_axes([0.56 / FIG_W, 0.46 / FIG_H, 3.44 / FIG_W, 1.50 / FIG_H])
    ax_b.set_facecolor("white")
    ax_q = ax_b.twinx()
    ax_q.set_facecolor("none")

    t_flow = np.array(skx_meta["flow_t"], dtype=float)
    e_flow = np.array(skx_meta["flow_E_best"], dtype=float)
    p_steps = np.array(skx_meta["polish_steps"], dtype=float)
    t_pol = 1.0 + 0.35 * (p_steps / 80.0)
    e_pol = np.array(skx_meta["polish_E_best"], dtype=float)
    t_all = np.concatenate([t_flow, t_pol[1:]])
    e_all = np.concatenate([e_flow, e_pol[1:]])
    evo_q_arr = np.array(skx_meta["evo_Q"], dtype=float)

    bz_skx = float(skx_meta.get("Bz_mev", 0.45))
    e_fm_ref = -2.0 - bz_skx
    ax_b.axvline(1.0, color=C_SLATE, ls="--", lw=0.75, zorder=2.0)
    ax_b.axhline(e_fm_ref, color=C_SLATE, ls=":", lw=0.90, zorder=2.2)
    ax_b.text(0.04, e_fm_ref + 0.04, rf"$E_{{\mathrm{{FM}}}}/N={e_fm_ref:.3f}\;\mathrm{{meV/site}}$", ha="left", va="bottom", fontsize=7.5, color=C_SLATE)

    ax_b.plot(t_all, e_all, "-o", color=C_NAVY, lw=1.85, ms=2.8, zorder=4.8)
    ax_b.scatter([t_all[-1]], [e_all[-1]], s=46, marker="*", facecolor=C_NAVY, edgecolor="white", lw=0.45, zorder=5.5)

    t_snaps = np.array([0.0, 0.25, 0.50, 0.75, 1.0, 1.35], dtype=float)
    ax_q.plot(t_snaps, evo_q_arr, "--D", color=C_VERMILION, lw=1.40, ms=3.5, zorder=4.2)

    leg_handles = [
        Line2D([0], [0], color=C_NAVY, marker="*", markersize=5.6, markeredgecolor="white", markeredgewidth=0.4, lw=1.85, label=r"Flow4Spin ($E/N$)"),
        Line2D([0], [0], color=C_VERMILION, ls="--", marker="D", markersize=3.4, lw=1.40, label=r"Topological charge $Q$"),
    ]
    ax_b.legend(
        handles=leg_handles, loc="upper right", bbox_to_anchor=(0.71, 0.99),
        frameon=False, fontsize=7.5, handlelength=1.45, handletextpad=0.35, labelspacing=0.24, borderpad=0.06,
    )

    ax_b.set_xlim(-0.04, 1.40)
    ax_b.set_ylim(-2.68, 0.22)
    ax_b.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0, 1.35])
    ax_b.set_xticklabels([r"$0.00$", r"$0.25$", r"$0.50$", r"$0.75$", r"$1.00$", "+80"], fontsize=7.5)
    ax_b.set_yticks([-2.5, -2.0, -1.0, 0.0])
    ax_b.set_yticklabels([r"$-2.5$", r"$-2.0$", r"$-1.0$", r"$0.0$"], fontsize=7.5)
    ax_b.set_xlabel(r"Trajectory coordinate ($t \in [0,1]$ and $+80$ steps)", fontsize=7.8, labelpad=2.0)
    ax_b.set_ylabel(r"Energy $E/N$ (meV/site)", fontsize=7.8, color=C_NAVY, labelpad=2.0)
    ax_b.tick_params(axis="y", colors=C_NAVY)

    q_min = float(np.min(evo_q_arr)) if len(evo_q_arr) > 0 else -8.0
    q_max = float(np.max(evo_q_arr)) if len(evo_q_arr) > 0 else 0.0
    q_lo = min(-10.2, math.floor(q_min) - 1.5)
    q_hi = max(2.4, math.ceil(q_max) + 1.5)
    ax_q.set_ylim(q_lo, q_hi)
    q_ticks = [-12, -8, -4, 0] if q_min < -9.5 else [-8, -4, 0]
    for qt in (4, 8, 12):
        if q_max >= qt - 1.0:
            q_ticks = q_ticks + [qt]
    ax_q.set_yticks(q_ticks)
    ax_q.set_yticklabels([rf"${t}$" for t in q_ticks], fontsize=7.5)
    ax_q.set_ylabel(r"Topological charge $Q$", fontsize=7.8, color=C_VERMILION, labelpad=2.0)
    ax_q.tick_params(axis="y", colors=C_VERMILION)

    ax_b.spines["top"].set_visible(False)
    ax_q.spines["top"].set_visible(False)
    ax_q.spines["left"].set_visible(False)
    ax_q.spines["right"].set_edgecolor(C_VERMILION)
    ax_b.spines["left"].set_edgecolor(C_NAVY)

    # =========================================================================
    # Panel c: Continuous rho_Q(r) (right edge aligned to 6.44 & cax_c to X_RIGHT=6.65)
    # =========================================================================
    add_panel_tag(4.54, 2.04, "c")
    q_dens = topo_charge_density(evo_frames[-1])
    lx_c, ly_c = q_dens.shape
    q_tot = float(q_dens.sum())
    q_up = np.minimum(hmu.upsample_periodic_field(q_dens, factor=6, normalize_vec=False), 0.0)

    ax_c = fig.add_axes([4.94 / FIG_W, 0.46 / FIG_H, 1.50 / FIG_W, 1.50 / FIG_H])
    cmap_rho = mcolors.LinearSegmentedColormap.from_list("rho_q_cont", ["#00468B", "#2B7BBA", "#89C2E8", "#FFFFFF"])
    im_q = ax_c.imshow(
        q_up.T, origin="lower", cmap=cmap_rho, vmin=-0.050, vmax=0.000,
        extent=[0.0, float(lx_c), 0.0, float(ly_c)], interpolation="bicubic", aspect="equal",
    )
    ax_c.set_xticks([0, lx_c // 2, lx_c])
    ax_c.set_xticklabels([r"$0$", rf"${lx_c // 2}$", rf"${lx_c}$"], fontsize=7.5)
    ax_c.set_yticks([0, ly_c // 2, ly_c])
    ax_c.set_yticklabels([r"$0$", rf"${ly_c // 2}$", rf"${ly_c}$"], fontsize=7.5)
    ax_c.set_xlabel(r"$x/a\;[100]$", fontsize=7.8, labelpad=1.8)
    ax_c.set_ylabel(r"$y/a\;[010]$", fontsize=7.8, labelpad=1.8)
    ax_c.text(
        0.19 * lx_c, 0.88 * ly_c, rf"$Q={int(round(float(q_tot))):d}$",
        ha="left", va="center", fontsize=7.8, fontweight="bold", color=C_NAVY,
        path_effects=[patheffects.withStroke(linewidth=2.4, foreground="white")],
    )
    for sp in ax_c.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.60)

    cax_c = fig.add_axes([6.56 / FIG_W, 0.46 / FIG_H, 0.09 / FIG_W, 1.50 / FIG_H])
    cb_c = fig.colorbar(im_q, cax=cax_c)
    cb_c.set_ticks([0.00, -0.02, -0.04])
    cb_c.set_ticklabels([r"$0$", r"$-0.02$", r"$-0.04$"])
    cb_c.ax.tick_params(labelsize=7.5, length=2.0, width=0.55, pad=1.8)
    cb_c.outline.set_linewidth(0.60)
    cb_c.outline.set_edgecolor("#334155")
    ax_m.text(6.605, 0.46 + 1.50 + 0.05, r"$\rho_Q\;(\mathrm{plaq}^{-1})$", ha="center", va="bottom", fontsize=7.4, color=C_CHARCOAL)

    out_pdf = out_dir / "fig03_skyrmion_evolution.pdf"
    out_png = out_dir / "fig03_skyrmion_evolution.png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
