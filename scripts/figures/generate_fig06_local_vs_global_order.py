#!/usr/bin/env python3
"""Generate SI Figure S4 (fig06_local_vs_global_order): Clean 2x3 Continuous Real- & Reciprocal-Space Grid.

- Panels a-c: Smooth continuous real-space S_z(r) heatmaps along [100]/[010] (SA-MC glass vs RBB strained vs Flow4Spin crystal).
- Panels d-f: Corresponding 2D static spin structure factors |S(q)|^2 along [100]*/[010]*.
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
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from flow4spin.provenance.rw_guard import VerifiedDataStore

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hofmann_magnetism_utils as hmu

FIG_W, FIG_H = 6.80, 4.60

C_NAVY = "#00468B"
C_CHARCOAL = "#1F2933"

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


def structure_factor_2d(spins: np.ndarray, pad_size: int = 256, n_tile: int = 3) -> tuple[np.ndarray, float]:
    s_t = np.tile(spins, (n_tile, n_tile, 1)).astype(np.float64)
    tx, ty, _ = s_t.shape
    win = np.hanning(tx)[:, None] * np.hanning(ty)[None, :]
    sq_tot = np.zeros((pad_size, pad_size), dtype=np.float64)
    for c in range(3):
        comp = s_t[:, :, c] - float(np.mean(s_t[:, :, c]))
        fk = np.fft.fftshift(np.fft.fft2(comp * win, s=(pad_size, pad_size)))
        sq_tot += np.abs(fk) ** 2
    c_mid = pad_size // 2
    sq_tot[c_mid - 2 : c_mid + 3, c_mid - 2 : c_mid + 3] = 0.0
    q_zoom = 0.56
    half_pix = int(round((q_zoom / 2.0) * pad_size))
    crop = sq_tot[c_mid - half_pix : c_mid + half_pix, c_mid - half_pix : c_mid + half_pix]
    vmax = float(np.max(crop))
    if vmax > 1e-12:
        crop = crop / vmax
    return crop, q_zoom


def draw_continuous_realspace_panel(
    ax: plt.Axes,
    s_grid: np.ndarray,
    cmap_sky: mcolors.Colormap,
    *,
    show_ylabel: bool,
) -> mpl.image.AxesImage:
    ax.set_facecolor("white")
    lx, ly, _ = s_grid.shape
    s_up = hmu.upsample_periodic_field(s_grid, factor=6, normalize_vec=True)
    im = ax.imshow(
        s_up[:, :, 2].T, origin="lower", cmap=cmap_sky, vmin=-1.0, vmax=1.0,
        extent=[0.0, float(lx), 0.0, float(ly)], interpolation="bicubic", aspect="equal",
    )

    step = 3
    xs = np.arange(1, lx, step)
    ys = np.arange(1, ly, step)
    xx, yy = np.meshgrid(xs + 0.5, ys + 0.5, indexing="xy")
    u_vec = s_grid[xs[:, None], ys[None, :], 0].T
    v_vec = s_grid[xs[:, None], ys[None, :], 1].T
    ax.quiver(
        xx, yy, u_vec, v_vec,
        color=C_CHARCOAL, pivot="mid", scale=13.5,
        width=0.0068, headwidth=3.3, headlength=3.8, alpha=0.82, zorder=3.8,
    )

    ax.set_xlim(0.0, float(lx))
    ax.set_ylim(0.0, float(ly))
    ax.set_xticks([0, lx // 2, lx])
    ax.set_xticklabels([r"$0$", rf"${lx // 2}$", rf"${lx}$"], fontsize=7.5)
    ax.set_xlabel(r"$x/a\;[100]$", fontsize=7.8, labelpad=1.6)
    ax.set_yticks([0, ly // 2, ly])
    if show_ylabel:
        ax.set_yticklabels([r"$0$", rf"${ly // 2}$", rf"${ly}$"], fontsize=7.5)
        ax.set_ylabel(r"$y/a\;[010]$", fontsize=7.8, labelpad=2.2)
    else:
        ax.set_yticklabels([])

    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.65)
    return im


def draw_reciprocal_panel(
    ax: plt.Axes,
    s_grid: np.ndarray,
    cmap_sq: mcolors.Colormap,
    *,
    show_ylabel: bool,
) -> mpl.image.AxesImage:
    ax.set_facecolor("white")
    sq_hr, q_zoom = structure_factor_2d(s_grid, pad_size=256, n_tile=3)
    im = ax.imshow(
        sq_hr.T, origin="lower", cmap=cmap_sq, interpolation="bilinear",
        extent=[-q_zoom, q_zoom, -q_zoom, q_zoom], vmin=0.0, vmax=1.0,
    )
    ax.axhline(0.0, color="#94A3B8", lw=0.45, ls=":", alpha=0.50)
    ax.axvline(0.0, color="#94A3B8", lw=0.45, ls=":", alpha=0.50)
    theta_c = np.linspace(0.0, 2.0 * np.pi, 180)
    ax.plot(0.25 * np.cos(theta_c), 0.25 * np.sin(theta_c), color="#94A3B8", lw=0.55, ls="--", alpha=0.45)

    ax.set_xticks([-0.5, 0.0, 0.5])
    ax.set_xticklabels([r"$-\pi/2$", r"$0$", r"$+\pi/2$"], fontsize=7.5)
    ax.set_xlabel(r"$q_x \parallel [100]^*\;(\mathrm{rad}/a)$", fontsize=7.8, labelpad=1.6)
    ax.set_yticks([-0.5, 0.0, 0.5])
    if show_ylabel:
        ax.set_yticklabels([r"$-\pi/2$", r"$0$", r"$+\pi/2$"], fontsize=7.5)
        ax.set_ylabel(r"$q_y \parallel [010]^*\;(\mathrm{rad}/a)$", fontsize=7.8, labelpad=2.2)
    else:
        ax.set_yticklabels([])

    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.65)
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
    arr = store.read_npz("data/figure_data/viz_arrays.npz")
    meta = store.read_json("data/figure_data/viz_meta.json")

    skx = meta["skx_24x24"]
    s_mc = np.asarray(arr["S_mc"], dtype=float)
    s_rbb = np.asarray(arr["S_rbb_med"], dtype=float)
    s_glob = np.asarray(arr["S_global"], dtype=float)

    e_mc, q_mc = float(skx["E_mc"]), float(skx["Q_mc"])
    # Bind strictly to E_rbb_med first (exact 0.0 energy parity with plotted S_rbb_med configuration!)
    e_rbb_med = float(skx.get("E_rbb_med", skx.get("E_rbb_med_equalK", 0.0)))
    e_rbb_best = float(skx.get("E_rbb_best_equalK", e_rbb_med))
    q_rbb = float(skx.get("Q_rbb_med", skx.get("Q_rbb", 0.0)))
    e_glob = float(skx.get("E_flow4spin_best", skx["E_global"]))
    e_glob_med = float(skx.get("E_flow4spin_med", e_glob))
    q_glob = float(skx.get("Q_flow4spin", skx["Q_global"]))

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
    cmap_sq = mcolors.LinearSegmentedColormap.from_list(
        "sq_white", ["#FFFFFF", "#E2EEF8", "#6BA3D6", "#00468B", "#A61C1C"]
    )

    pw = 1.60
    top_y0 = 2.74
    bot_y0 = 0.50
    col_x0 = [0.64, 2.48, 4.32]
    tag_x = [0.16, 2.26, 4.10]

    cols = [
        {"top_tag": "a", "bot_tag": "d", "head": "SA-MC (240 sweeps, best)", "spins": s_mc, "foot": rf"$\mathrm{{best}}\,{e_mc:.3f},\;Q={q_mc:.0f}$", "highlight": False},
        {"top_tag": "b", "bot_tag": "e", "head": "RBB (200 steps, median)", "spins": s_rbb, "foot": rf"$\mathrm{{med}}\,{e_rbb_med:.3f}\;(\mathrm{{best}}\,{e_rbb_best:.3f}),\;Q={q_rbb:.0f}$", "highlight": False},
        {"top_tag": "c", "bot_tag": "f", "head": r"Flow4Spin + RBB (200 steps, best)", "spins": s_glob, "foot": rf"$\mathrm{{best}}\,{e_glob:.3f}\;(\mathrm{{med}}\,{e_glob_med:.3f}),\;Q={q_glob:.0f}$", "highlight": False},
    ]

    im_real = None
    im_sq = None

    for idx, col in enumerate(cols):
        x0 = col_x0[idx]
        xc = x0 + 0.5 * pw

        add_panel_tag(tag_x[idx], top_y0 + pw + 0.16, col["top_tag"])
        ax_top = fig.add_axes([x0 / FIG_W, top_y0 / FIG_H, pw / FIG_W, pw / FIG_H])
        im_real = draw_continuous_realspace_panel(ax_top, col["spins"], cmap_sky, show_ylabel=(idx == 0))
        ax_m.text(xc, top_y0 + pw + 0.06, col["head"], ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_CHARCOAL)

        ax_m.text(
            xc, top_y0 - 0.34, col["foot"],
            ha="center", va="top", fontsize=7.6,
            fontweight="bold" if col["highlight"] else "normal",
            color=C_NAVY if col["highlight"] else C_CHARCOAL,
        )

        add_panel_tag(tag_x[idx], bot_y0 + pw + 0.16, col["bot_tag"])
        ax_bot = fig.add_axes([x0 / FIG_W, bot_y0 / FIG_H, pw / FIG_W, pw / FIG_H])
        im_sq = draw_reciprocal_panel(ax_bot, col["spins"], cmap_sq, show_ylabel=(idx == 0))

    cax_top = fig.add_axes([6.08 / FIG_W, top_y0 / FIG_H, 0.10 / FIG_W, pw / FIG_H])
    cb_top = fig.colorbar(im_real, cax=cax_top)
    cb_top.set_ticks([-1.0, 0.0, 1.0])
    cb_top.set_ticklabels([r"$-1$", r"$0$", r"$+1$"])
    cb_top.ax.tick_params(labelsize=7.5, length=2.2, width=0.55)
    cb_top.outline.set_linewidth(0.60)
    cb_top.outline.set_edgecolor("#334155")
    ax_m.text(6.13, top_y0 + pw + 0.05, r"$S_z$", ha="center", va="bottom", fontsize=8.0, color=C_CHARCOAL)
    ax_m.text(6.22, top_y0 - 0.18, r"$\odot\,\mathbf{c}\parallel[001]$", ha="center", va="top", fontsize=7.0, color=C_CHARCOAL)

    cax_bot = fig.add_axes([6.08 / FIG_W, bot_y0 / FIG_H, 0.10 / FIG_W, pw / FIG_H])
    cb_bot = fig.colorbar(im_sq, cax=cax_bot)
    cb_bot.set_ticks([0.0, 0.5, 1.0])
    cb_bot.set_ticklabels([r"$0.0$", r"$0.5$", r"$1.0$"])
    cb_bot.ax.tick_params(labelsize=7.5, length=2.2, width=0.55)
    cb_bot.outline.set_linewidth(0.60)
    cb_bot.outline.set_edgecolor("#334155")
    ax_m.text(6.15, bot_y0 + pw + 0.05, r"$|S(\mathbf{q})|^2$", ha="center", va="bottom", fontsize=8.0, color=C_CHARCOAL)

    out_pdf = out_dir / "fig06_local_vs_global_order.pdf"
    out_png = out_dir / "fig06_local_vs_global_order.png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
