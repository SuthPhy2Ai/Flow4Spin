#!/usr/bin/env python3
"""Generate Main Figure 4 (fig04_field_controlled_textures): Zero-Shot Magnetic Texture Control
Under Spatially Inhomogeneous, In-Plane, and Tilted Vector Fields.

Physics-first 2x3 layout from 100% locked disk data (external_field_arrays.npz &
external_field_summary.json):
  - Panel a: Localized magnetic tweezers triad (28x28) S_z(r) with tweezer-well contour overlay.
  - Panel b: Nonperiodic spatial linear field gradient (36x24, B_z: 0.02 -> 0.92 meV) phase coexistence.
  - Panel c: In-plane chiral soliton lattice (28x28, B || x_hat, Q=0) with |S(q)|^2 diffraction inset.
  - Panel d: Tilted-field elongated skyrmion crystal (28x28, B=(0.35, 0, 0.38) meV, theta=42.647 deg, kappa=1.171).
  - Panel e: Continuous polar tilt-angle phase diagram (24x24, |B|=0.50 meV: M_z, M_x, |Q| plateaus).
  - Panel f: Equal wall-clock energy contrast (best & median excess energy relative to Flow4Spin best)
    across the three inhomogeneous and in-plane field regimes.
"""

from __future__ import annotations

# --- Flow4Spin Read-Only Provenance Guard (plotting scripts have ZERO write permission to data) ---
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
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D

FIG_W = 7.20
FIG_H = 4.82

C_NAVY = "#00468B"
C_TEAL = "#007368"
C_VERMILION = "#D55E00"
C_CRIMSON = "#A61C1C"
C_SLATE = "#475569"
C_CHARCOAL = "#1E293B"

STYLE_RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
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
    parser = argparse.ArgumentParser(description="Generate Main Figure 4 (Field-Controlled Spin Textures).")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    code_root = Path(__file__).resolve().parents[2]
    out_dir = args.out_dir if args.out_dir is not None else (code_root / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def compute_sq_2d(spins: np.ndarray, n_tile: int = 4, n_pad: int = 384) -> np.ndarray:
    """Compute Hann-windowed high-resolution static spin structure factor |S(q)|^2."""
    s = np.asarray(spins, dtype=np.float64)
    s_t = np.tile(s, (n_tile, n_tile, 1))
    s_t = s_t - np.mean(s_t, axis=(0, 1), keepdims=True)
    nx, ny, _ = s_t.shape
    w = np.outer(np.hanning(nx), np.hanning(ny))[:, :, None]
    sw = s_t * w
    fk = np.fft.fftshift(np.fft.fft2(sw, s=(n_pad, n_pad), axes=(0, 1)), axes=(0, 1))
    pwr = np.sum(np.abs(fk) ** 2, axis=-1)
    c = n_pad // 2
    pwr[c - 3 : c + 4, c - 3 : c + 4] = 0.0
    pwr /= max(float(pwr.max()), 1e-12)
    half = n_pad // 6
    return pwr[c - half : c + half, c - half : c + half]


def main() -> None:
    out_dir = resolve_out_dir()
    code_root = Path(__file__).resolve().parents[2]
    store = VerifiedDataStore(repo_root=code_root)

    ef_doc = store.read_json("data/figure_data/external_field_summary.json")
    ef_arr = store.read_npz("data/figure_data/external_field_arrays.npz")

    s_tw = np.asarray(ef_arr["S_tweezers_28x28"], dtype=np.float64)
    bz_tw = np.asarray(ef_arr["Bz_tweezers_28x28"], dtype=np.float64)
    s_gr = np.asarray(ef_arr["S_grad_36x24"], dtype=np.float64)
    s_csl = np.asarray(ef_arr["S_inplane_csl"], dtype=np.float64)
    s_tilt = np.asarray(ef_arr["S_tilted_x_skx"], dtype=np.float64)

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

    # =========================================================================
    # ROW 1 (a, b, c): Inhomogeneous & In-Plane Field Spin Textures
    # =========================================================================
    y1 = 2.86
    h1 = 1.62
    w_a = 1.62
    w_b = 2.16
    w_c = 1.62

    # Panel a: Magnetic tweezers triad (28x28)
    add_tag(0.08, y1 + h1 + 0.24, "a")
    ax_a = fig.add_axes([0.48 / FIG_W, y1 / FIG_H, w_a / FIG_W, h1 / FIG_H])
    im_a = ax_a.imshow(s_tw[:, :, 2].T, origin="lower", extent=[0, 28, 0, 28], cmap=cmap_sz, vmin=-1.0, vmax=1.0, interpolation="bicubic")
    ax_a.contour(np.linspace(0.5, 27.5, 28), np.linspace(0.5, 27.5, 28), bz_tw.T, levels=[0.18], colors=["#0F172A"], linewidths=0.85, linestyles="--")
    ax_a.set_xticks([0, 14, 28])
    ax_a.set_yticks([0, 14, 28])
    ax_a.set_xlabel(r"$x/a$", fontsize=7.4, labelpad=1.5)
    ax_a.set_ylabel(r"$y/a$", fontsize=7.4, labelpad=1.5)
    q_tw = int(round(float(ef_doc["mode5_inhomogeneous"]["tweezers_triad_28x28"]["Q"])))
    ax_a.set_title(rf"Magnetic tweezers ($28^2$, $Q={q_tw}$)", fontsize=7.5, fontweight="bold", color=C_NAVY, pad=4.0)

    # Panel b: Spatial linear field gradient (36x24, true 3:2 equal aspect)
    add_tag(2.22, y1 + h1 + 0.24, "b")
    w_b_eq = 2.28
    h_b_eq = w_b_eq * (24.0 / 36.0)
    ax_b = fig.add_axes([2.56 / FIG_W, (y1 + 0.5 * (h1 - h_b_eq)) / FIG_H, w_b_eq / FIG_W, h_b_eq / FIG_H])
    ax_b.imshow(s_gr[:, :, 2].T, origin="lower", extent=[0, 36, 0, 24], cmap=cmap_sz, vmin=-1.0, vmax=1.0, interpolation="bicubic", aspect="equal")
    ax_b.set_xticks([0, 18, 36])
    ax_b.set_yticks([0, 12, 24])
    ax_b.set_xlabel(r"$x/a$ ($B_z: 0.02 \to 0.92$ meV)", fontsize=7.2, labelpad=1.5)
    ax_b.set_title(r"Spatial field gradient ($36 \times 24$)", fontsize=7.5, fontweight="bold", color=C_NAVY, pad=4.0)

    # Panel c: In-plane chiral soliton lattice (28x28) + |S(q)|^2 inset
    add_tag(4.96, y1 + h1 + 0.24, "c")
    ax_c = fig.add_axes([5.24 / FIG_W, y1 / FIG_H, w_c / FIG_W, h1 / FIG_H])
    ax_c.imshow(s_csl[:, :, 2].T, origin="lower", extent=[0, 28, 0, 28], cmap=cmap_sz, vmin=-1.0, vmax=1.0, interpolation="bicubic")
    ax_c.set_xticks([0, 14, 28])
    ax_c.set_yticks([0, 14, 28])
    ax_c.set_xlabel(r"$x/a$", fontsize=7.4, labelpad=1.5)
    ax_c.set_title(r"In-plane soliton lattice ($\mathbf{B}\parallel\hat{\mathbf{x}}$)", fontsize=7.4, fontweight="bold", color=C_NAVY, pad=4.0)
    sq_csl = compute_sq_2d(s_csl, n_tile=4, n_pad=384)
    ax_ci = ax_c.inset_axes([0.64, 0.64, 0.34, 0.34])
    ax_ci.imshow(sq_csl.T ** 0.45, origin="lower", cmap="inferno", interpolation="bilinear")
    ax_ci.set_xticks([])
    ax_ci.set_yticks([])
    for sp in ax_ci.spines.values():
        sp.set_edgecolor("white")
        sp.set_linewidth(0.70)

    # Shared S_z colorbar on right of Row 1
    cax = fig.add_axes([6.94 / FIG_W, y1 / FIG_H, 0.09 / FIG_W, h1 / FIG_H])
    cb = fig.colorbar(im_a, cax=cax, ticks=[-1.0, 0.0, 1.0])
    cb.set_ticklabels([r"$-1$", r"$0$", r"$+1$"])
    cax.tick_params(labelsize=6.6, length=2.0, pad=1.6)
    cb.outline.set_linewidth(0.50)
    ax_m.text(6.985, y1 + h1 + 0.05, r"$S_z$", ha="center", va="bottom", fontsize=7.5, color=C_CHARCOAL)

    # =========================================================================
    # ROW 2 (d, e, f): Tilted Skyrmion Texture, Polar Phase Diagram, Energy Contrast
    # =========================================================================
    y2 = 0.46
    h2 = 1.66

    # Panel d: Tilted-field elongated skyrmion crystal (28x28, theta_B = 42.647 deg, kappa = 1.171)
    add_tag(0.08, y2 + h2 + 0.28, "d")
    ax_d = fig.add_axes([0.48 / FIG_W, y2 / FIG_H, 1.62 / FIG_W, h2 / FIG_H])
    ax_d.imshow(s_tilt[:, :, 2].T, origin="lower", extent=[0, 28, 0, 28], cmap=cmap_sz, vmin=-1.0, vmax=1.0, interpolation="bicubic")
    ax_d.set_xticks([0, 14, 28])
    ax_d.set_yticks([0, 14, 28])
    ax_d.set_xlabel(r"$x/a$", fontsize=7.4, labelpad=1.5)
    ax_d.set_ylabel(r"$y/a$", fontsize=7.4, labelpad=1.5)
    tilt_meta = ef_doc["mode23_showcase"]["tilted_x_skx"]
    kappa_t = float(tilt_meta["aspect_ratio"])
    q_t = int(round(float(tilt_meta["Q"])))
    bx_t, by_t, bz_t = [float(v) for v in tilt_meta["B_vec"]]
    theta_t = float(np.degrees(np.arctan2(np.hypot(bx_t, by_t), bz_t)))
    ax_d.set_title(rf"Tilted ($\theta={theta_t:.3f}^\circ$, $\kappa={kappa_t:.3f}$, $Q={q_t}$)", fontsize=6.5, fontweight="bold", color=C_CHARCOAL, pad=4.0)

    # Panel e: Continuous polar tilt-angle phase diagram (24x24, |B|=0.50 meV)
    add_tag(2.38, y2 + h2 + 0.28, "e")
    ax_e = fig.add_axes([2.82 / FIG_W, y2 / FIG_H, 1.76 / FIG_W, h2 / FIG_H])
    tsw = ef_doc["mode2_tilt_sweep"]
    thetas = np.array([float(r["theta_deg"]) for r in tsw])
    mzs = np.array([float(r["mz"]) for r in tsw])
    mxs = np.array([float(r["mx"]) for r in tsw])
    qs = np.array([abs(float(r["Q"])) for r in tsw])
    b_mag = float(tsw[0]["B_mag_mev"])
    ax_e.plot(thetas, mzs, color=C_NAVY, lw=1.55, marker="o", ms=3.2, label=r"$M_z$")
    ax_e.plot(thetas, mxs, color=C_TEAL, lw=1.45, ls="--", marker="s", ms=3.0, label=r"$M_x$")
    ax_e.set_xlim(-3.0, 93.0)
    ax_e.set_ylim(-0.05, 1.05)
    ax_e.set_xticks([0, 30, 60, 90])
    ax_e.set_xticklabels([r"$0^\circ$", r"$30^\circ$", r"$60^\circ$", r"$90^\circ$"], fontsize=7.0)
    ax_e.set_xlabel(rf"Polar tilt angle $\theta$ ($|\mathbf{{B}}|={b_mag:g}$ meV)", fontsize=7.2, labelpad=1.8)
    ax_e.set_ylabel(r"Magnetization $M_z, M_x$", fontsize=7.3, labelpad=1.8)
    ax_e2 = ax_e.twinx()
    ax_e2.step(thetas, qs, where="mid", color=C_VERMILION, lw=1.35, ls="-.", label=r"$|Q|$")
    ax_e2.set_ylim(-0.4, max(qs.max() + 1.5, 9.5))
    ax_e2.set_ylabel(r"$|Q|$", fontsize=7.3, color=C_VERMILION, labelpad=1.5)
    ax_e2.tick_params(axis="y", colors=C_VERMILION, labelsize=6.9)
    ax_e.spines["top"].set_visible(False)
    ax_e2.spines["top"].set_visible(False)
    h_e1, l_e1 = ax_e.get_legend_handles_labels()
    h_e2, l_e2 = ax_e2.get_legend_handles_labels()
    ax_e.legend(h_e1 + h_e2, l_e1 + l_e2, loc="upper right", bbox_to_anchor=(0.98, 0.98), frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, fontsize=6.2, handlelength=1.25, labelspacing=0.16, borderpad=0.10)

    # Panel f: Equal wall-clock energy contrast across tweezers, gradient, in-plane soliton lattice
    add_tag(4.92, y2 + h2 + 0.28, "f")
    ax_f = fig.add_axes([5.40 / FIG_W, y2 / FIG_H, 1.68 / FIG_W, h2 / FIG_H])
    m5 = ef_doc["mode5_inhomogeneous"]
    m23 = ef_doc["mode23_showcase"]
    cases_f = [
        ("Tweezers\n" + r"$28^2$", m5["tweezers_triad_28x28"]),
        ("Gradient\n" + r"$36\times 24$", m5["gradient_strip_36x24"]),
        ("In-plane\nsoliton", m23["inplane_csl"]),
    ]
    xs_f = np.arange(len(cases_f), dtype=float)
    dx = 0.22
    for i, (_, rec) in enumerate(cases_f):
        e0 = float(rec["flow4spin_rlbfgs_best_mev"])
        f_med = (float(rec["flow4spin_rlbfgs_median_mev"]) - e0) * 1e3
        r_best = (float(rec["iso_time_gpu_rlbfgs_best_mev"]) - e0) * 1e3
        r_med = (float(rec["iso_time_gpu_rlbfgs_median_mev"]) - e0) * 1e3
        b_best = (float(rec["iso_time_rbb_best_mev"]) - e0) * 1e3
        b_med = (float(rec["iso_time_rbb_median_mev"]) - e0) * 1e3

        ax_f.plot([i - dx, i - dx], [0.0, f_med], color=C_NAVY, lw=1.5, zorder=3.0)
        ax_f.scatter([i - dx], [0.0], s=32, marker="*", facecolor=C_NAVY, edgecolor="white", lw=0.25, zorder=5.0)
        ax_f.scatter([i - dx], [f_med], s=22, marker="o", facecolor="white", edgecolor=C_NAVY, lw=1.1, zorder=4.5)

        ax_f.plot([i, i], [r_best, r_med], color=C_VERMILION, lw=1.5, zorder=3.0)
        ax_f.scatter([i], [r_best], s=26, marker="*", facecolor=C_VERMILION, edgecolor="white", lw=0.25, zorder=5.0)
        ax_f.scatter([i], [r_med], s=22, marker="o", facecolor="white", edgecolor=C_VERMILION, lw=1.1, zorder=4.5)

        ax_f.plot([i + dx, i + dx], [b_best, b_med], color=C_CRIMSON, lw=1.5, zorder=3.0)
        ax_f.scatter([i + dx], [b_best], s=24, marker="*", facecolor=C_CRIMSON, edgecolor="white", lw=0.25, zorder=5.0)
        ax_f.scatter([i + dx], [b_med], s=22, marker="o", facecolor="white", edgecolor=C_CRIMSON, lw=1.1, zorder=4.5)

    ax_f.axhline(0.0, color=C_SLATE, ls=":", lw=0.70)
    ax_f.set_xticks(xs_f)
    ax_f.set_xticklabels([c[0] for c in cases_f], fontsize=6.6)
    ax_f.set_xlim(-0.52, 2.52)
    ax_f.set_ylim(-2.5, 42.0)
    ax_f.set_yticks([0, 10, 20, 30, 40])
    ax_f.set_ylabel(r"$\Delta E$ ($10^{-3}$ meV/site)", fontsize=7.3, labelpad=1.6)
    leg_f = [
        Line2D([0], [0], color=C_NAVY, lw=1.4, marker="*", ms=5.0, mfc=C_NAVY, mec="white", label="Flow4Spin + R-LBFGS"),
        Line2D([0], [0], color=C_VERMILION, lw=1.4, marker="*", ms=4.8, mfc=C_VERMILION, mec="white", label="Matched R-LBFGS"),
        Line2D([0], [0], color=C_CRIMSON, lw=1.4, marker="*", ms=4.5, mfc=C_CRIMSON, mec="white", label="Matched RBB"),
        Line2D([0], [0], color="none", marker="o", ms=4.2, mfc="white", mec=C_CHARCOAL, mew=1.0, label="Open = median"),
    ]
    ax_f.legend(handles=leg_f, loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, fontsize=5.7, handlelength=1.1, handletextpad=0.22, labelspacing=0.14, borderpad=0.08)
    for sp in ("top", "right"):
        ax_f.spines[sp].set_visible(False)

    out_pdf = out_dir / "fig04_field_controlled_textures.pdf"
    out_png = out_dir / "fig04_field_controlled_textures.png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
