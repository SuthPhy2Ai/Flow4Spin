#!/usr/bin/env python3
"""Generate Main Figure 5 (fig05_dft_crystal_textures_and_cert): Lossless 3D First-Principles
Crystal Magnetic Ground States and Exact Rational Certification.

Physics-first 2-row layout from locked disk data (viz_arrays.npz, dft_tb2j_*json,
data/tb2j_examples/*.out). Requires ASE + hofmann (optional extras: pip install -e ".[figures]"):
  - Top row (a-c): Lossless 1:1 3D crystal magnetic structures with exact DFT Wyckoff coordinates
    and wireframe S^2 spin-orientation insets:
      (a) Monoclinic multiferroic CuO (C2/c, noncoplanar 3D spiral, 0.66 meV/site below single-q),
      (b) Orthorhombic helimagnet FeP (Pnma, c-axis double helix, 2.34 meV/site below single-q),
      (c) Layered van der Waals A-type antiferromagnet CrSBr (Pmmn, 2x1x1 supercell).
  - Bottom row (d-e):
      (d) Absolute energy ladder across two decades (-4.4 to -157 meV/site, 8 flagship compounds:
          exact rational L_exact vs Flow4Spin vs single-q projection, absorbed from old Fig. 1c),
      (e) Logarithmic certified relative optimality gap across all 15 DFT+TB2J supercells
          (Flow4Spin vs random-start double-precision R-LBFGS vs single-q; 15/15 exact parity).
"""

from __future__ import annotations

# --- Flow4Spin Read-Only Provenance Guard (plotting scripts have ZERO write permission to data) ---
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
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from hofmann import BondSpec

import hofmann_magnetism_utils as hmu

FIG_W = 7.20
FIG_H = 5.45

C_NAVY = "#00468B"
C_TEAL = "#007368"
C_VERMILION = "#D55E00"
C_SLATE = "#475569"
C_CHARCOAL = "#1E293B"
C_DEEP_RED = "#A61C1C"


def build_ortho_rotation(azim_deg: float, elev_deg: float) -> np.ndarray:
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    rz = np.array([[math.cos(az), -math.sin(az), 0.0], [math.sin(az), math.cos(az), 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(el), -math.sin(el)], [0.0, math.sin(el), math.cos(el)]])
    base = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    return rx @ base @ rz


def draw_wireframe_s2_inset(
    ax_m: plt.Axes,
    spins: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    azim_deg: float,
    elev_deg: float,
    draw_kramers: bool = False,
) -> None:
    theta = np.linspace(0.0, 2.0 * math.pi, 180)
    ax_m.plot(cx + radius * np.cos(theta), cy + radius * np.sin(theta), color="#64748B", lw=0.60, zorder=22.0)

    rot = build_ortho_rotation(azim_deg, elev_deg)

    def proj(pts: np.ndarray):
        v = np.asarray(pts, dtype=np.float64) @ rot.T
        return cx + radius * v[:, 0], cy + radius * v[:, 1], v[:, 2]

    phi = np.linspace(0.0, 2.0 * math.pi, 181)
    for arc in (
        np.column_stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)]),
        np.column_stack([np.cos(phi), np.zeros_like(phi), np.sin(phi)]),
    ):
        xa, ya, da = proj(arc)
        ax_m.plot(np.where(da >= 0, xa, np.nan), np.where(da >= 0, ya, np.nan), color="#94A3B8", lw=0.42, ls=":", zorder=22.2)

    s_unit = spins / np.clip(np.linalg.norm(spins, axis=1, keepdims=True), 1e-12, None)
    if draw_kramers:
        pos_s = s_unit[s_unit[:, 2] > 1e-4]
        if len(pos_s) == 0:
            pos_s = s_unit[s_unit[:, 0] > 1e-4]
        if len(pos_s) > 0:
            vm = pos_s.mean(axis=0)
            vm /= np.linalg.norm(vm)
            xk, yk, _ = proj(np.vstack([-vm, vm]))
            ax_m.plot(xk, yk, ls="--", lw=0.58, color=C_TEAL, zorder=22.5)

    xs, ys, ds = proj(s_unit)
    ord_i = np.argsort(ds)
    ax_m.scatter(
        xs[ord_i], ys[ord_i],
        color=C_DEEP_RED,
        s=9.5, edgecolors="#1F2933", linewidths=0.22,
        rasterized=True, zorder=23.0,
    )
    ax_m.text(cx, cy + radius + 0.03, r"$S^2$", ha="center", va="bottom", fontsize=7.5, color=C_SLATE, zorder=24.0)


STYLE_RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.2,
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

SHORT_LABELS = {
    "Fe_SOC_6x6x6": r"$\mathrm{Fe}\ 6^3$",
    "Fe_SOC_4x4x4": r"$\mathrm{Fe}\ 4^3$",
    "hcpCo_4x4x4": r"$\mathrm{Co}\ 4^3$",
    "BiFeO3_SOC_4x4x4": r"$\mathrm{BiFeO_3}\ 4^3$",
    "BiFeO3_SOC_8x8x8": r"$\mathrm{BiFeO_3}\ 8^3$",
    "CuO_4x4x4": r"$\mathrm{CuO}\ 4^3$",
    "FeO_QE_6x6x6": r"$\mathrm{FeO}\ 6^3$",
    "FeO_QE_4x4x4": r"$\mathrm{FeO}\ 4^3$",
    "SrMnO3_VASP_4x4x4": r"$\mathrm{SrMnO_3}\ 4^3$",
    "CrSBr_6x6x2": r"$\mathrm{CrSBr}\ 6^2\!\times\!2$",
    "Mn5Si3_3x3x3": r"$\mathrm{Mn_5Si_3}\ 3^3$",
    "FePS3_6x6x1": r"$\mathrm{FePS_3}\ 6^2$",
    "CrI3_VASP_SOC_16x16x1": r"$\mathrm{CrI_3}\ 16^2$",
    "CrI3_VASP_SOC_8x8x1": r"$\mathrm{CrI_3}\ 8^2$",
    "FeP_4x4x4": r"$\mathrm{FeP}\ 4^3$",
}


def resolve_dirs() -> tuple[Path, Path]:
    parser = argparse.ArgumentParser(description="Generate Main Figure 5 (3D DFT Crystals & Certification).")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    code_root = Path(__file__).resolve().parents[2]
    tb2j_dir = code_root / "data/tb2j_examples"
    out_dir = args.out_dir if args.out_dir is not None else (code_root / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    return tb2j_dir, out_dir


def main() -> None:
    tb2j_dir, out_dir = resolve_dirs()
    code_root = Path(__file__).resolve().parents[2]
    store = VerifiedDataStore(repo_root=code_root)

    viz_arr = store.read_npz("data/figure_data/viz_arrays.npz")
    s_cuo = np.asarray(viz_arr["CuO_S"], dtype=np.float64).reshape(-1, 3)
    s_fep = np.asarray(viz_arr["FeP_S"], dtype=np.float64).reshape(-1, 3)
    s_crsbr = np.asarray(viz_arr["CrSBr_S"], dtype=np.float64).reshape(-1, 3)
    cr_repeat = tuple(int(x) for x in viz_arr["CrSBr_repeat"]) if "CrSBr_repeat" in viz_arr else (6, 6, 2)

    gpu_all = store.read_json("data/figure_data/dft_tb2j_gpu.json") + store.read_json("data/figure_data/dft_tb2j_extra5_gpu.json")
    sdp_all = store.read_json("data/figure_data/dft_tb2j_sdp_cert.json") + store.read_json("data/figure_data/dft_tb2j_extra5_sdp.json")
    gpu_map = {r["name"]: r for r in gpu_all}
    sdp_map = {r["name"]: r for r in sdp_all}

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

    # =========================================================================
    # ROW 1 (a, b, c): 3 Flagship Lossless 3D First-Principles Crystal Structures
    # =========================================================================
    y_top = 3.24
    h_top = 1.88
    w_cryst = 2.16
    xs_cryst = [0.20, 2.52, 4.84]

    # Panel a: Monoclinic CuO (noncoplanar 3D spiral)
    add_tag(0.08, y_top + h_top + 0.24, "a")
    ax_a = fig.add_axes([xs_cryst[0] / FIG_W, y_top / FIG_H, w_cryst / FIG_W, h_top / FIG_H])
    cuo_atoms, cuo_spins = hmu.build_tb2j_ase_with_spins(tb2j_dir / "CuO_exchange.out", s_cuo, (4, 4, 4), (1, 1, 1))
    hmu.render_crystal_with_spins_hofmann(
        ax_a, cuo_atoms,
        [BondSpec(species=("Cu", "O"), max_length=2.15, complete="Cu")],
        look_direction=(0.35, -1.0, 0.42), up_vector=(0.0, 0.0, 1.0),
        zoom=0.90, atom_scale=0.39, pbc=True, spin_map=cuo_spins, spin_len_ang=1.65,
    )
    draw_wireframe_s2_inset(ax_m, s_cuo, cx=xs_cryst[0] + w_cryst - 0.23, cy=y_top + h_top - 0.20, radius=0.19, azim_deg=36.0, elev_deg=24.0)
    ax_m.text(xs_cryst[0] + 0.40 * w_cryst, y_top + h_top + 0.04, r"$\mathrm{CuO}$ ($C2/c$, 3D spiral)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_NAVY)

    # Panel b: Orthorhombic FeP (c-axis double helix)
    add_tag(2.40, y_top + h_top + 0.24, "b")
    ax_b = fig.add_axes([xs_cryst[1] / FIG_W, y_top / FIG_H, w_cryst / FIG_W, h_top / FIG_H])
    fep_atoms, fep_spins = hmu.build_tb2j_ase_with_spins(tb2j_dir / "FeP_exchange.out", s_fep, (4, 4, 4), (1, 1, 3))
    hmu.render_crystal_with_spins_hofmann(
        ax_b, fep_atoms,
        [BondSpec(species=("Fe", "P"), max_length=2.48, complete="Fe")],
        look_direction=(0.48, -1.0, 0.30), up_vector=(1.0, 0.0, 0.0),
        zoom=0.90, atom_scale=0.37, pbc=True, spin_map=fep_spins, spin_len_ang=1.60,
    )
    draw_wireframe_s2_inset(ax_m, s_fep, cx=xs_cryst[1] + w_cryst - 0.23, cy=y_top + h_top - 0.20, radius=0.19, azim_deg=28.0, elev_deg=22.0)
    ax_m.text(xs_cryst[1] + 0.40 * w_cryst, y_top + h_top + 0.04, r"$\mathrm{FeP}$ ($Pnma$, double helix)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_NAVY)

    # Panel c: Layered vdW A-type AFM CrSBr
    add_tag(4.72, y_top + h_top + 0.24, "c")
    ax_c = fig.add_axes([xs_cryst[2] / FIG_W, y_top / FIG_H, w_cryst / FIG_W, h_top / FIG_H])
    cr_atoms, cr_spins = hmu.build_tb2j_ase_with_spins(tb2j_dir / "CrSBr_exchange.out", s_crsbr, cr_repeat, (2, 1, 1))
    hmu.render_crystal_with_spins_hofmann(
        ax_c, cr_atoms,
        [
            BondSpec(species=("Cr", "S"), max_length=2.55, complete="Cr"),
            BondSpec(species=("Cr", "Br"), max_length=2.65, complete="Cr"),
        ],
        look_direction=(0.36, -1.0, 0.22), up_vector=(0.0, 0.0, 1.0),
        zoom=0.90, atom_scale=0.38, pbc=True, spin_map=cr_spins, spin_len_ang=1.60,
    )
    draw_wireframe_s2_inset(ax_m, s_crsbr, cx=xs_cryst[2] + w_cryst - 0.23, cy=y_top + h_top - 0.20, radius=0.19, azim_deg=38.0, elev_deg=22.0, draw_kramers=True)
    ax_m.text(xs_cryst[2] + 0.40 * w_cryst, y_top + h_top + 0.04, r"$\mathrm{CrSBr}$ ($Pmmn$, A-type AFM)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_NAVY)

    # =========================================================================
    # ROW 2 (d, e): Absolute Certified Energy Ladder (old Fig. 1c) & 15-Supercell Gap Parity
    # =========================================================================
    y_bot = 0.46
    h_bot = 2.40

    # Panel d: Absolute Energy Ladder across 8 flagship compounds (absorbed from old Fig. 1c)
    add_tag(0.08, y_bot + h_bot + 0.20, "d")
    ax_d = fig.add_axes([0.74 / FIG_W, y_bot / FIG_H, 2.74 / FIG_W, h_bot / FIG_H])
    flagship_specs = [
        ("CrI3_VASP_SOC_16x16x1", r"$\mathrm{CrI_3}$"),
        ("FePS3_6x6x1", r"$\mathrm{FePS_3}$"),
        ("CrSBr_6x6x2", r"$\mathrm{CrSBr}$"),
        ("FeP_4x4x4", r"$\mathrm{FeP}$"),
        ("FeO_QE_6x6x6", r"$\mathrm{FeO}$"),
        ("CuO_4x4x4", r"$\mathrm{CuO}$"),
        ("Mn5Si3_3x3x3", r"$\mathrm{Mn_5Si_3}$"),
        ("BiFeO3_SOC_8x8x8", r"$\mathrm{BiFeO_3}$"),
    ]
    ys_d = np.arange(len(flagship_specs), dtype=float)
    l_ex = np.array([float(sdp_map[k]["L_exact_mev"]) for k, _ in flagship_specs])
    e_sp = np.array([float(sdp_map[k]["spiral_mev"]) for k, _ in flagship_specs])
    e_f4 = np.array([float(gpu_map[k].get("flow4spin_best_overall_mev", gpu_map[k]["flow4spin_rlbfgs_best_mev"])) for k, _ in flagship_specs])

    x_min = min(-175.0, math.floor((float(l_ex.min()) * 1.12) / 20.0) * 20.0)
    for yi in ys_d:
        ax_d.plot([x_min + 4.0, 2.0], [yi, yi], color="#F1F5F9", lw=0.60, zorder=1.0)

    ax_d.scatter(e_sp, ys_d, s=44, marker="o", facecolor="none", edgecolor=C_VERMILION, lw=1.20, label=r"Single-$\mathbf{q}$ spiral", zorder=3.5)
    ax_d.scatter(l_ex, ys_d, s=28, marker="D", facecolor=C_TEAL, edgecolor="white", lw=0.35, label=r"Exact $L_{\mathrm{exact}}$", zorder=4.2)
    ax_d.scatter(e_f4, ys_d, s=30, marker="*", facecolor=C_NAVY, edgecolor="white", lw=0.25, label="Flow4Spin + R-LBFGS", zorder=5.0)

    de_cuo = float(e_sp[5] - e_f4[5])
    de_fep = float(e_sp[3] - e_f4[3])
    ax_d.text(float(e_sp[5]) + 6.0, 5.0, rf"$\Delta_{{1\mathbf{{q}}}} = +{de_cuo:.3f}$ meV/site", ha="left", va="center", fontsize=6.3, fontweight="bold", color=C_TEAL)
    ax_d.text(float(l_ex[3]) - 5.0, 3.0, rf"$\Delta_{{1\mathbf{{q}}}} = +{de_fep:.3f}$ meV/site", ha="right", va="center", fontsize=6.3, fontweight="bold", color=C_TEAL)
    ax_d.text(float(l_ex[6]) + 6.0, 6.0, r"$B=20,\ \bar{d}=539$", ha="left", va="center", fontsize=6.3, color=C_SLATE)
    ax_d.text(float(l_ex[7]) + 6.0, 7.0, r"$N=1024$", ha="left", va="center", fontsize=6.3, color=C_SLATE)

    ax_d.set_xlim(x_min, 5.0)
    ax_d.set_ylim(-0.6, len(flagship_specs) - 0.4)
    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels([lbl for _, lbl in flagship_specs], fontsize=7.0)
    ax_d.set_xticks([-160, -120, -80, -40, 0])
    ax_d.set_xlabel(r"Energy per site $E/N$ (meV/site)", fontsize=7.6, labelpad=2.0)
    ax_d.legend(loc="lower left", bbox_to_anchor=(0.02, 0.04), frameon=True, facecolor="white", edgecolor="none", framealpha=0.90, fontsize=6.2, handletextpad=0.25, labelspacing=0.18, borderpad=0.10)
    for sp in ("top", "right"):
        ax_d.spines[sp].set_visible(False)

    # Panel e: Logarithmic certified optimality gap across ALL 15 supercells
    add_tag(3.66, y_bot + h_bot + 0.20, "e")
    ax_e = fig.add_axes([4.56 / FIG_W, y_bot / FIG_H, 2.52 / FIG_W, h_bot / FIG_H])
    items = []
    for g in gpu_all:
        nm = g["name"]
        sc = sdp_map[nm]
        lb = float(sc["L_exact_mev"])
        denom = max(abs(lb), 1e-12)
        gap_f = max(1e-6, 100.0 * max(0.0, float(g["flow4spin_rlbfgs_best_mev"]) - lb) / denom)
        gap_r = max(1e-6, 100.0 * max(0.0, float(g["gpu_rlbfgs_best_mev"]) - lb) / denom)
        gap_q = max(1e-6, 100.0 * max(0.0, float(sc["spiral_mev"]) - lb) / denom)
        items.append((nm, gap_f, gap_r, gap_q))
    items.sort(key=lambda x: (x[1], x[3]))

    ys_e = np.arange(len(items), dtype=float)
    gf = np.array([x[1] for x in items])
    gr = np.array([x[2] for x in items])
    gq = np.array([x[3] for x in items])

    ax_e.axvline(1.1e-4, color=C_TEAL, ls=":", lw=0.85, alpha=0.85, zorder=1.5)
    for yi, g_f, g_q in zip(ys_e, gf, gq):
        ax_e.plot([5e-7, 15.0], [yi, yi], color="#F1F5F9", lw=0.55, zorder=0.5)
        if g_q > g_f * 3.0:
            ax_e.plot([g_f, g_q], [yi, yi], color=C_VERMILION, lw=1.15, alpha=0.60, zorder=2.0)

    ax_e.scatter(gr, ys_e, s=26, marker="s", facecolor="none", edgecolor=C_TEAL, lw=1.05, label="Random-start R-LBFGS", zorder=4.0)
    ax_e.scatter(gf, ys_e, s=34, marker="*", facecolor=C_NAVY, edgecolor="white", lw=0.25, label="Flow4Spin + R-LBFGS", zorder=5.0)
    ax_e.scatter(gq, ys_e, s=22, marker="o", facecolor="none", edgecolor=C_VERMILION, lw=0.95, label=r"Single-$\mathbf{q}$ spiral", zorder=4.5)

    ax_e.set_xscale("log")
    ax_e.set_xlim(4e-7, 18.0)
    ax_e.set_ylim(-0.7, len(items) - 0.3)
    ax_e.set_yticks(ys_e)
    ax_e.set_yticklabels([SHORT_LABELS.get(x[0], x[0]) for x in items], fontsize=6.2)
    ax_e.set_xticks([1e-6, 1e-4, 1e-2, 1e0])
    ax_e.minorticks_off()
    ax_e.set_xlabel(r"Certified gap $100\times(E/N - L_{\mathrm{exact}})/|L_{\mathrm{exact}}|$ (%)", fontsize=7.2, labelpad=2.0)
    ax_e.text(1.8e-4, 1.3, r"$\leq 1.088\times 10^{-4}\%$" + "\n(14 of 15 exact;\nall 15 parity)", ha="left", va="bottom", fontsize=5.9, fontweight="bold", color=C_TEAL)
    ax_e.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.90, fontsize=5.8, handletextpad=0.22, labelspacing=0.14, borderpad=0.08)
    for sp in ("top", "right"):
        ax_e.spines[sp].set_visible(False)

    out_pdf = out_dir / "fig05_dft_crystal_textures_and_cert.pdf"
    out_png = out_dir / "fig05_dft_crystal_textures_and_cert.png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
