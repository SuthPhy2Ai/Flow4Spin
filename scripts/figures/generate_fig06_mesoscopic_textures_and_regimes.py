#!/usr/bin/env python3
"""Generate Main Figure 6 (fig06_mesoscopic_textures_and_regimes): Diverse 2D/3D Mesoscopic
Spin-Texture Gallery and Empirical Operational Regime Map.

Physics-first closing figure from locked disk data (viz_arrays.npz, viz_meta.json,
noncoplanar_3d_viz_data.npz, v4_disordered_zeroshot.json, external_field_summary.json,
dft_tb2j_*json, benchmark_suite.json, boundary_scaling.json, ultralarge_scaling.json).
Requires PyVista (optional extras: pip install -e ".[figures]") for exact 3D slab cutaway:
  - Top row (a-c): Mesoscopic spin textures across dimensionalities & symmetries:
      (a) 2D commensurate Neel skyrmion crystal (28x32, Q=-10) with 6-fold Bragg diffraction |S(q)|^2 inset,
      (b) Zero-field 2D Bloch labyrinthine domains (64x64, B_z=0, Q=+7),
      (c) 3D four-layer chiral multilayer skyrmion-tube slab (20x20x4, open-z, exact PyVista cutaway
          + symmetric chiral surface twist -61.799 deg -> -119.026 deg).
  - Bottom row (d): Empirical operational regime map across 15 representative physical systems
    partitioned into three physics-named bands (Frustrated & inhomogeneous regime, Certified
    bulk-crystal parity, Local-descent favorable).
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
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from generate_fig11_si_downfolding_reconstruction import load_or_render_row1_pyvista, place_cropped_render_in_axes, draw_vector_triad_2d

FIG_W = 7.20
FIG_H = 5.40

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


def resolve_dirs() -> tuple[Path, Path]:
    parser = argparse.ArgumentParser(description="Generate Main Figure 6 (Mesoscopic Textures & Regime Map).")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    code_root = Path(__file__).resolve().parents[2]
    tb2j_dir = code_root / "data/tb2j_examples"
    out_dir = args.out_dir if args.out_dir is not None else (code_root / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    return tb2j_dir, out_dir


def compute_sq_2d(spins: np.ndarray, n_tile: int = 3, n_pad: int = 256) -> np.ndarray:
    """Compute Hann-windowed static spin structure factor |S(q)|^2."""
    s = np.asarray(spins, dtype=np.float64)
    s_t = np.tile(s, (n_tile, n_tile, 1))
    s_t = s_t - np.mean(s_t, axis=(0, 1), keepdims=True)
    nx, ny, _ = s_t.shape
    w = np.outer(np.hanning(nx), np.hanning(ny))[:, :, None]
    fk = np.fft.fftshift(np.fft.fft2(s_t * w, s=(n_pad, n_pad), axes=(0, 1)), axes=(0, 1))
    pwr = np.sum(np.abs(fk) ** 2, axis=-1)
    c = n_pad // 2
    pwr[c - 3 : c + 4, c - 3 : c + 4] = 0.0
    pwr /= max(float(pwr.max()), 1e-12)
    half = n_pad // 6
    return pwr[c - half : c + half, c - half : c + half]


def main() -> None:
    tb2j_dir, out_dir = resolve_dirs()
    code_root = Path(__file__).resolve().parents[2]
    store = VerifiedDataStore(repo_root=code_root)

    viz_arr = store.read_npz("data/figure_data/viz_arrays.npz")
    viz_meta = store.read_json("data/figure_data/viz_meta.json")
    nc_npz = store.read_npz("data/figure_data/noncoplanar_3d_viz_data.npz")
    pv_row1, _, _ = load_or_render_row1_pyvista(store, tb2j_dir, include_extraction_prism=False)

    s_skx = np.asarray(viz_arr["S_global"], dtype=np.float64)
    s_bloch = np.asarray(viz_arr["helical_64x64"], dtype=np.float64)
    helicities = np.asarray(nc_npz["slab_helicity_deg"], dtype=np.float64)
    q_skx = int(round(float(viz_meta["skx_24x24"]["Q_flow4spin"])))
    q_bloch = int(round(float(viz_meta["ultra"]["helical_64x64"]["Q"])))

    dis = store.read_json("data/figure_data/v4_disordered_zeroshot.json")
    meso = store.read_json("data/figure_data/v4_mesoscopic_scaling.json")
    ef = store.read_json("data/figure_data/external_field_summary.json")
    dft = store.read_json("data/figure_data/dft_tb2j_gpu.json") + store.read_json("data/figure_data/dft_tb2j_extra5_gpu.json")
    bs = store.read_json("data/figure_data/benchmark_suite.json")
    bnd = store.read_json("data/figure_data/boundary_scaling.json")
    ul = store.read_json("data/figure_data/ultralarge_scaling.json")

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
    # ROW 1 (a, b, c): Diverse 2D/3D Mesoscopic Spin-Texture Gallery
    # =========================================================================
    y1 = 3.44
    h1 = 1.60
    w_a, w_b, w_c = h1 * 28.0 / 32.0, 1.60, 2.12

    # Panel a: 2D commensurate Neel SkX (28x32, Q=-10) + 6-fold Bragg diffraction inset
    add_tag(0.18, y1 + h1 + 0.24, "a")
    ax_a = fig.add_axes([0.62 / FIG_W, y1 / FIG_H, w_a / FIG_W, h1 / FIG_H])
    im_a = ax_a.imshow(s_skx[:, :, 2].T, origin="lower", extent=[0, s_skx.shape[0], 0, s_skx.shape[1]], cmap=cmap_sz, vmin=-1.0, vmax=1.0, interpolation="bicubic", aspect="equal")
    ax_a.set_xticks([0, 14, 28])
    ax_a.set_yticks([0, 16, 32])
    ax_a.set_xlabel(r"$x/a$", fontsize=7.3, labelpad=1.5)
    ax_a.set_ylabel(r"$y/a$", fontsize=7.3, labelpad=1.5)
    ax_a.set_title(rf"2D N" + "\u00e9" + rf"el SkX ($28\times 32$, $Q={q_skx}$)", fontsize=7.4, fontweight="bold", color=C_NAVY, pad=4.0)
    sq_skx = compute_sq_2d(s_skx, n_tile=3, n_pad=256)
    ax_ai = ax_a.inset_axes([0.62, 0.62, 0.36, 0.36])
    ax_ai.imshow(sq_skx.T ** 0.45, origin="lower", cmap="inferno", interpolation="bilinear")
    ax_ai.set_xticks([])
    ax_ai.set_yticks([])
    for sp in ax_ai.spines.values():
        sp.set_edgecolor("white")
        sp.set_linewidth(0.70)

    # Panel b: Zero-field 2D Bloch labyrinthine domains (64x64, B_z=0, Q=+7)
    add_tag(2.50, y1 + h1 + 0.24, "b")
    ax_b = fig.add_axes([2.86 / FIG_W, y1 / FIG_H, w_b / FIG_W, h1 / FIG_H])
    ax_b.imshow(s_bloch[:, :, 2].T, origin="lower", extent=[0, 64, 0, 64], cmap=cmap_sz, vmin=-1.0, vmax=1.0, interpolation="bicubic")
    ax_b.set_xticks([0, 32, 64])
    ax_b.set_yticks([0, 32, 64])
    ax_b.set_xlabel(r"$x/a$", fontsize=7.3, labelpad=1.5)
    ax_b.set_title(rf"Bloch labyrinth ($64^2$, $B_z=0$, $Q={q_bloch:+d}$)", fontsize=7.2, fontweight="bold", color=C_NAVY, pad=4.0)

    # Panel c: 3D 4-layer chiral multilayer skyrmion-tube slab (20x20x4, PyVista cutaway)
    add_tag(4.66, y1 + h1 + 0.24, "c")
    ax_c = fig.add_axes([4.78 / FIG_W, (y1 - 0.08) / FIG_H, w_c / FIG_W, (h1 + 0.14) / FIG_H])
    place_cropped_render_in_axes(ax_c, pv_row1["img_d_top"], left_pad_frac=0.04, right_pad_frac=0.02, bottom_pad_frac=0.03)
    draw_vector_triad_2d(ax_c, 0.10, 0.12, [(0.085, -0.036, "x"), (0.068, 0.048, "y"), (0.0, 0.095, "z")], italic=True)
    ax_m.text(4.78 + 0.5 * w_c, y1 + h1 + 0.06, r"3D chiral slab ($20\times 20\times 4$, open-$z$)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_NAVY)
    ax_m.text(
        4.78 + 0.5 * w_c, y1 - 0.10,
        rf"Surface twist: $\chi_z = {helicities[0]:.3f}^\circ \to {helicities[-1]:.3f}^\circ$",
        ha="center", va="top", fontsize=6.2, color=C_TEAL, fontweight="bold",
    )

    # Shared S_z colorbar on right of Row 1
    cax = fig.add_axes([6.94 / FIG_W, y1 / FIG_H, 0.09 / FIG_W, h1 / FIG_H])
    cb = fig.colorbar(im_a, cax=cax, ticks=[-1.0, 0.0, 1.0])
    cb.set_ticklabels([r"$-1$", r"$0$", r"$+1$"])
    cax.tick_params(labelsize=6.6, length=2.0, pad=1.6)
    cb.outline.set_linewidth(0.50)
    ax_m.text(6.985, y1 + h1 + 0.05, r"$S_z$", ha="center", va="bottom", fontsize=7.5, color=C_CHARCOAL)

    # =========================================================================
    # ROW 2 (d): Wide 15-System Empirical Operational Regime Map (Physics Terminology)
    # =========================================================================
    y2 = 0.44
    h2 = 2.48
    add_tag(0.08, y2 + h2 + 0.22, "d")
    ax_d = fig.add_axes([1.92 / FIG_W, y2 / FIG_H, 5.12 / FIG_W, h2 / FIG_H])

    dis_vac = {int(r["L"]): r for r in dis["suite_a_vacancy_ladder"]}
    dis_ood = {r["name"]: r for r in dis["suite_b_ood_disordered"]}
    meso_by_L = {int(r["L"]): r for r in meso["scales"]}
    dft_map = {r["name"]: r for r in dft}
    bs_map = {r["label"]: r for r in bs}
    ul_map = {c["label"]: c for c in ul["cases"]} if isinstance(ul.get("cases"), list) else ul.get("cases", {})

    def _pm(e_f4s: float, e_ref: float) -> float:
        return 1000.0 * (e_f4s - e_ref) / max(abs(e_ref), 1e-12)

    m5 = ef["mode5_inhomogeneous"]
    m23 = ef["mode23_showcase"]
    r512 = None
    for ck, cv in (ul_map.items() if isinstance(ul_map, dict) else []):
        if "512" in str(ck) or (isinstance(cv, dict) and cv.get("n_sites") == 262144):
            r512 = cv
            break

    r_fcc72p = dis_ood["fcc_PdFeIr_72x72_pinDisorder_s5201"]
    r_fcc48p = dis_ood["fcc_PdFeIr_48x48_pinDisorder_s5200"]
    r_fcc1500p = meso_by_L[1500]
    r_fcc960p = meso_by_L[960]
    r_fcc96v = dis_vac[96]

    entries = [
        # Disordered frustrated & inhomogeneous-field advantage band
        (r"fcc-$\mathrm{Pd/Fe/Ir}\ 1500^2$ (pinning)", _pm(r_fcc1500p["f4s_rlbfgs"]["best_mev"], r_fcc1500p["rlbfgs_500"]["best_mev"]), "adv"),
        (r"fcc-$\mathrm{Pd/Fe/Ir}\ 960^2$ (pinning)", _pm(r_fcc960p["f4s_rlbfgs"]["best_mev"], r_fcc960p["rlbfgs_500"]["best_mev"]), "adv"),
        (r"Magnetic tweezers ($28^2$)", _pm(m5["tweezers_triad_28x28"]["flow4spin_rlbfgs_best_mev"], m5["tweezers_triad_28x28"]["iso_time_gpu_rlbfgs_best_mev"]), "adv"),
        (r"fcc-$\mathrm{Pd/Fe/Ir}\ 72^2$ (pinning)", _pm(r_fcc72p["f4s_rlbfgs"]["best_mev"], r_fcc72p["rlbfgs_500"]["best_mev"]), "adv"),
        (r"fcc-$\mathrm{Pd/Fe/Ir}\ 48^2$ (pinning)", _pm(r_fcc48p["f4s_rlbfgs"]["best_mev"], r_fcc48p["rlbfgs_500"]["best_mev"]), "adv"),
        (r"Spatial field gradient ($36\times 24$)", _pm(m5["gradient_strip_36x24"]["flow4spin_rlbfgs_best_mev"], m5["gradient_strip_36x24"]["iso_time_gpu_rlbfgs_best_mev"]), "adv"),
        (r"In-plane soliton lattice ($28^2$)", _pm(m23["inplane_csl"]["flow4spin_rlbfgs_best_mev"], m23["inplane_csl"]["iso_time_gpu_rlbfgs_best_mev"]), "adv"),
        (r"fcc-$\mathrm{Pd/Fe/Ir}\ 96^2$ (10% vac.)", _pm(r_fcc96v["f4s_rlbfgs"]["best_mev"], r_fcc96v["rlbfgs_500"]["best_mev"]), "adv"),
        # Certified bulk-crystal parity band
        (r"$\mathrm{CuO}\ 4^3$ (first-principles)", _pm(dft_map["CuO_4x4x4"]["flow4spin_rlbfgs_best_mev"], dft_map["CuO_4x4x4"]["gpu_rlbfgs_best_mev"]), "parity"),
        (r"$\mathrm{FeP}\ 4^3$ (first-principles)", _pm(dft_map["FeP_4x4x4"]["flow4spin_rlbfgs_best_mev"], dft_map["FeP_4x4x4"]["gpu_rlbfgs_best_mev"]), "parity"),
        (r"$\mathrm{CrI_3}\ 16^2$ (first-principles)", _pm(dft_map["CrI3_VASP_SOC_16x16x1"]["flow4spin_rlbfgs_best_mev"], dft_map["CrI3_VASP_SOC_16x16x1"]["gpu_rlbfgs_best_mev"]), "parity"),
        (r"Kagome antiferromagnet ($12^2$)", _pm(bs_map["Kagome AFM+DMI 12x12 (N=432)"]["flow4spin_rlbfgs_best_mev"], bs_map["Kagome AFM+DMI 12x12 (N=432)"]["iso_time_gpu_rlbfgs_best_mev"]), "parity"),
        # Local-descent favorable band (strictly in-distribution single-shell / sparse-4-neighbor regimes)
        (r"Single-shell N" + "\u00e9" + r"el SkX ($64^2$)", _pm(bs_map["Chiral2D_neel 64x64 (N=4,096, true SkX)"]["flow4spin_rlbfgs_best_mev"], bs_map["Chiral2D_neel 64x64 (N=4,096, true SkX)"]["iso_time_gpu_rlbfgs_best_mev"]), "local"),
        (r"Single-shell N" + "\u00e9" + r"el SkX ($16^2$)", _pm(bs_map["Chiral2D_neel 16x16 (true SkX)"]["flow4spin_rlbfgs_best_mev"], bs_map["Chiral2D_neel 16x16 (true SkX)"]["iso_time_gpu_rlbfgs_best_mev"]), "local"),
    ]
    if r512 is not None:
        r512_d = r512.get("flow4spin", r512) if isinstance(r512, dict) else {}
        e_f512 = float(r512_d.get("e_pol", 0.0))
        e_i512 = float(r512.get("iso_time_rbb_long_best_mev", r512_d.get("iso_time_rbb_long_best_mev", 0.0)))
        if e_f512 < 0.0 and e_i512 < 0.0:
            entries.append((r"Sparse 4-neighbor N" + "\u00e9" + r"el ($512^2$, RBB)", _pm(e_f512, e_i512), "local"))

    entries = entries[::-1]
    ys_d = np.arange(len(entries), dtype=float)
    vals_d = np.array([e[1] for e in entries])
    cols_d = [C_NAVY if e[2] == "adv" else (C_TEAL if e[2] == "parity" else C_VERMILION) for e in entries]

    n_loc = sum(1 for e in entries if e[2] == "local")
    n_par = sum(1 for e in entries if e[2] == "parity")
    ax_d.axhspan(-0.5, n_loc - 0.5, color="#FFF7ED", alpha=0.72, zorder=0.5)
    ax_d.axhspan(n_loc - 0.5, n_loc + n_par - 0.5, color="#F0FDFA", alpha=0.72, zorder=0.5)
    ax_d.axhspan(n_loc + n_par - 0.5, len(entries) - 0.5, color="#EFF6FF", alpha=0.72, zorder=0.5)
    ax_d.axvline(0.0, color=C_CHARCOAL, lw=0.75, zorder=2.0)

    ax_d.barh(ys_d, vals_d, height=0.66, color=cols_d, alpha=0.90, edgecolor="none", zorder=3.5)
    for yi, v, grp in zip(ys_d, vals_d, [e[2] for e in entries]):
        if grp == "parity":
            ax_d.scatter([v], [yi], s=20, marker="D", facecolor=C_TEAL, edgecolor="white", lw=0.35, zorder=5.0)

    ax_d.set_xlim(-6.2, 6.2)
    ax_d.set_ylim(-0.6, len(entries) - 0.4)
    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels([e[0] for e in entries], fontsize=6.4)
    ax_d.set_xticks([-6, -4, -2, 0, 2, 4, 6])
    ax_d.set_xlabel(r"Relative energy difference $10^3\,(E_{\mathrm{Flow4Spin+R\text{-}LBFGS/RBB}} - E_{\mathrm{classical}})/|E_{\mathrm{classical}}|$", fontsize=7.5, labelpad=2.0)

    ax_d.text(5.90, len(entries) - 1.1, "Disordered frustrated & inhomogeneous\n(collective flow lowers energy)", ha="right", va="top", fontsize=6.4, fontweight="bold", color=C_NAVY)
    ax_d.text(5.90, n_loc + n_par - 1.0, "Certified bulk-crystal parity\n(exact agreement with local descent)", ha="right", va="top", fontsize=6.3, fontweight="bold", color=C_TEAL)
    ax_d.text(-5.90, n_loc - 0.85, "Local-descent favorable / crossover\n(clean single-shell or sparse 4-neighbor)", ha="left", va="top", fontsize=6.2, fontweight="bold", color=C_VERMILION)

    for sp in ("top", "right"):
        ax_d.spines[sp].set_visible(False)

    out_pdf = out_dir / "fig06_mesoscopic_textures_and_regimes.pdf"
    out_png = out_dir / "fig06_mesoscopic_textures_and_regimes.png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
