#!/usr/bin/env python3
"""Generate SI Figure S3 (figS3_pdfeir_extended): Extended Zero-Shot Disordered Monolayers,
ODE Flow Evolution under Quenched Pinning Disorder, and Independent Vacancy-Realization Robustness.

Renders from 100% locked v4 disk data
(v4_disordered_viz.npz, v4_disordered_viz_meta.json, and v4_disordered_zeroshot.json):
  - Panel a: Real-space S_z(r) on 10%-vacancy fcc-Pd/Fe/Ir(111) 96x96 (vacant sites masked
    in neutral gray; Flow4Spin + R-LBFGS vs R-LBFGS 500).
  - Panel b: Quenched-disorder ODE flow evolution on fcc-Pd/Fe/Ir(111) 48x48 pinDisorder
    (t = 0 -> 1 -> float64 R-LBFGS): energy E(t) and active topological charges Q_net(t), Q_+(t).
  - Panel c: Independent disorder-realization robustness across three independent 10%-vacancy
    realizations at 48x48 (s1048, s2048, s3048; K=8): RBB 500, R-LBFGS 500,
    Flow4Spin + R-LBFGS, standard C SA-MC 350, and standard C SA-MC 3k.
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

FIG_W = 7.20
FIG_H = 2.52

C_NAVY = "#00468B"
C_AZURE = "#0284C7"
C_AMBER = "#D97706"
C_TEAL = "#0F766E"
C_VERMILION = "#D95F02"
C_CRIMSON = "#B91C1C"
C_SLATE = "#475569"
C_CHARCOAL = "#1E293B"

STYLE_RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.linewidth": 0.65,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def resolve_out_dir() -> Path:
    parser = argparse.ArgumentParser(description="Generate SI Figure S3 (Extended Disordered Monolayers).")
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

    viz_npz = store.read_npz("data/figure_data/v4_disordered_viz.npz")
    viz_meta = store.read_json("data/figure_data/v4_disordered_viz_meta.json")
    dis_doc = store.read_json("data/figure_data/v4_disordered_zeroshot.json")

    mpl.rcParams.update(STYLE_RCPARAMS)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor="white")
    ax_m = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_m.set_xlim(0.0, FIG_W)
    ax_m.set_ylim(0.0, FIG_H)
    ax_m.set_aspect("equal")
    ax_m.axis("off")

    def add_tag(x: float, y: float, tag: str) -> None:
        fig.text(x / FIG_W, y / FIG_H, tag, ha="left", va="top", fontsize=11.0, fontweight="bold", fontfamily="sans-serif", color="#111827", zorder=50.0)

    cmap_sz = mcolors.LinearSegmentedColormap.from_list("sz_div", ["#00468B", "#6BA3D6", "#F8FAFC", "#E58A54", "#A61C1C"])
    cmap_sz.set_bad(color="#CBD5E1")

    y0 = 0.36
    h_plot = 1.54

    # Panel a: 96x96 10%-vacancy pair in true 60-deg fcc(111) Cartesian geometry (vacancies masked in neutral gray)
    add_tag(0.05, y0 + h_plot + 0.38, "a")
    w_sq = 1.15
    h_sq = w_sq * float(np.sqrt(3.0) / 2.0)
    gap = 0.06
    vm96 = np.asarray(viz_npz["fcc96_vac10_mask"], dtype=bool)
    s96_f_vec = np.asarray(viz_npz["fcc96_vac10_S_f4s"], dtype=np.float64)
    s96_r_vec = np.asarray(viz_npz["fcc96_vac10_S_rlb500"], dtype=np.float64)
    m96 = viz_meta["fcc96_vac10"]

    def _rasterize_tri_masked(s_vec: np.ndarray, vmask: np.ndarray, nx_pix: int = 320) -> tuple[np.ndarray, list[float]]:
        lx, ly = vmask.shape
        s3_2 = float(np.sqrt(3.0) / 2.0)
        w_phys = float(lx)
        h_phys = float(ly) * s3_2
        ny_pix = max(1, int(round(nx_pix * s3_2)))
        xs_g = np.linspace(0.0, w_phys, nx_pix, endpoint=False)
        ys_g = np.linspace(0.0, h_phys, ny_pix, endpoint=False)
        xx, yy = np.meshgrid(xs_g, ys_g)
        v_coord = yy / s3_2
        u_coord = xx - 0.5 * v_coord
        i_near = np.rint(u_coord).astype(np.int64) % lx
        j_near = np.rint(v_coord).astype(np.int64) % ly
        sz_img = s_vec[i_near, j_near, 2].astype(np.float64)
        vac_img = vmask[i_near, j_near]
        return np.ma.masked_where(vac_img, sz_img), [0.0, w_phys, 0.0, h_phys]

    ax_m.text(0.12 + w_sq + 0.5 * gap, y0 + h_sq + 0.44, r"10%-vacancy $96^2$ fcc-Pd/Fe/Ir ($S_z$)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_CHARCOAL)
    im_s96_ref = None
    for idx_s, (svec, e_val, q_act, prefix, col) in enumerate([
        (s96_f_vec, m96["e_f4s_best_mev"], m96["Q_f4s_active"], "Flow4Spin + R-LBFGS", C_NAVY),
        (s96_r_vec, m96["e_rlb500_best_mev"], m96["Q_rlb500_active"], "R-LBFGS 500", C_VERMILION),
    ]):
        masked_tri, ext_tri = _rasterize_tri_masked(svec, vm96, nx_pix=320)
        ax_s = fig.add_axes([(0.12 + idx_s * (w_sq + gap)) / FIG_W, (y0 + 0.22) / FIG_H, w_sq / FIG_W, h_sq / FIG_H])
        im_s96_ref = ax_s.imshow(masked_tri, origin="lower", extent=ext_tri, cmap=cmap_sz, vmin=-1.0, vmax=1.0, interpolation="nearest", aspect="equal")
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        ax_s.set_title(f"{prefix}\n" + rf"$E={e_val:.3f},\ Q_+^{{\mathrm{{act}}}}={q_act[1]:.3f}$", fontsize=5.8, fontweight="bold", color=col, pad=3.0)

    cax_a = fig.add_axes([2.50 / FIG_W, (y0 + 0.22) / FIG_H, 0.065 / FIG_W, h_sq / FIG_H])
    cb_a = fig.colorbar(im_s96_ref, cax=cax_a, ticks=[-1.0, 0.0, 1.0])
    cb_a.set_ticklabels([r"$-1$", r"$0$", r"$+1$"])
    cax_a.tick_params(labelsize=6.2, length=1.8, pad=1.2)
    cb_a.outline.set_linewidth(0.45)
    ax_m.text(2.53, y0 + 0.22 + h_sq + 0.04, r"$S_z$", ha="center", va="bottom", fontsize=6.6, color=C_CHARCOAL)

    # Panel b: Quenched-disorder ODE flow evolution (fcc 48^2 pinDisorder)
    add_tag(2.82, y0 + h_plot + 0.42, "b")
    ax_b = fig.add_axes([3.26 / FIG_W, y0 / FIG_H, 1.48 / FIG_W, h_plot / FIG_H])
    evo = viz_meta["fcc48_pin_evo"]
    ts = np.array(evo["t_grid"], dtype=float)
    es = np.array(evo["e_best_traj_mev"], dtype=float)
    q_arr = np.array(evo["q_traj_net_pos_neg"], dtype=float)
    q_pos_t = q_arr[:, 1]
    q_abs_net = np.abs(q_arr[:, 0])

    ax_b.plot(ts, es, color=C_NAVY, lw=1.6, marker="o", ms=2.5, label=r"$E(t)/N$ (ODE)")
    ax_b.scatter([1.08], [evo["e_polished_best_mev"]], s=40, marker="*", facecolor=C_NAVY, edgecolor="white", lw=0.3, zorder=6.0, label=r"+ R-LBFGS")
    ax_b.axhline(evo["e_rlb500_best_mev"], color=C_VERMILION, ls="--", lw=1.05, label=r"R-LBFGS 500")
    ax_b.set_xlim(-0.04, 1.15)
    ax_b.set_xticks([0.0, 0.5, 1.0])
    ax_b.set_xticklabels([r"$0$", r"$0.5$", r"$1$"])
    ax_b.set_xlabel(r"Flow time $t$ (disordered $48^2$ pin)", labelpad=1.6)
    ax_b.set_ylabel(r"$E/N$ (meV/site)", color=C_NAVY, labelpad=1.5)
    ax_b.tick_params(axis="y", colors=C_NAVY)

    ax_b2 = ax_b.twinx()
    ax_b2.plot(ts, q_pos_t, color=C_CRIMSON, ls=":", lw=1.25, label=r"$Q_+(t)$")
    ax_b2.plot(ts, q_abs_net, color=C_TEAL, ls="-.", lw=1.20, label=r"$|Q(t)|$")
    ax_b2.set_ylabel(r"Topological charge", color=C_TEAL, labelpad=1.5)
    ax_b2.tick_params(axis="y", colors=C_TEAL, labelsize=6.4)
    ax_b.spines["top"].set_visible(False)
    ax_b2.spines["top"].set_visible(False)
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.92, fontsize=6.5, handlelength=1.1, labelspacing=0.14, borderpad=0.16)

    # Panel c: Independent 10%-vacancy disorder realizations at 48^2 (K=8, standalone baselines + Flow4Spin + R-LBFGS)
    add_tag(5.10, y0 + h_plot + 0.42, "c")
    ax_c = fig.add_axes([5.60 / FIG_W, y0 / FIG_H, 1.50 / FIG_W, h_plot / FIG_H])
    reals = [
        dis_doc["suite_a_vacancy_ladder"][3],
        dis_doc["suite_a_48_multi_realization"][1],
        dis_doc["suite_a_48_multi_realization"][2],
    ]
    xs = np.arange(len(reals), dtype=float)
    labels = ["Real. 1", "Real. 2", "Real. 3"]
    for i in range(len(reals)):
        if i % 2 == 1:
            ax_c.axvspan(i - 0.48, i + 0.48, color="#F8FAFC", alpha=1.0, zorder=0.2)
    ax_c.grid(axis="y", color="#E2E8F0", lw=0.45, ls="-", zorder=0.4)
    ax_c.axhline(0.0, color=C_SLATE, ls="--", lw=0.72, alpha=0.80, zorder=1.0)

    def plot_strip_whisker(xc: float, vals: np.ndarray, mean_v: float, sd_v: float, col: str, marker: str, ms_val: float, is_hero: bool = False) -> None:
        k_n = len(vals)
        order = np.argsort(vals)
        jit = np.linspace(-0.032, 0.032, k_n) if k_n > 1 else np.array([0.0])
        xs_pts = np.empty(k_n, dtype=float)
        xs_pts[order] = xc + jit
        ax_c.scatter(xs_pts, vals, s=7.2 if is_hero else 6.0, color=col, alpha=0.34 if not is_hero else 0.42, edgecolors="none", zorder=2.6 if not is_hero else 3.2)
        ax_c.errorbar(
            [xc], [mean_v], yerr=[sd_v],
            fmt=marker,
            ms=ms_val,
            color=col,
            mfc=col,
            mec="white",
            mew=0.35,
            ecolor=col,
            elinewidth=1.15 if is_hero else 0.85,
            capsize=1.3 if is_hero else 1.0,
            capthick=0.80 if is_hero else 0.65,
            zorder=5.2 if is_hero else 4.2,
        )

    offs_c = (-0.30, -0.15, 0.00, 0.15, 0.30)
    for i, r in enumerate(reals):
        ref = float(r["rlbfgs_500"]["mean_mev"])
        specs = [
            (offs_c[0], np.array(r["rbb_500"]["all_mev"], dtype=float) - ref, float(r["rbb_500"]["mean_mev"]) - ref, float(r["rbb_500"]["std_mev"]), C_AMBER, "v", 3.1, False),
            (offs_c[1], np.array(r["rlbfgs_500"]["all_mev"], dtype=float) - ref, 0.0, float(r["rlbfgs_500"]["std_mev"]), C_VERMILION, "^", 3.2, False),
            (offs_c[2], np.array(r["f4s_rlbfgs"]["all_mev"], dtype=float) - ref, float(r["f4s_rlbfgs"]["mean_mev"]) - ref, float(r["f4s_rlbfgs"]["std_mev"]), C_NAVY, "*", 4.8, True),
            (offs_c[3], np.array(r["pure_mc_350"]["all_mev"], dtype=float) - ref, float(r["pure_mc_350"]["mean_mev"]) - ref, float(r["pure_mc_350"]["std_mev"]), C_CRIMSON, "s", 2.9, False),
            (offs_c[4], np.array(r["pure_mc_3k"]["all_mev"], dtype=float) - ref, float(r["pure_mc_3k"]["mean_mev"]) - ref, float(r["pure_mc_3k"]["std_mev"]), C_TEAL, "D", 2.9, False),
        ]
        for off, pts, mu, sd, col, mk, msz, hero in specs:
            plot_strip_whisker(xs[i] + off, pts, mu, sd, col, mk, msz, is_hero=hero)

    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(labels, fontsize=5.8)
    ax_c.set_xlim(-0.52, len(reals) - 0.48)
    ax_c.set_ylim(-0.042, 0.068)
    ax_c.set_yticks([-0.04, -0.02, 0.00, 0.02, 0.04, 0.06])
    ax_c.set_ylabel(r"$\Delta E$ vs R-LBFGS mean (meV/site)", fontsize=6.0, labelpad=1.0)

    leg_c = [
        Line2D([0], [0], color=C_AMBER, lw=1.0, ls="none", marker="v", ms=3.4, mfc=C_AMBER, mec="white", label="RBB 500"),
        Line2D([0], [0], color=C_VERMILION, lw=1.0, ls="none", marker="^", ms=3.5, mfc=C_VERMILION, mec="white", label="R-LBFGS 500"),
        Line2D([0], [0], color=C_NAVY, lw=1.2, ls="none", marker="*", ms=5.5, mfc=C_NAVY, mec="white", label="Flow4Spin + R-LBFGS"),
        Line2D([0], [0], color=C_CRIMSON, lw=1.0, ls="none", marker="s", ms=3.2, mfc=C_CRIMSON, mec="white", label="SA-MC 350"),
        Line2D([0], [0], color=C_TEAL, lw=1.0, ls="none", marker="D", ms=3.2, mfc=C_TEAL, mec="white", label="SA-MC 3k"),
    ]
    ax_c.legend(handles=leg_c, loc="upper center", bbox_to_anchor=(0.46, 1.38), ncol=2, frameon=False, fontsize=6.5, columnspacing=0.55, handlelength=0.95, handletextpad=0.22, labelspacing=0.16, borderpad=0.02)
    for sp in ("top", "right"):
        ax_c.spines[sp].set_visible(False)

    out_pdf = out_dir / "figS3_pdfeir_extended.pdf"
    out_png = out_dir / "figS3_pdfeir_extended.png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
