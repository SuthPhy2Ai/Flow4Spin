#!/usr/bin/env python3
"""Read-only publication-grade generator for SI Fig. S6 (Controlled Inference Ablations).

Clean 2x2 publication layout reading from locked ablation data (`v3_ablations.json`):
  (a) Sampler stochasticity (sigma_0) & late-field guidance (gamma_0)
  (b) Uniform paramagnetic prior vs Bloch SDP spectral prior wall-clock overhead
  (c) Sparse message-passing cutoff k_max on dense DFT crystals (FeP, CuO)
  (d) Manifold refinement optimizer & floating-point precision Pareto frontier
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
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.labelsize": 8.8,
    "axes.titlesize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#882255"
C_GOLD = "#E69F00"
C_GRAY = "#5C6670"
C_SKY = "#56B4E9"


def add_panel_tag(ax, tag: str, x: float = -0.15, y: float = 1.09):
    ax.text(
        x, y, tag, transform=ax.transAxes,
        fontfamily="sans-serif", fontweight="bold", fontsize=10.5,
        va="top", ha="left", color="#111111"
    )


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    ap = argparse.ArgumentParser(description="Generate SI Fig. S6 (Controlled Inference Ablations).")
    ap.add_argument("--data-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    args = ap.parse_args()
    code_root = pathlib.Path(__file__).resolve().parents[2]
    OUT_DIR = args.out_dir if args.out_dir is not None else (code_root / "figures")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    store = VerifiedDataStore(repo_root=code_root)
    ab = store.read_json("data/figure_data/v3_ablations.json")

    scales = {
        k: v["energy_scale"]
        for k, v in ab["sampler_guidance_ablation"][0]["per_system"].items()
    }
    L_map = {
        k: v["L_exact_mev"]
        for k, v in ab["sampler_guidance_ablation"][0]["per_system"].items()
    }

    fig = plt.figure(figsize=(7.20, 4.95), dpi=450)
    gs = GridSpec(
        2, 2, figure=fig,
        hspace=0.38, wspace=0.30,
        left=0.10, right=0.975, top=0.94, bottom=0.10
    )

    # Panel a: Sampler stochasticity & late-field guidance
    ax_a = fig.add_subplot(gs[0, 0])
    clean_spines(ax_a)
    add_panel_tag(ax_a, "a", x=-0.16, y=1.12)

    s_rows = ab["sampler_guidance_ablation"]
    s_labels = ["Flow4Spin ODE\n(default)", "Annealed\nSDE", "Guided\nODE", "Guided\nSDE"]
    x = np.arange(len(s_rows))
    w = 0.25

    v_pure = [r["mean_norm_gap_pure"] * 1e3 for r in s_rows]
    v_rbb = [r["mean_norm_gap_rbb"] * 1e3 for r in s_rows]
    v_rlb = [r["mean_norm_gap_rlbfgs"] * 1e3 for r in s_rows]

    ax_a.bar(x - w, v_pure, width=w, color="#0284C7", edgecolor="none", label="Flow4Spin ODE")
    ax_a.bar(x, v_rbb, width=w, color="#D97706", edgecolor="none", label="+RBB")
    b3 = ax_a.bar(x + w, v_rlb, width=w, color="#00468B", edgecolor="none", label="+R-LBFGS")

    ymax_a = max(max(v_pure), max(v_rbb), max(v_rlb)) * 1.28
    for rect, val in zip(b3, v_rlb):
        ax_a.text(
            rect.get_x() + rect.get_width() / 2.0 + 0.03, val + ymax_a * 0.02, f"{val:.3f}",
            ha="center", va="bottom", fontsize=6.5, color="#00468B", fontweight="bold"
        )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(s_labels, fontsize=7.6)
    ax_a.set_ylabel(r"Mean norm. gap ($\times 10^{-3}$)")
    ax_a.set_ylim(0, ymax_a)
    ax_a.grid(axis="y", linestyle=":", alpha=0.45, linewidth=0.6)
    ax_a.set_axisbelow(True)
    ax_a.legend(frameon=False, ncol=3, loc="upper right", columnspacing=0.8, handletextpad=0.35, bbox_to_anchor=(1.02, 1.03))

    # Panel b: Uniform prior vs Bloch SDP spectral prior wall-clock overhead
    ax_b = fig.add_subplot(gs[0, 1])
    clean_spines(ax_b)
    add_panel_tag(ax_b, "b", x=-0.16, y=1.12)

    p_unif = [p for p in ab["sdp_spectral_prior_ablation"] if not p["use_sdp_spectral_prior"]][0]["per_system"]
    p_sdp = [p for p in ab["sdp_spectral_prior_ablation"] if p["use_sdp_spectral_prior"]][0]["per_system"]
    sys_order = ["Chiral2D_28x32", "FeP_4x4x4", "CuO_4x4x4"]
    sys_labels_b = ["Chiral 2D\n$28\\times 32$", "FeP\n$4^3$", "CuO\n$4^3$"]
    xb = np.arange(len(sys_order))
    wb = 0.34

    t_unif = [p_unif[k]["total_s"] for k in sys_order]
    t_sdp = [p_sdp[k]["total_s"] for k in sys_order]

    ax_b.bar(xb - wb / 2, t_unif, width=wb, color="#00468B", edgecolor="none", label="Uniform prior (default)")
    bars_sdp = ax_b.bar(xb + wb / 2, t_sdp, width=wb, color="#D95F02", edgecolor="none", label="Bloch SDP spectral prior")

    ymax_b = max(t_sdp) * 1.24
    for rect, tu, ts in zip(bars_sdp, t_unif, t_sdp):
        ratio = ts / tu
        ax_b.text(
            rect.get_x() + rect.get_width() / 2.0, ts + ymax_b * 0.02, f"{ratio:.2f}$\\times$",
            ha="center", va="bottom", fontsize=6.8, color="#D95F02", fontweight="bold"
        )

    ax_b.text(
        0.04, 0.56, "No best-energy gain on\nall evaluated benchmarks",
        transform=ax_b.transAxes, fontsize=7.0, color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F6F8", edgecolor="#CCCCCC", linewidth=0.6)
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(sys_labels_b, fontsize=7.6)
    ax_b.set_ylabel("Total wall-clock time (s)")
    ax_b.set_ylim(0, ymax_b)
    ax_b.grid(axis="y", linestyle=":", alpha=0.45, linewidth=0.6)
    ax_b.set_axisbelow(True)
    ax_b.legend(frameon=False, loc="upper left", handletextpad=0.4)

    # Panel c: Sparse message-passing cutoff k_max on dense DFT crystals
    ax_c = fig.add_subplot(gs[1, 0])
    clean_spines(ax_c)
    add_panel_tag(ax_c, "c", x=-0.16, y=1.12)

    k_list = [r["topk_edges"] for r in ab["topk_edge_ablation"]]
    fep_t = [r["per_system"]["FeP_4x4x4"]["flow_s"] for r in ab["topk_edge_ablation"]]
    fep_d = [r["per_system"]["FeP_4x4x4"]["pure_best_mev"] - L_map["FeP_4x4x4"] for r in ab["topk_edge_ablation"]]
    cuo_t = [r["per_system"]["CuO_4x4x4"]["flow_s"] for r in ab["topk_edge_ablation"]]
    cuo_d = [r["per_system"]["CuO_4x4x4"]["pure_best_mev"] - L_map["CuO_4x4x4"] for r in ab["topk_edge_ablation"]]

    ax_c.plot(fep_t, fep_d, "-o", color="#00468B", linewidth=1.35, markersize=4.0, label=r"$\mathrm{FeP}\ 4^3\ (\bar{d}=255)$")
    ax_c.plot(cuo_t, cuo_d, "-s", color="#B91C1C", linewidth=1.35, markersize=3.9, label=r"$\mathrm{CuO}\ 4^3\ (\bar{d}=340)$")

    idx24 = k_list.index(24)
    ax_c.scatter([fep_t[idx24], cuo_t[idx24]], [fep_d[idx24], cuo_d[idx24]],
                 s=62, facecolors="none", edgecolors="#D95F02", linewidths=1.20, zorder=5)

    fep_offsets = {8: (7, 5), 16: (-16, -13), 24: (7, 11), 64: (-12, -14)}
    cuo_offsets = {8: (6, 7), 16: (-16, -13), 24: (7, 10), 64: (-20, 9)}
    for km, tx, dy in zip(k_list, fep_t, fep_d):
        dx, dyy = fep_offsets[km]
        tag = rf"$k_{{\max}}={km}$ (def.)" if km == 24 else rf"$k_{{\max}}={km}$"
        ax_c.annotate(tag, (tx, dy), xytext=(dx, dyy), textcoords="offset points",
                      fontsize=6.4, color="#D95F02" if km == 24 else "#00468B",
                      fontweight="bold" if km == 24 else "normal")
    for km, tx, dy in zip(k_list, cuo_t, cuo_d):
        dx, dyy = cuo_offsets[km]
        tag = rf"$k_{{\max}}={km}$ (def.)" if km == 24 else rf"$k_{{\max}}={km}$"
        ax_c.annotate(tag, (tx, dy), xytext=(dx, dyy), textcoords="offset points",
                      fontsize=6.4, color="#D95F02" if km == 24 else "#B91C1C",
                      fontweight="bold" if km == 24 else "normal")

    ax_c.set_xscale("log")
    ax_c.set_xticks([0.1, 0.15, 0.2, 0.3, 0.5, 0.7])
    ax_c.set_xticklabels(["0.1", "0.15", "0.2", "0.3", "0.5", "0.7"])
    ax_c.minorticks_off()
    ax_c.set_xlabel("Flow4Spin ODE runtime (s)")
    ax_c.set_ylabel(r"Flow4Spin ODE $\Delta E$ (meV/site)")
    ax_c.set_xlim(0.095, 0.88)
    ax_c.set_ylim(min(fep_d + cuo_d) * 0.45, max(fep_d + cuo_d) * 1.24)
    ax_c.grid(True, linestyle=":", alpha=0.45, linewidth=0.6)
    ax_c.set_axisbelow(True)
    ax_c.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.50), handletextpad=0.4)

    # Panel d: Manifold optimizer & floating-point precision Pareto
    ax_d = fig.add_subplot(gs[1, 1])
    clean_spines(ax_d)
    add_panel_tag(ax_d, "d", x=-0.16, y=1.12)

    p_vars = ab["polish_precision_ablation"]
    p_times, p_gaps, p_names = [], [], []
    for item in p_vars:
        gs_norm = [v["gap_mev"] / scales[k] for k, v in item["per_system"].items()]
        ts = [v["polish_s"] for v in item["per_system"].values()]
        p_times.append(float(np.mean(ts)))
        p_gaps.append(float(np.mean(gs_norm)) * 1e3)
        p_names.append(item["polish_variant"])

    pareto_idx = [0, 2, 3]
    ax_d.plot([p_times[i] for i in pareto_idx], [p_gaps[i] for i in pareto_idx],
              "--", color="#888888", linewidth=1.0, zorder=2)

    styles = {
        "RBB-f32": ("#0F766E", "o", "RBB (single prec.)\nfast default", (-8, -32), "left"),
        "RBB-f64": ("#64748B", "s", "RBB (double prec.)\n(dominated)", (8, -4), "left"),
        "R-LBFGS-f32": ("#0284C7", "^", "R-LBFGS (single prec.)", (-2, 34), "center"),
        "R-LBFGS-f64": ("#00468B", "D", "R-LBFGS (double prec.)\nexact default", (-4, -30), "right"),
    }
    for t_val, g_val, nm in zip(p_times, p_gaps, p_names):
        col, mk, lbl_txt, (ox, oy), ha_align = styles[nm]
        sz = 62 if nm in ("RBB-f32", "R-LBFGS-f64") else 46
        ax_d.scatter([t_val], [g_val], s=sz, color=col, marker=mk,
                     edgecolors="white", linewidths=0.6, zorder=4)
        arr_kw = dict(arrowstyle="-", color=col, lw=0.75, shrinkA=2, shrinkB=4) if "R-LBFGS" in nm else None
        ax_d.annotate(
            lbl_txt, (t_val, g_val), xytext=(ox, oy), textcoords="offset points",
            ha=ha_align, fontsize=6.7, color=col,
            fontweight="bold" if nm in ("RBB-f32", "R-LBFGS-f64") else "normal",
            arrowprops=arr_kw,
        )

    ax_d.set_xlabel("Mean 120-iteration optimization time (s)")
    ax_d.set_ylabel(r"Mean norm. gap ($\times 10^{-3}$)")
    ax_d.set_xlim(min(p_times) * 0.55, max(p_times) * 1.15)
    gmin, gmax = min(p_gaps), max(p_gaps)
    gpad = max((gmax - gmin) * 0.35, 0.25)
    ax_d.set_ylim(gmin - gpad, gmax + gpad)
    ax_d.grid(True, linestyle=":", alpha=0.45, linewidth=0.6)
    ax_d.set_axisbelow(True)

    pdf_path = OUT_DIR / "figS6_controlled_ablations.pdf"
    png_path = OUT_DIR / "figS6_controlled_ablations.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {pdf_path} ({pdf_path.stat().st_size} bytes)")
    print(f"Saved {png_path} ({png_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
