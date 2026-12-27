#!/usr/bin/env python3
"""Pure-Matplotlib Double-Column Figure 2 for Flow4Spin.

Renders the frameless Flow4Spin Internal Equivariant Architecture & Two-Stage
Training overview (`fig02_flow4spin_architecture.{pdf,png}`) at 1:1 publication print
width (7.05 x 4.65 in). Panel (a) is an architectural schematic grounded in the
MnPS3 honeycomb bond geometry and live `evo_frames` SDE trajectory; Panel (b)
plots exact verified validation curves from `flow4spin_train_log.json`.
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

import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Double-Column Publication Canvas (179.07 x 125.73 mm) & Unified Palette
# ---------------------------------------------------------------------------
FIG_W, FIG_H = 7.05, 4.65

C_NAVY = "#00468B"       # Primary SO(3) vector stream
C_TEAL = "#007368"       # Exact tangent guidance, scalar stream, Stage B / SDE
C_VERMILION = "#D55E00"  # Exact full-graph field bypass
C_CRIMSON = "#A61C1C"    # Initial prior spin S_0, central spin site
C_PLUM = "#6A4C93"       # Spectral & velocity-MSE accent
C_CHARCOAL = "#1F2933"   # Neutral primary ink
C_SLATE = "#64748B"      # Secondary ink & subtle coordinate annotations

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
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.minor.size": 0.0,
    "ytick.minor.size": 0.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


# ---------------------------------------------------------------------------
# Pure-Matplotlib Geometric & Shading Primitives (Inch Coordinates)
# ---------------------------------------------------------------------------
def draw_iso_cuboid(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    dx: float,
    dy: float,
    *,
    fc_front: str,
    fc_top: str,
    fc_right: str,
    ec: str,
    lw: float = 0.58,
    alpha: float = 0.96,
    zorder: float = 5.0,
) -> None:
    """Render a 3-face lit isometric tensor block cuboid using Polygon patches."""
    front = Polygon(
        [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)],
        closed=True, facecolor=fc_front, edgecolor=ec, lw=lw, alpha=alpha,
        joinstyle="round", zorder=zorder,
    )
    right = Polygon(
        [(x0 + w, y0), (x0 + w + dx, y0 + dy), (x0 + w + dx, y0 + h + dy), (x0 + w, y0 + h)],
        closed=True, facecolor=fc_right, edgecolor=ec, lw=lw, alpha=alpha,
        joinstyle="round", zorder=zorder + 0.05,
    )
    top = Polygon(
        [(x0, y0 + h), (x0 + w, y0 + h), (x0 + w + dx, y0 + h + dy), (x0 + dx, y0 + h + dy)],
        closed=True, facecolor=fc_top, edgecolor=ec, lw=lw, alpha=alpha,
        joinstyle="round", zorder=zorder + 0.10,
    )
    for patch in (front, right, top):
        ax.add_patch(patch)


def render_phong_sphere(
    ax: plt.Axes,
    cx: float,
    cy: float,
    radius: float,
    *,
    res: int = 240,
    zorder: float = 3.0,
) -> None:
    """Render an anti-aliased 3-point Phong-shaded S^2 manifold sphere in inch space."""
    lin = np.linspace(-1.04, 1.04, res)
    U, V = np.meshgrid(lin, lin)
    r2 = U**2 + V**2
    W = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

    px_eps = 2.0 / res
    mask = np.clip((1.0 - r2 + 2.5 * px_eps) / (5.0 * px_eps), 0.0, 1.0)

    L_key = np.array([-0.40, 0.55, 0.73])
    L_key /= np.linalg.norm(L_key)
    ndotl = np.clip(U * L_key[0] + V * L_key[1] + W * L_key[2], 0.0, 1.0)
    H = L_key + np.array([0.0, 0.0, 1.0])
    H /= np.linalg.norm(H)
    spec = np.clip(U * H[0] + V * H[1] + W * H[2], 0.0, 1.0) ** 26
    rim = (1.0 - np.clip(W, 0.0, 1.0)) ** 2.2

    c_hi = np.array([0.96, 0.99, 0.985])
    c_mid = np.array([0.78, 0.90, 0.89])
    c_lo = np.array([0.38, 0.68, 0.66])
    t = np.clip(0.18 + 0.82 * ndotl, 0.0, 1.0)
    rgb = np.zeros((res, res, 3), dtype=float)
    for ch in range(3):
        base = np.where(
            t > 0.5,
            c_mid[ch] + (t - 0.5) * 2.0 * (c_hi[ch] - c_mid[ch]),
            c_lo[ch] + t * 2.0 * (c_mid[ch] - c_lo[ch]),
        )
        rgb[:, :, ch] = np.clip(base * (1.0 - 0.22 * rim) + 0.32 * spec, 0.0, 1.0)

    rgba = np.dstack([rgb, mask * 0.96])
    ax.imshow(
        rgba, origin="lower",
        extent=[cx - 1.04 * radius, cx + 1.04 * radius, cy - 1.04 * radius, cy + 1.04 * radius],
        interpolation="bilinear", rasterized=True, zorder=zorder,
    )


def draw_gradient_curve(
    ax: plt.Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    colors: list[str],
    lw: float = 2.0,
    zorder: float = 8.0,
) -> None:
    """Draw a smooth color-graded trajectory using LineCollection."""
    cmap = mcolors.LinearSegmentedColormap.from_list("flow_grad", colors)
    pts = np.column_stack([xs, ys]).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(
        segs, cmap=cmap, norm=plt.Normalize(0.0, 1.0),
        linewidth=lw, capstyle="round", zorder=zorder,
    )
    lc.set_array(np.linspace(0.0, 1.0, len(segs)))
    ax.add_collection(lc)


def draw_curved_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = C_NAVY,
    lw: float = 1.20,
    rad: float = -0.10,
    ls: str = "-",
    head_len: float = 4.0,
    head_wid: float = 2.4,
    shrink_a: float = 0.0,
    shrink_b: float = 0.0,
    zorder: float = 12.0,
) -> None:
    """Draw a crisp vector curved flow arrow."""
    ax.add_patch(
        FancyArrowPatch(
            p0, p1,
            arrowstyle=f"-|>,head_length={head_len},head_width={head_wid}",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=lw, linestyle=ls,
            shrinkA=shrink_a, shrinkB=shrink_b, zorder=zorder,
        )
    )


def slerp_pair(a: np.ndarray, b: np.ndarray, n: int = 20) -> np.ndarray:
    """Exact spherical linear interpolation between unit vectors a and b on S^2."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    dot = float(np.clip(np.dot(a, b), -0.999999, 0.999999))
    omega = math.acos(dot)
    ts = np.linspace(0.0, 1.0, n)
    if omega < 1e-5:
        pts = (1.0 - ts[:, None]) * a[None, :] + ts[:, None] * b[None, :]
        return pts / np.linalg.norm(pts, axis=1, keepdims=True)
    so = math.sin(omega)
    return (
        np.sin((1.0 - ts)[:, None] * omega) / so * a[None, :]
        + np.sin(ts[:, None] * omega) / so * b[None, :]
    )


def extract_local_physics_and_star(jij_doc: dict, canted_spins: np.ndarray) -> dict:
    """Compute schematic Path A tangent fields (h_i, g_i, p_i) & Path B star weights for the architecture diagram.

    Uses real MnPS3 lattice geometry and isotropic DFT J_ij magnitudes from `MnPS3_detailed_Jij.json`
    augmented with an illustrative chiral DMI / symmetric-anisotropy decomposition solely to visualize
    the full 3x3 tensor decomposition `J_ij = J_iso I + [D_ij]_x + J_ani` in Panel a.
    """
    cell = np.array(jij_doc["unit_cell_cart"], dtype=float)
    f0 = np.array(jij_doc["atoms_frac"][0]["coords"], dtype=float)
    bonds_0 = [
        b for b in jij_doc["jij_parameters"]
        if np.linalg.norm(np.array(b["i"]["frac_coords"], dtype=float) - f0) < 1e-3
    ]

    s_i = canted_spins[0] / np.linalg.norm(canted_spins[0])
    h_vec = np.zeros(3, dtype=float)
    ray_records = []

    for idx, b in enumerate(bonds_0):
        fi = np.array(b["i"]["frac_coords"], dtype=float)
        fj = np.array(b["j"]["frac_coords"], dtype=float)
        d_cart = (fj - fi) @ cell
        dist = float(np.linalg.norm(d_cart))
        r_hat = d_cart / max(dist, 1e-12)

        j_mev = float(b["jij"]) * 1000.0
        e_z = np.array([0.0, 0.0, 1.0])
        d_vec = 0.22 * abs(j_mev) * np.cross(e_z, r_hat)
        D_skew = np.array([
            [0.0, -d_vec[2], d_vec[1]],
            [d_vec[2], 0.0, -d_vec[0]],
            [-d_vec[1], d_vec[0], 0.0],
        ])
        J_ani = 0.28 * abs(j_mev) * (np.outer(r_hat, r_hat) - np.eye(3) / 3.0)
        J_ten = -j_mev * np.eye(3) + D_skew + J_ani
        j_frob = float(np.linalg.norm(J_ten))

        s_j = canted_spins[(idx + 1) % len(canted_spins)]
        s_j = s_j / np.linalg.norm(s_j)
        h_vec -= J_ten @ s_j
        ray_records.append((d_cart, j_frob, int(b["shell"])))

    # Add real 2-hop lattice displacements from bonds_0 to represent distant weak shells
    seen_xy = [(round(r[0][0], 2), round(r[0][1], 2)) for r in ray_records]
    nn_vecs = [r[0] for r in ray_records if r[2] in (1, 2)]
    nnn_vecs = [r[0] for r in ray_records if r[2] in (3, 4)]
    for vec_a in nn_vecs:
        for vec_b in nnn_vecs:
            vc = vec_a + vec_b
            key = (round(float(vc[0]), 2), round(float(vc[1]), 2))
            if np.linalg.norm(vc[:2]) > 7.4 and all(
                math.hypot(key[0] - kx, key[1] - ky) > 1.2 for kx, ky in seen_xy
            ):
                seen_xy.append(key)
                ray_records.append((vc, 0.015, 9))

    g_vec = h_vec - float(np.dot(h_vec, s_i)) * s_i
    p_vec = np.cross(s_i, h_vec)
    return {
        "s_i": s_i,
        "h_i": h_vec / max(np.linalg.norm(h_vec), 1e-12),
        "g_i": g_vec / max(np.linalg.norm(g_vec), 1e-12),
        "p_i": p_vec / max(np.linalg.norm(p_vec), 1e-12),
        "rays": ray_records,
    }


# ---------------------------------------------------------------------------
# Panel Builders
# ---------------------------------------------------------------------------
def draw_panel_a(
    ax: plt.Axes,
    local_phys: dict,
    evo_frames: np.ndarray,
    train_meta: dict,
) -> None:
    """Render Panel a: Frameless 4-zone equivariant velocity architecture pipeline."""
    del train_meta

    # Aligned top zone headers at y = 4.38
    y_shift = -0.30
    ax.text(0.90, 4.68 + y_shift, r"Decoupled inputs ($\mathbf{S}_t, t$)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=C_CHARCOAL)
    ax.text(2.94, 4.68 + y_shift, r"Equivariant $\mathrm{SO}(3)$ tensor stream", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=C_NAVY)
    ax.text(4.78, 4.68 + y_shift, "Physics-residual head", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=C_CHARCOAL)
    ax.text(6.25, 4.68 + y_shift, r"$(S^2)^N$ geodesic ODE", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=C_TEAL)

    # --- Zone 1A: Upper Path A (Exact full-graph tangent physics + time embedding) ---
    cx_m, cy_m, r_m = 0.56, 4.00 + y_shift, 0.20
    render_phong_sphere(ax, cx_m, cy_m, r_m, res=200, zorder=3.0)
    ang = np.linspace(0.0, 2.0 * math.pi, 120)
    ax.plot(cx_m + r_m * np.cos(ang), cy_m + r_m * np.sin(ang), color=C_TEAL, lw=0.72, alpha=0.82, zorder=4.0)
    mask_eq = np.sin(ang) <= 0.05
    ax.plot(cx_m + r_m * np.cos(ang)[mask_eq], (cy_m + 0.16 * r_m * np.sin(ang))[mask_eq], color=C_TEAL, lw=0.45, alpha=0.22, zorder=3.8)

    # Tilted tangent plane T_{S_i} S^2 at north-east contact point
    p_tip = (0.59, 4.16 + y_shift)
    tp_corners = [(0.42, 4.09 + y_shift), (0.76, 4.09 + y_shift), (0.82, 4.26 + y_shift), (0.48, 4.26 + y_shift)]
    ax.add_patch(Polygon(tp_corners, closed=True, facecolor="#EEF6F5", edgecolor=C_TEAL, lw=0.62, alpha=0.90, zorder=4.3))

    # Schematic tangent frame on T_{S_i} S^2
    draw_curved_arrow(ax, (cx_m, cy_m), p_tip, color=C_CHARCOAL, lw=1.10, rad=0.0, head_len=3.1, head_wid=1.9, zorder=5.2)
    ax.scatter([p_tip[0]], [p_tip[1]], s=12, facecolor=C_CHARCOAL, edgecolor="white", lw=0.45, zorder=6.0)

    # Schematic tangent vectors (h_i, g_i, p_i) oriented using local_phys directions
    g_3d = local_phys["g_i"]
    p_3d = local_phys["p_i"]
    g_ang = math.atan2(float(g_3d[1]), float(g_3d[0]))
    p_h = (p_tip[0] - 0.13, p_tip[1] + 0.21)
    p_g = (p_tip[0] + 0.16 * math.cos(0.12 * g_ang), p_tip[1] + 0.02)
    p_p = (p_tip[0] + 0.05 + 0.01 * float(p_3d[2]), p_tip[1] + 0.16)

    draw_curved_arrow(ax, p_tip, p_h, color=C_VERMILION, lw=1.08, rad=0.0, head_len=3.1, head_wid=1.9, zorder=6.2)
    draw_curved_arrow(ax, p_tip, p_g, color=C_TEAL, lw=1.12, rad=0.0, head_len=3.1, head_wid=1.9, zorder=6.2)
    draw_curved_arrow(ax, p_tip, p_p, color=C_NAVY, lw=1.08, rad=0.0, head_len=3.1, head_wid=1.9, zorder=6.2)
    ax.plot([p_h[0], p_g[0]], [p_h[1], p_g[1]], color=C_SLATE, ls=":", lw=0.50, alpha=0.65, zorder=5.0)

    ax.text(p_h[0] - 0.03, p_h[1] + 0.01, r"$\mathbf{h}_i$", ha="right", va="center", fontsize=7.5, fontweight="bold", color=C_VERMILION, zorder=15.0)
    ax.text(0.83, p_g[1] - 0.01, r"$\mathbf{g}_i$", ha="left", va="center", fontsize=7.5, fontweight="bold", color=C_TEAL, zorder=15.0)
    ax.text(p_p[0] + 0.03, p_p[1] + 0.02, r"$\mathbf{p}_i$", ha="left", va="center", fontsize=7.5, fontweight="bold", color=C_NAVY, zorder=15.0)

    # Sinusoidal time embedding phi(t) beside sphere
    ts_emb = np.linspace(0.0, 1.0, 120)
    x_emb = 1.01 + 0.51 * ts_emb
    y_emb1 = 4.00 + y_shift + 0.068 * np.sin(2.0 * math.pi * 1.5 * ts_emb)
    y_emb2 = 4.00 + y_shift + 0.048 * np.cos(2.0 * math.pi * 2.5 * ts_emb)
    ax.plot([1.00, 1.54], [4.00 + y_shift, 4.00 + y_shift], color="#CBD5E1", lw=0.50, zorder=3.5)
    ax.plot(x_emb, y_emb2, color="#94A3B8", lw=0.72, zorder=4.2)
    ax.plot(x_emb, y_emb1, color=C_SLATE, lw=1.00, zorder=4.5)
    ax.text(1.27, 4.11 + y_shift, r"$\boldsymbol{\phi}(t)$", ha="center", va="bottom", fontsize=7.5, color=C_SLATE)

    ax.text(0.92, 3.63 + y_shift, r"Full-graph $\mathbf{h}_i, \mathbf{g}_i, \mathbf{p}_i$", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEAL)

    # --- Zone 1B: Lower Path B (Coupling-weighted Top-24 star graph) ---
    cx_b, cy_b = 0.92, 3.11 + y_shift
    rays = local_phys["rays"]
    max_r = max(math.hypot(float(r[0][0]), float(r[0][1])) for r in rays)
    strong_frob = [r[1] for r in rays if r[2] <= 6]
    f_max = max(strong_frob)

    for d_cart, j_frob, shell_id in rays:
        rx = cx_b + (float(d_cart[0]) / max_r) * 0.36 + 0.02 * (float(d_cart[2]) / 7.0)
        ry = cy_b + (float(d_cart[1]) / max_r) * 0.30 + 0.02 * (float(d_cart[2]) / 7.0)
        if shell_id <= 6:
            w_norm = j_frob / f_max
            lw_edge = 0.80 + 1.15 * w_norm
            ax.plot([cx_b, rx], [cy_b, ry], color=C_NAVY, lw=lw_edge, alpha=0.88, zorder=4.2)
            ax.scatter([rx], [ry], s=9.5, facecolor="#DCE9F7", edgecolor=C_NAVY, lw=0.55, zorder=5.0)
        else:
            ax.plot([cx_b, rx], [cy_b, ry], color="#CBD5E1", lw=0.55, ls=":", zorder=3.2)
            ax.scatter([rx], [ry], s=6.5, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.45, zorder=3.5)

    ax.scatter([cx_b], [cy_b], s=22, facecolor=C_CRIMSON, edgecolor="white", lw=0.65, zorder=6.0)
    ax.text(0.92, 2.66 + y_shift, r"Sparse subgraph $\mathcal{N}_{k_{\max}}(i)$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_NAVY)
    ax.text(0.92, 2.40 + y_shift, r"$w_{ij} \propto \|\tilde{\mathbf{J}}^{\mathrm{dir}}_{ij}\|_F$", ha="center", va="center", fontsize=7.5, color=C_SLATE)

    # --- Zone 2: 4-Layer Dual-Stream Isometric Tensor Cuboids ---
    draw_curved_arrow(ax, (1.56, 3.98 + y_shift), (1.92, 3.82 + y_shift), color=C_TEAL, lw=1.15, rad=-0.08)
    draw_curved_arrow(ax, (1.54, 3.84 + y_shift), (1.92, 3.14 + y_shift), color=C_TEAL, lw=0.95, rad=0.10, ls="--")
    draw_curved_arrow(ax, (1.38, 3.11 + y_shift), (1.92, 3.04 + y_shift), color=C_NAVY, lw=1.15, rad=0.04)

    x_cols = [1.96, 2.47, 2.98, 3.49]
    w_c, dx_c, dy_c = 0.27, 0.095, 0.065
    scalar_fills = [
        ("#E6F4F1", "#F2FAF8", "#C8E6E0"),
        ("#B5DFD7", "#D7EFEA", "#8EC9BE"),
        ("#68B8A9", "#9BD3C8", "#459B8B"),
        ("#1F8A78", "#4CA898", "#007368"),
    ]
    vector_fills = [
        ("#DCE9F7", "#EEF5FC", "#B6D4EE"),
        ("#9BC4E5", "#C9E1F5", "#6EA5D4"),
        ("#5594C7", "#8FBBE0", "#3172AA"),
        ("#1D5E9A", "#4D8BC2", "#00468B"),
    ]

    for idx_l, x0 in enumerate(x_cols):
        zo = 5.0 + idx_l * 0.25
        # Upper Scalar Stream h_i^(l) in R^96
        sf, st, sr = scalar_fills[idx_l]
        draw_iso_cuboid(
            ax, x0, 3.60 + y_shift, w_c, 0.39, dx_c, dy_c,
            fc_front=sf, fc_top=st, fc_right=sr, ec=C_TEAL, lw=0.58, zorder=zo,
        )
        bar_col = "#FFFFFF" if idx_l >= 2 else C_TEAL
        for frac_y in (0.30, 0.52, 0.74):
            yb = 3.60 + y_shift + frac_y * 0.39
            ax.plot([x0 + 0.055, x0 + w_c - 0.055], [yb, yb], color=bar_col, lw=0.60, alpha=0.80, zorder=zo + 0.15)

        # Lower Vector Stream V_i^(l) in R^(24x3)
        vf, vt, vr = vector_fills[idx_l]
        draw_iso_cuboid(
            ax, x0, 2.83 + y_shift, w_c, 0.43, dx_c, dy_c,
            fc_front=vf, fc_top=vt, fc_right=vr, ec=C_NAVY, lw=0.58, zorder=zo,
        )
        cx_f, cy_f = x0 + 0.50 * w_c, 2.83 + y_shift + 0.48 * 0.43
        triad_col = "#FFFFFF" if idx_l >= 2 else C_NAVY
        for vx_t, vy_t in ((0.062, 0.022), (-0.050, 0.036), (0.0, -0.064)):
            ax.plot([cx_f, cx_f + vx_t], [cy_f, cy_f + vy_t], color=triad_col, lw=0.68, alpha=0.88, zorder=zo + 0.15)

        # Bidirectional scalar-gate / vector-norm vertical coupling
        xm = x0 + 0.52 * w_c
        draw_curved_arrow(ax, (xm - 0.035, 3.58 + y_shift), (xm - 0.035, 3.35 + y_shift), color=C_TEAL, lw=0.72, rad=0.0, head_len=2.5, head_wid=1.5, zorder=zo + 0.2)
        draw_curved_arrow(ax, (xm + 0.035, 3.35 + y_shift), (xm + 0.035, 3.58 + y_shift), color=C_NAVY, lw=0.72, rad=0.0, head_len=2.5, head_wid=1.5, zorder=zo + 0.2)

        if idx_l < 3:
            xn = x_cols[idx_l + 1]
            draw_curved_arrow(ax, (x0 + w_c + 0.07, 3.81 + y_shift), (xn - 0.01, 3.81 + y_shift), color=C_TEAL, lw=0.80, rad=0.0, head_len=2.6, head_wid=1.6, zorder=zo + 0.18)
            draw_curved_arrow(ax, (x0 + w_c + 0.07, 3.06 + y_shift), (xn - 0.01, 3.06 + y_shift), color=C_NAVY, lw=0.80, rad=0.0, head_len=2.6, head_wid=1.6, zorder=zo + 0.18)

    ax.text(2.94, 4.10 + y_shift, r"Scalar $\mathbf{h}_{s,i}^{(\ell)}\in\mathbb{R}^{H_s}$", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEAL)
    ax.text(2.94, 2.66 + y_shift, r"Vector $\mathbf{V}_i^{(\ell)}\in\mathbb{R}^{H_v\times 3}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_NAVY)
    ax.text(2.94, 2.40 + y_shift, r"$\mathbf{A}_{v,i}^{(\ell)}$ over $\mathcal{N}_{k_{\max}}(i)$", ha="center", va="center", fontsize=7.5, color=C_SLATE)

    # Exact Physics Bypass Arc cleanly above scalar stream into Physics-Residual Head
    draw_curved_arrow(
        ax, (1.48, 4.33 + y_shift), (4.76, 3.90 + y_shift),
        color=C_VERMILION, lw=1.05, rad=-0.14, ls="--", head_len=3.6, head_wid=2.2, zorder=7.5,
    )
    ax.text(3.04, 4.44 + y_shift, r"exact $\mathbf{g}_i, \mathbf{p}_i$", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_VERMILION)

    # --- Zone 3: Physics-Residual Velocity Head ---
    draw_curved_arrow(ax, (3.88, 3.82 + y_shift), (4.30, 3.58 + y_shift), color=C_TEAL, lw=1.10, rad=-0.06)
    draw_curved_arrow(ax, (3.88, 3.06 + y_shift), (4.26, 3.24 + y_shift), color=C_NAVY, lw=1.10, rad=0.06)
    ax.text(4.10, 3.80 + y_shift, r"$\alpha_i, \beta_i$", ha="center", va="bottom", fontsize=7.5, color=C_TEAL, zorder=15.0)

    head_poly = [(4.20, 3.06 + y_shift), (5.22, 3.06 + y_shift), (5.40, 3.86 + y_shift), (4.38, 3.86 + y_shift)]
    ax.add_patch(Polygon(head_poly, closed=True, facecolor="#F4F6FA", edgecolor=C_SLATE, lw=0.75, zorder=2.5))

    p0_v = (4.60, 3.20 + y_shift)
    p_vgnn = (4.80, 3.56 + y_shift)
    p_ag = (4.98, 3.23 + y_shift)
    p_bp = (4.49, 3.50 + y_shift)
    p_vtot = (5.12, 3.59 + y_shift)

    ax.plot([p_vgnn[0], p_vtot[0]], [p_vgnn[1], p_vtot[1]], color="#94A3B8", ls=":", lw=0.55, zorder=4.6)
    ax.plot([p_ag[0], p_vtot[0]], [p_ag[1], p_vtot[1]], color="#94A3B8", ls=":", lw=0.55, zorder=4.6)

    draw_curved_arrow(ax, p0_v, p_vgnn, color=C_NAVY, lw=1.20, rad=0.0, head_len=3.2, head_wid=1.9, zorder=5.5)
    draw_curved_arrow(ax, p0_v, p_ag, color=C_TEAL, lw=1.20, rad=0.0, head_len=3.2, head_wid=1.9, zorder=5.5)
    draw_curved_arrow(ax, p0_v, p_bp, color=C_VERMILION, lw=1.12, rad=0.0, head_len=3.1, head_wid=1.8, zorder=5.5)
    draw_curved_arrow(ax, p0_v, p_vtot, color=C_CHARCOAL, lw=1.75, rad=0.0, head_len=3.8, head_wid=2.3, zorder=6.5)
    ax.scatter([p0_v[0]], [p0_v[1]], s=14, facecolor=C_CHARCOAL, edgecolor="white", lw=0.5, zorder=7.0)

    ax.text(4.78, 3.60 + y_shift, r"$\mathbf{v}_{\mathrm{res},i}$", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_NAVY, zorder=15.0)
    ax.text(5.01, 3.22 + y_shift, r"$\alpha_i\mathbf{g}_i$", ha="left", va="center", fontsize=7.5, fontweight="bold", color=C_TEAL, zorder=15.0)
    ax.text(4.50, 3.54 + y_shift, r"$\beta_i\mathbf{p}_i$", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_VERMILION, zorder=15.0)
    ax.text(5.13, 3.61 + y_shift, r"$\mathbf{v}_{\theta,i}$", ha="left", va="bottom", fontsize=7.6, fontweight="bold", color=C_CHARCOAL, zorder=15.0)
    ax.text(4.78, 2.94 + y_shift, r"$T_{\mathbf{S}_i}S^2$ tangent sum", ha="center", va="top", fontsize=7.5, color=C_SLATE, zorder=15.0)

    ax.text(4.78, 2.66 + y_shift, r"$\tilde{\mathbf{v}}_{\theta,i} = P_{\mathbf{S}_i}(\mathbf{v}_{\mathrm{res},i} + \alpha_i\mathbf{g}_i + \beta_i\mathbf{p}_i)$", ha="center", va="center", fontsize=7.4, color=C_CHARCOAL)
    ax.text(4.78, 2.40 + y_shift, r"Smooth cap $\|\mathbf{v}_{\theta,i}\|_2 \leq v_{\max}$", ha="center", va="center", fontsize=7.5, color=C_SLATE)

    # --- Zone 4: Studio Phong (S^2)^N Annealed SDE Integrator ---
    draw_curved_arrow(ax, (5.34, 3.48 + y_shift), (5.76, 3.52 + y_shift), color=C_CHARCOAL, lw=1.25, rad=-0.05)

    cx_s, cy_s, r_s = 6.26, 3.54 + y_shift, 0.41
    render_phong_sphere(ax, cx_s, cy_s, r_s, res=240, zorder=3.0)
    for tilt in (-0.48, 0.0, 0.48):
        ex = cx_s + r_s * np.cos(ang) * math.sqrt(max(1.0 - tilt**2, 0.01))
        ey = cy_s + r_s * tilt + 0.14 * r_s * np.sin(ang)
        ax.plot(ex[mask_eq], ey[mask_eq], color=C_TEAL, lw=0.48, alpha=0.18, zorder=4.0)
    for lon in (-0.48, 0.0, 0.48):
        th = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 90)
        ax.plot(cx_s + r_s * lon * np.cos(th), cy_s + r_s * np.sin(th), color=C_TEAL, lw=0.48, alpha=0.18, zorder=4.0)
    ax.plot(cx_s + r_s * np.cos(ang), cy_s + r_s * np.sin(ang), color=C_TEAL, lw=0.88, alpha=0.82, zorder=4.5)

    # Real 5-snapshot pure SDE trajectory (t = 0.00 -> 1.00) from viz_arrays.npz["evo_frames"]
    iy_c, ix_c = np.unravel_index(int(np.argmin(evo_frames[-1, :, :, 2])), evo_frames.shape[1:3])
    core_sde = evo_frames[:5, iy_c, ix_c, :].astype(float)
    core_sde /= np.linalg.norm(core_sde, axis=1, keepdims=True)

    v_cam = core_sde.mean(axis=0)
    e_z = v_cam / np.linalg.norm(v_cam)
    d_lr = core_sde[-1] - core_sde[0]
    d_lr = d_lr - float(np.dot(d_lr, e_z)) * e_z
    e_x = d_lr / np.linalg.norm(d_lr)
    e_y = np.cross(e_z, e_x)
    if float(np.dot(core_sde[2] - 0.5 * (core_sde[0] + core_sde[-1]), e_y)) < 0.0:
        e_y = -e_y

    segs_3d = [slerp_pair(core_sde[k], core_sde[k + 1], n=20)[:-1] for k in range(4)]
    segs_3d.append(core_sde[-1:])
    traj_3d = np.vstack(segs_3d)

    rx_u = traj_3d @ e_x
    ry_u = traj_3d @ e_y
    roll_ang = math.radians(-28.0)
    rx = rx_u * math.cos(roll_ang) - ry_u * math.sin(roll_ang)
    ry = rx_u * math.sin(roll_ang) + ry_u * math.cos(roll_ang)
    rx_mid = 0.5 * (float(rx.min()) + float(rx.max()))
    ry_mid = 0.5 * (float(ry.min()) + float(ry.max()))
    rx_span = max(0.5 * (float(rx.max()) - float(rx.min())), 1e-6)
    ry_span = max(0.5 * (float(ry.max()) - float(ry.min())), 1e-6)
    gx = cx_s + 0.52 * r_s * ((rx - rx_mid) / rx_span)
    gy = cy_s + 0.32 * r_s * ((ry - ry_mid) / ry_span) + 0.02 * r_s

    # Pure deterministic geodesic ODE trajectory (default sigma = 0, gamma = 0)

    draw_gradient_curve(ax, gx[:-7], gy[:-7], [C_CRIMSON, C_VERMILION, C_NAVY, C_TEAL], lw=2.0, zorder=7.0)
    draw_curved_arrow(
        ax, (float(gx[-11]), float(gy[-11])), (float(gx[-1]), float(gy[-1])),
        color=C_TEAL, lw=1.35, rad=0.0, head_len=3.6, head_wid=2.2, shrink_b=4.5, zorder=8.0,
    )
    ax.scatter([gx[0]], [gy[0]], s=20, facecolor=C_CRIMSON, edgecolor="white", lw=0.65, zorder=9.0)
    ax.scatter([gx[-1]], [gy[-1]], s=46, marker="*", facecolor=C_TEAL, edgecolor="white", lw=0.50, zorder=9.5)

    ax.text(float(gx[0]) - 0.01, float(gy[0]) - 0.055, r"$\mathbf{S}_0$", ha="center", va="top", fontsize=7.6, fontweight="bold", color=C_CRIMSON, zorder=15.0)
    # Clean pure-ODE sphere (optional stochastic term ablated in SI Sec. S3)
    ax.text(float(gx[-1]) - 0.02, float(gy[-1]) - 0.060, r"$\widehat{\mathbf{S}}_1$", ha="center", va="top", fontsize=7.6, fontweight="bold", color=C_TEAL, zorder=15.0)

    ax.text(6.26, 2.66 + y_shift, r"$\mathbf{S}_i^{(k+1)}$ midpoint ODE [Eq. (9)]", ha="center", va="center", fontsize=7.4, color=C_CHARCOAL)
    ax.text(6.26, 2.40 + y_shift, r"Geodesic ODE, $\|\mathbf{S}_i\|_2=1$", ha="center", va="center", fontsize=7.5, color=C_SLATE)



def resolve_dirs() -> tuple[Path, Path]:
    """Return (data_dir, out_dir) relative to the Flow4Spin repository."""
    import argparse
    parser = argparse.ArgumentParser(description="Generate Flow4Spin publication figure from verified data.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for rendered PDF/PNG files.")
    args = parser.parse_args()
    code_root = Path(__file__).resolve().parents[2]
    data_dir = code_root / "data/figure_data"
    out_dir = args.out_dir if args.out_dir is not None else (code_root / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def draw_panel_b(
    fig: plt.Figure,
    ax_master: plt.Axes,
    train_log: dict,
) -> None:
    """Render Panel b: Full-width aligned two-stage training trajectory (dynamic epochs & GPU count)."""
    del ax_master
    world_sz = int(train_log.get("world_size", 1))
    elapsed_s = round(float(train_log.get("elapsed_s", 0.0)))

    # Left spine at 0.56 (aligned with Zone 1 left edge cx_m=0.56) and right edge at 6.67 (aligned with Zone 4 cx_s+r_s=6.67)
    ax_b = fig.add_axes([0.56 / FIG_W, 0.46 / FIG_H, 6.11 / FIG_W, 1.44 / FIG_H])
    ax_b.set_facecolor("white")

    stage_a_eps = [int(r["ep"]) for r in train_log["history"] if str(r["stage"]).startswith("A")]
    stage_a_max = max(stage_a_eps) if stage_a_eps else 80
    xs, y_ode, y_sde, y_norm = [], [], [], []
    for row in train_log["history"]:
        ep = int(row["ep"])
        x = float(ep if str(row["stage"]).startswith("A") else stage_a_max + ep)
        xs.append(x)
        y_ode.append(float(row["val_excess_ode_mev"]))
        y_sde.append(float(row["val_excess_sde_mev"]))
        y_norm.append(float(row.get("val_excess_norm_ode", row["val_excess_ode_mev"])))

    x_arr = np.array(xs)
    ode_arr = np.array(y_ode)
    sde_arr = np.array(y_sde)
    norm_arr = np.array(y_norm)
    total_ep = int(round(float(x_arr[-1])))

    idx_split = int(np.where(x_arr <= float(stage_a_max))[0][-1])
    best_idx = int(np.argmin(norm_arr))
    e_ode_stage_a = float(ode_arr[idx_split])
    e_sde_stage_a = float(sde_arr[idx_split])
    e_ode_best = float(np.min(ode_arr))
    e_sde_best = float(np.min(sde_arr))
    # Strictly same-sampler reduction percentages (NO cross-sampler SDE/ODE mixing!)
    drop_pct_ode = (1.0 - e_ode_best / max(e_ode_stage_a, 1e-12)) * 100.0
    drop_pct_sde = (1.0 - e_sde_best / max(e_sde_stage_a, 1e-12)) * 100.0

    y_lo = 0.025
    ax_b.plot([float(stage_a_max), float(stage_a_max)], [y_lo * 1.08, 7.5], color=C_SLATE, ls="--", lw=0.80, zorder=2.0)
    ax_b.text(
        0.5 * float(stage_a_max), 4.8,
        f"Conditional flow-matching pretraining (epochs 1–{stage_a_max}, {world_sz}x GPU)",
        ha="center", va="center", fontsize=7.5, color=C_SLATE,
    )
    ax_b.text(
        0.5 * (float(stage_a_max) + float(total_ep)), 4.8,
        "Energy rollout",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_TEAL,
    )

    ax_b.semilogy(
        x_arr, sde_arr, "--s", color=C_VERMILION, lw=1.40, ms=3.0,
        label=rf"Annealed SDE (final ${sde_arr[-1]:.3f}$, best ${e_sde_best:.3f}\;\mathrm{{meV/site}}$)", zorder=4.0,
    )
    ax_b.semilogy(
        x_arr[: idx_split + 1], ode_arr[: idx_split + 1], "-o",
        color=C_NAVY, lw=1.90, ms=3.2, zorder=5.0,
    )
    ax_b.semilogy(
        x_arr[idx_split:], ode_arr[idx_split:], "-o",
        color=C_TEAL, lw=2.00, ms=3.2, zorder=5.2,
    )
    ax_b.scatter([x_arr[best_idx]], [ode_arr[best_idx]], s=56, marker="*", facecolor=C_TEAL, edgecolor="white", lw=0.50, zorder=6.0)

    h_existing, _ = ax_b.get_legend_handles_labels()
    h_ode = Line2D(
        [0], [0], color=C_TEAL, marker="*", markersize=6.2, lw=1.95,
        markerfacecolor=C_TEAL, markeredgecolor="white", markeredgewidth=0.4,
        label=rf"Deterministic ODE (best ep {int(round(float(x_arr[best_idx])))}: ${ode_arr[best_idx]:.3f}\;\mathrm{{meV/site}}$)",
    )
    ax_b.legend(
        handles=[h_ode] + h_existing,
        loc="upper right",
        bbox_to_anchor=(0.74, 0.80),
        frameon=False,
        fontsize=7.4,
        handlelength=1.55,
        handletextpad=0.38,
        labelspacing=0.22,
        borderpad=0.08,
    )

    ax_b.text(
        3.5, y_lo * 1.18,
        rf"Energy-rollout fine-tuning: $-{drop_pct_ode:.1f}\%$ ODE / $-{drop_pct_sde:.1f}\%$ SDE excess",
        ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=C_TEAL,
    )

    ax_b.set_xlim(-1.5, float(total_ep) + 2.5)
    ax_b.set_ylim(y_lo, 7.5)
    xticks_b = sorted({1, 40, 80, stage_a_max, total_ep})
    ax_b.set_xticks(xticks_b)
    ax_b.set_xticklabels([rf"${tk}$" for tk in xticks_b], fontsize=7.5)
    ax_b.set_yticks([0.03, 0.1, 0.3, 1.0, 3.0])
    ax_b.set_yticklabels(["0.03", "0.1", "0.3", "1.0", "3.0"], fontsize=7.5)
    ax_b.minorticks_off()
    ax_b.set_xlabel("Training epoch", fontsize=8.0, labelpad=2.0)
    ax_b.set_ylabel("Validation excess energy\n(meV/site)", fontsize=8.0, labelpad=2.0)

    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)


def main() -> None:
    data_dir, out_dir = resolve_dirs()
    code_root = Path(__file__).resolve().parents[2]
    store = VerifiedDataStore(repo_root=code_root)

    # Immutable DFT reference input for Panel (a) schematic bond-star inset (verified SHA-256)
    jij_path = code_root / "data/inputs/MnPS3_detailed_Jij.json"
    jij_doc = json.loads(jij_path.read_text(encoding="utf-8"))
    ov_tex = store.read_npz("data/figure_data/overview_textures.npz")
    canted_spins = np.asarray(ov_tex["canted_12x12"], dtype=float)

    viz_arr = store.read_npz("data/figure_data/viz_arrays.npz")
    evo_frames = np.asarray(viz_arr["evo_frames"], dtype=float)

    train_log = store.read_json("data/figure_data/flow4spin_train_log.json")

    local_phys = extract_local_physics_and_star(jij_doc, canted_spins)

    mpl.rcParams.update(STYLE_RCPARAMS)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W)
    ax.set_ylim(0.0, FIG_H)
    ax.set_aspect("equal")
    ax.axis("off")

    def add_panel_tag(x: float, y: float, tag: str) -> None:
        ax.text(
            x, y, tag,
            ha="left", va="top",
            fontsize=11.0, fontweight="bold", fontfamily="sans-serif",
            color="#111827", zorder=30.0,
        )

    add_panel_tag(0.14, 4.54, "a")
    draw_panel_a(ax, local_phys, evo_frames, train_log)

    add_panel_tag(0.14, 2.02, "b")
    draw_panel_b(fig, ax, train_log)

    out_pdf = out_dir / "fig02_flow4spin_architecture.pdf"
    out_png = out_dir / "fig02_flow4spin_architecture.png"

    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
