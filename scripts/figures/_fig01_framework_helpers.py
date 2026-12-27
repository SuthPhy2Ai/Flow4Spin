"""Pure drawing helper primitives for Main Figure 1 (`fig01_primal_dual_framework`).

Import-only helper module used by `generate_fig01_primal_dual_framework.py`, which installs
`install_readonly_guard(__file__)` and loads all data exclusively via `VerifiedDataStore`.
"""

from __future__ import annotations

import math

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Double-Column Publication Canvas (179.07 x 124.46 mm) & Semantic Palette
# ---------------------------------------------------------------------------
FIG_W, FIG_H = 7.05, 4.90

C_NAVY = "#00468B"       # Primal Flow4Spin operator, SDE flow, S_z < 0 cores
C_TEAL = "#007368"       # Dual Bloch SDP, 3B x 3B PSD block, Bareiss L_exact, RBB polish
C_VERMILION = "#D55E00"  # Classical SA-MC / single-q spiral baseline & h_i / J_ani accent
C_CRIMSON = "#A61C1C"    # Random prior S_0, trapped RBB baseline, S_z > 0 background
C_CHARCOAL = "#1F2933"   # Neutral primary ink
C_SLATE = "#64748B"      # Secondary ink & subtle wireframe annotations

STYLE_RCPARAMS = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 8.2,
    "axes.labelsize": 8.1,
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
def make_iso_projector(
    origin: tuple[float, float],
    scale_x: float,
    scale_y: float,
    scale_z: float,
    azim_deg: float = 34.0,
    elev_deg: float = 26.0,
):
    """Map 3D coordinates (u, v, w) -> physical inches (X, Y) + camera depth."""
    az, el = math.radians(azim_deg), math.radians(elev_deg)
    ux, uy = math.cos(az) * scale_x, -math.sin(az) * math.sin(el) * scale_x
    vx, vy = -math.sin(az) * scale_y, -math.cos(az) * math.sin(el) * scale_y
    wx, wy = 0.0, math.cos(el) * scale_z
    du, dv, dw = math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)
    ox, oy = origin

    def proj(u: float, v: float, w: float) -> tuple[float, float, float]:
        x = ox + u * ux + v * vx + w * wx
        y = oy + u * uy + v * vy + w * wy
        depth = u * du + v * dv + w * dw
        return float(x), float(y), float(depth)

    return proj


def draw_tilted_real_slice(
    ax: plt.Axes,
    field2d: np.ndarray,
    origin: tuple[float, float],
    vec_u: tuple[float, float],
    vec_v: tuple[float, float],
    *,
    cmap,
    vmin: float,
    vmax: float,
    ec: str = C_NAVY,
    lw: float = 0.85,
    alpha: float = 0.96,
    zorder: float = 6.0,
) -> None:
    """Warp a real 2D spin texture onto an isometric parallelogram with vector border."""
    nu, nv = field2d.shape
    U, V = np.meshgrid(
        np.linspace(0.0, 1.0, nu + 1),
        np.linspace(0.0, 1.0, nv + 1),
        indexing="ij",
    )
    X = origin[0] + U * vec_u[0] + V * vec_v[0]
    Y = origin[1] + U * vec_u[1] + V * vec_v[1]
    ax.pcolormesh(
        X, Y, field2d,
        cmap=cmap, vmin=vmin, vmax=vmax,
        shading="flat", alpha=alpha, rasterized=True, zorder=zorder,
    )
    corners = [
        origin,
        (origin[0] + vec_u[0], origin[1] + vec_u[1]),
        (origin[0] + vec_u[0] + vec_v[0], origin[1] + vec_u[1] + vec_v[1]),
        (origin[0] + vec_v[0], origin[1] + vec_v[1]),
    ]
    ax.add_patch(
        Polygon(
            corners, closed=True, facecolor="none",
            edgecolor=ec, lw=lw, joinstyle="round", zorder=zorder + 0.2,
        )
    )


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
    lw: float = 1.25,
    rad: float = -0.10,
    ls: str = "-",
    head_len: float = 4.2,
    head_wid: float = 2.5,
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


def slerp_chain(u0: np.ndarray, u1: np.ndarray, u2: np.ndarray, n_seg: int = 50) -> np.ndarray:
    """Exact spherical linear interpolation u0 -> u1 -> u2 on S^2."""
    def _slerp(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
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

    p_a = _slerp(u0, u1, n_seg)
    p_b = _slerp(u1, u2, n_seg)
    return np.vstack([p_a[:-1], p_b])


def compute_berg_luscher_q(spins_grid: np.ndarray) -> float:
    """Compute exact topological skyrmion charge Q on a periodic 2D spin lattice."""
    def _solid(s1: np.ndarray, s2: np.ndarray, s3: np.ndarray) -> np.ndarray:
        num = np.einsum("...i,...i->...", s1, np.cross(s2, s3))
        den = (
            1.0
            + np.einsum("...i,...i->...", s1, s2)
            + np.einsum("...i,...i->...", s2, s3)
            + np.einsum("...i,...i->...", s3, s1)
        )
        return 2.0 * np.arctan2(num, den)

    s00 = spins_grid
    s10 = np.roll(spins_grid, -1, axis=0)
    s01 = np.roll(spins_grid, -1, axis=1)
    s11 = np.roll(np.roll(spins_grid, -1, axis=0), -1, axis=1)
    q_tot = (_solid(s00, s10, s11).sum() + _solid(s00, s11, s01).sum()) / (4.0 * math.pi)
    return float(q_tot)


def assemble_mnps3_psd_block(jij_doc: dict) -> np.ndarray:
    """Assemble schematic 12x12 (3B x 3B, B=4) PSD Bloch matrix |K(q_*) + lambda I_12| for Panel a visual overview."""
    cell = np.array(jij_doc["unit_cell_cart"], dtype=float)
    basis = np.array([a["coords"] for a in jij_doc["atoms_frac"]], dtype=float)
    q_star = np.array([0.5 * math.pi, math.pi, 0.0], dtype=float)
    K_mat = np.zeros((12, 12), dtype=complex)

    # Schematic tensor decomposition overlay on the MnPS3 honeycomb lattice for overview diagram Panel a:
    # combines real isotropic DFT J_ij magnitudes with illustrative DMI + symmetric anisotropy terms.
    for bond in jij_doc["jij_parameters"]:
        fi = np.array(bond["i"]["frac_coords"], dtype=float)
        fj = np.array(bond["j"]["frac_coords"], dtype=float)
        bi = int(np.argmin(np.linalg.norm((fi - basis) - np.round(fi - basis), axis=1)))
        bj = int(np.argmin(np.linalg.norm((fj - basis) - np.round(fj - basis), axis=1)))
        d_cart = (fj - fi) @ cell
        r_hat = d_cart / (np.linalg.norm(d_cart) + 1e-12)
        j_mev = float(bond["jij"]) * 1000.0
        e_z = np.array([0.0, 0.0, 1.0])
        d_vec = 0.22 * abs(j_mev) * np.cross(e_z, r_hat)
        D_skew = np.array([
            [0.0, -d_vec[2], d_vec[1]],
            [d_vec[2], 0.0, -d_vec[0]],
            [-d_vec[1], d_vec[0], 0.0],
        ])
        J_ani = 0.28 * abs(j_mev) * (np.outer(r_hat, r_hat) - np.eye(3) / 3.0)
        J_tensor = -j_mev * np.eye(3) + D_skew + J_ani
        r_shift = np.round((fj - basis[bj]) - (fi - basis[bi]))
        phase = np.exp(1j * float(np.dot(q_star, r_shift)))
        K_mat[3 * bi : 3 * bi + 3, 3 * bj : 3 * bj + 3] += 0.5 * J_tensor * phase
        K_mat[3 * bj : 3 * bj + 3, 3 * bi : 3 * bi + 3] += 0.5 * J_tensor.T * np.conj(phase)

    lam_min = float(np.linalg.eigvalsh(K_mat).min())
    M_psd = np.abs(K_mat + (abs(lam_min) + 0.5) * np.eye(12))
    return M_psd


# ---------------------------------------------------------------------------
# Panel Builders
# ---------------------------------------------------------------------------
def draw_col0_input_crystal(
    ax: plt.Axes,
    jij_doc: dict,
    canted_spins: np.ndarray,
    cmap_sky: mcolors.Colormap,
) -> None:
    """Render Panel a Col 0: Orthographic 3D MnPS3 honeycomb lattice + centered canted Neel whirl."""
    proj = make_iso_projector((0.78, 3.66), 0.64, 0.64, 0.46, azim_deg=34.0, elev_deg=26.0)

    def box_pt(u: float, v: float, w: float) -> tuple[float, float]:
        x, y, _ = proj(u - 0.5, v - 0.5, w - 0.5)
        return x, y

    c000, c100, c110, c010 = box_pt(0, 0, 0), box_pt(1, 0, 0), box_pt(1, 1, 0), box_pt(0, 1, 0)
    c001, c101, c111, c011 = box_pt(0, 0, 1), box_pt(1, 0, 1), box_pt(1, 1, 1), box_pt(0, 1, 1)

    # Whisper-tinted back prism walls
    ax.add_patch(Polygon([c000, c010, c011, c001], closed=True, facecolor="#F8FAFC", edgecolor="none", zorder=1.0))
    ax.add_patch(Polygon([c000, c100, c101, c001], closed=True, facecolor="#F3F7FB", edgecolor="none", zorder=1.0))
    ax.add_patch(Polygon([c000, c100, c110, c010], closed=True, facecolor="#EEF3F8", edgecolor="none", zorder=1.1))

    for a, b in ((c000, c100), (c000, c010), (c000, c001)):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#CBD5E1", lw=0.60, ls="--", zorder=1.5)

    # Tile real Mn fractional coordinates across a 2x2 supercell inside [-0.41, 0.41]^2
    basis = [a["coords"] for a in jij_doc["atoms_frac"]]
    sites_uv: list[tuple[float, float]] = []
    sites_raw: list[np.ndarray] = []
    for iu in (0, 1):
        for iv in (0, 1):
            for fc in basis:
                ru, rv = (fc[0] + iu) / 2.0, (fc[1] + iv) / 2.0
                sites_raw.append(np.array([fc[0] + iu, fc[1] + iv, 0.0], dtype=float))
                sites_uv.append(((ru - 0.5) * 0.82, (rv - 0.5) * 0.82))

    # Match real exchange shells from jij_parameters (shell 1-2 nearest, shell 3-4 anisotropic NNN)
    d_shell12 = sorted({round(float(b["distance"]), 2) for b in jij_doc["jij_parameters"] if b["shell"] in (1, 2)})
    d_shell34 = sorted({round(float(b["distance"]), 2) for b in jij_doc["jij_parameters"] if b["shell"] in (3, 4)})
    cell = np.array(jij_doc["unit_cell_cart"], dtype=float)
    r_nn_max = max(d_shell12) + 0.25
    r_nnn_max = max(d_shell34) + 0.25

    w_plane = -0.04
    for i in range(len(sites_raw)):
        for j in range(i + 1, len(sites_raw)):
            dist = float(np.linalg.norm((sites_raw[j] - sites_raw[i]) @ cell))
            p_i = proj(sites_uv[i][0], sites_uv[i][1], w_plane)
            p_j = proj(sites_uv[j][0], sites_uv[j][1], w_plane)
            if dist <= r_nn_max:
                ax.plot([p_i[0], p_j[0]], [p_i[1], p_j[1]], color=C_SLATE, lw=0.90, alpha=0.85, zorder=3.2)
            elif dist <= r_nnn_max:
                ax.plot([p_i[0], p_j[0]], [p_i[1], p_j[1]], color=C_VERMILION, lw=0.62, ls="--", alpha=0.58, zorder=2.8)

    # Center skyrmion core of Chiral2D_neel_12x12_D0.6_B0.18 at (5, 5) and stride 4x4 [::3, ::3]
    cs_grid = canted_spins.reshape(12, 12, 3)
    core_iy, core_ix = np.unravel_index(int(np.argmin(cs_grid[:, :, 2])), (12, 12))
    cs_centered = np.roll(np.roll(cs_grid, 5 - int(core_iy), axis=0), 5 - int(core_ix), axis=1)
    whirl_4x4 = cs_centered[::3, ::3]

    # Spatially rank the 16 honeycomb sites into 4 rows x 4 cols so core sits at crystal center
    v_order = np.argsort([uv[1] for uv in sites_uv])
    spin_for_site: dict[int, np.ndarray] = {}
    for row_idx in range(4):
        row_sites = list(v_order[4 * row_idx : 4 * (row_idx + 1)])
        row_sites.sort(key=lambda idx_s: sites_uv[idx_s][0])
        for col_idx, idx_s in enumerate(row_sites):
            spin_for_site[int(idx_s)] = whirl_4x4[row_idx, col_idx]

    norm_sz = plt.Normalize(-1.0, 1.0)
    records = []
    for idx_s, (u, v) in enumerate(sites_uv):
        x, y, depth = proj(u, v, w_plane)
        sp = spin_for_site[idx_s]
        xt, yt, _ = proj(u + 0.15 * float(sp[0]), v + 0.15 * float(sp[1]), w_plane + 0.23 * float(sp[2]))
        records.append((depth, x, y, xt, yt, float(sp[2])))
    records.sort(key=lambda item: item[0])

    for rank, (_, x, y, xt, yt, _sz) in enumerate(records):
        zo = 4.0 + rank * 0.03
        ax.scatter([x], [y], s=19, facecolor="#E2E8F0", edgecolor=C_CHARCOAL, lw=0.55, zorder=zo)
        ax.add_patch(
            FancyArrowPatch(
                (x, y), (xt, yt),
                arrowstyle="-|>,head_length=2.9,head_width=1.80",
                color="#9B1C1C", linewidth=1.08, shrinkA=0.0, shrinkB=0.0, zorder=zo + 0.01,
            )
        )

    # Front wireframe edges
    front_edges = (
        (c100, c110), (c010, c110), (c100, c101), (c010, c011),
        (c110, c111), (c001, c101), (c001, c011), (c101, c111), (c011, c111),
    )
    for a, b in front_edges:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#94A3B8", lw=0.62, zorder=6.5)

    ax.text(0.78, 4.62, r"Spin crystal $\mathcal{G}$", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_CHARCOAL)
    ax.text(
        0.82, 3.04,
        r"$\mathbf{J}_{ij} = J^{\mathrm{iso}}_{ij}\mathbf{I}_3 + [\mathbf{D}_{ij}]_\times + \mathbf{J}^{\mathrm{ani}}_{ij}$",
        ha="center", va="top", fontsize=7.6, color=C_CHARCOAL,
    )
    ax.text(0.82, 2.80, r"2D/3D supercell, $\mathbf{K}_i, \mathbf{B}_i$", ha="center", va="top", fontsize=7.5, color=C_SLATE)


def draw_left_leg(
    ax: plt.Axes,
    train_meta: dict,
    canted_spins: np.ndarray,
    pure_spins: np.ndarray,
    sky_spins: np.ndarray,
) -> None:
    """Render Upper Primal Neural Left Leg (L1 equivariant tensor cuboids + L2 Phong S^2 flow)."""
    topk = int(train_meta["topk_edges"])

    # L1: 4 lit isometric 3D equivariant tensor cuboids (trimmed height so top <= 4.285 in)
    cuboid_specs = [
        (1.92, 3.81, 0.19, 0.41, 0.085, 0.065, "#DCE9F7", "#EEF5FC", "#B6D4EE"),
        (2.21, 3.83, 0.19, 0.37, 0.085, 0.065, "#9BC4E5", "#C9E1F5", "#6EA5D4"),
        (2.50, 3.85, 0.19, 0.33, 0.085, 0.065, "#5594C7", "#8FBBE0", "#3172AA"),
        (2.79, 3.81, 0.19, 0.41, 0.085, 0.065, "#1D5E9A", "#4D8BC2", "#00468B"),
    ]
    for idx_c, (x0, y0, w, h, dx, dy, ff, ft, fr) in enumerate(cuboid_specs):
        zo = 5.0 + idx_c * 0.2
        draw_iso_cuboid(
            ax, x0, y0, w, h, dx, dy,
            fc_front=ff, fc_top=ft, fc_right=fr,
            ec=C_NAVY, lw=0.58, alpha=0.96, zorder=zo,
        )
        cx_f, cy_f = x0 + 0.50 * w, y0 + 0.48 * h
        triad_col = "#FFFFFF" if idx_c >= 2 else C_NAVY
        for vx_t, vy_t in ((0.052, 0.018), (-0.042, 0.030), (0.0, -0.055)):
            ax.plot([cx_f, cx_f + vx_t], [cy_f, cy_f + vy_t], color=triad_col, lw=0.65, alpha=0.85, zorder=zo + 0.15)

    # Exact full-graph effective field h_i bypass arc cleanly above cuboids + inline symbol
    draw_curved_arrow(
        ax, (1.96, 4.33), (2.96, 4.33),
        color=C_VERMILION, lw=1.0, rad=-0.11, ls="--", head_len=3.6, head_wid=2.2, zorder=7.0,
    )
    ax.text(2.46, 4.445, r"$\mathbf{h}_i$", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_VERMILION)
    ax.text(2.50, 4.62, r"Flow4Spin ($\mathrm{SO}(3)$ net)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_NAVY)
    ax.text(2.50, 3.72, r"Exact $\mathbf{h}_i$ + sparse $\mathcal{N}_{k_{\max}}$", ha="center", va="top", fontsize=7.5, color=C_SLATE)

    # Connector L1 -> L2
    draw_curved_arrow(ax, (3.12, 4.13), (3.72, 4.13), color=C_NAVY, lw=1.25, rad=-0.06)

    # L2: Studio Phong-shaded (S^2)^N sphere + centered wide geodesic S_0 -> S_1 -> S^*
    cx_s, cy_s, r_s = 4.34, 4.14, 0.365
    render_phong_sphere(ax, cx_s, cy_s, r_s, res=240, zorder=3.0)

    ang = np.linspace(0.0, 2.0 * math.pi, 140)
    for tilt in (-0.48, 0.0, 0.48):
        ex = cx_s + r_s * np.cos(ang) * math.sqrt(max(1.0 - tilt**2, 0.01))
        ey = cy_s + r_s * tilt + 0.14 * r_s * np.sin(ang)
        mask_f = np.sin(ang) <= 0.05
        ax.plot(ex[mask_f], ey[mask_f], color=C_TEAL, lw=0.48, alpha=0.18, zorder=4.0)
    for lon in (-0.48, 0.0, 0.48):
        th = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 90)
        ax.plot(cx_s + r_s * lon * np.cos(th), cy_s + r_s * np.sin(th), color=C_TEAL, lw=0.48, alpha=0.18, zorder=4.0)
    ax.plot(cx_s + r_s * np.cos(ang), cy_s + r_s * np.sin(ang), color=C_TEAL, lw=0.88, alpha=0.80, zorder=4.5)

    # Deterministic lattice site with monotonic geodesic progression S_0 -> S_1 -> S^* on S^2
    s_init_raw = canted_spins[0]
    idx_geo = 188
    s_mid_raw = pure_spins[idx_geo]
    s_star_raw = sky_spins[idx_geo]

    v_cam = s_init_raw + s_mid_raw + s_star_raw
    v_cam_n = float(np.linalg.norm(v_cam))
    e_z = (v_cam / v_cam_n) if v_cam_n > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d_lr = s_star_raw - s_init_raw
    d_lr = d_lr - np.dot(d_lr, e_z) * e_z
    d_lr_n = float(np.linalg.norm(d_lr))
    if d_lr_n < 1e-8:
        ref = np.array([1.0, 0.0, 0.0]) if abs(e_z[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        d_lr = ref - np.dot(ref, e_z) * e_z
        d_lr_n = float(np.linalg.norm(d_lr))
    e_x = d_lr / max(d_lr_n, 1e-12)
    e_y = np.cross(e_z, e_x)
    if np.dot(s_mid_raw - 0.5 * (s_init_raw + s_star_raw), e_y) < 0.0:
        e_y = -e_y

    geo_3d = slerp_chain(s_init_raw, s_mid_raw, s_star_raw, n_seg=48)
    gx_u = geo_3d @ e_x
    gy_u = geo_3d @ e_y
    theta_roll = math.radians(15.0)
    rx = gx_u * math.cos(theta_roll) - gy_u * math.sin(theta_roll)
    ry = gx_u * math.sin(theta_roll) + gy_u * math.cos(theta_roll)

    # Centered symmetric sweep across sphere with zero left-bias
    rx_mid = 0.5 * (float(rx.min()) + float(rx.max()))
    ry_mid = 0.5 * (float(ry.min()) + float(ry.max()))
    rx_span = max(0.5 * (float(rx.max()) - float(rx.min())), 1e-6)
    ry_span = max(0.5 * (float(ry.max()) - float(ry.min())), 1e-6)
    gx = cx_s + 0.58 * r_s * ((rx - rx_mid) / rx_span)
    gy = cy_s + 0.40 * r_s * ((ry - ry_mid) / ry_span) - 0.02 * r_s

    # Stop gradient line & shrink arrowhead cleanly before the S^* star marker
    draw_gradient_curve(ax, gx[:-8], gy[:-8], [C_CRIMSON, C_NAVY, C_TEAL], lw=2.05, zorder=7.0)
    draw_curved_arrow(
        ax, (float(gx[-12]), float(gy[-12])), (float(gx[-1]), float(gy[-1])),
        color=C_TEAL, lw=1.35, rad=0.0, head_len=3.7, head_wid=2.2, shrink_b=4.8, zorder=8.0,
    )
    mid_idx = 47
    ax.scatter([gx[0]], [gy[0]], s=22, facecolor=C_CRIMSON, edgecolor="white", lw=0.7, zorder=9.0)
    ax.scatter([gx[mid_idx]], [gy[mid_idx]], s=20, facecolor=C_NAVY, edgecolor="white", lw=0.7, zorder=9.0)
    ax.scatter([gx[-1]], [gy[-1]], s=46, marker="*", facecolor=C_TEAL, edgecolor="white", lw=0.5, zorder=9.5)

    # Generous >= 4 pt breathing room between markers, labels, and sphere rim
    ax.text(float(gx[0]) + 0.055, float(gy[0]) - 0.015, r"$\mathbf{S}_0$", ha="left", va="top", fontsize=7.6, fontweight="bold", color=C_CRIMSON, zorder=10.0)
    ax.text(float(gx[mid_idx]) - 0.075, float(gy[mid_idx]) + 0.015, r"$\widehat{\mathbf{S}}_1$", ha="right", va="bottom", fontsize=7.5, fontweight="bold", color=C_NAVY, zorder=10.0)
    ax.text(float(gx[-1]) + 0.035, float(gy[-1]) - 0.055, r"$\mathbf{S}^*$", ha="left", va="top", fontsize=7.7, fontweight="bold", color=C_TEAL, zorder=10.0)

    ax.text(cx_s, 4.62, r"Riemannian flow on $(S^2)^N$", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_NAVY)
    ax.text(cx_s, 3.72, r"Geodesic ODE + RBB / R-LBFGS", ha="center", va="top", fontsize=7.5, color=C_SLATE)


def draw_right_leg(
    ax: plt.Axes,
    sky_grid: np.ndarray,
    psd_mat: np.ndarray,
) -> None:
    """Render Lower Dual Certification Right Leg (R1 Brillouin q-zone + R2 3Bx3B PSD + Bareiss)."""
    # R1: 2D hexagonal Brillouin zone with discrete q-mesh + 6-sector symmetric FFT Bragg star
    cx_bz, cy_bz = 2.48, 2.94
    rx_bz, ry_bz = 0.40, 0.31
    hex_angs = [math.radians(60.0 * k) for k in range(6)]
    hex_verts = [(cx_bz + rx_bz * math.cos(a), cy_bz + ry_bz * math.sin(a)) for a in hex_angs]
    ax.add_patch(Polygon(hex_verts, closed=True, facecolor="#F3F8F7", edgecolor=C_TEAL, lw=0.88, zorder=3.0))

    q_pts_x, q_pts_y = [], []
    for iu in range(-4, 5):
        for iv in range(-4, 5):
            qx = (iu + 0.5 * iv) * 0.075
            qy = (iv * 0.866) * 0.065
            if (qx / (rx_bz * 0.84)) ** 2 + (qy / (ry_bz * 0.84)) ** 2 <= 1.0:
                q_pts_x.append(cx_bz + qx)
                q_pts_y.append(cy_bz + qy)
    ax.scatter(q_pts_x, q_pts_y, s=4.2, facecolor="#94A3B8", edgecolor="none", alpha=0.65, zorder=4.0)

    # Greedy 45-deg angular separation (mod 180 deg) on upper-half-plane 2D FFT power, mirrored +/-q
    fk = np.fft.fftshift(np.sum(np.abs(np.fft.fft2(sky_grid, axes=(0, 1))) ** 2, axis=-1))
    ny, nx = fk.shape
    cy_f, cx_f = ny // 2, nx // 2
    candidates = []
    for iy in range(ny):
        for ix in range(nx):
            dkx, dky = ix - cx_f, iy - cy_f
            if dky < 0 or (dky == 0 and dkx <= 0):
                continue
            rad_q = math.hypot(dkx, dky)
            if 3.0 <= rad_q <= 6.2:
                ang_q = math.degrees(math.atan2(dky, dkx)) % 180.0
                candidates.append((float(fk[iy, ix]), dkx, dky, ang_q))
    candidates.sort(reverse=True)

    chosen_half = []
    for pwr, dkx, dky, ang_q in candidates:
        if all(min(abs(ang_q - a0), 180.0 - abs(ang_q - a0)) >= 45.0 for _, _, _, a0 in chosen_half):
            chosen_half.append((pwr, dkx, dky, ang_q))
        if len(chosen_half) == 3:
            break

    bragg_x, bragg_y = [], []
    for _, dkx, dky, _ in chosen_half:
        for sgn in (1.0, -1.0):
            bx = cx_bz + (sgn * dkx / 7.5) * rx_bz * 0.74
            by = cy_bz + (sgn * dky / 7.5) * ry_bz * 0.74
            bragg_x.append(bx)
            bragg_y.append(by)
            ax.plot([cx_bz, bx], [cy_bz, by], color=C_TEAL, lw=0.58, alpha=0.48, zorder=4.5)

    ax.scatter([cx_bz], [cy_bz], s=18, facecolor=C_VERMILION, edgecolor="white", lw=0.55, zorder=6.0)
    ax.scatter(bragg_x, bragg_y, s=15, facecolor=C_TEAL, edgecolor="white", lw=0.50, zorder=5.8)

    ax.text(cx_bz, 3.31, r"Bloch $\mathbf{q}$-space", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_TEAL)
    ax.text(cx_bz, 2.55, r"$N_c$ decoupled $\mathbf{q}$-modes", ha="center", va="top", fontsize=7.5, color=C_SLATE)

    # Connector R1 -> R2
    draw_curved_arrow(ax, (2.94, 2.94), (3.50, 2.94), color=C_TEAL, lw=1.25, rad=0.06)

    # R2: Real 12x12 (3B x 3B, B=4) Hermitian PSD Bloch matrix + exact Bareiss proof stack
    mx0, my0, mw, mh = 3.56, 2.63, 0.62, 0.62
    n_m = psd_mat.shape[0]
    gx_m, gy_m = np.meshgrid(
        np.linspace(mx0, mx0 + mw, n_m + 1),
        np.linspace(my0 + mh, my0, n_m + 1),
    )
    cmap_psd = mcolors.LinearSegmentedColormap.from_list(
        "psd_teal", ["#F8FAFC", "#CBE7E3", "#58ADA0", "#007368", "#00468B"]
    )
    ax.pcolormesh(
        gx_m, gy_m, psd_mat,
        cmap=cmap_psd,
        norm=mcolors.PowerNorm(gamma=0.38, vmin=0.0, vmax=float(psd_mat.max())),
        shading="flat", rasterized=True, zorder=4.5,
    )
    for b_idx in (1, 2, 3):
        frac = (3 * b_idx) / n_m
        ax.plot([mx0 + frac * mw, mx0 + frac * mw], [my0, my0 + mh], color="white", lw=0.65, alpha=0.92, zorder=5.0)
        ax.plot([mx0, mx0 + mw], [my0 + frac * mh, my0 + frac * mh], color="white", lw=0.65, alpha=0.92, zorder=5.0)
    ax.add_patch(
        Polygon(
            [(mx0, my0), (mx0 + mw, my0), (mx0 + mw, my0 + mh), (mx0, my0 + mh)],
            closed=True, facecolor="none", edgecolor=C_TEAL, lw=0.85, joinstyle="round", zorder=5.5,
        )
    )

    draw_curved_arrow(
        ax, (4.22, 2.94), (4.43, 2.94),
        color=C_TEAL, lw=1.05, rad=0.0, head_len=3.5, head_wid=2.1, zorder=6.0,
    )

    bx_txt = 4.84
    ax.text(bx_txt, 3.13, r"Rational $\pi$ interval", ha="center", va="center", fontsize=7.5, color=C_CHARCOAL)
    ax.text(bx_txt, 2.94, r"Pivots $C_{pp}^{(p)} > 0$", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_TEAL)
    ax.text(bx_txt, 2.75, r"in $\mathbb{Z}[i]$", ha="center", va="center", fontsize=7.5, color=C_SLATE)

    ax.text(4.34, 3.31, r"$3B \times 3B$ SDP + Bareiss", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_TEAL)
    ax.text(4.34, 2.55, r"Rational $L_{\mathrm{exact}} \leq E^*/N$", ha="center", va="top", fontsize=7.5, color=C_SLATE)


def draw_col3_certified_skyrmion(
    ax: plt.Axes,
    sky_grid: np.ndarray,
    q_charge: int,
    cmap_sky: mcolors.Colormap,
) -> None:
    """Render Col 3: Isometric 3D periodic cell with real 48x48 skyrmion slice + gap caliper."""
    draw_curved_arrow(ax, (4.77, 4.14), (5.50, 3.84), color=C_NAVY, lw=1.35, rad=-0.12)
    draw_curved_arrow(ax, (5.22, 2.94), (5.50, 3.30), color=C_TEAL, lw=1.35, rad=0.12)

    proj = make_iso_projector((6.18, 3.46), 0.70, 0.70, 0.50, azim_deg=34.0, elev_deg=26.5)

    def pt(u: float, v: float, w: float) -> tuple[float, float]:
        x, y, _ = proj(u - 0.5, v - 0.5, w)
        return x, y

    c000, c100, c110, c010 = pt(0, 0, 0), pt(1, 0, 0), pt(1, 1, 0), pt(0, 1, 0)
    c001, c101, c111, c011 = pt(0, 0, 1), pt(1, 0, 1), pt(1, 1, 1), pt(0, 1, 1)

    ax.add_patch(Polygon([c000, c010, c011, c001], closed=True, facecolor="#F8FAFC", edgecolor="none", zorder=1.0))
    ax.add_patch(Polygon([c000, c100, c101, c001], closed=True, facecolor="#F3F7FB", edgecolor="none", zorder=1.0))
    ax.add_patch(Polygon([c000, c100, c110, c010], closed=True, facecolor="#EEF3F8", edgecolor="none", zorder=1.1))

    for a, b in ((c000, c100), (c000, c010), (c000, c001)):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#CBD5E1", lw=0.60, ls="--", zorder=1.5)

    o_sl = pt(0.0, 0.0, 0.48)
    u_end = pt(1.0, 0.0, 0.48)
    v_end = pt(0.0, 1.0, 0.48)
    vec_u = (u_end[0] - o_sl[0], u_end[1] - o_sl[1])
    vec_v = (v_end[0] - o_sl[0], v_end[1] - o_sl[1])
    draw_tilted_real_slice(
        ax, sky_grid[:, :, 2], o_sl, vec_u, vec_v,
        cmap=cmap_sky, vmin=-1.0, vmax=1.0, ec=C_NAVY, lw=0.85, zorder=5.0,
    )

    front_edges = (
        (c100, c110), (c010, c110), (c100, c101), (c010, c011),
        (c110, c111), (c001, c101), (c001, c011), (c101, c111), (c011, c111),
    )
    for a, b in front_edges:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#94A3B8", lw=0.62, zorder=7.0)

    ax.text(6.18, 4.62, r"Skyrmion state $\mathbf{S}^*$ ($48^2$)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_CHARCOAL)
    ax.text(6.18, 4.40, rf"Topological charge $Q = {q_charge}$", ha="center", va="bottom", fontsize=7.6, color=C_NAVY)

    # Primal-Dual Optimality Gap Caliper below periodic supercell
    y_hi, y_lo = 3.03, 2.86
    ax.plot([5.66, 6.34], [y_hi, y_hi], color=C_NAVY, lw=1.35, zorder=8.0)
    ax.plot([5.66, 6.34], [y_lo, y_lo], color=C_TEAL, lw=1.35, zorder=8.0)
    ax.add_patch(
        FancyArrowPatch(
            (6.00, y_hi + 0.11), (6.00, y_hi),
            arrowstyle="-|>,head_length=3.0,head_width=1.9",
            color=C_NAVY, lw=0.95, shrinkA=0.0, shrinkB=0.0, zorder=8.5,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (6.00, y_lo - 0.11), (6.00, y_lo),
            arrowstyle="-|>,head_length=3.0,head_width=1.9",
            color=C_TEAL, lw=0.95, shrinkA=0.0, shrinkB=0.0, zorder=8.5,
        )
    )
    ax.text(6.38, y_hi + 0.01, r"$E(\mathbf{S}^*)/N$", ha="left", va="center", fontsize=7.4, fontweight="bold", color=C_NAVY)
    ax.text(6.38, y_lo - 0.01, r"$L_{\mathrm{exact}}$", ha="left", va="center", fontsize=7.5, fontweight="bold", color=C_TEAL)

    ax.text(6.18, 2.68, r"Gap $E(\mathbf{S}^*)/N - L_{\mathrm{exact}}$", ha="center", va="top", fontsize=7.5, color=C_CHARCOAL)
    ax.text(6.18, 2.48, "Rational certificate", ha="center", va="top", fontsize=7.6, fontweight="bold", color=C_TEAL)
