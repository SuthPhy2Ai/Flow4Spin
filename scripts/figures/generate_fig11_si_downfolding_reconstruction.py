#!/usr/bin/env python3
"""Generate SI Figure S1 (fig11_si_downfolding_reconstruction): 3-Row x 5-Column Sublattice Downfolding & Lossless 3D Crystal Reconstruction Across Coplanar, Multi-Layer, and Non-Coplanar Magnets.

Unified 3-row x 5-column layout numbered strictly by column (a, b, c, d, e):
- Row 1 (Spin-Field S_z Heatmaps):
  - Columns a, b, c: 2D continuous S_z(r) heatmaps with dashed extraction patches for monolayer heterolayers;
  - Column d: Pure-Python PyVista 3D volume cutaway heatmap + S_z = 0 skyrmion-tube isosurface + dashed 3x3x4 prism;
  - Column e: Pure-Python PyVista 3D cutaway + buckled StructuredGrid surface heatmaps (FeP) + dashed 2x1x2 prism.
- Row 2 (Simplified Downfolded Magnetic Lattices G_mag = (V_mag, E)):
  - Magnetic Wyckoff nodes + effective exchange edges + unified deep-red magnetic-moment vectors (zero ligands).
- Row 3 (1:1 Losslessly Reconstructed Full 3D Crystal Structures C_full = V_mag U V_lig):
  - (a) 3D C_4v Fe/Ir(001) (25 Fe + 16 Ir)
  - (b) 3D ABC-stacked fcc(111) Pd/Fe/Ir(111) (16 Fe + 9 Pd + 9 Ir)
  - (c) 3D D_4 enantiomorphic chiral trilayer (25 Fe + 32 Ge)
  - (d) 3D 4-layer chiral multilayer [Fe/Ir]_4 (16 Fe + 12 Ir)
  - (e) 3D non-coplanar orthorhombic helimagnet FeP (16 Fe + 16 P)
Enforces exact outer left/right edge alignment (X_LEFT = 0.46 in, X_RIGHT = 8.16 in) across all three rows.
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

import tempfile

import math
from pathlib import Path
import sys

from ase import Atoms
from hofmann import BondSpec, RenderStyle, StructureScene
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hofmann_magnetism_utils as hmu
import pyvista_s1_3d_panels as pvs1

FIG_W, FIG_H = 8.60, 5.74

C_CHARCOAL = "#1F2933"
C_SLATE = "#475569"

STYLE_RCPARAMS = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 7.8,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 7.3,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.60,
    "ytick.major.width": 0.60,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "xtick.minor.size": 0.0,
    "ytick.minor.size": 0.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def find_skyrmion_center_square(spins: np.ndarray) -> tuple[int, int]:
    lx, ly, _ = spins.shape
    sz = spins[:, :, 2]
    best_ij = (15, 10)
    best_score = 999.0
    for ix in range(6, lx - 6):
        for iy in range(6, ly - 6):
            if float(sz[ix, iy]) > -0.75:
                continue
            r3 = [sz[ix + 3, iy], sz[ix - 3, iy], sz[ix, iy + 3], sz[ix, iy - 3]]
            score = float(sz[ix, iy]) - 0.85 * float(np.mean(r3)) + 0.60 * float(np.std(r3))
            if score < best_score:
                best_score = score
                best_ij = (ix, iy)
    return best_ij


def find_skyrmion_center_triangular(spins: np.ndarray) -> tuple[float, float]:
    lx, ly, _ = spins.shape
    s3_2 = math.sqrt(3.0) / 2.0
    best_xy = (44.5, 20.0)
    best_score = 999.0
    for j in range(14, ly - 14):
        yp = s3_2 * j
        for i in range(lx):
            xp = (i + 0.5 * j) % lx
            if not (14.0 <= xp <= lx - 14.0):
                continue
            s_c = float(spins[i, j, 2])
            if s_c > -0.70:
                continue
            ring_vals = [
                spins[(i + 4) % lx, j, 2],
                spins[(i - 4) % lx, j, 2],
                spins[i, j + 4, 2],
                spins[i, j - 4, 2],
                spins[(i + 4) % lx, j - 4, 2],
                spins[(i - 4) % lx, j + 4, 2],
            ]
            score = s_c - 0.60 * float(np.mean(ring_vals))
            if score < best_score:
                best_score = score
                best_xy = (xp, yp)
    return best_xy


def find_bloch_wall_center(spins: np.ndarray) -> tuple[int, int]:
    lx, ly, _ = spins.shape
    best_ij = (31, 31)
    best_grad = -1.0
    for ix in range(16, lx - 16):
        for iy in range(16, ly - 16):
            gx = float(spins[ix + 2, iy, 2] - spins[ix - 2, iy, 2])
            gy = float(spins[ix, iy + 2, 2] - spins[ix, iy - 2, 2])
            g_mag = math.hypot(gx, gy) - 1.5 * abs(float(spins[ix, iy, 2]))
            if g_mag > best_grad:
                best_grad = g_mag
                best_ij = (ix, iy)
    return best_ij


def resolve_dirs() -> tuple[Path, Path, Path]:
    import argparse

    parser = argparse.ArgumentParser(description="Generate Flow4Spin publication figure from verified data.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for rendered PDF/PNG files.")
    args = parser.parse_args()
    code_root = Path(__file__).resolve().parents[2]
    data_dir = code_root / "data/figure_data"
    tb2j_dir = code_root / "data/tb2j_examples"
    out_dir = args.out_dir if args.out_dir is not None else (code_root / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, tb2j_dir, out_dir


def load_or_render_row1_pyvista(
    store: VerifiedDataStore,
    tb2j_dir: Path,
    *,
    include_extraction_prism: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Load or render Row-1 PyVista 3D heatmaps (`img_d_top` & `img_e_top`) using OS temp cache only."""
    nc_npz = store.read_npz("data/figure_data/noncoplanar_3d_viz_data.npz")
    s_slab = np.asarray(nc_npz["S_chiral_slab_20x20x4"], dtype=np.float64)
    s_fep = np.asarray(nc_npz["FeP_S_4x4x4"], dtype=np.float64)

    # Content-addressed OS temp cache keyed by input array digest (NEVER writes to data_dir, never uses stale cache!)
    import hashlib
    h_in = hashlib.sha256(s_slab.tobytes() + s_fep.tobytes()).hexdigest()[:12]
    suffix = "" if include_extraction_prism else "_noprism"
    cache_path = Path(tempfile.gettempdir()) / f"flow4spin_pyvista_s1_row1_{h_in}{suffix}.npz"
    if cache_path.exists():
        with np.load(cache_path) as cached:
            panels = {k: np.asarray(cached[k], dtype=np.uint8) for k in ("img_d_top", "img_e_top")}
        return panels, s_slab, s_fep

    panels = pvs1.render_row1_pyvista_3d_heatmaps(
        s_slab, tb2j_dir / "FeP_exchange.out", s_fep, include_extraction_prism=include_extraction_prism
    )
    np.savez_compressed(cache_path, **panels)
    return panels, s_slab, s_fep


def place_cropped_render_in_axes(
    ax: plt.Axes,
    img: np.ndarray,
    *,
    left_pad_frac: float = 0.0,
    right_pad_frac: float = 0.0,
    top_pad_frac: float = 0.0,
    bottom_pad_frac: float = 0.0,
) -> None:
    """Place cropped white-background RGB render inside ax with exact 1:1 pixel aspect and fixed ax box."""
    ax.set_facecolor("white")
    ax.axis("off")
    h, w = img.shape[:2]
    bbox = ax.get_position()
    ax_aspect = (bbox.width * FIG_W) / (bbox.height * FIG_H)
    horiz_keep = max(1.0 - left_pad_frac - right_pad_frac, 0.25)
    vert_keep = max(1.0 - top_pad_frac - bottom_pad_frac, 0.25)
    req_w = int(math.ceil(w / horiz_keep))
    req_h = int(math.ceil(h / vert_keep))
    target_w = req_w
    target_h = int(round(target_w / ax_aspect))
    if target_h < req_h:
        target_h = req_h
        target_w = int(round(target_h * ax_aspect))
    canvas = np.full((target_h, target_w, img.shape[2]), 255, dtype=np.uint8)
    x_min = int(round(target_w * left_pad_frac))
    x_avail = max(w, int(round(target_w * (1.0 - left_pad_frac - right_pad_frac))))
    x0 = min(target_w - w, x_min + max(0, (x_avail - w) // 2))
    y_min = int(round(target_h * top_pad_frac))
    y_avail = max(h, int(round(target_h * (1.0 - top_pad_frac - bottom_pad_frac))))
    y0 = min(target_h - h, y_min + max(0, (y_avail - h) // 2))
    canvas[y0 : y0 + h, x0 : x0 + w] = img
    ax.imshow(canvas, interpolation="lanczos", aspect="auto")


def draw_vector_triad_2d(
    ax: plt.Axes,
    x0: float,
    y0: float,
    vecs: list[tuple[float, float, str]],
    *,
    italic: bool = True,
) -> None:
    """Draw razor-sharp vector 3D orientation triad in axes-fraction coordinates."""
    for dx, dy, lbl in vecs:
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x0 + dx, y0 + dy),
                transform=ax.transAxes,
                arrowstyle="-|>,head_length=2.2,head_width=1.3",
                mutation_scale=1.0,
                color=C_SLATE,
                lw=0.75,
                shrinkA=0.0,
                shrinkB=0.0,
                clip_on=False,
            )
        )
        ax.text(
            x0 + 1.42 * dx,
            y0 + 1.42 * dy,
            lbl,
            transform=ax.transAxes,
            fontsize=7.2,
            fontstyle="italic" if italic else "normal",
            color=C_SLATE,
            ha="center",
            va="center",
        )


def render_3d_downfolded_graph_hofmann(
    ax: plt.Axes,
    coords_xyz_ang: np.ndarray,
    spins_3d: np.ndarray,
    cmap_sky: mcolors.Colormap,
    *,
    species: str = "Fe",
    bond_max_ang: float = 3.05,
    look_direction: tuple[float, float, float] = (0.38, -1.0, 0.42),
    zoom: float = 0.86,
    atom_scale: float = 0.27,
    spin_len_ang: float = 1.65,
) -> None:
    """Render a 3D multi-layer or non-coplanar downfolded magnetic node graph G_mag via ASE + hofmann."""
    ax.set_facecolor("white")
    n_sites = len(coords_xyz_ang)
    atoms = Atoms(symbols=[species] * n_sites, positions=coords_xyz_ang, pbc=False)
    atom_styles = hmu.build_crystallographic_atom_styles(atoms)
    scene = StructureScene.from_ase(
        atoms,
        [BondSpec(species=(species, species), max_length=bond_max_ang, colour="#1A1A1A", radius=0.025)],
        atom_styles=atom_styles,
    )
    scene.view.look_along(list(look_direction), up=[0.0, 0.0, 1.0])
    scene.view.zoom = zoom

    style = RenderStyle(
        atom_scale=atom_scale,
        bond_scale=1.0,
        half_bonds=False,
        bond_colour="#1A1A1A",
        show_outlines=False,
        atom_outline_width=0.0,
        bond_outline_width=0.0,
        pbc=False,
        show_cell=False,
        show_axes=False,
        show_legend=False,
    )
    scene.render_mpl(ax=ax, style=style)

    spin_map = {i: spins_3d[i] for i in range(n_sites)}
    hmu.overlay_hofmann_3d_spins(
        ax,
        scene,
        atoms,
        spin_map,
        cmap_sky,
        spin_len_ang=spin_len_ang,
        tail_frac=0.26,
        head_len=2.15,
        head_wid=1.32,
        lw_main=0.84,
    )


def build_multilayer_feir_patch(
    s_slab: np.ndarray, center_ij: tuple[int, int] = (10, 10)
) -> tuple[np.ndarray, np.ndarray, Atoms, dict[int, np.ndarray], list[BondSpec]]:
    """Extract 2x2x4 magnetic graph G_mag (16 Fe) and 1:1 reconstructed 4-layer [Fe/Ir]_4 crystal (16 Fe + 12 Ir)."""
    a_lat = 2.85
    c_layer = 3.05
    m_side = 2
    rx, ry, rz, _ = s_slab.shape
    cx, cy = center_ij

    coords_mag = []
    spins_mag = []

    syms_full: list[str] = []
    pos_full: list[list[float]] = []
    spin_map_full: dict[int, np.ndarray] = {}

    # Nonmagnetic 5d heavy-metal Ir interfacial spacer sites (bridge/hollow coordination between the 4 Fe layers)
    ir_offsets = [(1.0, 1.0), (0.5, 1.0), (1.0, 0.5)]
    for iz in range(rz):
        z_ir = 0.42 + iz * c_layer
        for ox, oy in ir_offsets:
            syms_full.append("Ir")
            pos_full.append([ox * a_lat, oy * a_lat, z_ir])

    # Active 4-layer magnetic Fe sublattice (2x2x4 = 16 Fe in exact 1:1 bijection with Row-2 G_mag)
    for iz in range(rz):
        z_fe = 1.78 + iz * c_layer
        for ix in range(m_side):
            for iy in range(m_side):
                sv = s_slab[(cx + ix) % rx, (cy + iy) % ry, iz]
                sv_u = sv / max(float(np.linalg.norm(sv)), 1e-12)
                p_fe = [(ix + 0.5) * a_lat, (iy + 0.5) * a_lat, z_fe]
                coords_mag.append(p_fe)
                spins_mag.append(sv_u)

                cur_id = len(syms_full)
                syms_full.append("Fe")
                pos_full.append(p_fe)
                spin_map_full[cur_id] = sv_u

    span_xy = m_side * a_lat
    cell = np.array([[span_xy, 0.0, 0.0], [0.0, span_xy, 0.0], [0.0, 0.0, rz * c_layer + 0.35]], dtype=np.float64)
    atoms_full = Atoms(symbols=syms_full, positions=np.array(pos_full, dtype=np.float64), cell=cell, pbc=True)
    bonds_full = [
        BondSpec(species=("Fe", "Fe"), max_length=3.15),
        BondSpec(species=("Fe", "Ir"), max_length=2.68),
    ]
    return (
        np.array(coords_mag, dtype=np.float64),
        np.array(spins_mag, dtype=np.float64),
        atoms_full,
        spin_map_full,
        bonds_full,
    )


def draw_compact_downfold_bridge(ax_m: plt.Axes, xc: float, y_top: float, y_bot: float) -> None:
    """Draw compact 5-column bidirectional Downfold <-> 1:1 3D arrows with generous inter-column whitespace."""
    dx = 0.048
    ax_m.add_patch(
        FancyArrowPatch(
            (xc - dx, y_bot),
            (xc - dx, y_top),
            arrowstyle="-|>,head_length=2.3,head_width=1.4",
            mutation_scale=1.0,
            color="#64748B",
            lw=0.78,
            ls="--",
            zorder=25.0,
        )
    )
    ax_m.add_patch(
        FancyArrowPatch(
            (xc + dx, y_top),
            (xc + dx, y_bot),
            arrowstyle="-|>,head_length=2.4,head_width=1.45",
            mutation_scale=1.0,
            color="#007368",
            lw=0.90,
            ls="-",
            zorder=25.0,
        )
    )
    ym = 0.5 * (y_top + y_bot)
    ax_m.text(
        xc - dx - 0.040,
        ym,
        "Downfold",
        ha="right",
        va="center",
        fontsize=7.3,
        color="#64748B",
    )
    ax_m.text(
        xc + dx + 0.040,
        ym,
        r"$1\!:\!1$ 3D",
        ha="left",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color="#007368",
    )


def main() -> None:
    data_dir, tb2j_dir, out_dir = resolve_dirs()
    code_root = Path(__file__).resolve().parents[2]
    store = VerifiedDataStore(repo_root=code_root)
    arr = store.read_npz("data/figure_data/viz_arrays.npz")

    s_neel = np.asarray(arr["S_global"], dtype=np.float64)        # converged Neel skyrmion crystal (dynamic Lx x Ly)
    s_pdfe = np.asarray(arr["pdfe_64x64"], dtype=np.float64)      # 64x64 converged Pd/Fe/Ir(111)
    s_bloch = np.asarray(arr["helical_64x64"], dtype=np.float64)  # 64x64 converged Bloch helical stripes
    pv_row1, s_slab, s_fep = load_or_render_row1_pyvista(store, tb2j_dir)

    mpl.rcParams.update(STYLE_RCPARAMS)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor="white")
    ax_m = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_m.set_xlim(0.0, FIG_W)
    ax_m.set_ylim(0.0, FIG_H)
    ax_m.set_aspect("equal")
    ax_m.axis("off")

    def add_column_tag(x: float, y: float, tag: str) -> None:
        fig.text(
            x / FIG_W, y / FIG_H, tag,
            ha="left", va="top",
            fontsize=11.0, fontweight="bold", fontfamily="sans-serif",
            color="#111827", zorder=50.0,
        )

    cmap_sky = mcolors.LinearSegmentedColormap.from_list(
        "sky_div", ["#00468B", "#6BA3D6", "#F8FAFC", "#E58A54", "#A61C1C"]
    )

    # Exact outer-edge alignment across all 3 rows:
    # Left outer edge = 0.46 in, Right outer edge = 8.16 in (span = 7.70 in)
    X_LEFT = 0.46
    X_RIGHT = 8.16

    col_w = 1.416
    col_gap = 0.155
    cryst_x0 = [X_LEFT + i * (col_w + col_gap) for i in range(5)]  # [0.460, 2.031, 3.602, 5.173, 6.744]
    cryst_xc = [x + 0.5 * col_w for x in cryst_x0]                  # right edge: 6.744 + 1.416 = 8.160

    hm_h = 1.18
    top_y0 = 4.16
    mid_y0 = 2.42
    mid_h = 1.16
    bot_y0 = 0.44
    bot_h = 1.32

    top_x0_2d = [X_LEFT, 2.15, 3.79]
    top_x0_3d = [5.21, 6.66]
    top_w_3d = 1.34
    cax_w = 0.08
    cax_x0 = X_RIGHT - cax_w  # 8.08 -> right edge = 8.16 == X_RIGHT

    # Strictly vertical plumb-line x positions for Row 1 -> Row 2 dashed extraction arrows
    arrow_xc = [
        1.11,
        cryst_xc[1],
        4.35,
        cryst_xc[3],
        7.39,
    ]

    # Single-row column labels ONLY: a, b, c, d, e
    col_tag_x = [0.14, 1.78, 3.43, 5.05, 6.54]
    col_tag_y = top_y0 + hm_h + 0.28
    for idx, letter in enumerate(("a", "b", "c", "d", "e")):
        add_column_tag(col_tag_x[idx], col_tag_y, letter)

    neel_cx, neel_cy = find_skyrmion_center_square(s_neel)
    pdfe_cx, pdfe_cy = find_skyrmion_center_triangular(s_pdfe)
    bloch_cx, bloch_cy = find_bloch_wall_center(s_bloch)

    # =========================================================================
    # ROW 1: Spin-Field S_z Heatmaps (2D in a-c; Pure-Python PyVista 3D in d-e)
    # =========================================================================
    win_half = 6.0

    # Column a, Row 1: 2D Neel skyrmion crystal heatmap (dynamic Lx x Ly extent)
    lx_n, ly_n = s_neel.shape[0], s_neel.shape[1]
    ax_a1 = fig.add_axes([top_x0_2d[0] / FIG_W, top_y0 / FIG_H, hm_h / FIG_W, hm_h / FIG_H])
    s_neel_up = hmu.upsample_periodic_field(s_neel, factor=8, normalize_vec=True)
    im_top = ax_a1.imshow(
        s_neel_up[:, :, 2].T, origin="lower", cmap=cmap_sky, vmin=-1.0, vmax=1.0,
        extent=[0.0, float(lx_n), 0.0, float(ly_n)], interpolation="bicubic", aspect="equal",
    )
    ax_a1.add_patch(Rectangle((neel_cx - 2.0, neel_cy - 2.0), 5.0, 5.0, facecolor="none", edgecolor="#FFFFFF", lw=1.7, zorder=5.0))
    ax_a1.add_patch(Rectangle((neel_cx - 2.0, neel_cy - 2.0), 5.0, 5.0, facecolor="none", edgecolor=C_CHARCOAL, lw=0.90, ls="--", zorder=5.2))
    ax_a1.set_xlim(neel_cx + 0.5 - win_half, neel_cx + 0.5 + win_half)
    ax_a1.set_ylim(neel_cy + 0.5 - win_half, neel_cy + 0.5 + win_half)
    ax_a1.set_xticks([neel_cx - 4, neel_cx + 1, neel_cx + 5])
    ax_a1.set_xticklabels(["$%d$" % (neel_cx - 4), "$%d$" % (neel_cx + 1), "$%d$" % (neel_cx + 5)], fontsize=7.3)
    ax_a1.set_yticks([neel_cy - 4, neel_cy + 1, neel_cy + 5])
    ax_a1.set_yticklabels(["$%d$" % (neel_cy - 4), "$%d$" % (neel_cy + 1), "$%d$" % (neel_cy + 5)], fontsize=7.3)
    ax_a1.set_xlabel(r"$x/a\;[100]$", fontsize=7.5, labelpad=1.5)
    ax_a1.set_ylabel(r"$y/a\;[010]$", fontsize=7.5, labelpad=1.6)
    for sp in ax_a1.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.65)
    ax_m.text(top_x0_2d[0] + hm_h, top_y0 + hm_h + 0.04, r"$\odot\,[001]$", ha="right", va="bottom", fontsize=7.4, color=C_CHARCOAL)

    # Column b, Row 1: 2D fcc(111) Pd/Fe/Ir(111) heatmap
    ax_b1 = fig.add_axes([top_x0_2d[1] / FIG_W, top_y0 / FIG_H, hm_h / FIG_W, hm_h / FIG_H])
    sz_tri, ext_tri = hmu.rasterize_triangular_continuous(s_pdfe, nx_pix=512, ny_pix=444)
    ax_b1.imshow(
        sz_tri, origin="lower", cmap=cmap_sky, vmin=-1.0, vmax=1.0,
        extent=list(ext_tri), interpolation="bicubic", aspect="equal",
    )
    xy_b2, sp_b2, (i0_tri, j0_tri) = hmu.extract_fcc111_rhombus_patch(s_pdfe, (pdfe_cx, pdfe_cy), n_side=4)
    s3_2 = math.sqrt(3.0) / 2.0
    x_ref = (i0_tri + 0.5 * j0_tri) % 64.0
    y_ref = s3_2 * float(j0_tri)
    rhomb_pts = np.array([
        [x_ref - 0.45 - 0.225, y_ref - 0.45 * s3_2],
        [x_ref + 3.45 - 0.225, y_ref - 0.45 * s3_2],
        [x_ref + 3.45 + 1.725, y_ref + 3.45 * s3_2],
        [x_ref - 0.45 + 1.725, y_ref + 3.45 * s3_2],
    ])
    ax_b1.add_patch(Polygon(rhomb_pts, closed=True, facecolor="none", edgecolor="#FFFFFF", lw=1.7, zorder=5.0))
    ax_b1.add_patch(Polygon(rhomb_pts, closed=True, facecolor="none", edgecolor=C_CHARCOAL, lw=0.90, ls="--", zorder=5.2))
    cx_rh = float(rhomb_pts[:, 0].mean())
    cy_rh = float(rhomb_pts[:, 1].mean())
    ax_b1.set_xlim(cx_rh - win_half, cx_rh + win_half)
    ax_b1.set_ylim(cy_rh - win_half, cy_rh + win_half)
    ax_b1.set_xticks([int(round(cx_rh - 4)), int(round(cx_rh)), int(round(cx_rh + 4))])
    ax_b1.set_yticks([int(round(cy_rh - 4)), int(round(cy_rh)), int(round(cy_rh + 4))])
    ax_b1.set_xlabel(r"$x/a\;[1\bar{1}0]$", fontsize=7.5, labelpad=1.5)
    ax_b1.set_ylabel(r"$y/a\;[11\bar{2}]$", fontsize=7.5, labelpad=1.6)
    for sp in ax_b1.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.65)
    ax_m.text(top_x0_2d[1] + hm_h, top_y0 + hm_h + 0.04, r"$\mathrm{fcc(111)}\;\odot\,[111]$", ha="right", va="bottom", fontsize=7.4, color=C_CHARCOAL)

    # Column c, Row 1: 2D Bloch helical wall heatmap
    ax_c1 = fig.add_axes([top_x0_2d[2] / FIG_W, top_y0 / FIG_H, hm_h / FIG_W, hm_h / FIG_H])
    s_bloch_up = hmu.upsample_periodic_field(s_bloch, factor=6, normalize_vec=True)
    ax_c1.imshow(
        s_bloch_up[:, :, 2].T, origin="lower", cmap=cmap_sky, vmin=-1.0, vmax=1.0,
        extent=[0.0, 64.0, 0.0, 64.0], interpolation="bicubic", aspect="equal",
    )
    ax_c1.add_patch(Rectangle((bloch_cx - 2.0, bloch_cy - 2.0), 5.0, 5.0, facecolor="none", edgecolor="#FFFFFF", lw=1.7, zorder=5.0))
    ax_c1.add_patch(Rectangle((bloch_cx - 2.0, bloch_cy - 2.0), 5.0, 5.0, facecolor="none", edgecolor=C_CHARCOAL, lw=0.90, ls="--", zorder=5.2))
    ax_c1.set_xlim(bloch_cx + 0.5 - win_half, bloch_cx + 0.5 + win_half)
    ax_c1.set_ylim(bloch_cy + 0.5 - win_half, bloch_cy + 0.5 + win_half)
    ax_c1.set_xticks([bloch_cx - 4, bloch_cx + 1, bloch_cx + 5])
    ax_c1.set_yticks([bloch_cy - 4, bloch_cy + 1, bloch_cy + 5])
    ax_c1.set_xlabel(r"$x/a\;[100]$", fontsize=7.5, labelpad=1.5)
    ax_c1.set_ylabel(r"$y/a\;[010]$", fontsize=7.5, labelpad=1.6)
    for sp in ax_c1.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.65)
    ax_m.text(top_x0_2d[2] + hm_h, top_y0 + hm_h + 0.04, r"$\odot\,[001]$", ha="right", va="bottom", fontsize=7.4, color=C_CHARCOAL)

    # Column d, Row 1: Pure-Python PyVista 3D multi-layer chiral slab volume cutaway heatmap
    ax_d1 = fig.add_axes([top_x0_3d[0] / FIG_W, (top_y0 - 0.14) / FIG_H, top_w_3d / FIG_W, (hm_h + 0.14) / FIG_H])
    place_cropped_render_in_axes(ax_d1, pv_row1["img_d_top"], left_pad_frac=0.06, right_pad_frac=0.02, bottom_pad_frac=0.04)
    draw_vector_triad_2d(ax_d1, 0.10, 0.12, [(0.085, -0.036, "x"), (0.068, 0.048, "y"), (0.0, 0.095, "z")], italic=True)
    ax_m.text(top_x0_3d[0] + top_w_3d - 0.04, top_y0 + hm_h + 0.04, r"3D ($r_z=4$)", ha="right", va="bottom", fontsize=7.4, color=C_CHARCOAL)

    # Column e, Row 1: Pure-Python PyVista 3D non-coplanar FeP cutaway + buckled StructuredGrid heatmaps
    ax_e1 = fig.add_axes([top_x0_3d[1] / FIG_W, (top_y0 - 0.14) / FIG_H, top_w_3d / FIG_W, (hm_h + 0.14) / FIG_H])
    place_cropped_render_in_axes(ax_e1, pv_row1["img_e_top"], left_pad_frac=0.14, right_pad_frac=0.02, bottom_pad_frac=0.04)
    draw_vector_triad_2d(ax_e1, 0.10, 0.12, [(0.085, -0.036, "a"), (0.068, 0.048, "b"), (0.0, 0.095, "c")], italic=True)
    ax_m.text(top_x0_3d[1] + top_w_3d - 0.04, top_y0 + hm_h + 0.04, r"3D ($B=4$)", ha="right", va="bottom", fontsize=7.4, color=C_CHARCOAL)

    # Shared vertical S_z colorbar aligned to X_RIGHT = 8.16 in
    cax = fig.add_axes([cax_x0 / FIG_W, top_y0 / FIG_H, cax_w / FIG_W, hm_h / FIG_H])
    cb = fig.colorbar(im_top, cax=cax)
    cb.set_ticks([-1.0, 0.0, 1.0])
    cb.set_ticklabels([r"$-1$", r"$0$", r"$+1$"])
    cax.tick_params(labelsize=7.4, length=2.0, width=0.55, pad=1.8, direction="out")
    cb.outline.set_edgecolor("#334155")
    cb.outline.set_linewidth(0.60)
    ax_m.text(cax_x0 + 0.5 * cax_w, top_y0 + hm_h + 0.05, r"$S_z$", ha="center", va="bottom", fontsize=7.8, color=C_CHARCOAL)

    # Strictly vertical bidirectional arrows (Row 1 <-> Row 2) across all 5 columns
    # Avoids implying a one-way mapping between the spin-field representation and G_mag
    for idx in range(5):
        y_start = (top_y0 - 0.30) if idx < 3 else (top_y0 - 0.22)
        ax_m.add_patch(
            FancyArrowPatch(
                (arrow_xc[idx], y_start), (arrow_xc[idx], mid_y0 + mid_h + 0.04),
                arrowstyle="<|-|>,head_length=2.7,head_width=1.65",
                mutation_scale=1.0,
                color="#475569", lw=0.88, ls="-", zorder=20.0,
            )
        )

    # =========================================================================
    # ROW 2: Simplified Downfolded Magnetic Lattices G_mag across all 5 columns
    # =========================================================================
    # Column a, Row 2
    ax_a2 = fig.add_axes([cryst_x0[0] / FIG_W, mid_y0 / FIG_H, col_w / FIG_W, mid_h / FIG_H])
    xy_a2, sp_a2 = hmu.extract_square_patch(s_neel, (neel_cx, neel_cy), half_span=2)
    hmu.render_local_spin_patch_hofmann(
        ax_a2, xy_a2, sp_a2, cmap_sky,
        look_direction=(0.35, -1.0, 0.72), zoom=0.88, atom_scale=0.28, spin_len_lat=0.82,
    )
    ax_m.text(
        cryst_xc[0], mid_y0 - 0.02,
        r"$\mathcal{G}_{\mathrm{mag}}$ (N" + "\u00e9" + r"el, $25\;\mathrm{Fe}$)",
        ha="center", va="top", fontsize=7.4, color=C_CHARCOAL,
    )

    # Column b, Row 2
    ax_b2 = fig.add_axes([cryst_x0[1] / FIG_W, mid_y0 / FIG_H, col_w / FIG_W, mid_h / FIG_H])
    hmu.render_local_spin_patch_hofmann(
        ax_b2, xy_b2, sp_b2, cmap_sky,
        bond_max_lat=1.08, look_direction=(0.34, -1.0, 0.74), zoom=0.88, atom_scale=0.28, spin_len_lat=0.82,
    )
    ax_m.text(
        cryst_xc[1], mid_y0 - 0.02,
        r"$\mathcal{G}_{\mathrm{mag}}$ ($\mathrm{fcc(111)}$, $16\;\mathrm{Fe}$)",
        ha="center", va="top", fontsize=7.4, color=C_CHARCOAL,
    )

    # Column c, Row 2
    ax_c2 = fig.add_axes([cryst_x0[2] / FIG_W, mid_y0 / FIG_H, col_w / FIG_W, mid_h / FIG_H])
    xy_c2, sp_c2 = hmu.extract_square_patch(s_bloch, (bloch_cx, bloch_cy), half_span=2)
    hmu.render_local_spin_patch_hofmann(
        ax_c2, xy_c2, sp_c2, cmap_sky,
        look_direction=(0.35, -1.0, 0.72), zoom=0.88, atom_scale=0.28, spin_len_lat=0.82,
    )
    ax_m.text(
        cryst_xc[2], mid_y0 - 0.02,
        r"$\mathcal{G}_{\mathrm{mag}}$ (Bloch, $25\;\mathrm{Fe}$)",
        ha="center", va="top", fontsize=7.4, color=C_CHARCOAL,
    )

    # Column d, Row 2: 4-layer 3D stacked magnetic lattice G_mag (2x2x4 = 16 Fe, zero Ir)
    coords_d2, spins_d2, ml_atoms_full, ml_spins_full, ml_bonds_full = build_multilayer_feir_patch(
        s_slab, center_ij=(10, 10)
    )
    ax_d2 = fig.add_axes([cryst_x0[3] / FIG_W, mid_y0 / FIG_H, col_w / FIG_W, mid_h / FIG_H])
    render_3d_downfolded_graph_hofmann(
        ax_d2, coords_d2, spins_d2, cmap_sky,
        bond_max_ang=3.15, look_direction=(0.40, -1.0, 0.40), zoom=0.84, atom_scale=0.28, spin_len_ang=1.75,
    )
    ax_m.text(
        cryst_xc[3], mid_y0 - 0.02,
        r"$\mathcal{G}_{\mathrm{mag}}$ ($4$-layer, $16$ mag.)",
        ha="center", va="top", fontsize=7.4, color=C_CHARCOAL,
    )

    # Column e, Row 2: Non-coplanar buckled FeP magnetic lattice G_mag (2x1x2 = 16 Fe, zero P)
    fep_atoms_full, fep_spins_full = hmu.build_tb2j_ase_with_spins(
        tb2j_dir / "FeP_exchange.out", s_fep, full_repeat=(4, 4, 4), view_repeat=(2, 1, 2)
    )
    fe_only_indices = [idx for idx, sym in enumerate(fep_atoms_full.get_chemical_symbols()) if sym == "Fe"]
    coords_e2 = fep_atoms_full.get_positions()[fe_only_indices]
    spins_e2 = np.array([fep_spins_full[idx] for idx in fe_only_indices], dtype=np.float64)

    ax_e2 = fig.add_axes([cryst_x0[4] / FIG_W, mid_y0 / FIG_H, col_w / FIG_W, mid_h / FIG_H])
    render_3d_downfolded_graph_hofmann(
        ax_e2, coords_e2, spins_e2, cmap_sky,
        bond_max_ang=3.88, look_direction=(0.42, -1.0, 0.34), zoom=0.85, atom_scale=0.28, spin_len_ang=1.65,
    )
    ax_m.text(
        cryst_xc[4], mid_y0 - 0.02,
        r"$\mathcal{G}_{\mathrm{mag}}$ (buckled, $16\;\mathrm{Fe}$)",
        ha="center", va="top", fontsize=7.4, color=C_CHARCOAL,
    )

    # Bidirectional bridges (Downfold <-> 1:1 3D) across all 5 columns
    for idx in range(5):
        draw_compact_downfold_bridge(ax_m, xc=cryst_xc[idx], y_top=2.20, y_bot=1.88)

    # =========================================================================
    # ROW 3: 1:1 Losslessly Reconstructed Full 3D Crystal Structures C_full
    # =========================================================================
    def add_two_line_bot_label(xc: float, line1: str, line2: str) -> None:
        ax_m.text(xc, bot_y0 - 0.02, line1, ha="center", va="top", fontsize=7.4, color=C_CHARCOAL)
        ax_m.text(xc, bot_y0 - 0.20, line2, ha="center", va="top", fontsize=7.4, color=C_CHARCOAL)

    # Column a, Row 3: 3D C_4v Fe/Ir(001)
    ax_a3 = fig.add_axes([cryst_x0[0] / FIG_W, bot_y0 / FIG_H, col_w / FIG_W, bot_h / FIG_H])
    c4v_atoms, c4v_spins, c4v_bonds = hmu.reconstruct_c4v_bilayer_from_patch(
        s_neel, (neel_cx, neel_cy), half_span=2
    )
    hmu.render_crystal_with_spins_hofmann(
        ax_a3, c4v_atoms, c4v_bonds,
        look_direction=(0.35, -1.0, 0.44), up_vector=(0.0, 0.0, 1.0),
        zoom=0.82, atom_scale=0.30, pbc=False,
        spin_map=c4v_spins, cmap_sky=cmap_sky, spin_len_ang=1.45,
    )
    add_two_line_bot_label(cryst_xc[0], r"3D $C_{4v}$ $\mathrm{Fe/Ir(001)}$", r"($25\;\mathrm{Fe}+16\;\mathrm{Ir}$)")

    # Column b, Row 3: 3D Pd/Fe/Ir(111)
    ax_b3 = fig.add_axes([cryst_x0[1] / FIG_W, bot_y0 / FIG_H, col_w / FIG_W, bot_h / FIG_H])
    pdfe_atoms, pdfe_spins, pdfe_bonds = hmu.reconstruct_pdfeir111_trilayer_from_patch(
        s_pdfe, (pdfe_cx, pdfe_cy), n_side=4
    )
    hmu.render_crystal_with_spins_hofmann(
        ax_b3, pdfe_atoms, pdfe_bonds,
        look_direction=(0.35, -1.0, 0.46), up_vector=(0.0, 0.0, 1.0),
        zoom=0.82, atom_scale=0.30, pbc=False,
        axes_labels=(r"$a_1$", r"$a_2$", r"$[111]$"), axes_italic=False,
        spin_map=pdfe_spins, cmap_sky=cmap_sky, spin_len_ang=1.45,
    )
    add_two_line_bot_label(cryst_xc[1], r"3D $\mathrm{Pd/Fe/Ir(111)}$", r"($16\;\mathrm{Fe}+9\;\mathrm{Pd}+9\;\mathrm{Ir}$)")

    # Column c, Row 3: 3D D_4 chiral trilayer
    ax_c3 = fig.add_axes([cryst_x0[2] / FIG_W, bot_y0 / FIG_H, col_w / FIG_W, bot_h / FIG_H])
    d4_atoms, d4_spins, d4_bonds = hmu.reconstruct_d4_bloch_trilayer_from_patch(
        s_bloch, (bloch_cx, bloch_cy), half_span=2
    )
    hmu.render_crystal_with_spins_hofmann(
        ax_c3, d4_atoms, d4_bonds,
        look_direction=(0.35, -1.0, 0.46), up_vector=(0.0, 0.0, 1.0),
        zoom=0.82, atom_scale=0.29, pbc=False,
        spin_map=d4_spins, cmap_sky=cmap_sky, spin_len_ang=1.45,
    )
    add_two_line_bot_label(cryst_xc[2], r"3D $D_4$ chiral trilayer", r"($25\;\mathrm{Fe}+32\;\mathrm{Ge}$)")

    # Column d, Row 3: 3D 4-layer bulk Bloch-DMI chiral slab (16 magnetic + 12 nonmagnetic spacer sites)
    ax_d3 = fig.add_axes([cryst_x0[3] / FIG_W, bot_y0 / FIG_H, col_w / FIG_W, bot_h / FIG_H])
    hmu.render_crystal_with_spins_hofmann(
        ax_d3, ml_atoms_full, ml_bonds_full,
        look_direction=(0.40, -1.0, 0.36), up_vector=(0.0, 0.0, 1.0),
        zoom=0.80, atom_scale=0.29, pbc=False,
        legend_label_map={"Fe": "Mag.", "Ir": "Spacer"},
        spin_map=ml_spins_full, cmap_sky=cmap_sky, spin_len_ang=1.60,
    )
    add_two_line_bot_label(cryst_xc[3], r"3D $4$-layer chiral slab", r"($16\;\mathrm{mag.}+12\;\mathrm{spacer}$)")

    # Column e, Row 3: 3D non-coplanar orthorhombic helimagnet FeP (16 Fe + 16 P)
    ax_e3 = fig.add_axes([cryst_x0[4] / FIG_W, bot_y0 / FIG_H, col_w / FIG_W, bot_h / FIG_H])
    hmu.render_crystal_with_spins_hofmann(
        ax_e3, fep_atoms_full, [BondSpec(species=("Fe", "P"), max_length=2.48)],
        look_direction=(0.42, -1.0, 0.32), up_vector=(0.0, 0.0, 1.0),
        zoom=0.80, atom_scale=0.30, pbc=False,
        spin_map=fep_spins_full, cmap_sky=cmap_sky, spin_len_ang=1.55,
    )
    add_two_line_bot_label(cryst_xc[4], r"3D non-coplanar $\mathrm{FeP}$", r"($16\;\mathrm{Fe}+16\;\mathrm{P}$)")

    out_pdf = out_dir / "fig11_si_downfolding_reconstruction.pdf"
    out_png = out_dir / "fig11_si_downfolding_reconstruction.png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=600)
    plt.close(fig)
    print("Saved %s and %s" % (out_pdf, out_png))


if __name__ == "__main__":
    main()
