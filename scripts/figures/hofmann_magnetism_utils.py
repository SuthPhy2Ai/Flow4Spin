#!/usr/bin/env python3
"""Unified `ASE + hofmann` Sublattice-Downfolding & Lossless 3D Crystal Reconstruction Toolkit.

Implements the exact physical bijection between:
  (A) Reduced Magnetic-Sublattice Spin Graph G_mag = (V_mag, E_eff)
      where nonmagnetic ligand/substrate/capping sublattices V_nonmag are integrated out
      into 3x3 effective coupling tensors J_ij = J_iso I_3 + [D_ij]_x + Gamma_ij and K_{z,i};
  (B) Full 3D Crystallographic Structure C_full = V_mag U V_nonmag
      where Flow4Spin's converged spin vectors S_hat_i on V_mag are re-embedded 1-to-1
      losslessly onto their exact 3D Wyckoff coordinates alongside V_nonmag.

Ball-and-stick styling rules enforced globally:
1. Chemical bonds: slender solid black lines (`#1A1A1A`, `half_bonds=False`).
2. Unit-cell / supercell borders: slender dashed grey lines (`#7C8798`, `linestyle="dashed"`).
3. Atom spheres & legend dots: frameless (`show_outlines=False`).
4. High-contrast standard crystallographic element palette (`O` red, `Cu` bright blue,
   `P` purple, `Fe` earth-yellow, `S` bright yellow, `Cr` Prussian blue, etc.).
"""

from __future__ import annotations

import math
from pathlib import Path
import re

try:
    from ase import Atoms
    from hofmann import (
        AtomStyle,
        AxesStyle,
        BondSpec,
        COVALENT_RADII,
        CellEdgeStyle,
        LegendStyle,
        PolyhedronSpec,
        RenderStyle,
        StructureScene,
        WidgetCorner,
    )
except ImportError:  # Optional 3D-crystal dependencies; 2D continuous heatmap helpers remain usable without ase/hofmann
    Atoms = None  # type: ignore[assignment,misc]
    AtomStyle = AxesStyle = BondSpec = COVALENT_RADII = CellEdgeStyle = None  # type: ignore[assignment]
    LegendStyle = PolyhedronSpec = RenderStyle = StructureScene = None  # type: ignore[assignment]

    class WidgetCorner:  # type: ignore[no-redef]
        BOTTOM_LEFT = "bottom_left"
        BOTTOM_RIGHT = "bottom_right"
        TOP_LEFT = "top_left"
        TOP_RIGHT = "top_right"
import matplotlib as mpl
import matplotlib.colors as mcolors
from matplotlib.patches import FancyArrowPatch
import numpy as np
from scipy.ndimage import gaussian_filter


CRYSTALLOGRAPHIC_ELEMENT_COLOURS: dict[str, str] = {
    "O":  "#E52B2B",  # Red
    "Cu": "#1E90FF",  # Bright Blue
    "P":  "#8E38EE",  # Purple
    "Fe": "#C68E28",  # Earth Yellow / Ochre
    "S":  "#FFD60A",  # Bright Yellow
    "Cr": "#003B73",  # Prussian Blue
    "Br": "#B45309",  # Warm Bromine Amber-Brown (high contrast vs deep-red spin arrows)
    "Ir": "#24527A",  # Deep Iridium Slate-Blue
    "Pd": "#17A589",  # Palladium Teal
    "Ge": "#2E8B57",  # Germanium Emerald-Sage
    "Bi": "#7E57C2",  # Bismuth Violet
}


def _require_3d_deps() -> None:
    if Atoms is None or StructureScene is None or AtomStyle is None:
        raise ImportError(
            "3D crystallographic rendering requires optional `ase` and `hofmann` packages; "
            "2D continuous heatmap helpers remain usable without them."
        )


def build_crystallographic_atom_styles(atoms: Atoms) -> dict[str, AtomStyle]:
    """Construct high-contrast frameless crystallographic `AtomStyle` map for all species in `atoms`."""
    _require_3d_deps()
    styles: dict[str, AtomStyle] = {}
    for sym in set(atoms.get_chemical_symbols()):
        rad = float(COVALENT_RADII.get(sym, 1.20))
        col = CRYSTALLOGRAPHIC_ELEMENT_COLOURS.get(sym, "#64748B")
        styles[sym] = AtomStyle(radius=rad, colour=col, visible=True)
    return styles


# =============================================================================
# 1. Continuous Heatmap Interpolation (Square & fcc(111) 60-deg Triangular)
# =============================================================================

def upsample_periodic_field(arr: np.ndarray, factor: int = 6, normalize_vec: bool = True) -> np.ndarray:
    """Exact periodic Fourier trigonometric upsampling for smooth seam-free continuous heatmaps."""
    is_2d = arr.ndim == 2
    work = arr[:, :, None] if is_2d else arr
    lx, ly, nc = work.shape
    nx, ny = lx * factor, ly * factor
    out = np.empty((nx, ny, nc), dtype=np.float64)
    hx, hy = lx // 2, ly // 2
    for c in range(nc):
        fk = np.fft.fftshift(np.fft.fft2(work[:, :, c]))
        pad = np.zeros((nx, ny), dtype=np.complex128)
        x0 = nx // 2 - hx
        y0 = ny // 2 - hy
        pad[x0 : x0 + lx, y0 : y0 + ly] = fk
        out[:, :, c] = np.fft.ifft2(np.fft.ifftshift(pad)).real * (factor * factor)
    if normalize_vec and not is_2d:
        nrm = np.clip(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12, None)
        out = out / nrm
    return out[:, :, 0] if is_2d else out


def upsample_nonperiodic_spins(s_grid: np.ndarray, factor: int = 6) -> np.ndarray:
    """Smooth cubic spline upsampling for open/non-periodic strips (e.g. 36x24 spatial gradient strip)."""
    from scipy.ndimage import zoom
    out = np.stack([zoom(s_grid[:, :, c], factor, order=3, mode="nearest") for c in range(3)], axis=-1)
    nrm = np.clip(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12, None)
    return out / nrm


def rasterize_triangular_continuous(
    s_grid: np.ndarray,
    nx_pix: int = 512,
    ny_pix: int = 444,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Evaluate smooth continuous S_z(x, y) in true isotropic fcc(111) crystal space [1-10] x [11-2]."""
    lx, ly, _ = s_grid.shape
    s3_2 = math.sqrt(3.0) / 2.0
    w_phys = float(lx)
    h_phys = float(ly) * s3_2

    xs = np.linspace(0.0, w_phys, nx_pix, endpoint=False)
    ys = np.linspace(0.0, h_phys, ny_pix, endpoint=False)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    v = yy / s3_2
    u = xx - 0.5 * v

    i0 = np.floor(u).astype(np.int64)
    j0 = np.floor(v).astype(np.int64)
    fu = u - i0
    fv = v - j0

    i0_m = i0 % lx
    i1_m = (i0 + 1) % lx
    j0_m = j0 % ly
    j1_m = (j0 + 1) % ly

    s00 = s_grid[i0_m, j0_m]
    s10 = s_grid[i1_m, j0_m]
    s01 = s_grid[i0_m, j1_m]
    s11 = s_grid[i1_m, j1_m]

    lower = (fu + fv) <= 1.0
    w_low = (1.0 - fu - fv)[:, :, None] * s00 + fu[:, :, None] * s10 + fv[:, :, None] * s01
    w_high = (fu + fv - 1.0)[:, :, None] * s11 + (1.0 - fv)[:, :, None] * s10 + (1.0 - fu)[:, :, None] * s01
    s_interp = np.where(lower[:, :, None], w_low, w_high)
    for c in range(3):
        s_interp[:, :, c] = gaussian_filter(s_interp[:, :, c], sigma=1.15, mode="wrap")
    nrm = np.clip(np.linalg.norm(s_interp, axis=-1, keepdims=True), 1e-12, None)
    s_unit = s_interp / nrm
    return s_unit[:, :, 2], (0.0, w_phys, 0.0, h_phys)


# =============================================================================
# 2. Lossless 1-to-1 3D Crystal Reconstruction Builders from Real Spin Patches
# =============================================================================

def extract_square_patch(
    s_grid: np.ndarray,
    center_ij: tuple[int, int],
    half_span: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract an exact `(2*half_span+1)^2` magnetic-sublattice patch `(coords_xy, spins_3d)`."""
    lx, ly, _ = s_grid.shape
    cx, cy = center_ij
    coords_xy, spins_sub = [], []
    for ix in range(-half_span, half_span + 1):
        for iy in range(-half_span, half_span + 1):
            coords_xy.append([float(ix + half_span), float(iy + half_span)])
            spins_sub.append(s_grid[(cx + ix) % lx, (cy + iy) % ly])
    return np.array(coords_xy, dtype=np.float64), np.array(spins_sub, dtype=np.float64)


def extract_fcc111_rhombus_patch(
    s_grid: np.ndarray,
    center_xy_phys: tuple[float, float],
    n_side: int = 4,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Extract an exact `n_side x n_side` oblique fcc(111) rhombus patch around `center_xy_phys`."""
    lx, ly, _ = s_grid.shape
    s3_2 = math.sqrt(3.0) / 2.0
    cx_p, cy_p = center_xy_phys
    j_c = int(round(cy_p / s3_2)) % ly
    i_c = int(round(cx_p - 0.5 * j_c)) % lx
    half = n_side // 2
    i_0 = i_c - half
    j_0 = j_c - half

    coords_xy, spins_sub = [], []
    for di in range(n_side):
        for dj in range(n_side):
            xp = float(di) + 0.5 * float(dj)
            yp = s3_2 * float(dj)
            coords_xy.append([xp, yp])
            spins_sub.append(s_grid[(i_0 + di) % lx, (j_0 + dj) % ly])
    return np.array(coords_xy, dtype=np.float64), np.array(spins_sub, dtype=np.float64), (i_0, j_0)


def reconstruct_c4v_bilayer_from_patch(
    s_grid: np.ndarray,
    center_ij: tuple[int, int],
    half_span: int = 2,
) -> tuple[Atoms, dict[int, np.ndarray], list[BondSpec]]:
    """Losslessly re-embed a real `(2*half_span+1)^2` converged spin patch onto a 3D C_4v `Fe/Ir(001)` crystal.

    Every single predicted spin S_hat_{ix,iy} maps 1-to-1 onto its exact 3D top-monolayer Fe atom
    at (ix*a, iy*a, z_Fe), bonded to the underlying 4-fold hollow nonmagnetic 5d Ir(001) substrate!
    """
    _require_3d_deps()
    a_lat = 2.72
    dz = 1.90
    m_side = 2 * half_span + 1
    lx, ly, _ = s_grid.shape
    cx, cy = center_ij

    syms: list[str] = []
    pos: list[list[float]] = []
    spin_map: dict[int, np.ndarray] = {}

    # Nonmagnetic 5d heavy-metal (001) 4-fold hollow substrate sublattice (downfolded during inference)
    for ix in range(m_side - 1):
        for iy in range(m_side - 1):
            syms.append("Ir")
            pos.append([(ix + 1.0) * a_lat, (iy + 1.0) * a_lat, 0.70])

    # Active magnetic monolayer sublattice: 1-to-1 lossless re-embedding of converged S_hat_{ix,iy}
    for ix in range(m_side):
        for iy in range(m_side):
            cur_id = len(syms)
            syms.append("Fe")
            pos.append([(ix + 0.5) * a_lat, (iy + 0.5) * a_lat, 0.70 + dz])
            sv = s_grid[(cx + ix - half_span) % lx, (cy + iy - half_span) % ly]
            spin_map[cur_id] = sv / max(float(np.linalg.norm(sv)), 1e-12)

    span_xy = m_side * a_lat
    cell = np.array([[span_xy, 0.0, 0.0], [0.0, span_xy, 0.0], [0.0, 0.0, dz + 1.45]], dtype=np.float64)
    atoms = Atoms(symbols=syms, positions=np.array(pos, dtype=np.float64), cell=cell, pbc=True)
    bonds = [
        BondSpec(species=("Fe", "Fe"), max_length=2.85),
        BondSpec(species=("Fe", "Ir"), max_length=2.82),
    ]
    return atoms, spin_map, bonds


def reconstruct_pdfeir111_trilayer_from_patch(
    s_grid: np.ndarray,
    center_xy_phys: tuple[float, float],
    n_side: int = 4,
) -> tuple[Atoms, dict[int, np.ndarray], list[BondSpec]]:
    """Losslessly re-embed a real `n_side x n_side` converged Pd/Fe/Ir(111) spin patch into the 3D ABC trilayer.

    - Bottom A-site monolayer: nonmagnetic Ir(111) substrate (z = 0.75 A)
    - Middle B-site monolayer: magnetic Fe atoms (z = 2.80 A) carrying 1-to-1 converged Flow4Spin spins S_hat
    - Top C-site monolayer: nonmagnetic Pd capping layer (z = 4.80 A)
    """
    _require_3d_deps()
    a_nn = 2.715  # 3.84 / sqrt(2) fcc(111) in-plane NN spacing
    s3_2 = math.sqrt(3.0) / 2.0
    a1 = np.array([a_nn, 0.0, 0.0])
    a2 = np.array([0.5 * a_nn, s3_2 * a_nn, 0.0])

    _, spins_sub, _ = extract_fcc111_rhombus_patch(s_grid, center_xy_phys, n_side=n_side)

    syms: list[str] = []
    pos: list[np.ndarray] = []
    spin_map: dict[int, np.ndarray] = {}

    # fcc(111) ABC stacking shifts inside interior of the n_side x n_side rhombus:
    # B-site (middle magnetic Fe): integer (di, dj) in [0..n_side-1]^2
    # A-site (bottom Ir(111)):     (di + 1/3, dj + 1/3) for di, dj in [0..n_side-2]^2
    # C-site (top Pd overlayer):   (di + 2/3, dj + 2/3) for di, dj in [-1..n_side-2]^2 clipped to rhombus
    for di in range(n_side - 1):
        for dj in range(n_side - 1):
            p_ir = (di + 0.5 + 1.0 / 3.0) * a1 + (dj + 0.5 + 1.0 / 3.0) * a2 + np.array([0.0, 0.0, 0.75])
            syms.append("Ir")
            pos.append(p_ir)

    idx_s = 0
    for di in range(n_side):
        for dj in range(n_side):
            cur_id = len(syms)
            p_fe = (float(di) + 0.5) * a1 + (float(dj) + 0.5) * a2 + np.array([0.0, 0.0, 2.80])
            syms.append("Fe")
            pos.append(p_fe)
            sv = spins_sub[idx_s]
            spin_map[cur_id] = sv / max(float(np.linalg.norm(sv)), 1e-12)
            idx_s += 1

    for di in range(n_side - 1):
        for dj in range(n_side - 1):
            p_pd = (di + 0.5 + 2.0 / 3.0) * a1 + (dj + 0.5 + 2.0 / 3.0) * a2 + np.array([0.0, 0.0, 4.80])
            syms.append("Pd")
            pos.append(p_pd)

    cell = np.array([n_side * a1, n_side * a2, np.array([0.0, 0.0, 5.55])], dtype=np.float64)
    atoms = Atoms(symbols=syms, positions=np.array(pos, dtype=np.float64), cell=cell, pbc=True)
    bonds = [
        BondSpec(species=("Fe", "Fe"), max_length=2.85),
        BondSpec(species=("Fe", "Ir"), max_length=2.75),
        BondSpec(species=("Fe", "Pd"), max_length=2.75),
    ]
    return atoms, spin_map, bonds


def reconstruct_d4_bloch_trilayer_from_patch(
    s_grid: np.ndarray,
    center_ij: tuple[int, int],
    half_span: int = 2,
) -> tuple[Atoms, dict[int, np.ndarray], list[BondSpec]]:
    """Losslessly re-embed a real `(2*half_span+1)^2` Bloch helical patch into a 3D D_4 chiral trilayer.

    Enantiomorphically twisted upper/lower nonmagnetic Ge ligands around the B=1 square Fe monolayer
    preserve C_2 rotation axes along [100] and [010] bonds while breaking all vertical/horizontal mirrors
    (point group D_4), generating longitudinal Bloch DMI D_ij = D r_hat_ij (Moriya Rule 4) with strict
    1-to-1 lossless atomic correspondence between the 2D node graph and the 3D crystal!
    """
    _require_3d_deps()
    a_lat = 2.76
    dz_lig = 1.62
    d_perp = 0.42 * a_lat
    m_side = 2 * half_span + 1
    lx, ly, _ = s_grid.shape
    cx, cy = center_ij

    syms: list[str] = []
    pos: list[list[float]] = []
    spin_map: dict[int, np.ndarray] = {}
    z_mid = 2.25

    # Enantiomorphic D_4 upper/lower nonmagnetic Ge coordination sites
    for ix in range(m_side - 1):
        for iy in range(m_side - 1):
            # Lower chiral bridge site (-z_lig) & upper chiral bridge site (+z_lig), twisted by C_2 along bonds
            syms.append("Ge")
            pos.append([(ix + 0.5 + 0.34) * a_lat, (iy + 0.5 + 0.66) * a_lat, z_mid - dz_lig])
            syms.append("Ge")
            pos.append([(ix + 0.5 + 0.66) * a_lat, (iy + 0.5 + 0.34) * a_lat, z_mid + dz_lig])
    del d_perp

    # Middle B=1 magnetic Fe monolayer: 1-to-1 lossless re-embedding of converged Bloch wall spins
    for ix in range(m_side):
        for iy in range(m_side):
            cur_id = len(syms)
            syms.append("Fe")
            pos.append([(ix + 0.5) * a_lat, (iy + 0.5) * a_lat, z_mid])
            sv = s_grid[(cx + ix - half_span) % lx, (cy + iy - half_span) % ly]
            spin_map[cur_id] = sv / max(float(np.linalg.norm(sv)), 1e-12)

    span_xy = m_side * a_lat
    cell = np.array([[span_xy, 0.0, 0.0], [0.0, span_xy, 0.0], [0.0, 0.0, 2.0 * z_mid]], dtype=np.float64)
    atoms = Atoms(symbols=syms, positions=np.array(pos, dtype=np.float64), cell=cell, pbc=True)
    bonds = [
        BondSpec(species=("Fe", "Fe"), max_length=2.85),
        BondSpec(species=("Fe", "Ge"), max_length=2.68),
    ]
    return atoms, spin_map, bonds


# =============================================================================
# 3. First-Principles TB2J Crystal Builders (Exact 1-to-1 3D Sublattice Bijection)
# =============================================================================

def parse_tb2j_unitcell(exchange_out_path: str | Path) -> tuple[Atoms, list[str], dict[int, str]]:
    """Parse TB2J *_exchange.out into an `ase.Atoms` unit cell + labels + sublattice index map."""
    _require_3d_deps()
    lines = Path(exchange_out_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    cell = np.zeros((3, 3), dtype=np.float64)
    labels: list[str] = []
    symbols: list[str] = []
    positions: list[list[float]] = []

    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("Cell (Angstrom):"):
            for r in range(3):
                cell[r] = [float(x) for x in lines[i + 1 + r].split()[:3]]
            i += 4
            continue
        if s.startswith("Atoms:"):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("Atom"):
                i += 1
            i += 1
            while i < len(lines):
                row = lines[i].strip()
                if not row or row.startswith("Total") or row.startswith("==="):
                    break
                parts = row.split()
                if len(parts) >= 4:
                    lbl = parts[0]
                    m_sym = re.match(r"^([A-Z][a-z]?)", lbl)
                    if m_sym:
                        labels.append(lbl)
                        symbols.append(m_sym.group(1))
                        positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
                i += 1
            continue
        i += 1

    text = "\n".join(lines)
    hdr = re.compile(
        r"^\s*([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s+\(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\)\s+([+-]?\d+(?:\.\d+)?)"
    )
    atom_to_idx: dict[str, int] = {}
    for blk in text.split("----------------------------------------------------------------------------------------"):
        bl = [ln.strip() for ln in blk.strip().splitlines() if ln.strip()]
        if bl:
            m = hdr.match(bl[0])
            if m:
                for nm in (m.group(1), m.group(2)):
                    if nm not in atom_to_idx:
                        atom_to_idx[nm] = len(atom_to_idx)
    b_to_name = {idx: nm for nm, idx in atom_to_idx.items()}
    atoms = Atoms(symbols=symbols, positions=np.array(positions, dtype=np.float64), cell=cell, pbc=True)
    return atoms, labels, b_to_name


def build_tb2j_ase_with_spins(
    exchange_out_path: str | Path,
    spin_array: np.ndarray,
    full_repeat: tuple[int, int, int],
    view_repeat: tuple[int, int, int] = (1, 1, 1),
    monolayer_z_centered: bool = False,
) -> tuple[Atoms, dict[int, np.ndarray]]:
    """Losslessly re-embed Flow4Spin's converged 3D sublattice spins S_{R,b} into the full TB2J crystal."""
    _require_3d_deps()
    base_atoms, labels, b_to_name = parse_tb2j_unitcell(exchange_out_path)
    cell = np.asarray(base_atoms.cell, dtype=np.float64)
    inv_cell = np.linalg.inv(cell)
    rx_f, ry_f, rz_f = full_repeat
    b_count = len(b_to_name)

    s_norm = np.asarray(spin_array, dtype=np.float64).copy()
    s_norm /= np.clip(np.linalg.norm(s_norm, axis=-1, keepdims=True), 1e-12, None)
    s_grid = s_norm.reshape(rx_f, ry_f, rz_f, b_count, 3)
    name_to_b = {v: k for k, v in b_to_name.items()}

    vx, vy, vz = view_repeat
    syms_out: list[str] = []
    pos_out: list[np.ndarray] = []
    spin_map: dict[int, np.ndarray] = {}
    site_cell_b: dict[int, tuple[int, int, int, int]] = {}

    raw_pos = base_atoms.get_positions()
    raw_syms = base_atoms.get_chemical_symbols()

    for ix in range(vx):
        for iy in range(vy):
            for iz in range(vz):
                for lbl, sym, cart in zip(labels, raw_syms, raw_pos):
                    frac_raw = cart @ inv_cell
                    if monolayer_z_centered:
                        f_shifted = frac_raw.copy()
                        f_shifted[2] += 0.5
                        c_shift = np.floor(f_shifted + 1e-5).astype(int)
                        frac_01 = f_shifted - c_shift
                        iz_orig_shift = int(math.floor(frac_raw[2] + 1e-5))
                        if abs(frac_01[2] - 0.5) > 0.23:
                            continue
                        f_vec = np.array([frac_01[0] + ix, frac_01[1] + iy, frac_01[2]])
                        p3 = f_vec @ cell
                        c_shift_spin = (int(c_shift[0]), int(c_shift[1]), iz_orig_shift)
                    else:
                        c_shift = np.floor(frac_raw + 1e-5).astype(int)
                        frac_01 = frac_raw - c_shift
                        f_vec = np.array([frac_01[0] + ix, frac_01[1] + iy, frac_01[2] + iz])
                        p3 = f_vec @ cell
                        c_shift_spin = (int(c_shift[0]), int(c_shift[1]), int(c_shift[2]))
                    cur_id = len(syms_out)
                    syms_out.append(sym)
                    pos_out.append(p3)
                    if lbl in name_to_b:
                        b_id = name_to_b[lbl]
                        r0_x = (ix - c_shift_spin[0]) % rx_f
                        r0_y = (iy - c_shift_spin[1]) % ry_f
                        r0_z = (iz - c_shift_spin[2]) % rz_f
                        sv = s_grid[r0_x, r0_y, r0_z, b_id]
                        spin_map[cur_id] = sv.copy()
                        site_cell_b[cur_id] = (r0_x, r0_y, r0_z, b_id)

    view_cell = np.array([vx * cell[0], vy * cell[1], vz * cell[2]], dtype=np.float64)
    pos_arr = np.array(pos_out, dtype=np.float64)
    out_atoms = Atoms(symbols=syms_out, positions=pos_arr, cell=view_cell, pbc=True)
    out_atoms.info["tb2j_spin_lattice"] = {
        "inv_prim_cell": inv_cell,
        "s_grid": s_grid,
        "orig_positions": pos_arr.copy(),
        "site_cell_b": site_cell_b,
    }
    return out_atoms, spin_map


# =============================================================================
# 4. Hofmann Frameless Ball-and-Stick + Exact 3D Spin-Vector Helpers
# =============================================================================

SPIN_ARROW_DEEP_RED = "#9B1C1C"


def overlay_hofmann_3d_spins(
    ax: mpl.axes.Axes,
    scene: StructureScene,
    atoms: Atoms,
    spin_map: dict[int, np.ndarray],
    cmap_sky: mcolors.Colormap | None = None,
    *,
    render_style: RenderStyle | None = None,
    spin_len_ang: float = 1.55,
    tail_frac: float = 0.35,
    head_len: float = 2.45,
    head_wid: float = 1.48,
    lw_main: float = 0.95,
) -> None:
    """Project and draw 3D magnetic moment arrows S_i in unified deep red (`#9B1C1C`, no temperature scale).

    When `render_style.pbc` is True, reproduces `hofmann`'s exact `RenderingSet` (including `pbc_padding`
    cell-boundary image atoms) and maps every periodic-image magnetic site to its exact supercell-translated
    spin vector `s_grid[(r_0 + delta_r) mod L_sc, b]` so 100% of visible magnetic atoms carry arrows.
    """
    _require_3d_deps()
    del cmap_sky
    arrow_targets: list[tuple[np.ndarray, np.ndarray]] = []
    frame = scene.frames[0]

    if render_style is not None and render_style.pbc and frame.lattice is not None:
        from hofmann.construction.bonds import compute_bonds
        from hofmann.construction.rendering_set import build_rendering_set, deduplicate_molecules

        pbonds = compute_bonds(scene.species, frame.coords, scene.bond_specs, lattice=frame.lattice)
        rset = build_rendering_set(
            scene.species,
            frame.coords,
            pbonds,
            scene.bond_specs,
            frame.lattice,
            max_recursive_depth=render_style.max_recursive_depth,
            pbc_padding=render_style.pbc_padding,
            polyhedra_specs=scene.polyhedra,
        )
        if render_style.deduplicate_molecules:
            rset = deduplicate_molecules(rset, frame.lattice)

        lat_meta = atoms.info.get("tb2j_spin_lattice")
        for p_c, src_raw in zip(rset.coords, rset.source_indices):
            src_idx = int(src_raw)
            if src_idx not in spin_map:
                continue
            if lat_meta is not None and src_idx in lat_meta["site_cell_b"]:
                inv_prim = lat_meta["inv_prim_cell"]
                s_grid = lat_meta["s_grid"]
                rx_f, ry_f, rz_f = s_grid.shape[:3]
                orig_p = lat_meta["orig_positions"][src_idx]
                d_int = np.rint((p_c - orig_p) @ inv_prim).astype(int)
                r0_x, r0_y, r0_z, b_id = lat_meta["site_cell_b"][src_idx]
                sv_raw = s_grid[
                    (r0_x + int(d_int[0])) % rx_f,
                    (r0_y + int(d_int[1])) % ry_f,
                    (r0_z + int(d_int[2])) % rz_f,
                    b_id,
                ]
            else:
                sv_raw = spin_map[src_idx]
            arrow_targets.append((np.asarray(p_c, dtype=np.float64), np.asarray(sv_raw, dtype=np.float64)))
    else:
        pos_3d = frame.coords if len(frame.coords) == len(atoms) else atoms.get_positions()
        for idx, sv_raw in spin_map.items():
            if idx < len(pos_3d):
                arrow_targets.append((np.asarray(pos_3d[idx], dtype=np.float64), np.asarray(sv_raw, dtype=np.float64)))

    arrow_items = []
    for p_c, sv in arrow_targets:
        nrm = float(np.linalg.norm(sv))
        if nrm < 1e-8:
            continue
        sv_u = sv / nrm
        p_0 = p_c - tail_frac * spin_len_ang * sv_u
        p_1 = p_c + (1.0 - tail_frac) * spin_len_ang * sv_u
        xy_pair, depths, _ = scene.view.project(np.vstack([p_0, p_1]))
        arrow_items.append((float(depths.mean()), xy_pair[0], xy_pair[1]))

    arrow_items.sort(key=lambda t: t[0])
    for rk, (_, xy0, xy1) in enumerate(arrow_items):
        dx_a = float(xy1[0] - xy0[0])
        dy_a = float(xy1[1] - xy0[1])
        len_2d = math.hypot(dx_a, dy_a)
        if len_2d < 0.08:
            # Ensure even an almost camera-aligned spin renders a visible tip rather than vanishing
            ux, uy = (dx_a / len_2d, dy_a / len_2d) if len_2d > 1e-9 else (0.0, 1.0)
            xm, ym = 0.5 * (float(xy0[0]) + float(xy1[0])), 0.5 * (float(xy0[1]) + float(xy1[1]))
            xy0 = np.array([xm - 0.04 * ux, ym - 0.04 * uy])
            xy1 = np.array([xm + 0.04 * ux, ym + 0.04 * uy])
        zo = 15.0 + 0.02 * rk
        ax.add_patch(
            FancyArrowPatch(
                (float(xy0[0]), float(xy0[1])),
                (float(xy1[0]), float(xy1[1])),
                arrowstyle=f"-|>,head_length={head_len + 0.38:.2f},head_width={head_wid + 0.32:.2f}",
                mutation_scale=1.0,
                color="#1F2933",
                lw=lw_main + 0.60,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=zo,
                clip_on=False,
            )
        )
        ax.add_patch(
            FancyArrowPatch(
                (float(xy0[0]), float(xy0[1])),
                (float(xy1[0]), float(xy1[1])),
                arrowstyle=f"-|>,head_length={head_len:.2f},head_width={head_wid:.2f}",
                mutation_scale=1.0,
                color=SPIN_ARROW_DEEP_RED,
                lw=lw_main,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=zo + 0.005,
                clip_on=False,
            )
        )


def render_crystal_with_spins_hofmann(
    ax: mpl.axes.Axes,
    atoms: Atoms,
    bond_specs: list[BondSpec],
    *,
    polyhedra: list[PolyhedronSpec] | None = None,
    look_direction: tuple[float, float, float] = (0.35, -1.0, 0.42),
    up_vector: tuple[float, float, float] = (0.0, 0.0, 1.0),
    zoom: float = 0.88,
    atom_scale: float = 0.36,
    bond_scale: float = 1.0,
    pbc: bool = True,
    show_cell: bool = True,
    show_axes: bool = True,
    axes_labels: tuple[str, str, str] = ("a", "b", "c"),
    axes_italic: bool = True,
    axes_corner: WidgetCorner = WidgetCorner.BOTTOM_LEFT,
    axes_font_size: float = 9.5,
    show_legend: bool = True,
    legend_corner: WidgetCorner = WidgetCorner.BOTTOM_RIGHT,
    legend_font_size: float = 9.5,
    legend_label_map: dict[str, str] | None = None,
    spin_map: dict[int, np.ndarray] | None = None,
    cmap_sky: mcolors.Colormap | None = None,
    spin_len_ang: float = 1.55,
) -> StructureScene:
    """Render frameless crystallographic ball-and-stick model with thin black bonds & grey dashed cell."""
    _require_3d_deps()
    del polyhedra, bond_scale
    ax.set_facecolor("white")

    norm_bonds = [
        BondSpec(
            species=b.species,
            max_length=b.max_length,
            min_length=b.min_length,
            radius=0.030,
            colour="#1A1A1A",
            complete=b.complete,
            recursive=b.recursive,
        )
        for b in bond_specs
    ]
    atom_styles = build_crystallographic_atom_styles(atoms)

    scene = StructureScene.from_ase(atoms, norm_bonds, atom_styles=atom_styles)
    scene.view.look_along(list(look_direction), up=list(up_vector))
    scene.view.zoom = zoom

    style = RenderStyle(
        atom_scale=atom_scale,
        bond_scale=1.0,
        half_bonds=False,
        bond_colour="#1A1A1A",
        show_polyhedra=False,
        show_outlines=False,
        atom_outline_width=0.0,
        bond_outline_width=0.0,
        pbc=pbc,
        show_cell=show_cell,
        cell_style=CellEdgeStyle(colour="#7C8798", line_width=0.58, linestyle="dashed"),
        show_axes=show_axes,
        axes_style=AxesStyle(
            colours=("#475569", "#475569", "#475569"),
            labels=axes_labels,
            font_size=axes_font_size,
            italic=axes_italic,
            arrow_length=0.13,
            line_width=0.80,
            corner=axes_corner,
            margin=0.13,
        ),
        show_legend=show_legend,
        legend_style=LegendStyle(
            corner=legend_corner,
            margin=0.12,
            font_size=legend_font_size,
            circle_radius=3.5,
            spacing=2.2,
            label_gap=4.2,
        ),
    )
    scene.render_mpl(ax=ax, style=style)

    if legend_label_map:
        for txt in ax.texts:
            raw_t = txt.get_text().strip()
            if raw_t in legend_label_map:
                txt.set_text(legend_label_map[raw_t])

    if spin_map is not None:
        overlay_hofmann_3d_spins(
            ax, scene, atoms, spin_map, cmap_sky, render_style=style, spin_len_ang=spin_len_ang
        )
    return scene


def render_local_spin_patch_hofmann(
    ax: mpl.axes.Axes,
    coords_xy_lat: np.ndarray,
    spins_3d: np.ndarray,
    cmap_sky: mcolors.Colormap,
    *,
    species: str = "Fe",
    a_ang: float = 2.72,
    bond_max_lat: float = 1.08,
    look_direction: tuple[float, float, float] = (0.35, -1.0, 0.56),
    up_vector: tuple[float, float, float] = (0.0, 0.0, 1.0),
    zoom: float = 0.90,
    atom_scale: float = 0.28,
    spin_len_lat: float = 0.80,
) -> StructureScene:
    """Render the downfolded magnetic-sublattice node graph G_mag (frameless magnetic nodes + effective edges)."""
    _require_3d_deps()
    ax.set_facecolor("white")
    n_sites = len(coords_xy_lat)
    pos_3d = np.zeros((n_sites, 3), dtype=np.float64)
    pos_3d[:, 0] = coords_xy_lat[:, 0] * a_ang
    pos_3d[:, 1] = coords_xy_lat[:, 1] * a_ang

    atoms = Atoms(symbols=[species] * n_sites, positions=pos_3d, pbc=False)
    atom_styles = build_crystallographic_atom_styles(atoms)
    scene = StructureScene.from_ase(
        atoms,
        [BondSpec(species=(species, species), max_length=bond_max_lat * a_ang, colour="#1A1A1A", radius=0.026)],
        atom_styles=atom_styles,
    )
    scene.view.look_along(list(look_direction), up=list(up_vector))
    scene.view.zoom = zoom

    style = RenderStyle(
        atom_scale=min(atom_scale, 0.28),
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
    overlay_hofmann_3d_spins(
        ax,
        scene,
        atoms,
        spin_map,
        cmap_sky,
        spin_len_ang=spin_len_lat * a_ang,
        tail_frac=0.22,
        head_len=2.25,
        head_wid=1.38,
        lw_main=0.88,
    )
    return scene
