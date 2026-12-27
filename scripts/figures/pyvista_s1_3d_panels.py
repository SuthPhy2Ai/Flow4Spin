#!/usr/bin/env python3
"""Pure-Python PyVista 3D Heatmaps for Row 1 (Columns d & e) of SI Figure S1.

Renders clean, zero-clutter 3D micromagnetic spin-field heatmaps using native PyVista (VTK)
with the unified manuscript diverging S_z colormap (`sky_div`) and dashed 3D extraction prisms
matching the 2D dashed extraction windows of Columns a-c:
- `img_d_top` (Column d, Row 1): 4-layer 3D chiral magnet slab (20x20x4, r_z = 4, N = 1,600)
  clipped-volume S_z(x,y,z) heatmap + Marching-Cubes S_z = 0 skyrmion-tube isosurface + dashed
  3x3x4 extraction prism around the central skyrmion tube.
- `img_e_top` (Column e, Row 1): Non-coplanar orthorhombic FeP (4x4x4, B = 4, N = 256)
  3D volumetric cutaway S_z(x,y,z) heatmap + 5 curvilinear buckled StructuredGrid atomic-sheet
  heatmaps (Delta z = 0.58 A) + dashed 2x1x2 extraction prism.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re

import matplotlib.colors as mcolors
import numpy as np

SKY_DIV_COLORS = ["#00468B", "#6BA3D6", "#F8FAFC", "#E58A54", "#A61C1C"]
SKY_DIV_CMAP = mcolors.LinearSegmentedColormap.from_list("sky_div", SKY_DIV_COLORS, N=256)


def upsample_periodic_xy(arr: np.ndarray, factor: int = 6) -> np.ndarray:
    """Exact 2D periodic Fourier trigonometric interpolation on (Lx, Ly, C)."""
    lx, ly, nc = arr.shape
    nx, ny = lx * factor, ly * factor
    out = np.empty((nx, ny, nc), dtype=np.float64)
    hx, hy = lx // 2, ly // 2
    for c in range(nc):
        fk = np.fft.fftshift(np.fft.fft2(arr[:, :, c]))
        pad = np.zeros((nx, ny), dtype=np.complex128)
        pad[nx // 2 - hx : nx // 2 - hx + lx, ny // 2 - hy : ny // 2 - hy + ly] = fk
        out[:, :, c] = np.fft.ifft2(np.fft.ifftshift(pad)).real * (factor * factor)
    return out


def crop_white_margins(img: np.ndarray, pad: int = 14) -> np.ndarray:
    """Crop pure-white border around an off-screen PyVista render with uniform small padding."""
    gray = img[..., :3].min(axis=-1)
    mask = gray < 252
    if not np.any(mask):
        return img
    ys, xs = np.where(mask)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(img.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(img.shape[1], int(xs.max()) + pad + 1)
    return img[y0:y1, x0:x1]


def parse_tb2j_fep_supercell(
    exchange_out_path: Path, spin_array: np.ndarray, full_repeat: tuple[int, int, int] = (4, 4, 4)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse FeP_exchange.out and return primitive cell (3,3), 256 Fe positions, and 256 Fe spins."""
    lines = exchange_out_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    cell = np.zeros((3, 3), dtype=np.float64)
    labels, positions = [], []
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
                if len(parts) >= 4 and re.match(r"^([A-Z][a-z]?)", parts[0]):
                    labels.append(parts[0])
                    positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
                i += 1
            continue
        i += 1

    text = "\n".join(lines)
    hdr = re.compile(r"^\s*([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s+\(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\)")
    atom_to_idx: dict[str, int] = {}
    for blk in text.split("----------------------------------------------------------------------------------------"):
        bl = [ln.strip() for ln in blk.strip().splitlines() if ln.strip()]
        if bl:
            m = hdr.match(bl[0])
            if m:
                for nm in (m.group(1), m.group(2)):
                    if nm not in atom_to_idx:
                        atom_to_idx[nm] = len(atom_to_idx)

    rx_f, ry_f, rz_f = full_repeat
    b_count = len(atom_to_idx)
    s_norm = np.asarray(spin_array, dtype=np.float64).copy()
    s_norm /= np.clip(np.linalg.norm(s_norm, axis=-1, keepdims=True), 1e-12, None)
    s_grid = s_norm.reshape(rx_f, ry_f, rz_f, b_count, 3)

    inv_cell = np.linalg.inv(cell)
    fe_pos, fe_s = [], []
    for ix in range(rx_f):
        for iy in range(ry_f):
            for iz in range(rz_f):
                for lbl, cart in zip(labels, positions):
                    if lbl not in atom_to_idx:
                        continue
                    frac_raw = np.einsum("i,ij->j", np.asarray(cart, dtype=np.float64), inv_cell)
                    c_shift = np.floor(frac_raw + 1e-5).astype(int)
                    frac_01 = frac_raw - c_shift
                    p3 = np.einsum(
                        "i,ij->j",
                        np.array([frac_01[0] + ix, frac_01[1] + iy, frac_01[2] + iz], dtype=np.float64),
                        cell,
                    )
                    b_id = atom_to_idx[lbl]
                    sv = s_grid[(ix - c_shift[0]) % rx_f, (iy - c_shift[1]) % ry_f, (iz - c_shift[2]) % rz_f, b_id]
                    fe_pos.append(p3)
                    fe_s.append(sv)
    return cell, np.array(fe_pos), np.array(fe_s)


def evaluate_fep_smooth_3d(
    pts_query: np.ndarray,
    fe_pos: np.ndarray,
    fe_spins: np.ndarray,
    super_cell: np.ndarray,
    sigma_xy: float = 1.85,
    sigma_z: float = 0.88,
) -> np.ndarray:
    """Periodic anisotropic 3D Gaussian kernel evaluation of spin vector S(R) over all 256 Fe sites."""
    inv_sc = np.linalg.inv(super_cell)
    q_flat = np.ascontiguousarray(pts_query.reshape(-1, 3), dtype=np.float64)
    fe_pos_c = np.ascontiguousarray(fe_pos, dtype=np.float64)
    fe_spins_c = np.ascontiguousarray(fe_spins, dtype=np.float64)
    f_q = np.einsum("ij,jk->ik", q_flat, inv_sc)
    f_fe = np.einsum("ij,jk->ik", fe_pos_c, inv_sc)
    out_s = np.empty((len(q_flat), 3), dtype=np.float64)
    inv_2xy = 0.5 / (sigma_xy * sigma_xy)
    inv_2z = 0.5 / (sigma_z * sigma_z)
    chunk = 1024
    for st in range(0, len(q_flat), chunk):
        ed = min(st + chunk, len(q_flat))
        df = f_q[st:ed, None, :] - f_fe[None, :, :]
        df -= np.rint(df)
        dcart = np.einsum("ijk,kl->ijl", df, super_cell)
        r2 = (dcart[..., 0] ** 2 + dcart[..., 1] ** 2) * inv_2xy + (dcart[..., 2] ** 2) * inv_2z
        w = np.exp(-np.clip(r2, 0.0, 60.0))
        s_raw = np.einsum("ij,jk->ik", w, fe_spins_c) / np.clip(w.sum(axis=-1, keepdims=True), 1e-12, None)
        out_s[st:ed] = s_raw
    return out_s.reshape(*pts_query.shape[:-1], 3)


def render_row1_pyvista_3d_heatmaps(
    s_slab: np.ndarray,
    tb2j_fep: Path,
    s_fep: np.ndarray,
    *,
    include_extraction_prism: bool = True,
) -> dict[str, np.ndarray]:
    """Render Row-1 3D heatmaps (`img_d_top` & `img_e_top`) via pure-Python off-screen PyVista."""
    import pyvista as pv
    from scipy.interpolate import CubicSpline

    pv.OFF_SCREEN = True
    pv.set_plot_theme("document")

    def new_plotter(win_size: tuple[int, int] = (1500, 1450)) -> pv.Plotter:
        pl = pv.Plotter(off_screen=True, window_size=list(win_size), lighting="light kit")
        pl.set_background("white")
        try:
            pl.enable_anti_aliasing("ssaa")
        except Exception:
            pl.enable_anti_aliasing("msaa")
        return pl

    def add_extraction_prism(
        pl: pv.Plotter, bounds: tuple[float, float, float, float, float, float], density: float = 1.6
    ) -> None:
        """Draw crisp white-haloed dark-charcoal dashed 3D extraction prism matching 2D extraction boxes."""
        x0, x1, y0, y1, z0, z1 = bounds
        edges = [
            ((x0, y0, z0), (x1, y0, z0)), ((x1, y0, z0), (x1, y1, z0)),
            ((x1, y1, z0), (x0, y1, z0)), ((x0, y1, z0), (x0, y0, z0)),
            ((x0, y0, z1), (x1, y0, z1)), ((x1, y0, z1), (x1, y1, z1)),
            ((x1, y1, z1), (x0, y1, z1)), ((x0, y1, z1), (x0, y0, z1)),
            ((x0, y0, z0), (x0, y0, z1)), ((x1, y0, z0), (x1, y0, z1)),
            ((x1, y1, z0), (x1, y1, z1)), ((x0, y1, z0), (x0, y1, z1)),
        ]
        full_pts, full_lines, f_idx = [], [], 0
        dash_pts, dash_lines, d_idx = [], [], 0
        for p_start, p_end in edges:
            p0, p1 = np.asarray(p_start, dtype=np.float64), np.asarray(p_end, dtype=np.float64)
            full_pts.extend([p0, p1])
            full_lines.extend([2, f_idx, f_idx + 1])
            f_idx += 2
            nd = max(5, int(round(float(np.linalg.norm(p1 - p0)) * density)))
            if nd % 2 == 0:
                nd += 1
            ts = np.linspace(0.0, 1.0, nd + 1)
            for k in range(0, nd, 2):
                dash_pts.append(p0 + ts[k] * (p1 - p0))
                dash_pts.append(p0 + ts[k + 1] * (p1 - p0))
                dash_lines.extend([2, d_idx, d_idx + 1])
                d_idx += 2
        halo_mesh = pv.PolyData(np.array(full_pts, dtype=np.float64), lines=np.array(full_lines, dtype=np.int64))
        dash_mesh = pv.PolyData(np.array(dash_pts, dtype=np.float64), lines=np.array(dash_lines, dtype=np.int64))
        pl.add_mesh(halo_mesh, color="#FFFFFF", line_width=3.2, opacity=0.88)
        pl.add_mesh(dash_mesh, color="#1F2933", line_width=2.0)

    # ---- Column d, Row 1: 4-layer 3D chiral magnet slab volume cutaway heatmap ----
    rx, ry, rz, _ = s_slab.shape
    z_scale = 2.85
    z_top = (rz - 1) * z_scale
    factor_xy, nz_fine = 6, 49
    up_xy = np.stack([upsample_periodic_xy(s_slab[:, :, iz, :], factor=factor_xy) for iz in range(rz)], axis=2)
    nx_p, ny_p = rx * factor_xy, ry * factor_xy
    up_wrap = np.zeros((nx_p + 1, ny_p + 1, rz, 3), dtype=np.float64)
    up_wrap[:nx_p, :ny_p] = up_xy
    up_wrap[nx_p, :ny_p] = up_xy[0, :]
    up_wrap[:, ny_p] = up_wrap[:, 0]
    z_coarse = np.arange(rz, dtype=np.float64) * z_scale
    z_fine = np.linspace(0.0, z_top, nz_fine)
    s_vol = CubicSpline(z_coarse, up_wrap, axis=2)(z_fine)
    s_vol /= np.clip(np.linalg.norm(s_vol, axis=-1, keepdims=True), 1e-12, None)

    vol_d = pv.ImageData(
        dimensions=(nx_p + 1, ny_p + 1, nz_fine),
        spacing=(float(rx) / nx_p, float(ry) / ny_p, z_fine[1] - z_fine[0]),
        origin=(0.0, 0.0, 0.0),
    )
    s_flat_d = s_vol.transpose(2, 1, 0, 3).reshape(-1, 3)
    vol_d.point_data["S"] = s_flat_d
    vol_d.point_data["Sz"] = s_flat_d[:, 2]

    pl = new_plotter((1500, 1450))
    clipped_d = vol_d.clip_box(bounds=(10.0, 20.2, -0.2, 10.0, -0.2, z_top + 0.2), invert=True)
    pl.add_mesh(
        clipped_d, scalars="Sz", cmap=SKY_DIV_CMAP, clim=[-1.0, 1.0],
        show_scalar_bar=False, smooth_shading=True, ambient=0.45, diffuse=0.60, specular=0.12,
    )
    floor_d = vol_d.slice(normal="z", origin=(10.0, 10.0, 0.02)).clip_box(
        bounds=(10.0, 20.0, 0.0, 10.0, -0.5, 0.5), invert=False
    )
    pl.add_mesh(
        floor_d, scalars="Sz", cmap=SKY_DIV_CMAP, clim=[-1.0, 1.0],
        opacity=0.85, show_scalar_bar=False, ambient=0.50,
    )
    iso_wall_d = vol_d.contour([0.0], scalars="Sz").clip_box(
        bounds=(9.95, 14.8, 5.2, 10.05, 0.0, z_top), invert=False
    )
    if iso_wall_d.n_points > 0:
        pl.add_mesh(
            iso_wall_d, color="#E2E8F0", opacity=0.62, smooth_shading=True,
            ambient=0.32, diffuse=0.65, specular=0.32, specular_power=28.0,
        )
    iso_core_d = vol_d.contour([-0.62], scalars="Sz").clip_box(
        bounds=(9.95, 14.8, 5.2, 10.05, 0.0, z_top), invert=False
    )
    if iso_core_d.n_points > 0:
        pl.add_mesh(
            iso_core_d, color="#00468B", opacity=0.90, smooth_shading=True,
            ambient=0.38, diffuse=0.65, specular=0.25,
        )
    for iz in range(rz):
        zv = iz * z_scale
        rect = pv.MultipleLines(
            points=np.array([[0.0, 0.0, zv], [rx, 0.0, zv], [rx, ry, zv], [0.0, ry, zv], [0.0, 0.0, zv]], dtype=np.float64)
        )
        pl.add_mesh(rect, color="#64748B", line_width=1.4 if iz in (0, rz - 1) else 0.9)
    pl.add_mesh(vol_d.outline(), color="#334155", line_width=1.8)
    cut_edges_d = clipped_d.extract_surface().extract_feature_edges(
        boundary_edges=True, feature_edges=True, feature_angle=60.0, manifold_edges=False, non_manifold_edges=False
    )
    pl.add_mesh(cut_edges_d, color="#1E293B", line_width=2.0)
    # Dashed 2x2x4 extraction prism around the exposed central skyrmion-tube cutaway corner (SI Fig. S1 only)
    if include_extraction_prism:
        add_extraction_prism(pl, (9.95, 12.6, 7.4, 10.05, 0.0, z_top), density=1.35)

    pl.camera_position = [(37.5, -24.0, 24.5), (10.0, 10.0, 0.48 * z_top), (0.0, 0.0, 1.0)]
    pl.reset_camera()
    pl.camera.zoom(0.97)
    img_d_top = crop_white_margins(pl.screenshot(return_img=True), pad=14)
    pl.close()

    # ---- Column e, Row 1: Non-coplanar FeP 3D cutaway + buckled StructuredGrid heatmaps ----
    prim_cell, fe_pos, fe_spins = parse_tb2j_fep_supercell(tb2j_fep, s_fep, (4, 4, 4))
    super_cell = 4.0 * prim_cell
    sx_v, sy_v, sz_v = 1.55, 1.40, 0.92
    nx, ny, nz = 55, 55, 76
    xs = np.linspace(0.0, 9.28, nx)
    ys = np.linspace(0.0, 10.40, ny)
    zs = np.linspace(0.40, 17.78, nz)
    XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="ij")
    s_field = evaluate_fep_smooth_3d(np.stack([XX, YY, ZZ], axis=-1), fe_pos, fe_spins, super_cell)

    vol_e = pv.ImageData(
        dimensions=(nx, ny, nz),
        spacing=((xs[1] - xs[0]) * sx_v, (ys[1] - ys[0]) * sy_v, (zs[1] - zs[0]) * sz_v),
        origin=(0.0, 0.0, zs[0] * sz_v),
    )
    s_flat_e = s_field.transpose(2, 1, 0, 3).reshape(-1, 3)
    vol_e.point_data["S"] = s_flat_e
    vol_e.point_data["Sz"] = s_flat_e[:, 2]

    xv_max, yv_max = 9.28 * sx_v, 10.40 * sy_v
    zv_min, zv_max = 0.40 * sz_v, 17.78 * sz_v
    xc_v, yc_v = 0.40 * xv_max, 0.56 * yv_max

    pl = new_plotter((1500, 1450))
    clipped_e = vol_e.clip_box(bounds=(xc_v, xv_max + 0.2, -0.2, yc_v, zv_min - 0.2, zv_max + 0.2), invert=True)
    pl.add_mesh(
        clipped_e, scalars="Sz", cmap=SKY_DIV_CMAP, clim=[-1.0, 1.0],
        show_scalar_bar=False, smooth_shading=True, ambient=0.45, diffuse=0.60, specular=0.12,
    )
    a_lat = float(prim_cell[0, 0])
    xc_p, yc_p = xc_v / sx_v, yc_v / sy_v
    XC, YC = np.meshgrid(np.linspace(xc_p, 9.28, 39), np.linspace(0.0, yc_p, 31), indexing="ij")
    for z_mid in (4.355, 7.248, 10.145, 13.042, 15.938):
        ZC = z_mid + 0.48 * np.cos(2.0 * math.pi * (XC - 0.77) / a_lat)
        sc_val = evaluate_fep_smooth_3d(np.stack([XC, YC, ZC], axis=-1), fe_pos, fe_spins, super_cell)
        sgrid = pv.StructuredGrid(XC * sx_v, YC * sy_v, ZC * sz_v)
        sgrid.point_data["Sz"] = sc_val[..., 2].transpose(1, 0).ravel()
        pl.add_mesh(
            sgrid, scalars="Sz", cmap=SKY_DIV_CMAP, clim=[-1.0, 1.0],
            show_scalar_bar=False, smooth_shading=True, show_edges=True,
            edge_color="#94A3B8", line_width=0.45, ambient=0.42, diffuse=0.64, specular=0.20,
        )
    pl.add_mesh(vol_e.outline(), color="#334155", line_width=1.8)
    cut_edges_e = clipped_e.extract_surface().extract_feature_edges(
        boundary_edges=True, feature_edges=True, feature_angle=60.0, manifold_edges=False, non_manifold_edges=False
    )
    pl.add_mesh(cut_edges_e, color="#1E293B", line_width=2.0)
    # Dashed 2x1x2 extraction prism around the exposed buckled StructuredGrid sheets in the cutaway quadrant
    add_extraction_prism(
        pl,
        (xc_v + 0.05, xv_max - 0.05, 0.05, yc_v - 0.05, 3.85 * sz_v, 16.45 * sz_v),
        density=1.05,
    )

    pl.camera_position = [(32.5, -19.5, 21.0), (0.50 * xv_max, 0.50 * yv_max, 0.52 * (zv_min + zv_max)), (0.0, 0.0, 1.0)]
    pl.reset_camera()
    pl.camera.zoom(0.97)
    img_e_top = crop_white_margins(pl.screenshot(return_img=True), pad=14)
    pl.close()

    return {"img_d_top": img_d_top, "img_e_top": img_e_top}


def main() -> None:
    """Smoke-test pure in-memory PyVista Row-1 rendering (strictly read-only on repo data)."""
    import sys as _sys_g
    _repo_src = str(Path(__file__).resolve().parents[2] / "src")
    if _repo_src not in _sys_g.path:
        _sys_g.path.insert(0, _repo_src)
    from flow4spin.provenance.rw_guard import VerifiedDataStore, install_readonly_guard

    install_readonly_guard(__file__)

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-npz", type=Path, required=True)
    parser.add_argument("--tb2j-fep", type=Path, required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    data_p = args.data_npz.resolve()
    try:
        rel_npz = data_p.relative_to(repo_root)
        data_dict = VerifiedDataStore(repo_root=repo_root).read_npz(rel_npz)
        s_slab = np.asarray(data_dict["S_chiral_slab_20x20x4"], dtype=np.float64)
        s_fep = np.asarray(data_dict["FeP_S_4x4x4"], dtype=np.float64)
    except ValueError:
        with np.load(data_p) as data:
            s_slab = np.asarray(data["S_chiral_slab_20x20x4"], dtype=np.float64)
            s_fep = np.asarray(data["FeP_S_4x4x4"], dtype=np.float64)
    renders = render_row1_pyvista_3d_heatmaps(s_slab, args.tb2j_fep, s_fep)
    print(f"Rendered Row-1 PyVista 3D heatmaps in memory: { {k: v.shape for k, v in renders.items()} }")


if __name__ == "__main__":
    main()
