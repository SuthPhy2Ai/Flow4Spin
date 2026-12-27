"""Tighter Lower Bounds via Translation-Invariant Local-Cluster Convex Decomposition.

Implementation guarantees:
  1. Rebuilds canonical `(u_rem, v_rem, J_rem)` synchronized with `rem_kernel` so `rem_prob`
     satisfies `check_translation_invariance` cleanly for all `theta >= 0`.
  2. Passes full covariant 3x3 on-site anisotropy matrices `A_i = Kz_i n_i n_i^T + sym(K_tensor_i)`
     into `_solve_small_cluster_sdp_rlt`, preserving soundness under arbitrary `K_tensor` and
     rotated `easy_axis`.
  3. Explicitly reports `inter_cell_bonds_omitted` and `covered_bond_fraction`.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import numpy as np

from .schema import TensorSpinProblem
from .tensor_sdp import solve_tensor_periodic_sdp


@dataclass(frozen=True)
class TightBoundResult:
    base_lb_per_site_mev: float
    tight_lb_per_site_mev: float
    improvement_mev_per_site: float
    best_theta: float
    cluster_kind: str
    cluster_lb_mev: float
    solve_s: float
    inter_cell_bonds_omitted: int = 0
    covered_bond_fraction: float = 1.0


def _edges_from_periodic_kernel(
    repeat: tuple[int, int, int],
    basis: int,
    kernel: dict[tuple[int, int, tuple[int, int, int]], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rx, ry, rz = repeat
    edge_acc: dict[tuple[int, int], np.ndarray] = {}
    for ix in range(rx):
        for iy in range(ry):
            for iz in range(rz):
                ci = (ix * ry + iy) * rz + iz
                for (a, b_idx, (dx, dy, dz)), mat in kernel.items():
                    jx, jy, jz = (ix + dx) % rx, (iy + dy) % ry, (iz + dz) % rz
                    cj = (jx * ry + jy) * rz + jz
                    i = ci * basis + a
                    j = cj * basis + b_idx
                    if i == j:
                        continue
                    if i < j:
                        edge_acc[(i, j)] = edge_acc.get((i, j), np.zeros((3, 3))) + 0.5 * mat
                    else:
                        edge_acc[(j, i)] = edge_acc.get((j, i), np.zeros((3, 3))) + 0.5 * mat.T
    u_l, v_l, j_l = [], [], []
    for (i, j), m_tot in sorted(edge_acc.items()):
        if np.any(m_tot != 0.0):
            u_l.append(i)
            v_l.append(j)
            j_l.append(m_tot)
    return (
        np.array(u_l, dtype=np.int32),
        np.array(v_l, dtype=np.int32),
        np.array(j_l, dtype=np.float64) if j_l else np.zeros((0, 3, 3), dtype=np.float64),
    )


def _solve_small_cluster_sdp_rlt(
    n_c: int,
    edges: list[tuple[int, int, np.ndarray]],
    on_site_A: np.ndarray,
    b_field: np.ndarray,
) -> float:
    """Solve RLT-strengthened cluster SDP with full covariant 3x3 on-site anisotropy `-S_i^T A_i S_i`."""
    import cvxpy as cp

    dim = 1 + 3 * n_c
    X = cp.Variable((dim, dim), symmetric=True)
    constraints = [X >> 0, X[0, 0] == 1.0]

    for i in range(n_c):
        sl = slice(1 + 3 * i, 1 + 3 * (i + 1))
        constraints.append(cp.trace(X[sl, sl]) == 1.0)
        for a in range(3):
            idx = 1 + 3 * i + a
            constraints.append(X[idx, idx] <= 1.0)
            constraints.append(X[0, idx] <= 1.0)
            constraints.append(X[0, idx] >= -1.0)

    # Build 100% coordinate-frame-independent SO(3)-covariant RLT axes directly from intrinsic
    # Hamiltonian tensors (ZERO hardcoded lab-frame [1,0,0]/[0,1,0]/[0,0,1] bias!):
    #   1. Per-site field directions b_i (survives staggered AFM fields where mean_b == 0!)
    #   2. Non-degenerate eigenvectors of each per-site on-site anisotropy A_i
    #   3. Non-degenerate eigenvectors of traceless symmetric bond anisotropy sym(J_e) - (Tr/3)I
    #      AND DMI vectors d_e of skew(J_e)
    # Every candidate transforms covariantly as u -> R u under arbitrary 3D Euler rotations R in SO(3)!
    scored_axes: list[tuple[float, np.ndarray]] = []

    def _add_cov_axis(vec: np.ndarray, weight: float) -> None:
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-12 and weight > 1e-12:
            scored_axes.append((float(weight), (vec / nrm).astype(np.float64)))

    def _add_sym_nondeg_axes(mat: np.ndarray) -> None:
        ms = 0.5 * (mat + mat.T)
        mt = ms - (float(np.trace(ms)) / 3.0) * np.eye(3)
        if float(np.max(np.abs(mt))) <= 1e-12:
            return
        evals, evecs = np.linalg.eigh(mt)
        # Only non-degenerate eigenspaces define unique SO(3)-covariant principal directions
        # (degenerate 2D eigenspace has an arbitrary rotation angle in that plane!).
        tol_deg = 1e-7 * max(1.0, float(np.max(np.abs(evals))))
        for idx_e in range(3):
            others = [abs(evals[idx_e] - evals[j]) for j in range(3) if j != idx_e]
            if min(others) > tol_deg:
                _add_cov_axis(evecs[:, idx_e], abs(float(evals[idx_e])))

    for i in range(n_c):
        _add_cov_axis(b_field[i], float(np.linalg.norm(b_field[i])) * 2.0)
        _add_sym_nondeg_axes(on_site_A[i])
    for _, _, mat in edges:
        _add_sym_nondeg_axes(mat)
        skew = 0.5 * (mat - mat.T)
        d_vec = np.array([skew[1, 2], skew[2, 0], skew[0, 1]], dtype=np.float64)
        _add_cov_axis(d_vec, float(np.linalg.norm(d_vec)))

    # Sort by physical strength (SO(3)-invariant weights) and deduplicate up to +-sign (cap at 6 for CLARABEL crispness)
    scored_axes.sort(key=lambda item: -item[0])
    rlt_axes: list[np.ndarray] = []
    for _, ax_v in scored_axes:
        if not any(abs(float(np.dot(ax_v, ex))) > 0.999 for ex in rlt_axes):
            rlt_axes.append(ax_v)
        if len(rlt_axes) >= 6:
            break
    # If two non-collinear covariant axes exist, also include their cross product (covariant 3rd axis!)
    if len(rlt_axes) == 2:
        c_ax = np.cross(rlt_axes[0], rlt_axes[1])
        if float(np.linalg.norm(c_ax)) > 1e-6:
            rlt_axes.append(c_ax / float(np.linalg.norm(c_ax)))
    # Only if the entire cluster is 100% isotropic Heisenberg (no field, anisotropy, or DMI),
    # any orthonormal triad is equivalent by exact global SO(3) symmetry.
    if not rlt_axes:
        rlt_axes = [
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
        ]

    for i in range(n_c):
        for j in range(i + 1, n_c):
            sli = slice(1 + 3 * i, 1 + 3 * (i + 1))
            slj = slice(1 + 3 * j, 1 + 3 * (j + 1))
            dot_ij = cp.trace(X[sli, slj])
            constraints.append(dot_ij <= 1.0)
            constraints.append(dot_ij >= -1.0)
            for u_ax in rlt_axes:
                # For any unit axis u, s_i . u in [-1, 1] => (1 +- s_i.u)(1 +- s_j.u) >= 0
                ui = u_ax @ X[0, sli]
                uj = u_ax @ X[0, slj]
                uij = cp.sum(cp.multiply(np.outer(u_ax, u_ax), X[sli, slj]))
                constraints.append(1.0 - ui - uj + uij >= 0.0)
                constraints.append(1.0 + ui + uj + uij >= 0.0)
                constraints.append(1.0 - ui + uj - uij >= 0.0)
                constraints.append(1.0 + ui - uj - uij >= 0.0)

    for i in range(n_c):
        for j in range(i + 1, n_c):
            for k in range(j + 1, n_c):
                sli = slice(1 + 3 * i, 1 + 3 * (i + 1))
                slj = slice(1 + 3 * j, 1 + 3 * (j + 1))
                slk = slice(1 + 3 * k, 1 + 3 * (k + 1))
                constraints.append(cp.trace(X[sli, slj]) + cp.trace(X[slj, slk]) + cp.trace(X[slk, sli]) >= -1.5)

    obj_terms = []
    for i, j, mat in edges:
        sli = slice(1 + 3 * i, 1 + 3 * (i + 1))
        slj = slice(1 + 3 * j, 1 + 3 * (j + 1))
        obj_terms.append(cp.sum(cp.multiply(mat, X[sli, slj])))
    for i in range(n_c):
        if float(np.max(np.abs(on_site_A[i]))) > 1e-14:
            sli = slice(1 + 3 * i, 1 + 3 * (i + 1))
            obj_terms.append(-cp.sum(cp.multiply(on_site_A[i], X[sli, sli])))
        for a in range(3):
            if abs(b_field[i, a]) > 1e-14:
                obj_terms.append(-float(b_field[i, a]) * X[0, 1 + 3 * i + a])

    prob_cp = cp.Problem(cp.Minimize(cp.sum(obj_terms)), constraints)
    prob_cp.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
    if prob_cp.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or prob_cp.value is None or not np.isfinite(prob_cp.value):
        raise RuntimeError(f"Cluster RLT-SDP failed with status={prob_cp.status}, value={prob_cp.value}")
    # Scale safety margin with problem energy magnitude for OPTIMAL_INACCURATE robustness
    tol_margin = 1e-6 * max(1.0, abs(float(prob_cp.value))) if prob_cp.status == cp.OPTIMAL_INACCURATE else 1e-7
    return float(prob_cp.value) - tol_margin


def tighten_tensor_lower_bound(
    problem: TensorSpinProblem,
    *,
    thetas: tuple[float, ...] = (0.0, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0),
) -> TightBoundResult:
    """Strengthen the 3B x 3B Tensor Periodic SDP bound via local-cluster convex decomposition."""
    t0 = perf_counter()
    base_sdp = solve_tensor_periodic_sdp(problem)
    base_lb = base_sdp.lower_bound_per_site_mev

    rx, ry, rz = problem.repeat
    B = problem.basis_size
    nc = rx * ry * rz
    kernel = problem.build_periodic_kernel()
    total_kernel_entries = len(kernel)
    inter_cell_bonds_omitted = 0
    cell_A = problem.on_site_anisotropy_matrices()[:B]  # (B, 3, 3)

    if B == 1 and rz == 1 and rx >= 3 and ry >= 3:
        cluster_kind = "2x2_chiral_plaquette_RLT_SDP"
        n_c = 4
        bond_specs = [
            (0, 1, (1, 0, 0), 0.5),
            (2, 3, (1, 0, 0), 0.5),
            (0, 2, (0, 1, 0), 0.5),
            (1, 3, (0, 1, 0), 0.5),
            (0, 3, (1, 1, 0), 1.0),
            (2, 1, (1, ry - 1, 0), 1.0),
        ]
        c_edges = []
        tiled_kernel_delta: dict[tuple[int, int, tuple[int, int, int]], np.ndarray] = {}
        for i_c, j_c, d_mod, weight_fac in bond_specs:
            if (0, 0, d_mod) in kernel:
                M_b = weight_fac * kernel[(0, 0, d_mod)]
                c_edges.append((i_c, j_c, M_b))
                rev_d = ((-d_mod[0]) % rx, (-d_mod[1]) % ry, (-d_mod[2]) % rz)
                tiled_kernel_delta[(0, 0, d_mod)] = tiled_kernel_delta.get((0, 0, d_mod), np.zeros((3, 3))) + M_b
                tiled_kernel_delta[(0, 0, rev_d)] = tiled_kernel_delta.get((0, 0, rev_d), np.zeros((3, 3))) + M_b.T
        inter_cell_bonds_omitted = sum(1 for k in kernel if k not in tiled_kernel_delta)
        c_A = np.tile(cell_A[0:1] / 4.0, (n_c, 1, 1))
        c_B = np.tile(problem.B[0] / 4.0, (n_c, 1))
    elif 2 <= B <= 4:
        cluster_kind = f"unit_cell_{B}site_RLT_SDP"
        n_c = B
        c_edges = []
        tiled_kernel_delta = {}
        for a in range(B):
            for b_idx in range(a + 1, B):
                if (a, b_idx, (0, 0, 0)) in kernel:
                    M_b = kernel[(a, b_idx, (0, 0, 0))]
                    c_edges.append((a, b_idx, M_b))
                    tiled_kernel_delta[(a, b_idx, (0, 0, 0))] = M_b
                    tiled_kernel_delta[(b_idx, a, (0, 0, 0))] = M_b.T
        inter_cell_bonds_omitted = sum(1 for (_, _, sh) in kernel if sh != (0, 0, 0))
        c_A = cell_A.copy()
        c_B = problem.B[:B].copy()
    else:
        return TightBoundResult(base_lb, base_lb, 0.0, 0.0, "unsupported_basis", 0.0, perf_counter() - t0, total_kernel_entries, 0.0)

    covered_frac = float((total_kernel_entries - inter_cell_bonds_omitted) / max(1, total_kernel_entries))
    if not c_edges:
        return TightBoundResult(base_lb, base_lb, 0.0, 0.0, "no_cluster_edges", 0.0, perf_counter() - t0, inter_cell_bonds_omitted, covered_frac)

    cluster_lb = _solve_small_cluster_sdp_rlt(n_c, c_edges, c_A, c_B)
    best_lb = base_lb
    best_theta = 0.0

    for theta in thetas:
        if theta == 0.0:
            continue
        rem_kernel = {k: v.copy() for k, v in kernel.items()}
        for k, dmat in tiled_kernel_delta.items():
            rem_kernel[k] = rem_kernel.get(k, np.zeros((3, 3))) - theta * dmat
        u_rem, v_rem, j_rem = _edges_from_periodic_kernel(problem.repeat, B, rem_kernel)
        rem_Kz = problem.Kz * (1.0 - theta)
        rem_B = problem.B * (1.0 - theta)
        rem_prob = TensorSpinProblem(
            problem_id=f"{problem.problem_id}_rem_{theta}",
            n_sites=problem.n_sites,
            repeat=problem.repeat,
            basis_size=B,
            u=u_rem,
            v=v_rem,
            J=j_rem,
            Kz=rem_Kz,
            B=rem_B,
            offset_mev=problem.offset_mev,
            periodic_kernel=rem_kernel,
            easy_axis=problem.easy_axis,
            K_tensor=(problem.K_tensor * (1.0 - theta)) if problem.K_tensor is not None else None,
        )
        rem_sdp = solve_tensor_periodic_sdp(rem_prob)
        total_lb = rem_sdp.lower_bound_mev + theta * nc * cluster_lb
        lb_per_site = total_lb / problem.n_sites
        if lb_per_site > best_lb + 1e-12:
            best_lb = lb_per_site
            best_theta = theta

    return TightBoundResult(
        base_lb_per_site_mev=base_lb,
        tight_lb_per_site_mev=best_lb,
        improvement_mev_per_site=max(0.0, best_lb - base_lb),
        best_theta=best_theta,
        cluster_kind=cluster_kind,
        cluster_lb_mev=cluster_lb,
        solve_s=perf_counter() - t0,
        inter_cell_bonds_omitted=inter_cell_bonds_omitted,
        covered_bond_fraction=covered_frac,
    )
