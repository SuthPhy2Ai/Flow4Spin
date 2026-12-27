"""Exact 3B x 3B Tensor Periodic Block SDP for S^2 Non-Collinear Spin Models.

Generalizes Lyons-Kaplan (1960) / Schmidt-Luban (2003) multi-sublattice Luttinger-Tisza
and Goemans-Williamson vector SDP to:
  1. Full 3x3 exchange tensors (J_iso + DMI + symmetric anisotropic exchange),
  2. Arbitrary covariant uniaxial easy-axis n_a in S^2 and general symmetric 3x3 single-ion
     anisotropy tensors K_a (SO(3)-covariant right leg!),
  3. Arbitrary cell-periodic 3D Zeeman fields B_a via q=0 Schur-complement homogenization.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from time import perf_counter
import numpy as np
from scipy.optimize import linprog

from .schema import TensorSpinProblem


@dataclass(frozen=True)
class TensorSDPResult:
    lower_bound_mev: float
    lower_bound_per_site_mev: float
    dominant_q: tuple[int, int, int]
    dominant_q_frac: tuple[float, float, float]
    spiral_spins: np.ndarray | None
    spiral_energy_mev: float | None
    certified_optimal: bool
    dual_status: str
    iterations: int
    solve_s: float
    dual_lam: np.ndarray | None = None
    dual_mu: float = 0.0


def _build_fourier_tensor_blocks(problem: TensorSpinProblem) -> tuple[np.ndarray, np.ndarray]:
    """Build Hermitian (N_c, 3B, 3B) Fourier blocks Q_hat(q) and per-cell field b_cell (3B,)."""
    rx, ry, rz = problem.repeat
    B = problem.basis_size
    nc = rx * ry * rz
    kernel = problem.build_periodic_kernel()

    ok_per, _, reason = problem.exact_edge_vs_kernel_l1_residual()
    if not ok_per:
        raise ValueError(f"Periodic tensor SDP requires translation-invariant Hamiltonian: {reason}")

    b_cell = problem.B[:B].reshape(3 * B).copy()
    on_site_A = problem.on_site_anisotropy_matrices()[:B]  # (B, 3, 3)

    real_space = np.zeros((rx, ry, rz, 3 * B, 3 * B), dtype=np.float64)
    for (a, b_idx, (dx, dy, dz)), mat in kernel.items():
        real_space[dx, dy, dz, 3 * a : 3 * a + 3, 3 * b_idx : 3 * b_idx + 3] += mat

    # Add on-site single-ion anisotropy: -S^T A_a S => -2 * A_a in Q_hat(0) diagonal block (since 0.5 * S^T Q S)
    for a in range(B):
        real_space[0, 0, 0, 3 * a : 3 * a + 3, 3 * a : 3 * a + 3] -= 2.0 * on_site_A[a]

    fourier = np.fft.ifftn(real_space, axes=(0, 1, 2), norm="forward")
    blocks = fourier.reshape(nc, 3 * B, 3 * B)
    blocks = 0.5 * (blocks + blocks.swapaxes(-2, -1).conj())
    return blocks, b_cell


def _reconstruct_single_q_spiral(
    blocks: np.ndarray,
    lam: np.ndarray,
    b_cell: np.ndarray,
    repeat: tuple[int, int, int],
    basis: int,
    problem: TensorSpinProblem,
) -> tuple[tuple[int, int, int], np.ndarray, float]:
    """Reconstruct deterministic phase-invariant single-q planar/conical spiral from active Fourier blocks."""
    rx, ry, rz = repeat
    nc = rx * ry * rz
    diag_shift = np.repeat(lam, 3)
    shifted = blocks.copy()
    idx = np.arange(3 * basis)
    shifted[:, idx, idx] -= diag_shift

    min_eigs = np.linalg.eigvalsh(shifted)[:, 0]
    min_ev = float(np.min(min_eigs))
    order = np.argsort(min_eigs)
    active_qs = [int(q) for q in order[: min(8, nc)] if float(min_eigs[q]) <= min_ev + 1e-2]
    if not active_qs:
        active_qs = [int(order[0])]

    cells = np.indices(repeat).reshape(3, nc).T
    b_norm = float(np.linalg.norm(b_cell))
    b_rep = None
    if b_norm > 1e-12:
        b_dir = b_cell.reshape(basis, 3)
        b_hat = b_dir / np.maximum(np.linalg.norm(b_dir, axis=1, keepdims=True), 1e-12)
        b_rep = np.tile(b_hat, (nc, 1))

    phis = np.linspace(0.0, np.pi, 16, endpoint=False)
    best_e = np.inf
    best_spins = np.zeros((nc * basis, 3), dtype=np.float64)
    best_q = (0, 0, 0)

    for q_flat in active_qs:
        q_vec = tuple(int(x) for x in np.unravel_index(q_flat, repeat))
        evals, evecs = np.linalg.eigh(shifted[q_flat])
        phase = 2.0 * np.pi * (cells @ (np.array(q_vec, dtype=np.float64) / np.array(repeat, dtype=np.float64)))
        exp_p = np.exp(1j * phase)

        cand_vecs = [evecs[:, 0] * np.exp(1j * phi) for phi in phis]
        if 3 * basis >= 2 and abs(float(evals[1] - evals[0])) <= 1e-4:
            cand_vecs.append(evecs[:, 0] + 1j * evecs[:, 1])
            cand_vecs.append(evecs[:, 0] - 1j * evecs[:, 1])

        for vc in cand_vecs:
            v_b = vc.reshape(basis, 3)
            lifted = np.real(exp_p[:, None, None] * v_b[None, :, :]).reshape(nc * basis, 3)
            norms = np.linalg.norm(lifted, axis=1, keepdims=True)
            if float(np.min(norms)) < 1e-8:
                lifted_im = np.imag(exp_p[:, None, None] * v_b[None, :, :]).reshape(nc * basis, 3)
                lifted = lifted + 0.5 * lifted_im
                norms = np.linalg.norm(lifted, axis=1, keepdims=True)
            s_cand = lifted / np.maximum(norms, 1e-12)
            e_cand = problem.energy(s_cand)
            if e_cand < best_e:
                best_e = e_cand
                best_spins = s_cand
                best_q = q_vec
            if b_rep is not None:
                for alpha in (0.1, 0.25, 0.4, 0.6, 0.8, 1.0):
                    cand = (1.0 - alpha) * s_cand + alpha * b_rep
                    cand /= np.maximum(np.linalg.norm(cand, axis=1, keepdims=True), 1e-12)
                    e_c = problem.energy(cand)
                    if e_c < best_e:
                        best_e = e_c
                        best_spins = cand
                        best_q = q_vec

    return best_q, best_spins, best_e


def solve_tensor_periodic_sdp(
    problem: TensorSpinProblem,
    *,
    max_iterations: int = 640,
    tol: float = 1e-7,
) -> TensorSDPResult:
    """Solve the 3B x 3B translation-reduced tensor SDP and return a rigorous lower bound."""
    t0 = perf_counter()
    blocks, b_cell = _build_fourier_tensor_blocks(problem)
    nc = prod(problem.repeat)
    B = problem.basis_size
    has_field = bool(np.any(b_cell != 0.0))
    sqrt_nc = float(np.sqrt(nc))

    dim_x = B + (1 if has_field else 0)
    c_obj = np.zeros(dim_x, dtype=np.float64)
    c_obj[:B] = -0.5 * nc
    if has_field:
        c_obj[B] = -1.0

    idx3 = np.arange(3 * B)
    raw_diag = blocks[:, idx3, idx3].real.reshape(nc, B, 3)
    lam_ub = np.min(raw_diag, axis=(0, 2))

    A_ub = []
    b_ub = []
    for a in range(B):
        row = np.zeros(dim_x)
        row[a] = 1.0
        A_ub.append(row)
        b_ub.append(float(lam_ub[a]))
    if has_field:
        row = np.zeros(dim_x)
        row[B] = 1.0
        A_ub.append(row)
        b_ub.append(0.0)

    def build_q0_block(lam_vec: np.ndarray, mu_val: float) -> np.ndarray:
        M0 = np.zeros((3 * B + 1, 3 * B + 1), dtype=np.complex128)
        M0[0, 0] = -2.0 * mu_val
        M0[0, 1:] = -sqrt_nc * b_cell
        M0[1:, 0] = -sqrt_nc * b_cell
        M0[1:, 1:] = blocks[0] - np.diag(np.repeat(lam_vec, 3))
        return M0

    def evaluate_strict_bound(lam_vec: np.ndarray, mu_val: float):
        shifted = blocks.copy()
        shifted[:, idx3, idx3] -= np.repeat(lam_vec, 3)
        min_eigs = np.linalg.eigvalsh(shifted)[:, 0]
        if has_field:
            M0 = build_q0_block(lam_vec, mu_val)
            min_eigs[0] = float(np.linalg.eigvalsh(M0)[0])
        worst_q = int(np.argmin(min_eigs))
        min_ev = float(min_eigs[worst_q])
        block_norm = float(np.max(np.abs(blocks))) + (sqrt_nc * float(np.linalg.norm(b_cell)) if has_field else 0.0)
        guard = max(1e-12, 1e-12 * block_norm * (3 * B + 1))
        violation = max(0.0, -min_ev) + guard
        safe_lam = lam_vec - violation
        safe_mu = (mu_val - 0.5 * violation) if has_field else 0.0
        lb = problem.offset_mev + 0.5 * nc * float(np.sum(safe_lam)) + safe_mu
        return lb, max(0.0, -min_ev), worst_q, safe_lam, safe_mu

    best_lb = -np.inf
    best_lam = lam_ub.copy() - 10.0 * (float(np.max(np.abs(blocks))) + 1.0)
    best_mu = -10.0 * (sqrt_nc * float(np.linalg.norm(b_cell)) + 1.0) if has_field else 0.0
    status = "iteration_limit"
    iters = 0

    for it in range(max_iterations):
        iters = it + 1
        lp = linprog(c_obj, A_ub=np.asarray(A_ub), b_ub=np.asarray(b_ub), bounds=(None, None), method="highs-ds")
        if not lp.success:
            status = "lp_failure"
            break
        lam_cur = lp.x[:B]
        mu_cur = float(lp.x[B]) if has_field else 0.0
        lb_cur, viol, worst_q, s_lam, s_mu = evaluate_strict_bound(lam_cur, mu_cur)
        if lb_cur > best_lb:
            best_lb = lb_cur
            best_lam = s_lam.copy()
            best_mu = s_mu
        if viol <= tol * (1.0 + float(np.max(np.abs(blocks)))):
            status = "optimal"
            break

        shifted = blocks.copy()
        shifted[:, idx3, idx3] -= np.repeat(lam_cur, 3)
        eigs_all = np.linalg.eigvalsh(shifted)[:, 0]
        if has_field:
            M0 = build_q0_block(lam_cur, mu_cur)
            e0, v0 = np.linalg.eigh(M0)
            if e0[0] < -tol:
                u0 = v0[:, 0]
                u_ref = u0[0]
                u_spin = u0[1:].reshape(B, 3)
                row = np.zeros(dim_x)
                row[:B] = np.sum(np.abs(u_spin) ** 2, axis=1)
                row[B] = 2.0 * float(np.abs(u_ref) ** 2)
                rhs = float(
                    np.vdot(u0[1:], blocks[0] @ u0[1:]).real
                    - 2.0 * np.real(np.conj(u_ref) * sqrt_nc * (b_cell @ u0[1:]))
                )
                A_ub.append(row)
                b_ub.append(rhs)
            eigs_all[0] = 0.0

        order = np.argsort(eigs_all)
        added = 0
        for q in order[:6]:
            if eigs_all[q] >= -tol:
                break
            _, vecs = np.linalg.eigh(shifted[q])
            u = vecs[:, 0]
            u_b = u.reshape(B, 3)
            row = np.zeros(dim_x)
            row[:B] = np.sum(np.abs(u_b) ** 2, axis=1)
            rhs = float(np.vdot(u, blocks[q] @ u).real)
            A_ub.append(row)
            b_ub.append(rhs)
            added += 1
        if added == 0 and not (has_field and e0[0] < -tol):
            status = "converged_no_cuts"
            break

    q_vec, spiral_spins, spiral_e = _reconstruct_single_q_spiral(
        blocks, best_lam, b_cell, problem.repeat, B, problem
    )
    q_frac = tuple(q_vec[d] / problem.repeat[d] for d in range(3))
    certified = (spiral_e - best_lb) <= 1e-6 * max(1.0, abs(best_lb))
    return TensorSDPResult(
        lower_bound_mev=best_lb,
        lower_bound_per_site_mev=best_lb / problem.n_sites,
        dominant_q=q_vec,
        dominant_q_frac=q_frac,
        spiral_spins=spiral_spins,
        spiral_energy_mev=spiral_e,
        certified_optimal=certified,
        dual_status=status,
        iterations=iters,
        solve_s=perf_counter() - t0,
        dual_lam=best_lam,
        dual_mu=best_mu,
    )
