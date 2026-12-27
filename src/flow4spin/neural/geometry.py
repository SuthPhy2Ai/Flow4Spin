"""Exact Riemannian geometry on (S^2)^N and symmetry-exact target alignment.

Implements floating-point-clean, NaN-free autograd spherical exponential/logarithmic maps across
the entire angular domain theta in [0, pi], exact geodesic velocity, and exact periodic-translation
+ continuous-symmetry (SO(3) / SO(2)) target alignment.
"""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn


def normalize_s2(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Project ambient 3D vectors onto the unit sphere S^2 with NaN-free autograd at x=0."""
    sq = (x * x).sum(dim=-1, keepdim=True)
    return x / torch.sqrt(sq.clamp_min(eps * eps))


def project_tangent_s2(s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Orthogonal projection of ambient vector v onto tangent space T_s S^2."""
    return v - (s * v).sum(dim=-1, keepdim=True) * s


def parallel_transport_s2(s_from: torch.Tensor, s_to: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exact isometric parallel transport of tangent vector v in T_{s_from} S^2 to T_{s_to} S^2.

    Uses the cancellation-free midpoint Householder form with u = s_from + s_to:
        PT(v) = v - 2 * ((u . v) / ||u||^2) * u,
    which equals v - ((s_to . v) / (1 + s_from . s_to)) * (s_from + s_to) since s_from . v = 0,
    preserves ||PT(v)||_2 == ||v||_2 to full machine precision even near theta -> pi, and avoids
    both catastrophic cancellation in 1 + s_from . s_to and extrinsic sign-flips at theta > pi/2.
    """
    vt = project_tangent_s2(s_from, v)
    u = s_from + s_to
    u_sq = (u * u).sum(dim=-1, keepdim=True)
    near_anti = u_sq < 2e-7
    safe_u_sq = torch.where(near_anti, torch.ones_like(u_sq), u_sq)
    pt = vt - (2.0 * (u * vt).sum(dim=-1, keepdim=True) / safe_u_sq) * u
    out = torch.where(near_anti, project_tangent_s2(s_to, vt), pt)
    return project_tangent_s2(s_to, out)


def exp_map_s2(s: torch.Tensor, v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Exact Riemannian exponential map exp_s(v) on S^2 with smooth NaN-free gradient at v=0."""
    vt = project_tangent_s2(s, v)
    vt_sq = (vt * vt).sum(dim=-1, keepdim=True)
    small = vt_sq < 1e-6
    safe_theta = torch.sqrt(torch.where(small, torch.ones_like(vt_sq), vt_sq))
    cos_t = torch.where(
        small,
        1.0 - 0.5 * vt_sq + (vt_sq * vt_sq) / 24.0,
        torch.cos(safe_theta),
    )
    sinc_t = torch.where(
        small,
        1.0 - vt_sq / 6.0 + (vt_sq * vt_sq) / 120.0,
        torch.sin(safe_theta) / safe_theta,
    )
    out = cos_t * s + sinc_t * vt
    return normalize_s2(out, eps=eps)


def log_map_s2(s0: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
    """Exact Riemannian logarithmic map log_{s0}(s1) in T_{s0} S^2 across all theta in [0, pi].

    Uses guarded sqrt on ||s0 x s1||^2 and theta = atan2(sin_t, dot) so forward values are
    accurate to machine precision across [0, pi] and autograd is 100% NaN-free even at s0 == +-s1.
    """
    dot = (s0 * s1).sum(dim=-1, keepdim=True)
    cross = torch.cross(s0, s1, dim=-1)
    cross_sq = (cross * cross).sum(dim=-1, keepdim=True)
    zero_c = cross_sq < 1e-24
    safe_sin = torch.sqrt(torch.where(zero_c, torch.ones_like(cross_sq), cross_sq))
    sin_t = torch.where(zero_c, torch.zeros_like(cross_sq), safe_sin)
    # Guard atan2 backward at (0, 0) (never reached for unit vectors, still kept strictly finite)
    theta = torch.atan2(sin_t, dot)

    v_tan = project_tangent_s2(s0, s1)

    anti_tol = 1e-7 if s0.dtype == torch.float64 else 1e-5
    small = theta < 1e-3
    antipodal = (theta > (math.pi - anti_tol)) | ((sin_t < anti_tol) & (dot < 0.0))

    # For theta < 1e-3: theta / sin(theta) = 1 + theta^2 / 6 + 7 * theta^4 / 360
    t2 = theta * theta
    scale_small = 1.0 + t2 / 6.0 + (7.0 / 360.0) * (t2 * t2)
    denom_sin = torch.where(small | antipodal | zero_c, torch.ones_like(sin_t), sin_t)
    scale_reg = theta / denom_sin
    scale = torch.where(small, scale_small, scale_reg)
    regular_vec = v_tan * scale

    # Deterministic orthogonal unit tangent at the antipodal cut locus (s1 ~ -s0)
    abs_s0 = s0.abs()
    use_x = (abs_s0[..., 0:1] <= abs_s0[..., 1:2]) & (abs_s0[..., 0:1] <= abs_s0[..., 2:3])
    use_y = (~use_x) & (abs_s0[..., 1:2] <= abs_s0[..., 2:3])
    ex = torch.zeros_like(s0)
    ex[..., 0] = 1.0
    ey = torch.zeros_like(s0)
    ey[..., 1] = 1.0
    ez = torch.zeros_like(s0)
    ez[..., 2] = 1.0
    ref_ax = torch.where(use_x, ex, torch.where(use_y, ey, ez))
    ortho = torch.cross(s0, ref_ax, dim=-1)
    ortho_sq = (ortho * ortho).sum(dim=-1, keepdim=True).clamp_min(1e-24)
    ortho = ortho / torch.sqrt(ortho_sq)
    antipodal_vec = ortho * math.pi

    out = torch.where(antipodal, antipodal_vec, regular_vec)
    return project_tangent_s2(s0, out)


def slerp_s2_and_velocity(
    s0: torch.Tensor, s1: torch.Tensor, t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact geodesic interpolant S_t and exact analytical tangent velocity dS_t/dt in T_{S_t} S^2.

    Uses the closed-form geodesic derivative:
      S_t = cos(t * theta) * s0 + sin(t * theta) * (v0 / theta)
      u_t = dS_t / dt = -theta * sin(t * theta) * s0 + cos(t * theta) * v0,
    which is exact and singularity-free across the entire interval t in [0, 1].
    """
    v0 = log_map_s2(s0, s1)
    v0_sq = (v0 * v0).sum(dim=-1, keepdim=True)
    small = v0_sq < 1e-6
    safe_theta = torch.sqrt(torch.where(small, torch.ones_like(v0_sq), v0_sq))

    t_v0_sq = (t * t) * v0_sq
    t_theta = t * safe_theta
    cos_tt = torch.where(
        small,
        1.0 - 0.5 * t_v0_sq + (t_v0_sq * t_v0_sq) / 24.0,
        torch.cos(t_theta),
    )
    sin_over_theta = torch.where(
        small,
        t * (1.0 - t_v0_sq / 6.0 + (t_v0_sq * t_v0_sq) / 120.0),
        torch.sin(t_theta) / safe_theta,
    )
    # Exact identities: sin(t*theta)/theta = sin_over_theta, and theta*sin(t*theta) = v0_sq * sin_over_theta.
    s_t = normalize_s2(cos_tt * s0 + sin_over_theta * v0)
    u_t = -(v0_sq * sin_over_theta) * s0 + cos_tt * v0
    u_t = project_tangent_s2(s_t, u_t)
    return s_t, u_t


def fft_align_periodic_spins(
    s0: np.ndarray, s1: np.ndarray, repeat: tuple[int, int, int], basis_size: int
) -> np.ndarray:
    """Align periodic spin configuration s1 to reference s0 via 3D circular cross-correlation."""
    rx, ry, rz = repeat
    if rx * ry * rz <= 1:
        return s1
    a0 = s0.reshape(rx, ry, rz, basis_size * 3)
    a1 = s1.reshape(rx, ry, rz, basis_size * 3)
    f0 = np.fft.fftn(a0, axes=(0, 1, 2))
    f1 = np.fft.fftn(a1, axes=(0, 1, 2))
    corr = np.fft.ifftn(np.conj(f0) * f1, axes=(0, 1, 2)).real.sum(axis=-1)
    best_flat = int(np.argmax(corr))
    dx, rem = divmod(best_flat, ry * rz)
    dy, dz = divmod(rem, rz)
    aligned = np.roll(a1, shift=(-dx, -dy, -dz), axis=(0, 1, 2))
    return aligned.reshape(-1, 3)


def _extract_axisymmetric_axis(tensors: np.ndarray, eps: float) -> np.ndarray | None:
    """Extract the unique symmetry axis from a batch of symmetric 3x3 tensors, if non-isotropic."""
    if len(tensors) == 0:
        return None
    eye3 = np.eye(3, dtype=np.float64)
    tr = np.trace(tensors, axis1=-2, axis2=-1) / 3.0
    dev = tensors - tr[:, None, None] * eye3[None, :, :]
    norms = np.linalg.norm(dev.reshape(-1, 9), axis=-1)
    if float(norms.max()) <= eps:
        return None
    idx = int(np.argmax(norms))
    evals, evecs = np.linalg.eigh(tensors[idx])
    if abs(evals[2] - evals[1]) > abs(evals[1] - evals[0]):
        return evecs[:, 2]
    return evecs[:, 0]


def detect_continuous_spin_symmetry(
    J: np.ndarray,
    A_aniso: np.ndarray,
    B: np.ndarray,
    *,
    tol: float = 1e-6,
) -> tuple[str, np.ndarray | None]:
    """Detect exact global continuous spin-rotation symmetry of the Hamiltonian.

    Returns:
      - `("so3", None)` if H is invariant under all R in SO(3) (isotropic J, scalar A, B=0).
      - `("so2", axis)` if H is invariant under SO(2) rotations about a unit `axis` n_hat
        (covering uniaxial B, DMI || n_hat, uniaxial A, and XXZ/Ising symmetric exchange J_sym).
      - `("none", None)` otherwise.
    """
    J64 = np.asarray(J, dtype=np.float64)
    A64 = np.asarray(A_aniso, dtype=np.float64)
    B64 = np.asarray(B, dtype=np.float64)

    j_scale = float(np.linalg.norm(J64.reshape(-1, 9), axis=-1).max()) if len(J64) else 0.0
    a_scale = float(np.linalg.norm(A64.reshape(-1, 9), axis=-1).max()) if len(A64) else 0.0
    b_scale = float(np.linalg.norm(B64, axis=-1).max()) if len(B64) else 0.0
    scale = max(j_scale, a_scale, b_scale, 1e-12)
    eps = tol * scale

    eye3 = np.eye(3, dtype=np.float64)

    b_zero = b_scale <= eps
    a_iso = True
    if len(A64):
        a_tr = np.trace(A64, axis1=-2, axis2=-1) / 3.0
        a_dev = A64 - a_tr[:, None, None] * eye3[None, :, :]
        a_iso = float(np.max(np.abs(a_dev))) <= eps
    j_iso = True
    if len(J64):
        j_tr = np.trace(J64, axis1=-2, axis2=-1) / 3.0
        j_dev = J64 - j_tr[:, None, None] * eye3[None, :, :]
        j_iso = float(np.max(np.abs(j_dev))) <= eps

    if b_zero and a_iso and j_iso:
        return "so3", None

    # Candidate SO(2) axis from B, DMI vectors, on-site A_aniso, or symmetric exchange J_sym
    cand_axis: np.ndarray | None = None
    if not b_zero:
        idx_b = int(np.argmax(np.linalg.norm(B64, axis=-1)))
        cand_axis = B64[idx_b] / max(float(np.linalg.norm(B64[idx_b])), 1e-15)
    elif len(J64):
        anti = 0.5 * (J64 - np.transpose(J64, (0, 2, 1)))
        d_vec = np.stack([anti[:, 2, 1], anti[:, 0, 2], anti[:, 1, 0]], axis=-1)
        d_norms = np.linalg.norm(d_vec, axis=-1)
        if float(d_norms.max()) > eps:
            idx_d = int(np.argmax(d_norms))
            cand_axis = d_vec[idx_d] / float(d_norms[idx_d])
    if cand_axis is None and len(A64) and not a_iso:
        cand_axis = _extract_axisymmetric_axis(A64, eps)
    if cand_axis is None and len(J64) and not j_iso:
        J_sym = 0.5 * (J64 + np.transpose(J64, (0, 2, 1)))
        cand_axis = _extract_axisymmetric_axis(J_sym, eps)

    if cand_axis is None:
        return "none", None

    axis = cand_axis / max(float(np.linalg.norm(cand_axis)), 1e-15)
    # Exact Rodrigues verification under an irrational angle phi around `axis`
    phi = 1.23456789
    K_ax = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    R = eye3 + math.sin(phi) * K_ax + (1.0 - math.cos(phi)) * (K_ax @ K_ax)
    RT = R.T

    if len(B64) and float(np.max(np.abs(B64 @ RT - B64))) > eps:
        return "none", None
    if len(A64) and float(np.max(np.abs(np.einsum("ab,nbc,cd->nad", R, A64, RT) - A64))) > eps:
        return "none", None
    if len(J64) and float(np.max(np.abs(np.einsum("ab,ebc,cd->ead", R, J64, RT) - J64))) > eps:
        return "none", None
    return "so2", axis


def _best_so3_rotation(s0: np.ndarray, s1: np.ndarray) -> np.ndarray:
    """Proper rotation R in SO(3) maximizing sum_i s0_i^T (R s1_i) via Kabsch SVD."""
    H = s0.astype(np.float64).T @ s1.astype(np.float64)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(U @ Vt)
    D = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    return (U @ D @ Vt).astype(np.float64)


def _best_so2_rotation(s0: np.ndarray, s1: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Proper rotation R(axis, phi) in SO(2)_axis maximizing sum_i s0_i^T (R s1_i)."""
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-15)
    ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(ax, ref)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(ax, e1)

    x0 = s0.astype(np.float64) @ e1
    y0 = s0.astype(np.float64) @ e2
    x1 = s1.astype(np.float64) @ e1
    y1 = s1.astype(np.float64) @ e2

    c_term = float(np.sum(x0 * x1 + y0 * y1))
    s_term = float(np.sum(y0 * x1 - x0 * y1))
    phi = math.atan2(s_term, c_term)
    K_ax = np.array(
        [[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(phi) * K_ax + (1.0 - math.cos(phi)) * (K_ax @ K_ax)


def align_target_spins(
    s0: np.ndarray,
    s1: np.ndarray,
    repeat: tuple[int, int, int],
    basis_size: int,
    *,
    is_periodic: bool = True,
    symmetry_type: str = "none",
    symmetry_axis: np.ndarray | None = None,
) -> np.ndarray:
    """Globally align target s1 to s0 over verified exact Hamiltonian symmetries.

    Jointly maximizes sum_{r,b} s0(r,b)^T (R s1((r + Delta) mod L_sc, b)) over all periodic
    shifts Delta in Z_{r_x} x Z_{r_y} x Z_{r_z} (when `is_periodic=True`) and exact continuous
    spin rotations R in SO(3) or SO(2)_axis (when verified invariant on the Hamiltonian) via
    a single batched 3D FFT cross-covariance tensor.
    """
    if symmetry_type == "none":
        return fft_align_periodic_spins(s0, s1, repeat, basis_size) if is_periodic else s1.copy()

    rx, ry, rz = repeat
    n_cells = rx * ry * rz
    if (not is_periodic) or n_cells <= 1:
        if symmetry_type == "so3":
            R = _best_so3_rotation(s0, s1)
        elif symmetry_type == "so2" and symmetry_axis is not None:
            R = _best_so2_rotation(s0, s1, symmetry_axis)
        else:
            return s1.copy()
        cur64 = s1.astype(np.float64) @ R.T
        cur64 /= np.maximum(np.linalg.norm(cur64, axis=-1, keepdims=True), 1e-15)
        return cur64.astype(s1.dtype)

    # Exact global joint optimization via batched 3D FFT cross-covariance H(Delta) in R^{N_c x 3 x 3}
    a0 = s0.astype(np.float64).reshape(rx, ry, rz, basis_size, 3)
    a1 = s1.astype(np.float64).reshape(rx, ry, rz, basis_size, 3)
    f0 = np.fft.fftn(a0, axes=(0, 1, 2))
    f1 = np.fft.fftn(a1, axes=(0, 1, 2))
    H_grid = np.fft.ifftn(np.einsum("...bp,...bq->...pq", np.conj(f0), f1), axes=(0, 1, 2)).real
    H_flat = H_grid.reshape(n_cells, 3, 3)

    if symmetry_type == "so3":
        U, sv, Vt = np.linalg.svd(H_flat)
        dets = np.linalg.det(U @ Vt)
        sgn = np.where(dets < 0.0, -1.0, 1.0)
        scores = sv[:, 0] + sv[:, 1] + sgn * sv[:, 2]
        best_flat = int(np.argmax(scores))
        D = np.diag([1.0, 1.0, float(sgn[best_flat])])
        R = (U[best_flat] @ D @ Vt[best_flat]).astype(np.float64)
    elif symmetry_type == "so2" and symmetry_axis is not None:
        ax = np.asarray(symmetry_axis, dtype=np.float64)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-15)
        ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(ax, ref)
        e1 /= float(np.linalg.norm(e1))
        e2 = np.cross(ax, e1)

        c0 = np.einsum("p,npq,q->n", ax, H_flat, ax)
        c_term = np.einsum("p,npq,q->n", e1, H_flat, e1) + np.einsum("p,npq,q->n", e2, H_flat, e2)
        s_term = np.einsum("p,npq,q->n", e2, H_flat, e1) - np.einsum("p,npq,q->n", e1, H_flat, e2)
        scores = c0 + np.hypot(c_term, s_term)
        best_flat = int(np.argmax(scores))
        phi = math.atan2(float(s_term[best_flat]), float(c_term[best_flat]))
        K_ax = np.array(
            [[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]],
            dtype=np.float64,
        )
        R = np.eye(3, dtype=np.float64) + math.sin(phi) * K_ax + (1.0 - math.cos(phi)) * (K_ax @ K_ax)
    else:
        return fft_align_periodic_spins(s0, s1, repeat, basis_size)

    dx, rem = divmod(best_flat, ry * rz)
    dy, dz = divmod(rem, rz)
    shifted = np.roll(a1, shift=(-dx, -dy, -dz), axis=(0, 1, 2)).reshape(-1, 3)
    cur64 = shifted @ R.T
    cur64 /= np.maximum(np.linalg.norm(cur64, axis=-1, keepdims=True), 1e-15)
    return cur64.astype(s1.dtype)


class SinusoidalTimeEmbedding(nn.Module):
    """Geometric-frequency sinusoidal flow-time embedding (even dimension)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(f"SinusoidalTimeEmbedding requires a positive even dim, got {dim}.")
        self.dim = dim
        half = dim // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(100.0), half))
        self.register_buffer("freqs", freqs)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_flat = t.reshape(-1, 1)
        ang = t_flat * self.freqs[None, :] * (2.0 * math.pi)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
