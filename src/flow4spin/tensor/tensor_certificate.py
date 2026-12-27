"""Floating-Point-Free Exact Rational/Interval Certificate for 3B x 3B Tensor Periodic SDP.

Exact certification guarantees:
  1. Uses `problem.exact_edge_vs_kernel_l1_residual()`: rejects NaN/Inf and any genuine
     non-periodicity (> 1e-12 entry diff), and subtracts the exact rational L1 edge-vs-kernel
     residual from `lb_frac`.
  2. Constructs on-site anisotropy matrices `A_a = Kz_a (n_a n_a^T) + 0.5*(K_a + K_a^T)` in
     exact arbitrary-precision Python `Fraction` arithmetic.
  3. Exact cardinal trig values for `turn in {0, 1/2, 1, 3/2}`, zero `1e-15` cutoff, and
     exact Hermitianized Gershgorin bound `max_i(row_rad[i] + col_rad[i]) + 1`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import ceil, inf, isqrt, lcm, nextafter
from time import perf_counter
import numpy as np

from .schema import TensorSpinProblem

ComplexInt = tuple[int, int]


def _float64_floor(val: Fraction) -> float:
    """Round an exact rational strictly downward (toward -inf) in IEEE-754 float64."""
    x = float(val)
    while Fraction.from_float(x) > val:
        x = nextafter(x, -inf)
    return x


_PI_LO = Fraction(314159265358979323846264338327950288, 10**35)
_PI_HI = _PI_LO + Fraction(1, 10**35)


@dataclass(frozen=True)
class ExactTensorCertificate:
    verified: bool
    exact_lower_bound_mev: float
    exact_lower_bound_fraction: str
    exact_lower_per_site_mev: float
    modes_checked: int
    total_modes: int
    quantization_scale: int
    trig_scale: int
    safety_shift_mev: float
    verify_s: float
    certificate_payload: dict


def _cos_taylor_interval(angle: Fraction, denom: int) -> tuple[Fraction, Fraction]:
    term = Fraction(1)
    total = Fraction(1)
    k = 0
    x2 = angle * angle
    tol = Fraction(1, 4 * denom)
    while True:
        k += 2
        term = -term * x2 / (k * (k - 1))
        nxt = total + term
        if abs(term) <= tol:
            lo, hi = (total, nxt) if total <= nxt else (nxt, total)
            return lo, hi
        total = nxt


def _sin_taylor_interval(angle: Fraction, denom: int) -> tuple[Fraction, Fraction]:
    if angle == 0:
        return Fraction(0), Fraction(0)
    term = angle
    total = angle
    k = 1
    x2 = angle * angle
    tol = Fraction(1, 4 * denom)
    while True:
        k += 2
        term = -term * x2 / (k * (k - 1))
        nxt = total + term
        if abs(term) <= tol:
            lo, hi = (total, nxt) if total <= nxt else (nxt, total)
            return lo, hi
        total = nxt


def _cos_sin_tables(period: int, scale: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    cos_tab: list[tuple[int, int]] = []
    sin_tab: list[tuple[int, int]] = []
    for m in range(period):
        turn = Fraction(2 * m, period)
        if turn == 0:
            cos_tab.append((2 * scale, 0))
            sin_tab.append((0, 0))
            continue
        if turn == Fraction(1, 2):
            cos_tab.append((0, 0))
            sin_tab.append((2 * scale, 0))
            continue
        if turn == Fraction(1, 1):
            cos_tab.append((-2 * scale, 0))
            sin_tab.append((0, 0))
            continue
        if turn == Fraction(3, 2):
            cos_tab.append((0, 0))
            sin_tab.append((-2 * scale, 0))
            continue

        if turn < Fraction(1, 2):
            a_lo, a_hi = turn * _PI_LO, turn * _PI_HI
            c_lo, _ = _cos_taylor_interval(a_hi, scale)
            _, c_hi = _cos_taylor_interval(a_lo, scale)
            s_lo, _ = _sin_taylor_interval(a_lo, scale)
            _, s_hi = _sin_taylor_interval(a_hi, scale)
        elif turn < Fraction(1, 1):
            rem = Fraction(1, 1) - turn
            a_lo, a_hi = rem * _PI_LO, rem * _PI_HI
            rc_lo, _ = _cos_taylor_interval(a_hi, scale)
            _, rc_hi = _cos_taylor_interval(a_lo, scale)
            c_lo, c_hi = -rc_hi, -rc_lo
            s_lo, _ = _sin_taylor_interval(a_lo, scale)
            _, s_hi = _sin_taylor_interval(a_hi, scale)
        elif turn < Fraction(3, 2):
            rem = turn - Fraction(1, 1)
            a_lo, a_hi = rem * _PI_LO, rem * _PI_HI
            rc_lo, _ = _cos_taylor_interval(a_hi, scale)
            _, rc_hi = _cos_taylor_interval(a_lo, scale)
            rs_lo, _ = _sin_taylor_interval(a_lo, scale)
            _, rs_hi = _sin_taylor_interval(a_hi, scale)
            c_lo, c_hi = -rc_hi, -rc_lo
            s_lo, s_hi = -rs_hi, -rs_lo
        else:
            rem = Fraction(2, 1) - turn
            a_lo, a_hi = rem * _PI_LO, rem * _PI_HI
            c_lo, _ = _cos_taylor_interval(a_hi, scale)
            _, c_hi = _cos_taylor_interval(a_lo, scale)
            rs_lo, _ = _sin_taylor_interval(a_lo, scale)
            _, rs_hi = _sin_taylor_interval(a_hi, scale)
            s_lo, s_hi = -rs_hi, -rs_lo

        cl = int(c_lo * scale // 1)
        ch = ceil(c_hi * scale)
        sl = int(s_lo * scale // 1)
        sh = ceil(s_hi * scale)
        cos_tab.append((cl + ch, ch - cl))
        sin_tab.append((sl + sh, sh - sl))
    return cos_tab, sin_tab


def _hermitian_bareiss_pd(matrix: list[list[ComplexInt]], shift: int) -> bool:
    """Exact fraction-free Hermitian Sylvester criterion (Bareiss elimination) over Z[i]."""
    n = len(matrix)
    work = [row.copy() for row in matrix]
    for i in range(n):
        work[i][i] = (work[i][i][0] + shift, 0)
    prev = 1
    for k in range(n):
        pivot = work[k][k][0]
        if pivot <= 0:
            return False
        for i in range(k + 1, n):
            u, v = work[k][i]
            for j in range(i, n):
                r, s = work[k][j]
                a, b = work[i][j]
                nr = (pivot * a - (u * r + v * s)) // prev
                ni = (pivot * b - (u * s - v * r)) // prev
                work[i][j] = (nr, ni)
        prev = pivot
    return True


def certify_tensor_dual(
    problem: TensorSpinProblem,
    lam: np.ndarray,
    mu: float = 0.0,
    *,
    quant_scale: int = 10**6,
    trig_scale: int = 10**9,
    safety_margin_mev: float = 1e-5,
) -> ExactTensorCertificate:
    """Independently certify a dual pair (lam, mu) using ONLY exact integer & rational arithmetic."""
    t0 = perf_counter()
    rx, ry, rz = problem.repeat
    B = problem.basis_size
    nc = rx * ry * rz

    # Mandatory exact periodicity + rational edge-vs-kernel residual accounting
    ok_per, edge_l1_residual, per_reason = problem.exact_edge_vs_kernel_l1_residual()
    if not ok_per:
        payload = {
            "format": "flow4spin-tensor-sdp-cert-v3",
            "problem_id": problem.problem_id,
            "verified": False,
            "error": f"non_periodic_hamiltonian: {per_reason}",
        }
        return ExactTensorCertificate(
            verified=False,
            exact_lower_bound_mev=float("-inf"),
            exact_lower_bound_fraction="-inf",
            exact_lower_per_site_mev=float("-inf"),
            modes_checked=0,
            total_modes=nc,
            quantization_scale=quant_scale,
            trig_scale=trig_scale,
            safety_shift_mev=0.0,
            verify_s=perf_counter() - t0,
            certificate_payload=payload,
        )

    kernel = problem.build_periodic_kernel()

    # Adaptive relative precision scaling for sub-meV / sub-ueV Hamiltonians:
    # keeps standard quant_scale=10^6 / safety_margin=1e-5 for normal meV Hamiltonians, while
    # automatically scaling resolution upward when max|H| < 1e-3 so tiny-J bounds remain tight.
    h_max = 0.0
    for mat in kernel.values():
        h_max = max(h_max, float(np.max(np.abs(mat))))
    if len(problem.B):
        h_max = max(h_max, float(np.max(np.abs(problem.B))))
    a_max = float(np.max(np.abs(problem.on_site_anisotropy_matrices()))) if problem.n_sites > 0 else 0.0
    h_scale = max(h_max, a_max)
    if 0.0 < h_scale < 1e-3:
        boost = max(1, int(round(1.0 / h_scale)))
        if quant_scale == 10**6:
            quant_scale = min(10**14, quant_scale * boost)
        if safety_margin_mev == 1e-5:
            safety_margin_mev = max(1e-13, safety_margin_mev * h_scale)

    S = quant_scale
    b_cell = problem.B[:B].reshape(3 * B)
    has_field = bool(np.any(b_cell != 0.0))

    quant_err_per_cell = Fraction(0)
    int_kernel: list[tuple[int, int, tuple[int, int, int], int, int, int]] = []
    for (a, b_idx, shift), mat in kernel.items():
        for alpha in range(3):
            for beta in range(3):
                val = float(mat[alpha, beta])
                if val != 0.0:
                    iv = round(val * S)
                    err = abs(Fraction.from_float(val) - Fraction(iv, S))
                    quant_err_per_cell += err / 2
                    if iv != 0:
                        int_kernel.append((3 * a + alpha, 3 * b_idx + beta, shift, iv, a, b_idx))

    # Construct on-site anisotropy A_a in EXACT Fraction arithmetic (ZERO float64 rounding trust!)
    a_int = np.zeros((B, 3, 3), dtype=object)
    for a in range(B):
        A_exact = problem.on_site_anisotropy_exact_fractions(a)
        for alpha in range(3):
            for beta in range(3):
                val_f = A_exact[alpha][beta]
                if val_f != 0:
                    iv = round(val_f * S)
                    quant_err_per_cell += abs(val_f - Fraction(iv, S))
                    a_int[a, alpha, beta] = int(iv)
                else:
                    a_int[a, alpha, beta] = 0

    b_int = []
    for k in range(3 * B):
        val = float(b_cell[k])
        iv = round(val * S) if val != 0.0 else 0
        if val != 0.0:
            quant_err_per_cell += abs(Fraction.from_float(val) - Fraction(iv, S))
        b_int.append(iv)

    if not (np.all(np.isfinite(lam)) and np.isfinite(mu)):
        return ExactTensorCertificate(
            verified=False,
            exact_lower_bound_mev=float("-inf"),
            exact_lower_bound_fraction="-inf",
            exact_lower_per_site_mev=float("-inf"),
            modes_checked=0,
            total_modes=nc,
            quantization_scale=S,
            trig_scale=trig_scale,
            safety_shift_mev=0.0,
            verify_s=perf_counter() - t0,
            certificate_payload={"verified": False, "rejection_reason": "Non-finite dual variables lam/mu"},
        )

    lam_shift = [round((float(lam[a]) - safety_margin_mev) * S) for a in range(B)]
    mu_shift = round((float(mu) - 0.5 * safety_margin_mev) * S) if has_field else 0

    period = lcm(rx, ry, rz)
    cos_tab, sin_tab = _cos_sin_tables(period, trig_scale)
    T2 = 2 * trig_scale

    nc_t2_sq = nc * T2 * T2
    sq_lo = isqrt(nc_t2_sq)
    sq_hi = sq_lo if sq_lo * sq_lo == nc_t2_sq else sq_lo + 1
    sq_mid = (sq_lo + sq_hi) // 2 if (sq_lo + sq_hi) % 2 == 0 else sq_lo
    sq_rad = 0 if sq_lo * sq_lo == nc_t2_sq else max(1, sq_hi - sq_mid)

    fx, fy, fz = period // rx, period // ry, period // rz
    dim = 3 * B

    all_ok = True
    checked = 0

    for attempt in range(3):
        all_ok = True
        checked = 0
        for qx, qy, qz in product(range(rx), range(ry), range(rz)):
            is_q0 = (qx == 0 and qy == 0 and qz == 0)
            use_aug = is_q0 and has_field
            msize = dim + 1 if use_aug else dim
            off = 1 if use_aug else 0

            M: list[list[ComplexInt]] = [[(0, 0) for _ in range(msize)] for _ in range(msize)]
            row_rad = [0] * msize
            col_rad = [0] * msize

            for a in range(B):
                for alpha in range(3):
                    idx = off + 3 * a + alpha
                    M[idx][idx] = (-lam_shift[a] * T2, 0)
                    for beta in range(3):
                        av = int(a_int[a, alpha, beta])
                        if av != 0:
                            jdx = off + 3 * a + beta
                            ar, ai = M[idx][jdx]
                            M[idx][jdx] = (ar - 2 * av * T2, ai)

            if use_aug:
                M[0][0] = (-2 * mu_shift * T2, 0)
                for k in range(dim):
                    if b_int[k] != 0:
                        val = -b_int[k] * sq_mid
                        rad = abs(b_int[k]) * sq_rad
                        M[0][off + k] = (val, 0)
                        M[off + k][0] = (val, 0)
                        row_rad[0] += rad
                        col_rad[off + k] += rad
                        row_rad[off + k] += rad
                        col_rad[0] += rad

            for row_i, col_j, (dx, dy, dz), iv, _, _ in int_kernel:
                ph = (qx * dx * fx + qy * dy * fy + qz * dz * fz) % period
                cm, cr = cos_tab[ph]
                sm, sr = sin_tab[ph]
                ri, cj = off + row_i, off + col_j
                ar, ai = M[ri][cj]
                M[ri][cj] = (ar + iv * cm, ai + iv * sm)
                r_err = abs(iv) * (cr + sr)
                row_rad[ri] += r_err
                col_rad[cj] += r_err

            M2: list[list[ComplexInt]] = [[(0, 0) for _ in range(msize)] for _ in range(msize)]
            for i in range(msize):
                M2[i][i] = (2 * M[i][i][0], 0)
                for j in range(i + 1, msize):
                    ar, ai = M[i][j]
                    br, bi = M[j][i]
                    M2[i][j] = (ar + br, ai - bi)
                    M2[j][i] = (ar + br, bi - ai)

            pert_bound = max(row_rad[i] + col_rad[i] for i in range(msize)) + 1
            if not _hermitian_bareiss_pd(M2, -pert_bound):
                all_ok = False
                break
            checked += 1

        if all_ok:
            break
        extra = max(2, round((10 ** (attempt + 1)) * max(safety_margin_mev, 1e-6) * S))
        lam_shift = [v - extra for v in lam_shift]
        if has_field:
            mu_shift -= max(1, extra // 2)

    if not all_ok:
        return ExactTensorCertificate(
            verified=False,
            exact_lower_bound_mev=float("-inf"),
            exact_lower_bound_fraction="-inf",
            exact_lower_per_site_mev=float("-inf"),
            modes_checked=checked,
            total_modes=nc,
            quantization_scale=S,
            trig_scale=trig_scale,
            safety_shift_mev=float(np.mean(lam) - np.mean([v / S for v in lam_shift])),
            verify_s=perf_counter() - t0,
            certificate_payload={
                "format": "flow4spin-tensor-sdp-cert-v3",
                "problem_id": problem.problem_id,
                "verified": False,
                "modes_checked": checked,
                "rejection_reason": "Bareiss PD verification failed across all retry shifts",
            },
        )

    # Rigorously deduct BOTH quantization residual AND exact edge-vs-kernel L1 residual!
    lb_frac = (
        Fraction.from_float(problem.offset_mev)
        + Fraction(nc * sum(lam_shift), 2 * S)
        + Fraction(mu_shift, S)
        - nc * quant_err_per_cell
        - edge_l1_residual
    )
    lb_float = _float64_floor(lb_frac)
    lb_per_site_float = _float64_floor(lb_frac / problem.n_sites)
    actual_shift = float(np.mean(lam) - np.mean([v / S for v in lam_shift]))

    payload = {
        "format": "flow4spin-tensor-sdp-cert-v3",
        "problem_id": problem.problem_id,
        "repeat": list(problem.repeat),
        "basis_size": B,
        "quant_scale": S,
        "trig_scale": trig_scale,
        "lam_int": lam_shift,
        "mu_int": mu_shift,
        "exact_lower_bound_fraction": f"{lb_frac.numerator}/{lb_frac.denominator}",
        "modes_checked": checked,
        "verified": all_ok,
        "periodicity_checked": True,
        "exact_fraction_anisotropy": True,
        "gershgorin_row_plus_col": True,
        "edge_l1_residual_mev": float(edge_l1_residual),
    }
    return ExactTensorCertificate(
        verified=all_ok,
        exact_lower_bound_mev=lb_float,
        exact_lower_bound_fraction=f"{lb_frac.numerator}/{lb_frac.denominator}",
        exact_lower_per_site_mev=lb_per_site_float,
        modes_checked=checked,
        total_modes=nc,
        quantization_scale=S,
        trig_scale=trig_scale,
        safety_shift_mev=actual_shift,
        verify_s=perf_counter() - t0,
        certificate_payload=payload,
    )
