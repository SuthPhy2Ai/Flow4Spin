"""Real-space (S^2)^N Riemannian Optimizer & Exact Berg-Luscher Topological Charge."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import numpy as np

from .schema import TensorSpinProblem


@dataclass(frozen=True)
class RelaxResult:
    spins: np.ndarray
    energy_mev: float
    energy_per_site_mev: float
    topological_charge: float
    best_seed_label: str
    grad_norm: float
    solve_s: float
    all_energies_per_site_mev: tuple[float, ...] = ()
    median_energy_per_site_mev: float = 0.0


def berg_luscher_per_sublattice(spins: np.ndarray, lx: int, ly: int, basis: int = 1) -> list[float]:
    """Exact Berg-Luscher (1981) discrete topological charge Q_b for EVERY sublattice b in 0..basis-1."""
    S = np.asarray(spins, dtype=np.float64).reshape(lx, ly, basis, 3)

    def tri_solid_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        num = np.sum(a * np.cross(b, c), axis=-1)
        den = 1.0 + np.sum(a * b, axis=-1) + np.sum(b * c, axis=-1) + np.sum(c * a, axis=-1)
        return 2.0 * np.arctan2(num, den)

    qs: list[float] = []
    for b_idx in range(basis):
        Sb = S[:, :, b_idx, :]
        s00 = Sb
        s10 = np.roll(Sb, -1, axis=0)
        s01 = np.roll(Sb, -1, axis=1)
        s11 = np.roll(np.roll(Sb, -1, axis=0), -1, axis=1)
        omega = tri_solid_angle(s00, s10, s11) + tri_solid_angle(s00, s11, s01)
        qs.append(float(np.sum(omega) / (4.0 * np.pi)))
    return qs


def berg_luscher_topological_charge(
    spins: np.ndarray, lx: int, ly: int, basis: int = 1, *, sublattice: int | None = None
) -> float:
    """Exact Berg-Luscher (1981) discrete topological charge Q on a 2D periodic lattice.

    When `basis > 1` and `sublattice is None`, averages across ALL sublattices `0..basis-1`
    instead of silently dropping sublattices `1..basis-1`.
    """
    qs = berg_luscher_per_sublattice(spins, lx, ly, basis=basis)
    if sublattice is not None:
        return float(qs[sublattice])
    return float(np.mean(qs))


def _project_tangent(S: np.ndarray, G: np.ndarray) -> np.ndarray:
    return G - np.sum(G * S, axis=1, keepdims=True) * S


def _riemannian_gd_barzilai_borwein(
    problem: TensorSpinProblem,
    S0: np.ndarray,
    *,
    max_steps: int = 600,
    tol: float = 1e-8,
) -> tuple[np.ndarray, float, float]:
    """Fast Riemannian Barzilai-Borwein gradient descent with Armijo backtracking on (S^2)^N."""
    S = S0 / np.maximum(np.linalg.norm(S0, axis=1, keepdims=True), 1e-12)
    E = problem.energy(S)
    G = _project_tangent(S, problem.gradient(S))
    g_norm = float(np.linalg.norm(G)) / np.sqrt(problem.n_sites)
    alpha = 0.25 / max(1.0, g_norm)

    for _ in range(max_steps):
        if g_norm < tol:
            break
        step = alpha
        accepted = False
        g_sq = float(np.sum(G * G))
        for _ls in range(20):
            S_new = S - step * G
            S_new /= np.maximum(np.linalg.norm(S_new, axis=1, keepdims=True), 1e-12)
            E_new = problem.energy(S_new)
            if E_new <= E - 1e-4 * step * g_sq:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        G_new = _project_tangent(S_new, problem.gradient(S_new))
        dS = S_new - S
        dG = G_new - G
        denom = float(np.sum(dS * dG))
        if denom > 1e-14:
            alpha = float(np.clip(np.sum(dS * dS) / denom, 1e-6, 5.0))
        else:
            alpha = min(max(step * 1.5, 1e-5), 2.0)

        S, E, G = S_new, E_new, G_new
        g_norm = float(np.linalg.norm(G)) / np.sqrt(problem.n_sites)
    return S, E, g_norm


def _skyrmion_lattice_ansatz(lx: int, ly: int, basis: int, n_skx: int = 1, helicity: float = 0.0) -> np.ndarray:
    """Construct analytical Neel (helicity=0) or Bloch (helicity=pi/2) skyrmion seed on 2D lattice."""
    xs, ys = np.meshgrid(np.arange(lx), np.arange(ly), indexing="ij")
    S = np.zeros((lx, ly, basis, 3), dtype=np.float64)
    S[:, :, :, 2] = 1.0

    centers = [(lx / 2.0, ly / 2.0)] if n_skx == 1 else [
        (lx * 0.25, ly * 0.25), (lx * 0.75, ly * 0.75),
    ]
    radius = max(2.2, min(lx, ly) / (2.5 * np.sqrt(n_skx)))

    for cx, cy in centers:
        dx = (xs - cx + lx / 2.0) % lx - lx / 2.0
        dy = (ys - cy + ly / 2.0) % ly - ly / 2.0
        r = np.sqrt(dx * dx + dy * dy)
        phi = np.arctan2(dy, dx) + helicity
        theta = np.pi * np.exp(-((r / radius) ** 2))
        mask = r < 2.2 * radius
        for b in range(basis):
            S[mask, b, 0] = np.sin(theta[mask]) * np.cos(phi[mask])
            S[mask, b, 1] = np.sin(theta[mask]) * np.sin(phi[mask])
            S[mask, b, 2] = np.cos(theta[mask])

    flat = S.reshape(-1, 3)
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    return flat


def relax_riemannian_s2(
    problem: TensorSpinProblem,
    *,
    extra_seeds: dict[str, np.ndarray] | None = None,
    n_random: int = 3,
    seed: int = 0,
    max_steps: int = 600,
    include_heuristic_seeds: bool = False,
) -> RelaxResult:
    """Multi-start Riemannian relaxation on (S^2)^N.

    Note: `include_heuristic_seeds` defaults to `False` so polishing neural proposals
    strictly refines the supplied candidates without adding analytical/FM seeds.
    """
    t0 = perf_counter()
    rng = np.random.default_rng(seed)
    rx, ry, rz = problem.repeat
    B = problem.basis_size
    n = problem.n_sites

    seeds: list[tuple[str, np.ndarray]] = []
    if extra_seeds:
        for lbl, arr in extra_seeds.items():
            seeds.append((lbl, np.asarray(arr, dtype=np.float64)))

    if include_heuristic_seeds:
        fm = np.zeros((n, 3), dtype=np.float64)
        fm[:, 2] = 1.0
        seeds.append(("fm_z", fm))
        if rz == 1 and rx >= 6 and ry >= 6:
            seeds.append(("skx_neel_1", _skyrmion_lattice_ansatz(rx, ry, B, n_skx=1, helicity=0.0)))
            seeds.append(("skx_neel_2", _skyrmion_lattice_ansatz(rx, ry, B, n_skx=2, helicity=0.0)))
            seeds.append(("skx_bloch_1", _skyrmion_lattice_ansatz(rx, ry, B, n_skx=1, helicity=np.pi / 2)))

    for k in range(n_random):
        r0 = rng.standard_normal((n, 3))
        r0 /= np.maximum(np.linalg.norm(r0, axis=1, keepdims=True), 1e-12)
        seeds.append((f"random_{k}", r0))

    if not seeds:
        raise ValueError("relax_riemannian_s2 received zero seeds (provide extra_seeds, n_random>0, or include_heuristic_seeds=True).")

    best_S, best_E, best_lbl, best_gn = None, np.inf, "", np.inf
    all_e_ps: list[float] = []
    for lbl, S0 in seeds:
        S_opt, E_opt, gn = _riemannian_gd_barzilai_borwein(problem, S0, max_steps=max_steps)
        all_e_ps.append(float(E_opt / n))
        if E_opt < best_E:
            best_S, best_E, best_lbl, best_gn = S_opt, E_opt, lbl, gn

    assert best_S is not None
    q_top = berg_luscher_topological_charge(best_S, rx, ry, B) if rz == 1 else 0.0
    return RelaxResult(
        spins=best_S,
        energy_mev=best_E,
        energy_per_site_mev=best_E / n,
        topological_charge=q_top,
        best_seed_label=best_lbl,
        grad_norm=best_gn,
        solve_s=perf_counter() - t0,
        all_energies_per_site_mev=tuple(all_e_ps),
        median_energy_per_site_mev=float(np.median(all_e_ps)),
    )
