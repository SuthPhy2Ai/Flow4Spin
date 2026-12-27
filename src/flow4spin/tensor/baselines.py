"""Continuous-Spin Optimization Baselines on (S^2)^N.

Design guarantees:
  1. `solve_riemannian_lbfgs`:
     - Unconditionally transports all stored `(s_k, y_k)` onto `T_{S_new}(S^2)^N` on every
       accepted step, recomputes `rho_k = 1.0 / <s_k, y_k>` after non-isometric projection, and
       prunes any pair where `<s_k, y_k> <= 1e-14` (preserving exact secant equation & H_k > 0!).
     - On Armijo line-search failure with non-empty history, clears history and retries steepest
       descent `-G` instead of prematurely aborting.
  2. `solve_pt_overrelaxation`:
     - Computes proper energy scale `e_scale` from Frobenius norms of `J`, `on_site_A`, and `B`
       (fixing 3x temperature underestimate & zero-edge handling).
     - Uses randomized site order during overrelaxation for detailed balance and exact energy
       refresh every 10 sweeps (preventing incremental drift in replica exchange).
     - Computes `best` & `median` over `num_runs` independent **cold-replica (`T_min`)** endpoints
       (NEVER contaminating median with hot paramagnetic bath replicas!).
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import numpy as np

from .riemannian import berg_luscher_topological_charge
from .schema import TensorSpinProblem


@dataclass(frozen=True)
class BaselineResult:
    method: str
    best_spins: np.ndarray
    best_energy_per_site_mev: float
    median_energy_per_site_mev: float
    all_energies_per_site_mev: tuple[float, ...]
    topological_charge_Q: float
    solve_s: float
    metadata: dict


def _project_tangent(S: np.ndarray, V: np.ndarray) -> np.ndarray:
    return V - np.sum(V * S, axis=1, keepdims=True) * S


def _riemannian_lbfgs_single(
    problem: TensorSpinProblem,
    S0: np.ndarray,
    *,
    max_steps: int = 200,
    history_size: int = 10,
    tol: float = 1e-8,
) -> tuple[np.ndarray, float]:
    """Single-trajectory two-loop Riemannian L-BFGS on (S^2)^N with exact transported curvature."""
    S = S0 / np.maximum(np.linalg.norm(S0, axis=1, keepdims=True), 1e-12)
    E = problem.energy(S)
    G = _project_tangent(S, problem.gradient(S))
    g_norm = float(np.linalg.norm(G)) / np.sqrt(problem.n_sites)

    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    for _ in range(max_steps):
        if g_norm < tol:
            break

        def _compute_direction(use_hist: bool) -> tuple[np.ndarray, float]:
            if not use_hist or not s_hist:
                d_sd = -G
                return d_sd, -float(np.sum(G * G))
            q = G.copy()
            alphas: list[float] = []
            for s_k, y_k, rho_k in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
                a_k = rho_k * float(np.sum(s_k * q))
                alphas.append(a_k)
                q = q - a_k * y_k
            sy_last = float(np.sum(s_hist[-1] * y_hist[-1]))
            yy_last = float(np.sum(y_hist[-1] * y_hist[-1]))
            gamma = float(np.clip(sy_last / max(yy_last, 1e-16), 1e-4, 10.0))
            r = gamma * q
            for s_k, y_k, rho_k, a_k in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
                b_k = rho_k * float(np.sum(y_k * r))
                r = r + s_k * (a_k - b_k)
            d_q = _project_tangent(S, -r)
            gd_q = float(np.sum(G * d_q))
            if gd_q >= 0.0:
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
                d_sd = -G
                return d_sd, -float(np.sum(G * G))
            return d_q, gd_q

        def _line_search(d_dir: np.ndarray, gd_val: float) -> tuple[bool, np.ndarray, float, float]:
            step_try = 1.0 if s_hist else min(1.0, 0.25 / max(1.0, g_norm))
            for _ls in range(14):
                cand = S + step_try * d_dir
                cand /= np.maximum(np.linalg.norm(cand, axis=1, keepdims=True), 1e-12)
                e_cand = problem.energy(cand)
                if e_cand <= E + 1e-4 * step_try * gd_val:
                    return True, cand, e_cand, step_try
                step_try *= 0.5
            return False, S, E, 0.0

        d, gd = _compute_direction(use_hist=True)
        accepted, S_new, E_new, step = _line_search(d, gd)
        if not accepted and s_hist:
            # Clear potentially ill-conditioned L-BFGS history and retry steepest descent -G!
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            d, gd = _compute_direction(use_hist=False)
            accepted, S_new, E_new, step = _line_search(d, gd)
        if not accepted:
            break

        G_new = _project_tangent(S_new, problem.gradient(S_new))

        # Unconditionally transport ALL existing history onto T_{S_new} AND recompute rho_k = 1 / <s_k, y_k>!
        new_s_hist: list[np.ndarray] = []
        new_y_hist: list[np.ndarray] = []
        new_rho_hist: list[float] = []
        for sv, yv in zip(s_hist, y_hist):
            sv_t = _project_tangent(S_new, sv)
            yv_t = _project_tangent(S_new, yv)
            sy_t = float(np.sum(sv_t * yv_t))
            if sy_t > 1e-14:
                new_s_hist.append(sv_t)
                new_y_hist.append(yv_t)
                new_rho_hist.append(1.0 / sy_t)

        s_vec = _project_tangent(S_new, step * d)
        y_vec = G_new - _project_tangent(S_new, G)
        sy = float(np.sum(s_vec * y_vec))
        if sy > 1e-14:
            new_s_hist.append(s_vec)
            new_y_hist.append(y_vec)
            new_rho_hist.append(1.0 / sy)

        if len(new_s_hist) > history_size:
            new_s_hist = new_s_hist[-history_size:]
            new_y_hist = new_y_hist[-history_size:]
            new_rho_hist = new_rho_hist[-history_size:]

        s_hist, y_hist, rho_hist = new_s_hist, new_y_hist, new_rho_hist
        S, E, G = S_new, E_new, G_new
        g_norm = float(np.linalg.norm(G)) / np.sqrt(problem.n_sites)

    return S, E


def solve_riemannian_lbfgs(
    problem: TensorSpinProblem,
    *,
    num_samples: int = 8,
    max_steps: int = 200,
    history_size: int = 10,
    seed: int = 0,
    init_spins: np.ndarray | None = None,
) -> BaselineResult:
    """Multi-start Riemannian L-BFGS baseline reporting BOTH best (min) and median."""
    t0 = perf_counter()
    rng = np.random.default_rng(seed)
    if init_spins is not None:
        starts = np.asarray(init_spins, dtype=np.float64)
    else:
        starts = rng.standard_normal((num_samples, problem.n_sites, 3))
        starts /= np.maximum(np.linalg.norm(starts, axis=-1, keepdims=True), 1e-12)

    all_e: list[float] = []
    best_e = np.inf
    best_s = starts[0]
    for k in range(starts.shape[0]):
        s_opt, e_opt = _riemannian_lbfgs_single(problem, starts[k], max_steps=max_steps, history_size=history_size)
        e_ps = float(e_opt / problem.n_sites)
        all_e.append(e_ps)
        if e_ps < best_e:
            best_e = e_ps
            best_s = s_opt

    rx, ry, rz = problem.repeat
    q_top = berg_luscher_topological_charge(best_s, rx, ry, problem.basis_size) if rz == 1 else 0.0
    return BaselineResult(
        method="Riemannian-LBFGS",
        best_spins=best_s,
        best_energy_per_site_mev=best_e,
        median_energy_per_site_mev=float(np.median(all_e)),
        all_energies_per_site_mev=tuple(all_e),
        topological_charge_Q=q_top,
        solve_s=perf_counter() - t0,
        metadata={"num_samples": int(starts.shape[0]), "max_steps": max_steps, "history_size": history_size},
    )


def _build_adjacency(problem: TensorSpinProblem) -> tuple[list[np.ndarray], list[np.ndarray]]:
    n = problem.n_sites
    nbrs: list[list[int]] = [[] for _ in range(n)]
    mats: list[list[np.ndarray]] = [[] for _ in range(n)]
    for idx in range(len(problem.u)):
        i, j = int(problem.u[idx]), int(problem.v[idx])
        m = problem.J[idx]
        nbrs[i].append(j)
        mats[i].append(m)
        nbrs[j].append(i)
        mats[j].append(m.T)
    return [np.asarray(x, dtype=np.int32) for x in nbrs], [
        np.asarray(x, dtype=np.float64) if x else np.zeros((0, 3, 3), dtype=np.float64) for x in mats
    ]


def _run_single_pt_ladder(
    problem: TensorSpinProblem,
    nbrs: list[np.ndarray],
    mats: list[np.ndarray],
    A_sia: np.ndarray,
    e_scale: float,
    *,
    num_replicas: int,
    n_sweeps: int,
    overrelax_per_sweep: int,
    t_min: float,
    t_max: float,
    final_lbfgs_steps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Run one Parallel Tempering + Overrelaxation ladder and return the quenched COLDEST replica."""
    n = problem.n_sites
    B = problem.B
    temps = np.geomspace(t_min * e_scale, t_max * e_scale, num_replicas)
    betas = 1.0 / temps

    replicas = rng.standard_normal((num_replicas, n, 3))
    replicas /= np.maximum(np.linalg.norm(replicas, axis=-1, keepdims=True), 1e-12)
    energies = np.array([problem.energy(replicas[r]) for r in range(num_replicas)], dtype=np.float64)

    def local_eff_field(S: np.ndarray, i: int) -> np.ndarray:
        h = B[i].copy()
        if len(nbrs[i]):
            h -= np.einsum("mij,mj->i", mats[i], S[nbrs[i]])
        return h

    for sw in range(n_sweeps):
        for r in range(num_replicas):
            S = replicas[r]
            beta = betas[r]
            cone = min(1.0, max(0.12, 0.8 * (temps[r] / temps[-1]) ** 0.5))
            # 1) Randomized Metropolis sweep
            for i in rng.permutation(n):
                ii = int(i)
                s_old = S[ii]
                h_lin = local_eff_field(S, ii)
                a_i = A_sia[ii]
                e_old = -float(h_lin @ s_old) - float(s_old @ a_i @ s_old)
                prop = s_old + cone * rng.standard_normal(3)
                prop /= max(float(np.linalg.norm(prop)), 1e-12)
                e_new = -float(h_lin @ prop) - float(prop @ a_i @ prop)
                de = e_new - e_old
                if de <= 0.0 or rng.random() < np.exp(-beta * de):
                    S[ii] = prop
                    energies[r] += de

            # 2) Randomized microcanonical overrelaxation sweeps (satisfies detailed balance!)
            for _ in range(overrelax_per_sweep):
                for i in rng.permutation(n):
                    ii = int(i)
                    h_lin = local_eff_field(S, ii)
                    hn = float(np.linalg.norm(h_lin))
                    if hn > 1e-12:
                        h_hat = h_lin / hn
                        s_old = S[ii]
                        s_ref = 2.0 * float(s_old @ h_hat) * h_hat - s_old
                        s_ref /= max(float(np.linalg.norm(s_ref)), 1e-12)
                        a_i = A_sia[ii]
                        de_a = -(float(s_ref @ a_i @ s_ref) - float(s_old @ a_i @ s_old))
                        if de_a <= 0.0 or rng.random() < np.exp(-beta * de_a):
                            S[ii] = s_ref
                            energies[r] += de_a

        # Exact energy refresh every 10 sweeps to eliminate any floating-point accumulation drift
        if (sw + 1) % 10 == 0:
            for r in range(num_replicas):
                energies[r] = problem.energy(replicas[r])

        # 3) Parallel Tempering replica exchange
        parity = sw % 2
        for r in range(parity, num_replicas - 1, 2):
            delta = (betas[r] - betas[r + 1]) * (energies[r] - energies[r + 1])
            if delta >= 0.0 or rng.random() < np.exp(delta):
                replicas[[r, r + 1]] = replicas[[r + 1, r]]
                energies[r], energies[r + 1] = energies[r + 1], energies[r]

    # Return quenched COLDEST replica (r = 0) — NEVER contaminate statistics with hot bath replicas!
    cold_s = replicas[0]
    if final_lbfgs_steps > 0:
        s_q, e_q = _riemannian_lbfgs_single(problem, cold_s, max_steps=final_lbfgs_steps)
    else:
        s_q, e_q = cold_s, problem.energy(cold_s)
    return s_q, float(e_q / n)


def solve_pt_overrelaxation(
    problem: TensorSpinProblem,
    *,
    num_replicas: int = 8,
    num_runs: int = 4,
    n_sweeps: int = 60,
    overrelax_per_sweep: int = 2,
    t_min: float = 0.02,
    t_max: float = 2.0,
    final_lbfgs_steps: int = 60,
    seed: int = 0,
) -> BaselineResult:
    """Parallel Tempering + Microcanonical Overrelaxation reporting clean COLD-REPLICA best & median."""
    t0 = perf_counter()
    rng = np.random.default_rng(seed)
    n = problem.n_sites
    nbrs, mats = _build_adjacency(problem)
    A_sia = problem.on_site_anisotropy_matrices()

    # Exact physical energy scale including J Frobenius norm (normalized by sqrt(3) so ||J I_3||_F/sqrt(3) = |J|),
    # single-ion anisotropy A_sia, and Zeeman field B (no 3x underestimate, safe for 0-edge problems!)
    if len(problem.u) > 0:
        j_eff = float(np.mean(np.linalg.norm(problem.J.reshape(-1, 9), axis=-1)) / np.sqrt(3.0))
        deg_mean = float(2.0 * len(problem.u) / max(1, n))
        j_scale = j_eff * max(1.0, deg_mean / 2.0)
    else:
        j_scale = 0.0
    a_scale = float(np.mean(np.linalg.norm(A_sia.reshape(n, 9), axis=-1)))
    b_scale = float(np.mean(np.linalg.norm(problem.B, axis=-1)))
    e_scale = max(0.5, j_scale + a_scale + b_scale)

    all_cold_e: list[float] = []
    best_e = np.inf
    best_s = np.zeros((n, 3), dtype=np.float64)
    for _ in range(max(1, num_runs)):
        s_cold, e_cold = _run_single_pt_ladder(
            problem,
            nbrs,
            mats,
            A_sia,
            e_scale,
            num_replicas=num_replicas,
            n_sweeps=n_sweeps,
            overrelax_per_sweep=overrelax_per_sweep,
            t_min=t_min,
            t_max=t_max,
            final_lbfgs_steps=final_lbfgs_steps,
            rng=rng,
        )
        all_cold_e.append(e_cold)
        if e_cold < best_e:
            best_e = e_cold
            best_s = s_cold

    rx, ry, rz = problem.repeat
    q_top = berg_luscher_topological_charge(best_s, rx, ry, problem.basis_size) if rz == 1 else 0.0
    return BaselineResult(
        method="PT+Overrelaxation",
        best_spins=best_s,
        best_energy_per_site_mev=best_e,
        median_energy_per_site_mev=float(np.median(all_cold_e)),
        all_energies_per_site_mev=tuple(all_cold_e),
        topological_charge_Q=q_top,
        solve_s=perf_counter() - t0,
        metadata={
            "num_replicas": num_replicas,
            "num_runs_cold_samples": max(1, num_runs),
            "n_sweeps": n_sweeps,
            "overrelax_per_sweep": overrelax_per_sweep,
            "e_scale": e_scale,
            "final_lbfgs_steps": final_lbfgs_steps,
            "median_computed_on_cold_replicas_only": True,
        },
    )
