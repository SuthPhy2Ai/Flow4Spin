"""Mature External Atomistic Spin Software Baseline: Forschungszentrum Julich Spirit 2.2.0.

Wraps Spirit's production C++ engine (Muller et al., Phys. Rev. B 99, 224414 (2019)) for:
  1. `spirit:llg_lbfgs` — Direct static energy minimization via Spirit's LLG / L-BFGS-OSO solver.
  2. `spirit:mc_tempered` — Tempered Metropolis Monte Carlo via Spirit's native C++ METHOD_MC
     followed by L-BFGS-OSO static convergence.

All resulting spin configurations are independently re-scored on the exact same
`TensorSpinProblem.energy(S)` to guarantee 100% apples-to-apples energy comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np

from .riemannian import berg_luscher_topological_charge
from .schema import TensorSpinProblem


@dataclass(frozen=True)
class SpiritResult:
    method: str
    energy_mev: float
    energy_per_site_mev: float
    topological_charge: float
    spins: np.ndarray
    solve_s: float


def _decompose_3x3_to_spirit_j_dmi(mat: np.ndarray) -> tuple[float, tuple[float, float, float], float]:
    """Decompose 3x3 matrix M (in H = +S_i^T M S_j) into Spirit's (-J S_i.S_j - D.(S_i x S_j)).

    Returns (J_spirit, (Dx, Dy, Dz)_spirit, max_aniso_residual).
    Spirit convention: H_spirit = -sum_{<i,j>} J_ij S_i.S_j - sum_{<i,j>} D_ij.(S_i x S_j).
    Our convention:    H_ours   = +sum_{i<j}   S_i^T J_e S_j.
    Therefore:
      J_spirit = -trace(M)/3
      For skew part A = (M - M^T)/2: S_i^T A S_j = D_ours . (S_i x S_j)
        where D_ours = (A[1,2], A[2,0], A[0,1]) => D_spirit = -D_ours!
    """
    j_iso_ours = float(np.trace(mat)) / 3.0
    sym = 0.5 * (mat + mat.T) - j_iso_ours * np.eye(3)
    skew = 0.5 * (mat - mat.T)
    d_ours = (float(skew[1, 2]), float(skew[2, 0]), float(skew[0, 1]))
    # Convert to Spirit sign convention (H = -J S.S - D.(S x S))
    return -j_iso_ours, (-d_ours[0], -d_ours[1], -d_ours[2]), float(np.max(np.abs(sym)))


def _write_spirit_files(problem: TensorSpinProblem, work_dir: Path) -> tuple[Path, Path]:
    rx, ry, rz = problem.repeat
    B = problem.basis_size
    kernel = problem.build_periodic_kernel()

    # Build unique undirected periodic pairs from kernel (avoid double counting (a,b,d) and (b,a,-d))
    pairs_lines = ["i j da db dc Jij Dij Dijx Dijy Dijz"]
    seen_pairs = set()
    for (a, b_idx, (dx, dy, dz)), mat in sorted(kernel.items()):
        # Convert modular shift to centered [-R/2, R/2) for clean Spirit periodic indexing
        cdx = dx - rx if dx > rx // 2 else dx
        cdy = dy - ry if dy > ry // 2 else dy
        cdz = dz - rz if dz > rz // 2 else dz
        rev_key = (b_idx, a, (-cdx, -cdy, -cdz))
        fwd_key = (a, b_idx, (cdx, cdy, cdz))
        if rev_key in seen_pairs or fwd_key in seen_pairs:
            continue
        seen_pairs.add(fwd_key)
        # Note: kernel stores directed matrix K where H = 0.5 * sum_{r,a,b,d} S^T K S.
        # Each undirected pair in Spirit contributes once to H_spirit = -J S_i.S_j - D.(S_i x S_j),
        # which equals S^T K S for the pair (i<j), so we pass K directly!
        j_sp, (dx_s, dy_s, dz_s), aniso_res = _decompose_3x3_to_spirit_j_dmi(mat)
        if aniso_res > 1e-9:
            raise ValueError(
                f"Spirit heisenberg_pairs backend cannot represent traceless symmetric exchange anisotropy "
                f"(max |J_ani|={aniso_res:.3e} meV on pair ({a},{b_idx},{cdx},{cdy},{cdz})); refusing silent truncation."
            )
        d_mag = float(np.sqrt(dx_s * dx_s + dy_s * dy_s + dz_s * dz_s))
        if abs(j_sp) > 1e-12 or d_mag > 1e-12:
            ux, uy, uz = (dx_s / d_mag, dy_s / d_mag, dz_s / d_mag) if d_mag > 1e-12 else (0.0, 0.0, 0.0)
            pairs_lines.append(f"{a} {b_idx} {cdx} {cdy} {cdz} {j_sp:.10f} {d_mag:.10f} {ux:.10f} {uy:.10f} {uz:.10f}")

    pairs_file = work_dir / "pairs.txt"
    pairs_file.write_text("\n".join(pairs_lines) + "\n", encoding="ascii")

    # Anisotropy & external field (Spirit uses mu_s = 1.0, mu_B = 0.057883818014 meV/T)
    if problem.K_tensor is not None and float(np.max(np.abs(problem.K_tensor))) > 1e-12:
        raise ValueError(
            "Spirit baseline wrapper does not support general 3x3 K_tensor anisotropy; refusing silent truncation."
        )
    if float(np.max(np.abs(problem.Kz - problem.Kz[0]))) > 1e-12:
        raise ValueError(
            "Spirit baseline wrapper requires spatially uniform Kz; refusing silent truncation of inhomogeneous Kz."
        )
    if float(np.max(np.abs(problem.B - problem.B[0]))) > 1e-12:
        raise ValueError(
            "Spirit baseline wrapper requires spatially uniform B; refusing silent truncation of inhomogeneous B."
        )
    easy_ax = problem.effective_easy_axis()
    if float(np.max(np.abs(problem.Kz))) > 1e-12:
        if float(np.max(np.abs(easy_ax - easy_ax[0]))) > 1e-12:
            raise ValueError(
                "Spirit baseline wrapper requires uniform easy_axis across sites; refusing silent truncation."
            )
        aniso_norm = easy_ax[0] / max(float(np.linalg.norm(easy_ax[0])), 1e-12)
    else:
        aniso_norm = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    MU_B = 0.057883818014
    kz = float(problem.Kz[0])
    b_vec = problem.B[0]
    b_mag_mev = float(np.linalg.norm(b_vec))
    b_tesla = b_mag_mev / MU_B if b_mag_mev > 1e-14 else 0.0
    b_dir = (b_vec / b_mag_mev) if b_mag_mev > 1e-14 else np.array([0.0, 0.0, 1.0])

    # Basis positions (simple distinct fractional coords inside unit cell)
    basis_lines = [f"{k / max(1, B):.6f} {k / max(1, B):.6f} {k / max(1, B):.6f}" for k in range(B)]
    mu_s_str = " ".join(["1.0"] * B)

    cfg = f"""log_to_console 0
log_to_file 0
output_to_console 0
hamiltonian heisenberg_pairs
bravais_lattice sc
n_basis_cells {rx} {ry} {rz}
boundary_conditions 1 1 1
basis
{B}
{chr(10).join(basis_lines)}
mu_s {mu_s_str}
external_field_magnitude {b_tesla:.12f}
external_field_normal {b_dir[0]:.8f} {b_dir[1]:.8f} {b_dir[2]:.8f}
anisotropy_magnitude {kz:.10f}
anisotropy_normal {aniso_norm[0]:.8f} {aniso_norm[1]:.8f} {aniso_norm[2]:.8f}
interaction_pairs_file {pairs_file.as_posix()}
llg_n_iterations 2000
llg_n_iterations_log 2000
llg_force_convergence 1e-8
mc_n_iterations 1000
mc_n_iterations_log 1000
"""
    cfg_file = work_dir / "spirit.cfg"
    cfg_file.write_text(cfg, encoding="ascii")
    return cfg_file, pairs_file


def _reorder_spirit_to_flow4spin(spins_sp: np.ndarray, repeat: tuple[int, int, int], basis: int) -> np.ndarray:
    """Convert Spirit's (iz, iy, ix, basis) ordering to Collinear (ix, iy, iz, basis) ordering."""
    rx, ry, rz = repeat
    arr = np.asarray(spins_sp, dtype=np.float64).reshape(rz, ry, rx, basis, 3)
    # Transpose (rz, ry, rx, B, 3) -> (rx, ry, rz, B, 3)
    reordered = np.transpose(arr, (2, 1, 0, 3, 4)).reshape(-1, 3)
    norms = np.linalg.norm(reordered, axis=1, keepdims=True)
    return reordered / np.maximum(norms, 1e-12)


def run_spirit_llg(problem: TensorSpinProblem, *, n_restarts: int = 3, seed: int = 0) -> SpiritResult:
    """Run Forschungszentrum Julich Spirit 2.2.0 LLG/L-BFGS-OSO static minimization."""
    from spirit import configuration, parameters, simulation, state, system

    t0 = perf_counter()
    rx, ry, rz = problem.repeat
    B = problem.basis_size
    best_e = np.inf
    best_s = None

    with TemporaryDirectory(prefix="flow4spin_spirit_") as tmp:
        cfg_file, _ = _write_spirit_files(problem, Path(tmp))
        with state.State(str(cfg_file), quiet=True) as p_state:
            parameters.llg.set_convergence(p_state, 1e-8)
            parameters.llg.set_iterations(p_state, 3000, 3000)
            for k in range(n_restarts):
                if k == 0:
                    configuration.random(p_state)
                elif k == 1 and rz == 1 and rx >= 8:
                    configuration.plus_z(p_state)
                    configuration.skyrmion(p_state, radius=max(2.5, rx / 3.5), up_down=True)
                else:
                    configuration.random(p_state)
                simulation.start(p_state, simulation.METHOD_LLG, simulation.SOLVER_LBFGS_OSO)
                sp = np.array(system.get_spin_directions(p_state), copy=True)
                s_ai = _reorder_spirit_to_flow4spin(sp, problem.repeat, B)
                e = problem.energy(s_ai)
                if e < best_e:
                    best_e = e
                    best_s = s_ai

    q_top = berg_luscher_topological_charge(best_s, rx, ry, B) if rz == 1 else 0.0
    return SpiritResult(
        method="Spirit 2.2.0 LLG (L-BFGS-OSO)",
        energy_mev=best_e,
        energy_per_site_mev=best_e / problem.n_sites,
        topological_charge=q_top,
        spins=best_s,
        solve_s=perf_counter() - t0,
    )


def run_spirit_tempered_mc(problem: TensorSpinProblem, *, n_temps: int = 8, sweeps_per_temp: int = 400) -> SpiritResult:
    """Run Forschungszentrum Julich Spirit 2.2.0 Tempered Metropolis MC + L-BFGS-OSO quench."""
    from spirit import configuration, parameters, simulation, state, system

    t0 = perf_counter()
    rx, ry, rz = problem.repeat
    B = problem.basis_size
    # Estimate temperature scale in Kelvin (1 meV ~ 11.6045 K)
    j_scale_mev = float(np.max(np.abs(problem.J))) if len(problem.J) else 1.0
    t_hi_k = max(20.0, 25.0 * j_scale_mev)
    t_lo_k = max(0.05, 0.05 * j_scale_mev)
    temps = np.geomspace(t_hi_k, t_lo_k, n_temps)

    with TemporaryDirectory(prefix="flow4spin_spirit_mc_") as tmp:
        cfg_file, _ = _write_spirit_files(problem, Path(tmp))
        with state.State(str(cfg_file), quiet=True) as p_state:
            configuration.random(p_state)
            parameters.mc.set_iterations(p_state, sweeps_per_temp, sweeps_per_temp)
            for T_k in temps:
                parameters.mc.set_temperature(p_state, float(T_k))
                simulation.start(p_state, simulation.METHOD_MC)
            # Final zero-temperature static quench via Spirit L-BFGS-OSO
            parameters.llg.set_convergence(p_state, 1e-8)
            parameters.llg.set_iterations(p_state, 2000, 2000)
            simulation.start(p_state, simulation.METHOD_LLG, simulation.SOLVER_LBFGS_OSO)
            sp = np.array(system.get_spin_directions(p_state), copy=True)
            best_s = _reorder_spirit_to_flow4spin(sp, problem.repeat, B)
            best_e = problem.energy(best_s)

    q_top = berg_luscher_topological_charge(best_s, rx, ry, B) if rz == 1 else 0.0
    return SpiritResult(
        method="Spirit 2.2.0 Tempered MC + LLG",
        energy_mev=best_e,
        energy_per_site_mev=best_e / problem.n_sites,
        topological_charge=q_top,
        spins=best_s,
        solve_s=perf_counter() - t0,
    )
