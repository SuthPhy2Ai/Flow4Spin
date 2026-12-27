"""Dual-leg Flow4Spin solver coupling refactored neural flow proposals with frozen Bareiss certification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol
import numpy as np
import torch

from flow4spin.tensor.riemannian import berg_luscher_topological_charge, relax_riemannian_s2
from flow4spin.tensor.schema import TensorSpinProblem
from flow4spin.tensor.tensor_certificate import ExactTensorCertificate, certify_tensor_dual
from flow4spin.tensor.tensor_sdp import TensorSDPResult, solve_tensor_periodic_sdp


@dataclass(frozen=True)
class TensorProposalBatch:
    """Batch of K candidate unit-vector spin configurations on (S^2)^N."""

    spins: np.ndarray
    inference_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class TensorProposalModel(Protocol):
    model_id: str

    def propose(
        self,
        problem: TensorSpinProblem,
        *,
        num_samples: int = 8,
        seed: int = 0,
        s0_override: np.ndarray | None = None,
    ) -> TensorProposalBatch:
        ...


@dataclass(frozen=True)
class Flow4SpinResult:
    model_id: str
    energy_per_site_mev: float
    exact_lower_per_site_mev: float | None
    exact_verified: bool
    optimality_gap_mev: float | None
    topological_charge_Q: float
    spins: np.ndarray
    certificate: ExactTensorCertificate | None
    median_energy_per_site_mev: float | None = None
    pure_flow_best_mev: float | None = None
    pure_flow_median_mev: float | None = None
    all_energies_mev: tuple[float, ...] = ()
    used_sdp_spectral_prior: bool = False


class Flow4SpinSolver:
    """Composes Flow4Spin neural left-leg sampling/polish with frozen right-leg Bareiss certification."""

    def __init__(
        self,
        model: TensorProposalModel,
        *,
        num_samples: int = 8,
        polish_steps: int = 80,
        polish_backend: str = "auto",
        certify_right_leg: bool = True,
        use_sdp_spectral_prior: bool = False,
        sdp_prior_mix: float = 0.35,
    ) -> None:
        self.model = model
        self.num_samples = num_samples
        self.polish_steps = polish_steps
        self.polish_backend = polish_backend
        self.certify_right_leg = certify_right_leg
        self.use_sdp_spectral_prior = use_sdp_spectral_prior
        self.sdp_prior_mix = float(sdp_prior_mix)

    def _build_sdp_spectral_prior(
        self, problem: TensorSpinProblem, sdp: TensorSDPResult, *, num_samples: int, seed: int
    ) -> np.ndarray:
        """Construct spherical mixture around the Right-Leg Bloch SDP soft-mode subspace."""
        rng = np.random.default_rng(seed)
        noise = rng.normal(size=(num_samples, problem.n_sites, 3)).astype(np.float64)
        noise /= np.maximum(np.linalg.norm(noise, axis=-1, keepdims=True), 1e-12)
        if sdp.spiral_spins is None:
            return noise
        base = np.asarray(sdp.spiral_spins, dtype=np.float64)
        s0 = noise.copy()
        n_coupled = max(1, num_samples // 2)
        rx, ry, rz = problem.repeat
        B = problem.basis_size
        base_grid = base.reshape(rx, ry, rz, B, 3)
        for k in range(n_coupled):
            dx = int(rng.integers(0, rx))
            dy = int(rng.integers(0, ry))
            dz = int(rng.integers(0, rz))
            shifted = np.roll(base_grid, shift=(dx, dy, dz), axis=(0, 1, 2)).reshape(problem.n_sites, 3)
            mix = (1.0 - self.sdp_prior_mix) * noise[k] + self.sdp_prior_mix * shifted
            mix /= np.maximum(np.linalg.norm(mix, axis=-1, keepdims=True), 1e-12)
            s0[k] = mix
        return s0

    def solve(self, problem: TensorSpinProblem, *, seed: int = 0) -> Flow4SpinResult:
        sdp: TensorSDPResult | None = None
        cert: ExactTensorCertificate | None = None
        exact_lb: float | None = None

        s0_override: np.ndarray | None = None
        ok_per_fast = False
        if self.use_sdp_spectral_prior or self.certify_right_leg:
            ok_per_fast, _, _ = problem.exact_edge_vs_kernel_l1_residual()

        if self.use_sdp_spectral_prior and ok_per_fast:
            sdp = solve_tensor_periodic_sdp(problem)
            s0_override = self._build_sdp_spectral_prior(
                problem, sdp, num_samples=self.num_samples, seed=seed
            )

        if s0_override is not None:
            batch = self.model.propose(
                problem, num_samples=self.num_samples, seed=seed, s0_override=s0_override
            )
        else:
            batch = self.model.propose(problem, num_samples=self.num_samples, seed=seed)

        already_polished = int(batch.metadata.get("gpu_polish_steps", 0)) > 0

        candidate_spins = list(batch.spins)
        # Polish SDP soft-mode spiral symmetrically on the SAME backend & precision as neural proposals
        if self.use_sdp_spectral_prior and sdp is not None and sdp.spiral_spins is not None:
            spiral_s = np.asarray(sdp.spiral_spins, dtype=np.float64)
            if already_polished and self.polish_backend != "none":
                if hasattr(self.model, "polish_candidates") and hasattr(self.model, "device"):
                    from flow4spin.neural.network import problem_to_torch_graph

                    g_sp = problem_to_torch_graph(
                        problem,
                        use_weighted_topk=getattr(self.model.model, "use_weighted_topk", True),
                        topk_edges=getattr(self.model.model, "topk_edges", 24),
                        device=self.model.device,
                    )
                    s_t = torch.from_numpy(spiral_s[None, :, :]).to(self.model.device)
                    s_pol = self.model.polish_candidates(g_sp, s_t)
                    spiral_s = s_pol[0].detach().cpu().numpy().astype(np.float64)
                    spiral_s /= np.maximum(np.linalg.norm(spiral_s, axis=-1, keepdims=True), 1e-15)
                else:
                    rel_sp = relax_riemannian_s2(
                        problem,
                        extra_seeds={"sdp_spiral": spiral_s},
                        n_random=0,
                        seed=seed,
                        max_steps=min(self.polish_steps, 80),
                        include_heuristic_seeds=False,
                    )
                    spiral_s = rel_sp.spins
            candidate_spins.append(spiral_s)

        if self.polish_backend == "none" or (self.polish_backend == "auto" and already_polished):
            norm_candidates = []
            for s in candidate_spins:
                s64 = np.asarray(s, dtype=np.float64)
                s64 = s64 / np.maximum(np.linalg.norm(s64, axis=-1, keepdims=True), 1e-15)
                norm_candidates.append(s64)
            energies = np.array([problem.energy(s) / float(problem.n_sites) for s in norm_candidates], dtype=np.float64)
            best_idx = int(np.argmin(energies))
            best_spins = norm_candidates[best_idx]
            best_e_ps = float(energies[best_idx])
            med_e_ps = float(np.median(energies[: self.num_samples]))
            all_e_ps = tuple(float(x) for x in energies)
        else:
            extra_seeds = {f"{self.model.model_id}_{k}": candidate_spins[k] for k in range(len(candidate_spins))}
            rel = relax_riemannian_s2(
                problem,
                extra_seeds=extra_seeds,
                n_random=0,
                seed=seed,
                max_steps=self.polish_steps,
                include_heuristic_seeds=False,
            )
            best_spins = rel.spins
            best_e_ps = rel.energy_per_site_mev
            med_e_ps = float(np.median(rel.all_energies_per_site_mev[: self.num_samples]))
            all_e_ps = rel.all_energies_per_site_mev

        gap = None
        if self.certify_right_leg:
            if ok_per_fast:
                if sdp is None:
                    sdp = solve_tensor_periodic_sdp(problem)
                cert = certify_tensor_dual(problem, sdp.dual_lam, sdp.dual_mu)
                if cert.verified:
                    exact_lb = cert.exact_lower_per_site_mev
                    gap = max(0.0, best_e_ps - exact_lb)
            else:
                cert = certify_tensor_dual(problem, np.zeros(problem.basis_size), 0.0)

        rx, ry, rz = problem.repeat
        if rz == 1 and problem.n_sites == rx * ry * problem.basis_size:
            pid_lo = problem.problem_id.lower()
            is_tri = (
                problem.basis_size == 1
                and (
                    problem.metadata.get("lattice") == "triangular"
                    or any(tok in pid_lo for tok in ("pdfeir", "frust_tri", "rhfeir", "tri_", "triangular"))
                )
            )
            if is_tri:
                S2d = best_spins.reshape(rx, ry, 3)
                Sx = np.roll(S2d, -1, axis=0)
                Sy = np.roll(S2d, -1, axis=1)
                Sxy = np.roll(Sx, -1, axis=1)
                def _tri_om(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
                    num = np.sum(a * np.cross(b, c), axis=-1)
                    den = 1.0 + np.sum(a * b, axis=-1) + np.sum(b * c, axis=-1) + np.sum(c * a, axis=-1)
                    return 2.0 * np.arctan2(num, den)
                q_top = float(np.sum(_tri_om(S2d, Sx, Sy) + _tri_om(Sx, Sxy, Sy)) / (4.0 * np.pi))
            else:
                q_top = berg_luscher_topological_charge(best_spins, rx, ry, problem.basis_size)
        else:
            q_top = 0.0
        return Flow4SpinResult(
            model_id=self.model.model_id,
            energy_per_site_mev=best_e_ps,
            exact_lower_per_site_mev=exact_lb,
            exact_verified=bool(cert is not None and cert.verified),
            optimality_gap_mev=gap,
            topological_charge_Q=q_top,
            spins=best_spins,
            certificate=cert,
            median_energy_per_site_mev=med_e_ps,
            pure_flow_best_mev=batch.metadata.get("pure_flow_best_mev"),
            pure_flow_median_mev=batch.metadata.get("pure_flow_median_mev"),
            all_energies_mev=all_e_ps,
            used_sdp_spectral_prior=bool(s0_override is not None),
        )
