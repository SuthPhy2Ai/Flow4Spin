"""Left-leg pure SO(3)-equivariant spherical Riemannian flow matching and batched manifold polish."""

from .geometry import (
    SinusoidalTimeEmbedding,
    align_target_spins,
    detect_continuous_spin_symmetry,
    exp_map_s2,
    fft_align_periodic_spins,
    log_map_s2,
    normalize_s2,
    parallel_transport_s2,
    project_tangent_s2,
    slerp_s2_and_velocity,
)
from .network import (
    RELEASE_TAG,
    EquivariantTensorSpinLayer,
    SpinFlowNet,
    SpinFlowProposal,
    TorchSpinGraph,
    integrate_spin_flow,
    problem_to_torch_graph,
    save_flow4spin_checkpoint,
    torch_energy_per_site,
    torch_exact_effective_field,
)
from .polish import polish_riemannian_torch, polish_rlbfgs_torch
from .solver import Flow4SpinResult, Flow4SpinSolver, TensorProposalBatch, TensorProposalModel

__all__ = [
    "RELEASE_TAG",
    "normalize_s2",
    "project_tangent_s2",
    "exp_map_s2",
    "log_map_s2",
    "parallel_transport_s2",
    "slerp_s2_and_velocity",
    "fft_align_periodic_spins",
    "detect_continuous_spin_symmetry",
    "align_target_spins",
    "SinusoidalTimeEmbedding",
    "TorchSpinGraph",
    "problem_to_torch_graph",
    "torch_energy_per_site",
    "torch_exact_effective_field",
    "EquivariantTensorSpinLayer",
    "SpinFlowNet",
    "integrate_spin_flow",
    "polish_riemannian_torch",
    "polish_rlbfgs_torch",
    "save_flow4spin_checkpoint",
    "SpinFlowProposal",
    "TensorProposalBatch",
    "TensorProposalModel",
    "Flow4SpinResult",
    "Flow4SpinSolver",
]
