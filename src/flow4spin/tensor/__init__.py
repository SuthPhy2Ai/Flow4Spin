"""Right-leg tensor spin Hamiltonian IR, periodic Tensor Max-Cut SDP, Bareiss certification, and gold-standard baselines."""

from .baselines import BaselineResult, solve_pt_overrelaxation, solve_riemannian_lbfgs
from .datasets import (
    build_chiral_skyrmion_2d,
    build_commensurate_skyrmion_2d,
    build_pd_fe_ir111,
    build_triangular_120_afm,
    load_tb2j_tensor,
)
from .riemannian import RelaxResult, berg_luscher_topological_charge, relax_riemannian_s2
from .schema import TensorSpinProblem, dmi_matrix
from .tensor_certificate import ExactTensorCertificate, certify_tensor_dual
from .tensor_sdp import TensorSDPResult, solve_tensor_periodic_sdp

__all__ = [
    "TensorSpinProblem",
    "dmi_matrix",
    "build_triangular_120_afm",
    "build_chiral_skyrmion_2d",
    "build_commensurate_skyrmion_2d",
    "build_pd_fe_ir111",
    "load_tb2j_tensor",
    "RelaxResult",
    "berg_luscher_topological_charge",
    "relax_riemannian_s2",
    "BaselineResult",
    "solve_pt_overrelaxation",
    "solve_riemannian_lbfgs",
    "TensorSDPResult",
    "solve_tensor_periodic_sdp",
    "ExactTensorCertificate",
    "certify_tensor_dual",
]
