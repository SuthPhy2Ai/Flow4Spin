"""Flow4Spin diagnostic verification suite gated by `test == on`."""

from .config import is_test_mode, set_test_mode, test_mode_context, test_mode_label
from .checks import (
    DiagnosticResult,
    run_all_diagnostics,
    check_p0_01_so3_equivariance,
    check_p0_02_tb2j_regex_zero_drop,
    check_p0_03_tb2j_unmerged_and_aliasing,
    check_p0_04_tb2j_double_counting_and_sia,
    check_p0_05_heuristic_seed_injection_and_neel_phase,
    check_p0_06_fair_statistics_min_vs_median,
    check_p0_07_cross_file_metric_consistency,
    check_p0_08_commensurate_skyrmion_defect_check,
    check_p0_09_figure_script_integrity_and_fake_data,
    check_p0_10_certificate_periodicity_and_gershgorin,
    check_p0_11_references_and_manuscript_bib,
    check_p0_12_provenance_hashes_and_repo_hygiene,
    check_p1_algorithmic_honesty_and_baselines,
    check_rw_whitelist_provenance_guard,
)

__all__ = [
    "DiagnosticResult",
    "is_test_mode",
    "set_test_mode",
    "test_mode_context",
    "test_mode_label",
    "run_all_diagnostics",
    "check_p0_01_so3_equivariance",
    "check_p0_02_tb2j_regex_zero_drop",
    "check_p0_03_tb2j_unmerged_and_aliasing",
    "check_p0_04_tb2j_double_counting_and_sia",
    "check_p0_05_heuristic_seed_injection_and_neel_phase",
    "check_p0_06_fair_statistics_min_vs_median",
    "check_p0_07_cross_file_metric_consistency",
    "check_p0_08_commensurate_skyrmion_defect_check",
    "check_p0_09_figure_script_integrity_and_fake_data",
    "check_p0_10_certificate_periodicity_and_gershgorin",
    "check_p0_11_references_and_manuscript_bib",
    "check_p0_12_provenance_hashes_and_repo_hygiene",
    "check_p1_algorithmic_honesty_and_baselines",
    "check_rw_whitelist_provenance_guard",
]
