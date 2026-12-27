"""Per-issue diagnostic check suite for Flow4Spin physics, numerics, provenance, and security.

Every check is gated by `is_test_mode()` (`test == on`, default `test == false`).
When `test == false`, checks are skipped with zero runtime cost.
When `test == on`, each check runs deterministic verification against the live
codebase, checkpoints, TB2J inputs, JSON/NPZ data, and plotting scripts.
"""

from __future__ import annotations

import ast
import builtins
from dataclasses import asdict, dataclass, field
import hashlib
import inspect
import json
from pathlib import Path
import re
import tempfile
from typing import Any

import numpy as np
import torch

from .config import is_test_mode, test_mode_label


@dataclass
class DiagnosticResult:
    issue_id: str
    severity: str  # CORE | OPT | SECURITY
    title: str
    passed: bool
    skipped: bool = False
    summary: str = ""
    evidence: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _skip_result(issue_id: str, severity: str, title: str) -> DiagnosticResult:
    return DiagnosticResult(
        issue_id=issue_id,
        severity=severity,
        title=title,
        passed=True,
        skipped=True,
        summary="Skipped because test mode is false (enable via FLOW4SPIN_TEST=on or --test on).",
    )


def _repo_root(repo_root: str | Path | None = None) -> Path:
    if repo_root is not None:
        return Path(repo_root).resolve()
    from flow4spin.provenance.rw_guard import _default_repo_root

    return _default_repo_root()


def _resolve_release_ckpt(root: Path) -> Path:
    v4 = root / "checkpoints/flow4spin_v4_seed42.pt"
    return v4 if v4.exists() else (root / "checkpoints/flow4spin.pt")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _rot_x_90() -> np.ndarray:
    return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# CHK-01: Full SpinFlowNet 3D SO(3) Equivariance Verification (single-step, ODE, K_tensor, deg>24)
# ---------------------------------------------------------------------------
def check_p0_01_so3_equivariance(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = (
        "CHK-01",
        "CORE",
        "Full SpinFlowNet 3D SO(3) Equivariance (Kz, K_tensor, deg>24, 16-step ODE)",
    )
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    root = _repo_root(repo_root)
    from flow4spin.neural.network import SpinFlowNet, integrate_spin_flow, problem_to_torch_graph
    from flow4spin.tensor.datasets import build_chiral_skyrmion_2d
    from flow4spin.tensor.schema import TensorSpinProblem

    evidence: list[str] = []
    details: dict[str, Any] = {}

    # 1. Code-line inspection for bare non-covariant sz2
    net_src = (root / "src/flow4spin/neural/network.py").read_text(encoding="utf-8", errors="ignore")
    net_code_lines = [ln for ln in net_src.splitlines() if not ln.lstrip().startswith(("#", '"', "'", "-"))]
    has_bare_sz2 = any(re.search(r"^\s*sz2\s*=\s*S\[:,\s*:,\s*2:3\]\s*\*\*\s*2", ln) for ln in net_code_lines)
    details["has_bare_sz2_in_source"] = has_bare_sz2
    if has_bare_sz2:
        evidence.append("network.py still computes bare non-covariant `sz2 = S[:, :, 2:3] ** 2` in SpinFlowNet.forward.")

    # 2. Require released checkpoint (never silently pass if missing!)
    ckpt = _resolve_release_ckpt(root)
    if not ckpt.exists():
        evidence.append("Missing required checkpoint `checkpoints/flow4spin_v4_seed42.pt`.")
        torch.manual_seed(0)
        net = SpinFlowNet(hidden_s=96, hidden_v=24, num_layers=4, use_weighted_topk=True, topk_edges=24).eval()
        details["model_source"] = "missing_fallback"
    else:
        data = torch.load(ckpt, map_location="cpu", weights_only=True)
        cfg = dict(data["model_config"])
        cfg.pop("use_spectral", None)
        net = SpinFlowNet(**cfg).eval()
        net.load_state_dict(data["state_dict"])
        details["model_source"] = str(ckpt)

    # 3. Test Kz=0, B=0 under R_x(pi/2) and random SO(3)
    prob = build_chiral_skyrmion_2d(6, 6, J_fm=1.0, D=0.75, Kz=0.0, Bz=0.0, dmi_type="neel")
    rotations = {"Rx_90": _rot_x_90(), "SO3_seed17": _random_so3(17), "SO3_seed99": _random_so3(99)}
    rng = np.random.default_rng(42)
    S = rng.standard_normal((2, prob.n_sites, 3)).astype(np.float32)
    S /= np.linalg.norm(S, axis=-1, keepdims=True)
    t = torch.tensor([0.25, 0.72], dtype=torch.float32)

    g_orig = problem_to_torch_graph(prob, use_weighted_topk=net.use_weighted_topk, topk_edges=net.topk_edges)
    with torch.no_grad():
        v_orig = net(torch.from_numpy(S), t, g_orig).numpy()

    errs_kz0: dict[str, float] = {}
    for name, R in rotations.items():
        J_rot = np.einsum("ai,eij,bj->eab", R, prob.J, R)
        prob_rot = TensorSpinProblem(
            problem_id=f"rot_{name}",
            n_sites=prob.n_sites,
            repeat=prob.repeat,
            basis_size=prob.basis_size,
            u=prob.u.copy(),
            v=prob.v.copy(),
            J=J_rot,
            Kz=np.zeros_like(prob.Kz),
            B=np.zeros_like(prob.B),
        )
        g_rot = problem_to_torch_graph(prob_rot, use_weighted_topk=net.use_weighted_topk, topk_edges=net.topk_edges)
        S_rot = np.einsum("ij,knj->kni", R.astype(np.float32), S)
        with torch.no_grad():
            v_rot = net(torch.from_numpy(S_rot), t, g_rot).numpy()
        v_orig_rot = np.einsum("ij,knj->kni", R.astype(np.float32), v_orig)
        rel_err = float(np.linalg.norm(v_orig_rot - v_rot) / (np.linalg.norm(v_rot) + 1e-8))
        errs_kz0[name] = rel_err
        if rel_err >= 1e-5:
            evidence.append(f"Kz=0, B=0 rotation {name} broke SO(3) equivariance: rel_err={rel_err:.6e} (>= 1e-5)")
    details["kz0_so3_rel_errors"] = errs_kz0

    # 3b. Zero-coupling edge invariance: J_ij == 0 edges MUST leave SpinFlowNet invariant!
    p_no_edge = TensorSpinProblem(
        problem_id="zero_edge_base",
        n_sites=8, repeat=(8, 1, 1), basis_size=1,
        u=np.zeros(0, dtype=np.int32), v=np.zeros(0, dtype=np.int32),
        J=np.zeros((0, 3, 3), dtype=np.float64),
        Kz=np.zeros(8, dtype=np.float64),
        B=np.tile(np.array([[0.0, 0.0, 1.0]]), (8, 1)),
    )
    p_zero_edge = TensorSpinProblem(
        problem_id="zero_edge_padded",
        n_sites=8, repeat=(8, 1, 1), basis_size=1,
        u=np.array([0, 1, 2, 3], dtype=np.int32), v=np.array([1, 2, 3, 4], dtype=np.int32),
        J=np.zeros((4, 3, 3), dtype=np.float64),
        Kz=np.zeros(8, dtype=np.float64),
        B=np.tile(np.array([[0.0, 0.0, 1.0]]), (8, 1)),
    )
    s_z8 = rng.standard_normal((1, 8, 3)).astype(np.float32)
    s_z8 /= np.linalg.norm(s_z8, axis=-1, keepdims=True)
    with torch.no_grad():
        v_ne = net(torch.from_numpy(s_z8), torch.tensor([0.5]), problem_to_torch_graph(p_no_edge, use_weighted_topk=net.use_weighted_topk, topk_edges=net.topk_edges)).numpy()
        v_ze = net(torch.from_numpy(s_z8), torch.tensor([0.5]), problem_to_torch_graph(p_zero_edge, use_weighted_topk=net.use_weighted_topk, topk_edges=net.topk_edges)).numpy()
    zero_edge_diff = float(np.max(np.abs(v_ne - v_ze)))
    details["zero_coupling_edge_max_diff"] = zero_edge_diff
    if zero_edge_diff >= 1e-6:
        evidence.append(f"SpinFlowNet broke Hamiltonian invariance on J_ij==0 edges: max |dv|={zero_edge_diff:.3e}")

    # 3c. Edge invariance regression: tiny J=1e-18 & duplicate/cancelling edges must leave SpinFlowNet invariant
    p_tiny_e = TensorSpinProblem(
        problem_id="tiny_edge_1e18",
        n_sites=8, repeat=(8, 1, 1), basis_size=1,
        u=np.array([0, 1, 2, 3], dtype=np.int32), v=np.array([1, 2, 3, 4], dtype=np.int32),
        J=np.full((4, 3, 3), 1e-18, dtype=np.float64),
        Kz=np.zeros(8, dtype=np.float64),
        B=np.tile(np.array([[0.0, 0.0, 1.0]]), (8, 1)),
    )
    p_dup_base = build_chiral_skyrmion_2d(4, 4, J_fm=1.0, D=0.6, Kz=0.2, Bz=0.3, dmi_type="neel")
    p_dup_split = TensorSpinProblem(
        problem_id="dup_split",
        n_sites=p_dup_base.n_sites, repeat=p_dup_base.repeat, basis_size=1,
        u=np.concatenate([p_dup_base.u, p_dup_base.u]),
        v=np.concatenate([p_dup_base.v, p_dup_base.v]),
        J=np.concatenate([0.5 * p_dup_base.J, 0.5 * p_dup_base.J], axis=0),
        Kz=p_dup_base.Kz.copy(), B=p_dup_base.B.copy(),
    )
    s_d16 = rng.standard_normal((1, 16, 3)).astype(np.float32)
    s_d16 /= np.linalg.norm(s_d16, axis=-1, keepdims=True)
    with torch.no_grad():
        v_te = net(torch.from_numpy(s_z8), torch.tensor([0.5]), problem_to_torch_graph(p_tiny_e, use_weighted_topk=net.use_weighted_topk, topk_edges=net.topk_edges)).numpy()
        v_db = net(torch.from_numpy(s_d16), torch.tensor([0.5]), problem_to_torch_graph(p_dup_base, use_weighted_topk=net.use_weighted_topk, topk_edges=net.topk_edges)).numpy()
        v_ds = net(torch.from_numpy(s_d16), torch.tensor([0.5]), problem_to_torch_graph(p_dup_split, use_weighted_topk=net.use_weighted_topk, topk_edges=net.topk_edges)).numpy()
    if float(np.max(np.abs(v_ne - v_te))) >= 1e-6:
        evidence.append(f"SpinFlowNet jumped at tiny J=1e-18: max |dv|={float(np.max(np.abs(v_ne - v_te))):.3e}")
    if float(np.max(np.abs(v_db - v_ds))) >= 1e-5:
        evidence.append(f"SpinFlowNet broke duplicate-edge invariance: max |dv|={float(np.max(np.abs(v_db - v_ds))):.3e}")

    # 4. Test covariant easy_axis + K_tensor representation invariance + 16-step ODE SO(3) equivariance
    prob_an = build_chiral_skyrmion_2d(6, 6, J_fm=1.0, D=0.75, Kz=0.35, Bz=0.0, dmi_type="neel")
    prob_an.B[:] = np.array([0.35, -0.22, 0.41], dtype=np.float64)
    n_orig = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (prob_an.n_sites, 1))
    prob_an.easy_axis = n_orig
    g_a1 = problem_to_torch_graph(prob_an, use_weighted_topk=net.use_weighted_topk, topk_edges=net.topk_edges)
    with torch.no_grad():
        va1 = net(torch.from_numpy(S), t, g_a1).numpy()

    # Representation invariance: Kz*easy_axis vs equivalent K_tensor = +Kz n n^T must match exactly!
    kt_equiv = np.zeros((prob_an.n_sites, 3, 3), dtype=np.float64)
    kt_equiv[:, 2, 2] = +0.35
    prob_kt = TensorSpinProblem(
        problem_id="kt_equiv",
        n_sites=prob_an.n_sites,
        repeat=prob_an.repeat,
        basis_size=prob_an.basis_size,
        u=prob_an.u.copy(),
        v=prob_an.v.copy(),
        J=prob_an.J.copy(),
        Kz=np.zeros_like(prob_an.Kz),
        B=prob_an.B.copy(),
        K_tensor=kt_equiv,
    )
    g_kt = problem_to_torch_graph(prob_kt, use_weighted_topk=net.use_weighted_topk, topk_edges=net.topk_edges)
    with torch.no_grad():
        va_kt = net(torch.from_numpy(S), t, g_kt).numpy()
    rep_err = float(np.linalg.norm(va1 - va_kt) / (np.linalg.norm(va1) + 1e-8))
    details["kz_vs_ktensor_rep_error"] = rep_err
    if rep_err >= 1e-5:
        evidence.append(f"Kz vs equivalent K_tensor representation inconsistency: rel_err={rep_err:.6e}")

    errs_cov: dict[str, float] = {}
    for name, R in rotations.items():
        prob_a2 = TensorSpinProblem(
            problem_id=f"rot_aniso_{name}",
            n_sites=prob_an.n_sites,
            repeat=prob_an.repeat,
            basis_size=prob_an.basis_size,
            u=prob_an.u.copy(),
            v=prob_an.v.copy(),
            J=np.einsum("ai,eij,bj->eab", R, prob_an.J, R),
            Kz=prob_an.Kz.copy(),
            B=prob_an.B @ R.T,
            easy_axis=n_orig @ R.T,
        )
        g_a2 = problem_to_torch_graph(prob_a2, use_weighted_topk=net.use_weighted_topk, topk_edges=net.topk_edges)
        S_rot = np.einsum("ij,knj->kni", R.astype(np.float32), S)
        with torch.no_grad():
            va2 = net(torch.from_numpy(S_rot), t, g_a2).numpy()
        va1_rot = np.einsum("ij,knj->kni", R.astype(np.float32), va1)
        rel_err = float(np.linalg.norm(va1_rot - va2) / (np.linalg.norm(va2) + 1e-8))
        errs_cov[name] = rel_err
        if rel_err >= 1e-5:
            evidence.append(f"Covariant Kz+B rotation {name} broke SO(3) equivariance: rel_err={rel_err:.6e}")
    details["covariant_aniso_so3_rel_errors"] = errs_cov

    # 5. Full 16-step ODE rollout SO(3) equivariance
    R_ode = _random_so3(314)
    prob_ode_rot = TensorSpinProblem(
        problem_id="rot_ode",
        n_sites=prob_an.n_sites,
        repeat=prob_an.repeat,
        basis_size=prob_an.basis_size,
        u=prob_an.u.copy(),
        v=prob_an.v.copy(),
        J=np.einsum("ai,eij,bj->eab", R_ode, prob_an.J, R_ode),
        Kz=prob_an.Kz.copy(),
        B=prob_an.B @ R_ode.T,
        easy_axis=n_orig @ R_ode.T,
    )
    g_ode_rot = problem_to_torch_graph(prob_ode_rot, use_weighted_topk=net.use_weighted_topk, topk_edges=net.topk_edges)
    S_rot_ode = np.einsum("ij,knj->kni", R_ode.astype(np.float32), S)
    with torch.no_grad():
        s1_orig = integrate_spin_flow(net, g_a1, torch.from_numpy(S), num_steps=16, sampler_mode="ode").numpy()
        s1_rot = integrate_spin_flow(net, g_ode_rot, torch.from_numpy(S_rot_ode), num_steps=16, sampler_mode="ode").numpy()
    s1_orig_rot = np.einsum("ij,knj->kni", R_ode.astype(np.float32), s1_orig)
    ode_err = float(np.linalg.norm(s1_orig_rot - s1_rot) / (np.linalg.norm(s1_rot) + 1e-8))
    details["ode_16step_so3_rel_error"] = ode_err
    if ode_err >= 1e-4:
        evidence.append(f"16-step ODE rollout broke SO(3) equivariance: rel_err={ode_err:.6e}")

    # 6. Degenerate high-degree shell (deg = 28 > topk_edges = 24) tie-break SO(3) invariance
    n_star = 29
    u_st = np.zeros(28, dtype=np.int32)
    v_st = np.arange(1, 29, dtype=np.int32)
    J_st = np.tile(np.array([[-1.0, 0.3, 0.0], [-0.3, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)[None, :, :], (28, 1, 1))
    p_deg1 = TensorSpinProblem(
        problem_id="deg28_orig", n_sites=n_star, repeat=(n_star, 1, 1), basis_size=1,
        u=u_st, v=v_st, J=J_st, Kz=np.zeros(n_star), B=np.zeros((n_star, 3)),
    )
    R_deg = _random_so3(777)
    p_deg2 = TensorSpinProblem(
        problem_id="deg28_rot", n_sites=n_star, repeat=(n_star, 1, 1), basis_size=1,
        u=u_st.copy(), v=v_st.copy(), J=np.einsum("ai,eij,bj->eab", R_deg, J_st, R_deg),
        Kz=np.zeros(n_star), B=np.zeros((n_star, 3)),
    )
    S_deg = rng.standard_normal((1, n_star, 3)).astype(np.float32)
    S_deg /= np.linalg.norm(S_deg, axis=-1, keepdims=True)
    S_deg_rot = np.einsum("ij,knj->kni", R_deg.astype(np.float32), S_deg)
    g_d1 = problem_to_torch_graph(p_deg1, use_weighted_topk=True, topk_edges=24)
    g_d2 = problem_to_torch_graph(p_deg2, use_weighted_topk=True, topk_edges=24)
    with torch.no_grad():
        vd1 = net(torch.from_numpy(S_deg), torch.tensor([0.5]), g_d1).numpy()
        vd2 = net(torch.from_numpy(S_deg_rot), torch.tensor([0.5]), g_d2).numpy()
    vd1_rot = np.einsum("ij,knj->kni", R_deg.astype(np.float32), vd1)
    deg_err = float(np.linalg.norm(vd1_rot - vd2) / (np.linalg.norm(vd2) + 1e-8))
    details["deg28_shell_tie_so3_rel_error"] = deg_err
    if deg_err >= 1e-5:
        evidence.append(f"Degenerate shell (deg=28 > topk=24) broke SO(3) equivariance: rel_err={deg_err:.6e}")

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: Full SpinFlowNet satisfies exact 3D SO(3) equivariance (<1e-5) across Kz, K_tensor, deg>24, and 16-step ODE." if passed else f"FAIL: {len(evidence)} SO(3) equivariance violations detected.",
        evidence=evidence,
        details=details,
    )


# ---------------------------------------------------------------------------
# CHK-02: TB2J Float-Token Normalization (`0.` / `-0.`) & Complete Parsing Check
# ---------------------------------------------------------------------------
def check_p0_02_tb2j_regex_zero_drop(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = "CHK-02", "CORE", "TB2J Float-Token Normalization (`0.`/`-0.`) & Complete Bond Parsing"
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    root = _repo_root(repo_root)
    from flow4spin.tensor.datasets import load_tb2j_tensor, normalize_tb2j_float_tokens

    ds_src = (root / "src/flow4spin/tensor/datasets.py").read_text(encoding="utf-8", errors="ignore")
    evidence: list[str] = []
    details: dict[str, Any] = {}

    old_bug_pattern = r"\[+-]\?\\d\+\(\?:\\\.\\d\+\)\?"
    if re.search(old_bug_pattern, ds_src):
        evidence.append("datasets.py still uses buggy float regex requiring digits after decimal point (fails on '0.' and '-0.').")

    # Verify explicit float-token data completion (`0.` -> `0.0`, `-0.` -> `-0.0`)
    sample_norm, sample_count = normalize_tb2j_float_tokens("[[-0.2  0.  -0. ]\n [ 0.  .5  -0.e+00]]")
    details["normalized_sample"] = sample_norm
    details["normalized_count"] = sample_count
    if "0.0" not in sample_norm or "-0.0" not in sample_norm or sample_count < 3:
        evidence.append(f"normalize_tb2j_float_tokens failed to complete `0.`/`-0.` tokens: {sample_norm!r}")

    robust_float = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
    robust_row_re = re.compile(rf"\[\s*({robust_float})\s+({robust_float})\s+({robust_float})\s*\]")

    # Malformed J_ani must raise ValueError (never silently dropped)
    bad_tb2j = (
        "==========================================================================================\n"
        "Merged from TB2J results in paths:\n"
        "----------------------------------------------------------------------------------------\n"
        "Fe1 Fe2 (1, 0, 0) 1.0 (1.0, 0.0, 0.0) 1.0\n"
        "J_iso: 1.0\n"
        "J_ani:\n"
        "[[ 0.1  0.0  0.0]\n"
        " [ 0.0  BROKEN 0.0]\n"
        " [ 0.0  0.0 -0.1]]\n"
        "----------------------------------------------------------------------------------------\n"
    )
    raised_on_bad = False
    with tempfile.NamedTemporaryFile("w", suffix=".out", delete=False, encoding="utf-8") as tf:
        tf.write(bad_tb2j)
        tmp_path = Path(tf.name)
    try:
        try:
            load_tb2j_tensor(tmp_path, repeat=(2, 2, 2), include_jani=True)
        except ValueError:
            raised_on_bad = True
    finally:
        tmp_path.unlink(missing_ok=True)
    details["raises_on_unparseable_jani"] = raised_on_bad
    if not raised_on_bad:
        evidence.append("load_tb2j_tensor silently swallowed a malformed J_ani block instead of raising ValueError.")

    # Synthetic '0.' / '-0.' J_ani block must be completed and parsed cleanly
    zero_dot_tb2j = (
        "==========================================================================================\n"
        "Merged from TB2J results in paths:\n"
        "----------------------------------------------------------------------------------------\n"
        "Cr1 Cr2 (1, 0, 0) 1.0 (1.0, 0.0, 0.0) 1.0\n"
        "J_iso: 1.0\n"
        "J_ani:\n"
        "[[-0.2  0.  -0. ]\n"
        " [ 0.   0.1  0. ]\n"
        " [-0.   0.   0.1]]\n"
        "----------------------------------------------------------------------------------------\n"
        "Cr2 Cr1 (-1, 0, 0) 1.0 (-1.0, 0.0, 0.0) 1.0\n"
        "J_iso: 1.0\n"
        "J_ani:\n"
        "[[-0.2  0.  -0. ]\n"
        " [ 0.   0.1  0. ]\n"
        " [-0.   0.   0.1]]\n"
        "----------------------------------------------------------------------------------------\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".out", delete=False, encoding="utf-8") as tf:
        tf.write(zero_dot_tb2j)
        tmp_path = Path(tf.name)
    try:
        p_with = load_tb2j_tensor(tmp_path, repeat=(3, 1, 1), include_jani=True)
        p_no = load_tb2j_tensor(tmp_path, repeat=(3, 1, 1), include_jani=False)
        diff_jani = float(np.max(np.abs(p_with.J - p_no.J))) if len(p_with.J) else 0.0
        details["zero_dot_jani_parsed_max_diff"] = diff_jani
        if diff_jani < 0.05:
            evidence.append(f"load_tb2j_tensor dropped J_ani containing '0.'/'-0.' (max J diff={diff_jani:.6f}).")
    finally:
        tmp_path.unlink(missing_ok=True)

    # All 11 TB2J files: 100% J_ani blocks parsed cleanly
    tb_dir = root / "data/tb2j_examples"
    file_stats: dict[str, dict[str, int]] = {}
    if tb_dir.exists():
        for p in sorted(tb_dir.glob("*.out")):
            txt, _ = normalize_tb2j_float_tokens(p.read_text(encoding="utf-8", errors="ignore"))
            n_jani = txt.count("J_ani:")
            blks = txt.split("----------------------------------------------------------------------------------------")
            n_robust = sum(1 for b in blks if "J_ani:" in b and len(robust_row_re.findall(b.split("J_ani:", 1)[1])) >= 3)
            file_stats[p.name] = {"total_jani_blocks": n_jani, "robust_parseable": n_robust}
            if n_jani != n_robust:
                evidence.append(f"{p.name}: {n_jani - n_robust} J_ani blocks failed robust parsing after completion.")
    details["tb2j_files"] = file_stats

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: TB2J parser completes 0./-0. tokens and parses 100% of J_ani blocks with zero drops." if passed else f"FAIL: {len(evidence)} TB2J parser flaws detected.",
        evidence=evidence,
        details=details,
    )


# ---------------------------------------------------------------------------
# CHK-03: TB2J Unmerged Single-Axis Isotropic Longitudinal Completion & Self-Image Folding
# ---------------------------------------------------------------------------
def check_p0_03_tb2j_unmerged_and_aliasing(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = "CHK-03", "CORE", "TB2J Single-Axis Completion (4 Unmerged), Traceless Preservation (CrSBr/Mn5Si3) & Self-Image Folding"
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    root = _repo_root(repo_root)
    from flow4spin.tensor.datasets import load_tb2j_tensor

    tb_dir = root / "data/tb2j_examples"
    evidence: list[str] = []
    details: dict[str, Any] = {}

    # 1a. Verify the 4 genuinely unmerged single-axis SOC files undergo unbiased isotropic longitudinal completion
    unmerged_files = [
        ("Fe_SOC_exchange.out", (2, 2, 2)),
        ("hcpCo_exchange.out", (2, 2, 2)),
        ("FeP_exchange.out", (2, 2, 2)),
        ("FePS3_exchange.out", (2, 2, 1)),
    ]
    for fname, rep in unmerged_files:
        fpath = tb_dir / fname
        if not fpath.exists():
            continue
        p = load_tb2j_tensor(fpath, repeat=rep, include_jani=True, complete_unmerged_anisotropy=True)
        audit = p.metadata.get("tb2j_audit", {})
        details[fname] = audit
        if audit.get("is_merged_header", True):
            evidence.append(f"{fname}: Unmerged single-axis TB2J file misclassified as merged!")
        if audit.get("jani_blocks_parsed", 0) > 0 and "completion" not in str(audit.get("anisotropy_completion_mode", "")):
            evidence.append(f"{fname}: Unmerged single-axis [Testing!]J_ani was NOT data-completed (mode={audit.get('anisotropy_completion_mode')})!")
        if audit.get("max_completed_uniaxial_bias_mev", 1.0) > 1e-8:
            evidence.append(
                f"{fname}: Completed J_ani introduced spurious uniaxial anisotropy bias={audit.get('max_completed_uniaxial_bias_mev')}!"
            )

        # Check cubic symmetry on bcc Fe_SOC (no spurious uniaxial MAE) and FM sign on hcpCo
        if fname in ("Fe_SOC_exchange.out", "hcpCo_exchange.out"):
            s_fm_z = np.zeros((p.n_sites, 3), dtype=np.float64)
            s_fm_z[:, 2] = 1.0
            s_fm_x = np.zeros((p.n_sites, 3), dtype=np.float64)
            s_fm_x[:, 0] = 1.0
            e_fm_z = p.energy(s_fm_z) / p.n_sites
            e_fm_x = p.energy(s_fm_x) / p.n_sites
            details[f"{fname}_fm_check"] = {"e_fm_z_mev": e_fm_z, "e_fm_x_mev": e_fm_x}
            max_aniso = 0.05 if fname == "Fe_SOC_exchange.out" else 5.0
            if e_fm_z > 0.0 or abs(e_fm_z - e_fm_x) > max_aniso:
                evidence.append(
                    f"{fname}: Unmerged [Testing!]J_ani poisoned Hamiltonian! "
                    f"E(FM_z)={e_fm_z:+.4f} vs E(FM_x)={e_fm_x:+.4f} meV/site (|diff| > {max_aniso})."
                )

    # 1b. Verify TB2J 0.7.4+ already-merged traceless 3D SOC files (CrSBr, Mn5Si3) are preserved verbatim
    for fname, rep in [("CrSBr_exchange.out", (2, 2, 1)), ("Mn5Si3_exchange.out", (2, 2, 2))]:
        fpath = tb_dir / fname
        if not fpath.exists():
            continue
        p = load_tb2j_tensor(fpath, repeat=rep, include_jani=True, complete_unmerged_anisotropy=True)
        audit = p.metadata.get("tb2j_audit", {})
        details[fname] = audit
        if audit.get("anisotropy_completion_mode") != "merged_traceless_exact":
            evidence.append(
                f"{fname}: Already-merged traceless TB2J file misclassified (mode={audit.get('anisotropy_completion_mode')})!"
            )
        if audit.get("max_completed_jani_trace_mev", 1.0) > 0.005:
            evidence.append(
                f"{fname}: Traceless J_ani corrupted (trace inflated to {audit.get('max_completed_jani_trace_mev')} meV)!"
            )

    # 2. Check self-image wrapping folds BOTH isotropic (offset_mev) AND traceless J_ani (K_tensor)
    self_wrap_tb2j = (
        "==========================================================================================\n"
        "Merged from TB2J results in paths:\n"
        "----------------------------------------------------------------------------------------\n"
        "Fe1 Fe1 (2, 0, 0) 5.0 (2.0, 0.0, 0.0) 2.0\n"
        "J_iso: 5.0\n"
        "J_ani:\n"
        "[[ 0.3  0.0  0.0]\n"
        " [ 0.0  0.3  0.0]\n"
        " [ 0.0  0.0 -0.6]]\n"
        "----------------------------------------------------------------------------------------\n"
        "Fe1 Fe1 (-2, 0, 0) 5.0 (-2.0, 0.0, 0.0) 2.0\n"
        "J_iso: 5.0\n"
        "J_ani:\n"
        "[[ 0.3  0.0  0.0]\n"
        " [ 0.0  0.3  0.0]\n"
        " [ 0.0  0.0 -0.6]]\n"
        "----------------------------------------------------------------------------------------\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".out", delete=False, encoding="utf-8") as tf:
        tf.write(self_wrap_tb2j)
        tmp_path = Path(tf.name)
    try:
        p_wrap = load_tb2j_tensor(tmp_path, repeat=(2, 1, 1), include_jani=True)
        s_fm_z = np.tile(np.array([[0.0, 0.0, 1.0]]), (p_wrap.n_sites, 1))
        s_fm_x = np.tile(np.array([[1.0, 0.0, 0.0]]), (p_wrap.n_sites, 1))
        e_z = p_wrap.energy(s_fm_z) / p_wrap.n_sites
        e_x = p_wrap.energy(s_fm_x) / p_wrap.n_sites
        details["self_image_wrap"] = {"e_z": e_z, "e_x": e_x, "offset_mev": p_wrap.offset_mev}
        if abs(e_z) < 1e-6 or abs(e_z - e_x) < 0.1:
            evidence.append(
                f"load_tb2j_tensor failed to fold self-image isotropic+anisotropic bonds (e_z={e_z:.4f}, e_x={e_x:.4f})."
            )
    finally:
        tmp_path.unlink(missing_ok=True)

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: 4 unmerged single-axis TB2J files completed via unbiased isotropic completion, 2 traceless merged files (CrSBr/Mn5Si3) preserved verbatim, and self-image bonds folded accurately." if passed else f"FAIL: {len(evidence)} TB2J physical integrity errors.",
        evidence=evidence,
        details=details,
    )


# ---------------------------------------------------------------------------
# CHK-04: TB2J 2x Ordered-Pair Convention & Kernel Parity Check
# ---------------------------------------------------------------------------
def check_p0_04_tb2j_double_counting_and_sia(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = "CHK-04", "CORE", "TB2J Ordered-Pair 2x Factor & Exact Periodic Kernel Parity"
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    from flow4spin.tensor.datasets import load_tb2j_tensor

    evidence: list[str] = []
    details: dict[str, Any] = {}

    dimer_tb2j = (
        "==========================================================================================\n"
        "Merged from TB2J results in paths:\n"
        "----------------------------------------------------------------------------------------\n"
        "A1 A2 (0, 0, 0) 3.0 (1.0, 0.0, 0.0) 1.0\n"
        "J_iso: 3.0\n"
        "----------------------------------------------------------------------------------------\n"
        "A2 A1 (0, 0, 0) 3.0 (-1.0, 0.0, 0.0) 1.0\n"
        "J_iso: 3.0\n"
        "----------------------------------------------------------------------------------------\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".out", delete=False, encoding="utf-8") as tf:
        tf.write(dimer_tb2j)
        tmp_path = Path(tf.name)
    try:
        prob = load_tb2j_tensor(tmp_path, repeat=(1, 1, 1), include_dmi=False, include_jani=False)
        s_fm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        e_tot = prob.energy(s_fm)
        expected_tot = -6.0
        details["dimer_e_tot_mev"] = e_tot
        details["dimer_expected_tot_mev"] = expected_tot
        if abs(e_tot - expected_tot) > 1e-9:
            evidence.append(
                f"TB2J double-counting factor mismatch: dimer E_FM={e_tot:.6f} meV, expected {expected_tot:.6f} meV."
            )
        ok_res, l1_frac, msg_res = prob.exact_edge_vs_kernel_l1_residual()
        l1_res = float(l1_frac)
        details["exact_edge_vs_kernel_l1_residual"] = l1_res
        if not ok_res or l1_res > 1e-12:
            evidence.append(f"exact_edge_vs_kernel_l1_residual failed: ok={ok_res}, l1={l1_res:.3e}, msg={msg_res}")
    finally:
        tmp_path.unlink(missing_ok=True)

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: TB2J ordered-pair energy scale matches He et al. (2021) convention & exact kernel parity." if passed else f"FAIL: {len(evidence)} TB2J convention errors.",
        evidence=evidence,
        details=details,
    )


# ---------------------------------------------------------------------------
# CHK-05: Strict Neural Proposal Refinement & Noncollinear Skyrmion Benchmark Phase Check
# ---------------------------------------------------------------------------
def check_p0_05_heuristic_seed_injection_and_neel_phase(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = "CHK-05", "CORE", "Strict Proposal-Only Polishing & Noncollinear Skyrmion Phase Consistency"
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    root = _repo_root(repo_root)
    from flow4spin.neural.solver import Flow4SpinSolver, TensorProposalBatch
    from flow4spin.tensor.datasets import build_chiral_skyrmion_2d

    evidence: list[str] = []
    details: dict[str, Any] = {}

    class _SouthPoleDummyModel:
        model_id = "DummySouthPole"

        def propose(self, problem, *, num_samples=4, seed=0, s0_override=None):
            del seed, s0_override
            s = np.zeros((num_samples, problem.n_sites, 3), dtype=np.float64)
            s[:, :, 2] = -1.0
            return TensorProposalBatch(spins=s, inference_s=0.0, metadata={"gpu_polish_steps": 0})

    prob_fm = build_chiral_skyrmion_2d(6, 6, J_fm=1.0, D=0.0, Kz=0.5, Bz=2.0, dmi_type="neel")
    solver = Flow4SpinSolver(_SouthPoleDummyModel(), num_samples=2, polish_steps=10, polish_backend="cpu", certify_right_leg=False)
    res = solver.solve(prob_fm, seed=0)
    mean_sz = float(np.mean(res.spins[:, 2]))
    details["dummy_south_pole_polished_mean_sz"] = mean_sz
    if mean_sz > 0.5:
        evidence.append(
            f"Flow4SpinSolver CPU polish path silently injected fm_z heuristic seed (mean Sz={mean_sz:+.4f})."
        )

    fig1_path = root / "scripts/figures/generate_fig01_primal_dual_framework.py"
    if fig1_path.exists():
        f1_src = fig1_path.read_text(encoding="utf-8", errors="ignore")
        if "pure_flow_48x48" in f1_src and "polished_skx_48x48" in f1_src:
            evidence.append("generate_fig01_primal_dual_framework.py splices unrelated Hamiltonians (`pure_flow_48x48` + `polished_skx_48x48`).")

    # Case-insensitive `"neel" in name.lower()` catches `Chiral2D_neel_16x16` etc.!
    bs_path = root / "data/figure_data/benchmark_suite.json"
    ckpt_file = _resolve_release_ckpt(root)
    live_ckpt_sha = _sha256_file(ckpt_file) if ckpt_file.exists() else None
    if bs_path.exists():
        bs = json.loads(bs_path.read_text(encoding="utf-8"))
        for row in bs if isinstance(bs, list) else bs.get("results", []):
            name = str(row.get("name", row.get("problem_id", "")))
            if "neel" in name.lower() and abs(float(row.get("L_exact_mev", row.get("sdp_lb_mev", 0.0))) - (-2.35)) < 1e-3:
                evidence.append(f"benchmark_suite.json contains collinear FM-phase Chiral Neel ({name}, L=-2.3500 meV/site).")
            if "neel" in name.lower() and ("spirit_llg" in row or "spirit_mc" in row):
                evidence.append(f"benchmark_suite.json ({name}) still contains stale FM-phase spirit_llg/spirit_mc entries.")
            if live_ckpt_sha is not None and row.get("checkpoint_sha256") != live_ckpt_sha:
                evidence.append(f"benchmark_suite.json ({name}) checkpoint_sha256 mismatch (stale row).")

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: Solver strictly refines neural proposals without hidden seed injection and benchmark_suite uses true SkX phase." if passed else f"FAIL: {len(evidence)} seed-injection/phase issues.",
        evidence=evidence,
        details=details,
    )


# ---------------------------------------------------------------------------
# CHK-06: Equal-K Multi-Start Statistical Symmetry (Min & Median Parity)
# ---------------------------------------------------------------------------
def check_p0_06_fair_statistics_min_vs_median(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = "CHK-06", "CORE", "Equal-K Multi-Start Statistical Symmetry (Min & Median Reporting)"
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    root = _repo_root(repo_root)
    evidence: list[str] = []
    details: dict[str, Any] = {}

    # 1. Code check of run_verified_benchmarks.py: ensure symmetric equal-K sampling and explicit median reporting
    bench_path = root / "scripts/run_verified_benchmarks.py"
    if bench_path.exists():
        b_src = bench_path.read_text(encoding="utf-8", errors="ignore")
        if "for extra_seed in" in b_src:
            evidence.append("run_verified_benchmarks.py contains asymmetric extra-seed sampling loop (`for extra_seed in`).")
        if 'r["e_flow4spin_median_mev"] = r.get("e_flow4spin_polished_mev"' in b_src:
            evidence.append("run_verified_benchmarks.py assigns median from best-of-K energy instead of true sample median.")

    # 2. Data audit of ALL 4 sections of external_field_summary.json (including mode1_bz_sweep!)
    ef_path = root / "data/figure_data/external_field_summary.json"
    if ef_path.exists():
        ef = json.loads(ef_path.read_text(encoding="utf-8"))
        missing_f4s_median = 0
        checked_rows = 0
        for sec_key in ("mode1_bz_sweep", "mode23_showcase", "mode4_dft_afm", "mode2_tilt_sweep"):
            sec = ef.get(sec_key)
            rows = sec if isinstance(sec, list) else (list(sec.values()) if isinstance(sec, dict) else [])
            for r in rows:
                if not isinstance(r, dict):
                    continue
                if "e_rbb_median_mev" in r or "rbb_median_mev" in r:
                    checked_rows += 1
                    if "e_flow4spin_median_mev" not in r and "flow4spin_median_mev" not in r:
                        missing_f4s_median += 1
        details["external_field_rows_checked"] = checked_rows
        details["external_field_missing_flow4spin_median"] = missing_f4s_median
        if missing_f4s_median > 0:
            evidence.append(
                f"external_field_summary.json has {missing_f4s_median}/{checked_rows} rows with RBB median but NO Flow4Spin median."
            )

    vm_path = root / "data/figure_data/viz_meta.json"
    if vm_path.exists():
        vm = json.loads(vm_path.read_text(encoding="utf-8"))
        skx = vm.get("skx_24x24", {})
        if "rbb_E_min" in skx and "E_global" in skx and "E_flow4spin_med" not in skx:
            evidence.append("viz_meta.json (skx_24x24) reports E_rbb_med vs Flow4Spin best while missing E_flow4spin_med.")

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: Benchmark code & datasets report genuine symmetric min & median under strictly equal K." if passed else f"FAIL: {len(evidence)} statistical fairness violations.",
        evidence=evidence,
        details=details,
    )


# ---------------------------------------------------------------------------
# CHK-07: Cross-File Numerical, Parameter & Schema Key Consistency
# ---------------------------------------------------------------------------
def check_p0_07_cross_file_metric_consistency(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = "CHK-07", "CORE", "Cross-File Parameter (K, Bz) & Producer-Consumer Schema Parity"
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    root = _repo_root(repo_root)
    fd = root / "data/figure_data"
    evidence: list[str] = []
    details: dict[str, Any] = {}

    # 1. Schema parity between run_verified_benchmarks.py and fig01/fig12 consumers
    bench_path = root / "scripts/run_verified_benchmarks.py"
    if bench_path.exists():
        b_src = bench_path.read_text(encoding="utf-8", errors="ignore")
        for req_key in ('"flow4spin_polished_mev"', '"flow4spin_vram_mib"', '"offset_per_site_mev"'):
            if req_key not in b_src:
                evidence.append(f"run_verified_benchmarks.py omits required figure-consumer schema key {req_key}!")

    # 2. Cross-file JSON metadata consistency
    ul_path = fd / "ultralarge_scaling.json"
    vm_path = fd / "viz_meta.json"
    bs_path = fd / "boundary_scaling.json"

    if ul_path.exists() and vm_path.exists():
        ul = json.loads(ul_path.read_text(encoding="utf-8"))
        vm = json.loads(vm_path.read_text(encoding="utf-8"))
        ul_pd = ul.get("cases", {}).get("PdFeIr_64x64", {}).get("flow4spin", {})
        vm_pd = vm.get("ultra", {}).get("pdfe_64x64", {})
        if ul_pd and vm_pd:
            t_ul, t_vm = float(ul_pd.get("t_total", 0)), float(vm_pd.get("time_s", 0))
            e_ul, e_vm = float(ul_pd.get("E_ps", 0)), float(vm_pd.get("E_ps", 0))
            details["PdFeIr_64x64_ultralarge"] = {"t": t_ul, "E": e_ul, "K": ul_pd.get("K", ul_pd.get("num_samples")), "Bz": ul_pd.get("Bz")}
            details["PdFeIr_64x64_viz_meta"] = {"t": t_vm, "E": e_vm, "K": vm_pd.get("K", vm_pd.get("num_samples")), "Bz": vm_pd.get("Bz")}
            if abs(e_ul - e_vm) > 0.05 and (ul_pd.get("Bz") is None or vm_pd.get("Bz") is None):
                evidence.append(
                    f"PdFeIr_64x64 conflict across JSONs without explicit Bz/K metadata: "
                    f"ultralarge_scaling (E={e_ul:.4f}, t={t_ul:.3f}s) vs viz_meta (E={e_vm:.4f}, t={t_vm:.3f}s)."
                )

    if bs_path.exists():
        bs = json.loads(bs_path.read_text(encoding="utf-8"))
        s2d = bs.get("scale_2d", [])
        k_vals = {r.get("batch_k", r.get("K")) for r in s2d if isinstance(r, dict)}
        details["boundary_scaling_batch_k_values"] = sorted([x for x in k_vals if x is not None])
        if 1 in k_vals and ul_path.exists():
            ul = json.loads(ul_path.read_text(encoding="utf-8"))
            n512 = ul.get("cases", {}).get("Neel_512x512", {}).get("flow4spin", {})
            if n512 and n512.get("num_samples", n512.get("K")) is None:
                evidence.append("ultralarge_scaling.json (Neel_512x512) omits explicit `num_samples` (K).")
        if vm_path.exists():
            vm = json.loads(vm_path.read_text(encoding="utf-8"))
            vm_pd = vm.get("ultra", {}).get("pdfe_64x64", {})
            bs_pd = next((r for r in bs.get("ood_physics", []) if r.get("key") == "PdFeIr_64x64"), None)
            if vm_pd and bs_pd and vm_pd.get("num_samples") == bs_pd.get("batch_k"):
                v_vm = float(vm_pd.get("vram_mib", 0.0))
                v_bs = float(bs_pd.get("peak_vram_mib", 0.0))
                details["PdFeIr_64x64_vram_parity_mib"] = {"viz_meta": v_vm, "boundary_scaling": v_bs}
                if abs(v_vm - v_bs) > 50.0:
                    evidence.append(
                        f"PdFeIr_64x64 VRAM mismatch (suspected leaked GPU cache): "
                        f"boundary_scaling={v_bs:.2f} MiB vs viz_meta={v_vm:.2f} MiB (|diff|={abs(v_vm - v_bs):.2f} > 50 MiB)."
                    )
        if s2d and isinstance(s2d[0], dict) and s2d[0].get("L") == 16:
            t16 = float(s2d[0].get("total_s", 0.0))
            details["scale_2d_L16_total_s"] = t16
            if t16 > 0.25:
                evidence.append(f"boundary_scaling.json scale_2d L=16 shows un-warmed CUDA cold-start spike (total_s={t16:.3f}s > 0.25s)!")

    # 3. Cross-file Data-Integrity Parity Audits:
    #    - ultralarge_scaling.json: ALL cases recomputed with live ckpt AND t_flow + t_pol == t_total
    #    - external_field_arrays.npz vs external_field_summary.json: rhoQ sum == Q, Bz_tweezers present, true CrSBr [+1,-1,-1,+1]
    #    - noncoplanar_3d_viz_data.npz vs viz_arrays.npz: CuO/FeP exact match
    #    - viz_arrays.npz vs viz_meta.json: S_mc uncrippled, zero stale 24x24 keys
    if ul_path.exists():
        ul = json.loads(ul_path.read_text(encoding="utf-8"))
        for cname, cdict in ul.get("cases", {}).items():
            f4 = cdict.get("flow4spin", {}) if isinstance(cdict, dict) else {}
            if not f4.get("recomputed_with_live_ckpt"):
                evidence.append(f"ultralarge_scaling.json case `{cname}` was NOT recomputed with live checkpoint!")
            if "t_flow" in f4 and "t_pol" in f4 and "t_total" in f4:
                if abs((float(f4["t_flow"]) + float(f4["t_pol"])) - float(f4["t_total"])) > 1e-4:
                    evidence.append(f"ultralarge_scaling.json `{cname}` has inconsistent t_flow+t_pol != t_total!")

    ef_sum_p = fd / "external_field_summary.json"
    ef_npz_p = fd / "external_field_arrays.npz"
    if ef_sum_p.exists() and ef_npz_p.exists():
        ef_s = json.loads(ef_sum_p.read_text(encoding="utf-8"))
        with np.load(ef_npz_p) as ef_z:
            if "Bz_tweezers_28x28" not in ef_z.files:
                evidence.append("external_field_arrays.npz missing `Bz_tweezers_28x28`!")
            m23 = ef_s.get("mode23_showcase", {})
            for lbl_m, qk in (
                ("perp_skx", "rhoQ_perp_skx"),
                ("tilted_x_skx", "rhoQ_tilted_x_skx"),
                ("tilted_diag_skx", "rhoQ_tilted_diag_skx"),
                ("inplane_csl", "rhoQ_inplane_csl"),
            ):
                if qk in ef_z.files and lbl_m in m23:
                    q_sum = float(np.sum(ef_z[qk]))
                    q_meta = float(m23[lbl_m].get("Q", 0.0))
                    if abs(q_sum - q_meta) > 1e-2:
                        evidence.append(f"external_field_arrays.npz `{qk}` sum={q_sum:.3f} != summary Q={q_meta:.3f} (stale rhoQ)!")
        for row4 in ef_s.get("mode4_dft_afm", []):
            if row4.get("problem_id") == "CrSBr_staggered_Neel_By1.5":
                bb = row4.get("b_basis", [])
                expected_bb = [[0.0, 1.5, 0.0], [0.0, -1.5, 0.0], [0.0, -1.5, 0.0], [0.0, 1.5, 0.0]]
                if bb != expected_bb:
                    evidence.append(f"CrSBr_staggered_Neel_By1.5 has wrong sublattice parity b_basis={bb} (expected [+1,-1,-1,+1])!")
                if float(row4.get("neel_Ly", 0.0)) < 0.90:
                    evidence.append(f"CrSBr_staggered_Neel_By1.5 neel_Ly={row4.get('neel_Ly')} < 0.90 (parity mismatch)!")

    nc_npz_p = fd / "noncoplanar_3d_viz_data.npz"
    vz_npz_p = fd / "viz_arrays.npz"
    if nc_npz_p.exists() and vz_npz_p.exists():
        with np.load(nc_npz_p) as nc_z, np.load(vz_npz_p) as vz_z:
            for k_nc, k_vz in (("CuO_S_4x4x4", "CuO_S"), ("FeP_S_4x4x4", "FeP_S")):
                if k_nc in nc_z.files and k_vz in vz_z.files:
                    diff_c = float(np.max(np.abs(np.asarray(nc_z[k_nc], dtype=np.float64) - np.asarray(vz_z[k_vz], dtype=np.float64))))
                    if diff_c > 1e-6:
                        evidence.append(f"noncoplanar_3d_viz_data.npz `{k_nc}` diverges from viz_arrays.npz `{k_vz}` (max diff={diff_c:.3e})!")

    if vm_path.exists():
        vm = json.loads(vm_path.read_text(encoding="utf-8"))
        skx_m = vm.get("skx_24x24", {})
        if "polish_w" in skx_m:
            evidence.append("viz_meta.json (skx_24x24) contains unexpected `polish_w` keys.")
        if "E_mc" in skx_m and float(skx_m["E_mc"]) > -2.30:
            evidence.append(f"viz_meta.json S_mc baseline appears under-annealed (E_mc={skx_m['E_mc']:.4f} > -2.30 meV/site)!")

    # Check sanitized hostnames across JSONs
    _internal_host_re = re.compile(r"\bins-[a-z0-9]{6,}\b")
    for jn7 in ("external_field_summary.json", "ultralarge_scaling.json", "boundary_scaling.json"):
        jp7 = fd / jn7
        if jp7.exists() and _internal_host_re.search(jp7.read_text(encoding="utf-8", errors="ignore")):
            evidence.append(f"{jn7} leaks an internal cloud compute hostname!")

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: Cross-file benchmark parameters (K, Bz) and producer-consumer schemas are consistent." if passed else f"FAIL: {len(evidence)} cross-file/schema discrepancies.",
        evidence=evidence,
        details=details,
    )


# ---------------------------------------------------------------------------
# CHK-08: Commensurate Hexagonal Skyrmion Grid & Real-Space Geometry Check
# ---------------------------------------------------------------------------
def check_p0_08_commensurate_skyrmion_defect_check(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = "CHK-08", "CORE", "Commensurate Skyrmion Geometry (28x32) & Core Circularity Check"
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    root = _repo_root(repo_root)
    from flow4spin.tensor.datasets import build_commensurate_skyrmion_2d

    evidence: list[str] = []
    details: dict[str, Any] = {}

    # 1. Verify default commensurate builder uses 28x32 (exact 4x3=12 hexagonal packing), NOT incommensurate 24x28!
    p_def = build_commensurate_skyrmion_2d()
    details["default_commensurate_repeat"] = list(p_def.repeat)
    if p_def.repeat[:2] != (28, 32):
        evidence.append(f"build_commensurate_skyrmion_2d() default grid is {p_def.repeat[:2]}, expected truly commensurate (28, 32).")

    # 2. Audit disk S_global for merged/elongated peanut cores
    npz_path = root / "data/figure_data/viz_arrays.npz"
    if not npz_path.exists():
        evidence.append("viz_arrays.npz not found")
    else:
        with np.load(npz_path) as arrs:
            if "S_global" in arrs:
                S = np.asarray(arrs["S_global"], dtype=np.float64)
                lx, ly = S.shape[0], S.shape[1]
                sz = S[:, :, 2]
                core_mask = sz < 0.0
                visited = np.zeros_like(core_mask, dtype=bool)
                areas: list[int] = []
                aspect_ratios: list[float] = []
                for x0 in range(lx):
                    for y0 in range(ly):
                        if not core_mask[x0, y0] or visited[x0, y0]:
                            continue
                        stack = [(x0, y0, 0, 0)]
                        visited[x0, y0] = True
                        pts = []
                        while stack:
                            x, y, ux, uy = stack.pop()
                            pts.append((ux, uy))
                            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                                nx, ny = (x + dx) % lx, (y + dy) % ly
                                if core_mask[nx, ny] and not visited[nx, ny]:
                                    visited[nx, ny] = True
                                    stack.append((nx, ny, ux + dx, uy + dy))
                        areas.append(len(pts))
                        if len(pts) >= 4:
                            p_arr = np.asarray(pts, dtype=np.float64)
                            p_arr -= p_arr.mean(axis=0, keepdims=True)
                            cov = (p_arr.T @ p_arr) / len(pts)
                            ev = np.sort(np.linalg.eigvalsh(cov))
                            aspect_ratios.append(float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))))
                details["grid_shape"] = [lx, ly]
                details["num_cores"] = len(areas)
                details["core_areas"] = sorted(areas)
                details["max_core_aspect_ratio"] = max(aspect_ratios) if aspect_ratios else 0.0
                if areas:
                    area_ratio = max(areas) / max(1, min(areas))
                    details["core_area_max_over_min"] = float(area_ratio)
                    if area_ratio > 1.75 or (aspect_ratios and max(aspect_ratios) > 1.85):
                        evidence.append(
                            f"S_global ({lx}x{ly}) has merged/elongated core defect: "
                            f"core areas={sorted(areas)} (max/min={area_ratio:.2f}), max aspect ratio={max(aspect_ratios):.2f} (area>1.75 or aspect>1.85)."
                        )
            else:
                evidence.append("S_global missing from viz_arrays.npz")

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: Commensurate 28x32 geometry active and disk S_global cores are uniform without merged defects." if passed else f"FAIL: {len(evidence)} skyrmion lattice defect(s) found.",
        evidence=evidence,
        details=details,
    )


def _find_undefined_names_in_functions(tree: ast.Module) -> list[tuple[int, str]]:
    """Lightweight AST scope audit catching undefined names (like `viz_arrs` vs `arr`)."""
    builtin_names = set(dir(builtins)) | {"__file__", "__name__", "__package__", "__spec__", "__annotations__"}
    module_defined: set[str] = set()

    def _collect_targets(node: ast.AST, dest: set[str]) -> None:
        if isinstance(node, ast.Name):
            dest.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                _collect_targets(elt, dest)
        elif isinstance(node, ast.Starred):
            _collect_targets(node.value, dest)

    def _collect_module_defs(stmts: list[ast.stmt], dest: set[str]) -> None:
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                dest.add(node.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    dest.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        dest.add(alias.asname or alias.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    _collect_targets(t, dest)
            elif isinstance(node, ast.AnnAssign):
                _collect_targets(node.target, dest)
            elif isinstance(node, ast.If):
                _collect_module_defs(node.body, dest)
                _collect_module_defs(node.orelse, dest)
            elif isinstance(node, ast.Try) or (hasattr(ast, "TryStar") and isinstance(node, ast.TryStar)):
                _collect_module_defs(node.body, dest)
                for h in node.handlers:
                    if h.name:
                        dest.add(h.name)
                    _collect_module_defs(h.body, dest)
                _collect_module_defs(node.orelse, dest)
                _collect_module_defs(node.finalbody, dest)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        _collect_targets(item.optional_vars, dest)
                _collect_module_defs(node.body, dest)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                _collect_targets(node.target, dest)
                _collect_module_defs(node.body, dest)
                _collect_module_defs(node.orelse, dest)

    _collect_module_defs(tree.body, module_defined)

    undef: list[tuple[int, str]] = []

    def _collect_local_bindings(stmts: list[ast.stmt], dest: set[str]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                dest.add(stmt.name)
                continue
            stack: list[ast.AST] = [stmt]
            while stack:
                cur = stack.pop()
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    dest.add(cur.name)
                    continue
                if isinstance(cur, ast.Import):
                    for alias in cur.names:
                        dest.add(alias.asname or alias.name.split(".")[0])
                elif isinstance(cur, ast.ImportFrom):
                    for alias in cur.names:
                        if alias.name != "*":
                            dest.add(alias.asname or alias.name)
                elif isinstance(cur, ast.Assign):
                    for t in cur.targets:
                        _collect_targets(t, dest)
                elif isinstance(cur, ast.AnnAssign):
                    _collect_targets(cur.target, dest)
                elif isinstance(cur, (ast.For, ast.AsyncFor)):
                    _collect_targets(cur.target, dest)
                elif isinstance(cur, (ast.With, ast.AsyncWith)):
                    for item in cur.items:
                        if item.optional_vars is not None:
                            _collect_targets(item.optional_vars, dest)
                elif isinstance(cur, ast.ExceptHandler) and cur.name:
                    dest.add(cur.name)
                elif isinstance(cur, ast.comprehension):
                    _collect_targets(cur.target, dest)
                elif isinstance(cur, ast.NamedExpr):
                    _collect_targets(cur.target, dest)
                elif isinstance(cur, ast.Lambda):
                    for a in cur.args.posonlyargs + cur.args.args + cur.args.kwonlyargs:
                        dest.add(a.arg)
                    if cur.args.vararg:
                        dest.add(cur.args.vararg.arg)
                    if cur.args.kwarg:
                        dest.add(cur.args.kwarg.arg)
                stack.extend(ast.iter_child_nodes(cur))

    def _check_func(fn: ast.FunctionDef | ast.AsyncFunctionDef, outer: set[str]) -> None:
        local = set(outer)
        for arg in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
            local.add(arg.arg)
        if fn.args.vararg:
            local.add(fn.args.vararg.arg)
        if fn.args.kwarg:
            local.add(fn.args.kwarg.arg)

        _collect_local_bindings(fn.body, local)

        # Check all Name loads inside this function body (recursing cleanly into nested defs with isolated scopes)
        nested_fns: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        walk_stack: list[ast.AST] = list(fn.body)
        for d in list(fn.args.defaults) + [x for x in fn.args.kw_defaults if x is not None]:
            walk_stack.append(d)
        while walk_stack:
            cur = walk_stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nested_fns.append(cur)
                continue
            if isinstance(cur, ast.ClassDef):
                continue
            if isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Load):
                if cur.id not in local and cur.id not in builtin_names:
                    undef.append((cur.lineno, cur.id))
            walk_stack.extend(ast.iter_child_nodes(cur))

        for nfn in nested_fns:
            _check_func(nfn, local)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _check_func(node, module_defined)
    return undef


# ---------------------------------------------------------------------------
# CHK-09: Figure Script Static AST, Undefined-Name & Read-Only Verification
# ---------------------------------------------------------------------------
def check_p0_09_figure_script_integrity_and_fake_data(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = "CHK-09", "CORE", "Figure Scripts Static AST Scope, Color Contrast & Read-Only Check"
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    root = _repo_root(repo_root)
    evidence: list[str] = []
    details: dict[str, Any] = {}

    f02 = root / "scripts/figures/generate_fig02_flow4spin_architecture.py"
    if f02.exists():
        src02 = f02.read_text(encoding="utf-8", errors="ignore")
        if "e_ode_best" not in src02 or "e_sde_best" not in src02:
            evidence.append("generate_fig02 must compute separate `e_ode_best` and `e_sde_best` (no cross-sampler SDE/ODE misattribution)!")

    f11 = root / "scripts/figures/generate_fig11_si_downfolding_reconstruction.py"
    if f11.exists():
        src11 = f11.read_text(encoding="utf-8", errors="ignore")
        if 'data_dir / "pyvista_s1_row1_3d_heatmaps.npz"' in src11:
            evidence.append("generate_fig11 writes PyVista cache into protected `data/figure_data/` instead of OS temp dir!")

    hmu_path = root / "scripts/figures/hofmann_magnetism_utils.py"
    if hmu_path.exists():
        h_src = hmu_path.read_text(encoding="utf-8", errors="ignore")
        if '"Br": "#9E2A2B"' in h_src:
            evidence.append("hofmann_magnetism_utils.py assigns Br `#9E2A2B` which clashes with deep-red spin arrows.")

    if (root / "scripts/figures/generate_pyvista_3d_micromag_heatmaps.py").exists():
        evidence.append("Unused helper script `generate_pyvista_3d_micromag_heatmaps.py` is present in scripts/figures/.")

    net_src = (root / "src/flow4spin/neural/network.py").read_text(encoding="utf-8", errors="ignore")
    if "torch.clamp(self.max_velocity_norm / v_norm, max=1.0)" in net_src:
        evidence.append("network.py uses non-smooth hard clamp contradicting Fig. 2a 'Smooth cap'.")

    # Full AST scan of ALL scripts/figures/*.py:
    #   (a) syntax errors & undefined names (catches `NameError: viz_arrs`)
    #   (b) ANY call to `savez`/`savez_compressed`/`save`/`write_text`/`write_bytes` outside tempdir/alignment
    fig_dir = root / "scripts/figures"
    bad_writes: list[str] = []
    undef_errors: list[str] = []
    if fig_dir.exists():
        for pyf in sorted(fig_dir.glob("*.py")):
            src = pyf.read_text(encoding="utf-8", errors="ignore")
            try:
                tree = ast.parse(src)
            except SyntaxError as exc:
                undef_errors.append(f"{pyf.name}: SyntaxError {exc}")
                continue
            for ln, name in _find_undefined_names_in_functions(tree):
                undef_errors.append(f"{pyf.name}:{ln}: undefined name `{name}`")
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute):
                        is_shutil_copy = node.func.attr in ("copy", "copy2", "copyfile") and (
                            (isinstance(node.func.value, ast.Name) and node.func.value.id == "shutil")
                            or len(node.args) >= 2
                        )
                        if node.func.attr in ("savez", "savez_compressed", "save", "write_text", "write_bytes", "dump", "fdopen") or is_shutil_copy:
                            seg = ast.get_source_segment(src, node) or ""
                            if pyf.name == "audit_panel_alignment.py" and ("install_readonly_guard" in src):
                                continue
                            if pyf.name == "generate_fig11_si_downfolding_reconstruction.py" and "tempfile.gettempdir()" in src and "cache_path" in seg:
                                continue
                            bad_writes.append(f"{pyf.name}:{node.lineno}: {seg[:80]}")
                    elif isinstance(node.func, ast.Name) and node.func.id == "open":
                        # Flag any open(..., "w"/"a"/"x") write call in figure scripts
                        mode_s = ""
                        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                            mode_s = node.args[1].value
                        for kw in node.keywords:
                            if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                                mode_s = kw.value.value
                        if any(ch in mode_s for ch in ("w", "a", "x", "+")) and pyf.name != "audit_panel_alignment.py":
                            seg = ast.get_source_segment(src, node) or ""
                            bad_writes.append(f"{pyf.name}:{node.lineno}: {seg[:80]}")

    details["unauthorized_data_writes_in_figure_scripts"] = bad_writes
    details["undefined_names_in_figure_scripts"] = undef_errors
    for bw in bad_writes:
        evidence.append(f"Figure script performs unauthorized file write: {bw}")
    for ue in undef_errors:
        evidence.append(f"Figure script static error: {ue}")

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: All figure scripts pass AST scope, read-only, and color-contrast checks." if passed else f"FAIL: {len(evidence)} figure script issues.",
        evidence=evidence,
        details=details,
    )


# ---------------------------------------------------------------------------
# CHK-10: Certificate Periodicity (0 tol, NaN), Exact Fraction on_site_A & Tight Bounds Soundness
# ---------------------------------------------------------------------------
def check_p0_10_certificate_periodicity_and_gershgorin(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = (
        "CHK-10",
        "CORE",
        "Certificate Exact Periodicity (atol=0, NaN), Exact Fraction Anisotropy & Tight-Bounds Soundness",
    )
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    root = _repo_root(repo_root)
    from flow4spin.tensor.datasets import build_chiral_skyrmion_2d
    from flow4spin.tensor.schema import TensorSpinProblem
    from flow4spin.tensor.tensor_certificate import _cos_sin_tables, certify_tensor_dual
    from flow4spin.tensor.tensor_sdp import solve_tensor_periodic_sdp
    from flow4spin.tensor.tight_bounds import tighten_tensor_lower_bound

    evidence: list[str] = []
    details: dict[str, Any] = {}

    # 1. Non-periodic external field chain
    p_nonper = TensorSpinProblem(
        problem_id="non_periodic_field_chain",
        n_sites=4, repeat=(4, 1, 1), basis_size=1,
        u=np.array([0, 1, 2, 0], dtype=np.int32),
        v=np.array([1, 2, 3, 3], dtype=np.int32),
        J=np.tile(-np.eye(3, dtype=np.float64)[None, :, :], (4, 1, 1)),
        Kz=np.zeros(4, dtype=np.float64),
        B=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0], [0.0, 0.0, 100.0], [0.0, 0.0, 100.0]], dtype=np.float64),
    )
    cert_nonper = certify_tensor_dual(p_nonper, np.array([-2.0]), 0.0)
    if cert_nonper.verified:
        evidence.append(f"SOUNDNESS BUG: certify_tensor_dual verified non-periodic field chain (L={cert_nonper.exact_lower_per_site_mev:.4f})!")

    # 2. Sub-1e-11 edge perturbation MUST NOT slip through!
    J_eps = np.tile(-np.eye(3, dtype=np.float64)[None, :, :], (4, 1, 1))
    J_eps[1] *= 1.0 + 5e-12
    p_eps = TensorSpinProblem(
        problem_id="tiny_nonperiodic_edge",
        n_sites=4, repeat=(4, 1, 1), basis_size=1,
        u=np.array([0, 1, 2, 0], dtype=np.int32),
        v=np.array([1, 2, 3, 3], dtype=np.int32),
        J=J_eps, Kz=np.zeros(4), B=np.zeros((4, 3)),
    )
    cert_eps = certify_tensor_dual(p_eps, np.array([-2.0]), 0.0)
    details["tiny_1e12_nonperiodic_rejected"] = not cert_eps.verified
    if cert_eps.verified:
        evidence.append("SOUNDNESS BUG: certify_tensor_dual silently passed 5e-12 non-periodic edge perturbation!")

    # 3. NaN coupling MUST NOT pass periodicity check!
    J_nan = np.tile(-np.eye(3, dtype=np.float64)[None, :, :], (4, 1, 1))
    J_nan[2, 0, 0] = float("nan")
    p_nan = TensorSpinProblem(
        problem_id="nan_edge",
        n_sites=4, repeat=(4, 1, 1), basis_size=1,
        u=np.array([0, 1, 2, 0], dtype=np.int32),
        v=np.array([1, 2, 3, 3], dtype=np.int32),
        J=J_nan, Kz=np.zeros(4), B=np.zeros((4, 3)),
    )
    cert_nan = certify_tensor_dual(p_nan, np.array([-2.0]), 0.0)
    details["nan_rejected"] = not cert_nan.verified
    if cert_nan.verified:
        evidence.append("SOUNDNESS BUG: certify_tensor_dual verified a Hamiltonian containing NaN!")

    # 3b. NaN offset_mev rejected cleanly & invalid dual lam returns verified=False with -inf
    p_nan_off = TensorSpinProblem(
        problem_id="nan_offset", n_sites=4, repeat=(4, 1, 1), basis_size=1,
        u=np.array([0, 1, 2, 0], dtype=np.int32), v=np.array([1, 2, 3, 3], dtype=np.int32),
        J=np.tile(-np.eye(3, dtype=np.float64)[None, :, :], (4, 1, 1)),
        Kz=np.zeros(4), B=np.zeros((4, 3)), offset_mev=float("nan"),
    )
    cert_nan_off = certify_tensor_dual(p_nan_off, np.array([-2.0]), 0.0)
    if cert_nan_off.verified:
        evidence.append("SOUNDNESS BUG: certify_tensor_dual verified NaN offset_mev!")
    p_clean = TensorSpinProblem(
        problem_id="bad_lam", n_sites=4, repeat=(4, 1, 1), basis_size=1,
        u=np.array([0, 1, 2, 0], dtype=np.int32), v=np.array([1, 2, 3, 3], dtype=np.int32),
        J=np.tile(-np.eye(3, dtype=np.float64)[None, :, :], (4, 1, 1)),
        Kz=np.zeros(4), B=np.zeros((4, 3)),
    )
    cert_bad_lam = certify_tensor_dual(p_clean, np.array([+100.0]), 0.0)
    if cert_bad_lam.verified or not np.isneginf(cert_bad_lam.exact_lower_per_site_mev):
        evidence.append(f"certify_tensor_dual returned bogus finite lower bound ({cert_bad_lam.exact_lower_per_site_mev}) when verified=False!")

    # 4. Code audit for col_rad & exact_on_site_A_fractions
    cert_src = (root / "src/flow4spin/tensor/tensor_certificate.py").read_text(encoding="utf-8", errors="ignore")
    if "col_rad" not in cert_src:
        evidence.append("tensor_certificate.py omits `col_rad` in Hermitianized Gershgorin radius.")
    if "on_site_anisotropy_exact_fractions" not in cert_src:
        evidence.append("tensor_certificate.py does not build on-site anisotropy in exact Fraction arithmetic.")

    # 5. Exact quadrant trig check at period=4
    ctab, stab = _cos_sin_tables(4, 10**9)
    if ctab[1][1] != 0 or stab[1][1] != 0:
        evidence.append(f"_cos_sin_tables at angle=pi/2 is not exact: cos={ctab[1]}, sin={stab[1]}.")

    # 6. tighten_tensor_lower_bound on a REAL 4x4 lattice (runs when optional [cluster-sdp] cvxpy is installed)
    import importlib.util

    if importlib.util.find_spec("cvxpy") is not None:
        p_aniso_tb = build_chiral_skyrmion_2d(4, 4, J_fm=0.5, D=0.2, Kz=0.0, Bz=0.0, dmi_type="neel")
        p_aniso_tb.K_tensor = np.tile(np.diag([2.0, 0.0, -0.5])[None, :, :], (p_aniso_tb.n_sites, 1, 1))
        s_ex = np.tile(np.array([[1.0, 0.0, 0.0]]), (p_aniso_tb.n_sites, 1))
        e_true_ps = p_aniso_tb.energy(s_ex) / p_aniso_tb.n_sites
        try:
            tb_res = tighten_tensor_lower_bound(p_aniso_tb, thetas=(0.0, 0.5))
            details["tight_bounds_ktensor"] = {"kind": tb_res.cluster_kind, "L": tb_res.tight_lb_per_site_mev, "E_true": e_true_ps}
            if tb_res.cluster_kind == "unsupported_basis":
                evidence.append("tighten_tensor_lower_bound short-circuited to unsupported_basis on 4x4 lattice!")
            if tb_res.tight_lb_per_site_mev > e_true_ps + 1e-4:
                evidence.append(
                    f"SOUNDNESS BUG: tighten_tensor_lower_bound returned illegal L={tb_res.tight_lb_per_site_mev:.5f} > E*/N={e_true_ps:.5f} on 4x4 K_tensor!"
                )
        except Exception as exc:
            evidence.append(f"tighten_tensor_lower_bound(theta=0.5) crashed: {exc}")

        # 6b. Arbitrary Euler SO(3) rotation invariance of tighten_tensor_lower_bound
        from flow4spin.tensor.datasets import _build_from_periodic_bonds
        I3_tb = np.eye(3, dtype=np.float64)
        bonds_tb = [
            (0, 0, (1, 0, 0), 1.0 * I3_tb),
            (0, 0, (0, 1, 0), 1.0 * I3_tb),
            (0, 0, (1, 1, 0), 0.7 * I3_tb),
            (0, 0, (1, -1, 0), 0.7 * I3_tb),
        ]
        p_tb_z = _build_from_periodic_bonds("tb_z", (4, 4, 1), 1, bonds_tb, Kz_basis=np.array([1.2]), B_basis=np.array([[0.0, 0.0, 1.5]]))
        R_euler = _random_so3(375329)
        p_tb_r = _build_from_periodic_bonds(
            "tb_r", (4, 4, 1), 1, bonds_tb,
            Kz_basis=np.array([1.2]),
            easy_axis_basis=(np.array([[0.0, 0.0, 1.0]]) @ R_euler.T),
            B_basis=(np.array([[0.0, 0.0, 1.5]]) @ R_euler.T),
        )
        tb_z = tighten_tensor_lower_bound(p_tb_z, thetas=(0.0, 0.5, 1.0))
        tb_r = tighten_tensor_lower_bound(p_tb_r, thetas=(0.0, 0.5, 1.0))
        details["tight_bounds_so3_euler"] = {"z": tb_z.tight_lb_per_site_mev, "euler": tb_r.tight_lb_per_site_mev}
        if abs(tb_z.tight_lb_per_site_mev - tb_r.tight_lb_per_site_mev) > 1e-3:
            evidence.append(
                f"tighten_tensor_lower_bound broke arbitrary Euler SO(3) invariance: L_z={tb_z.tight_lb_per_site_mev:.5f} vs L_rot={tb_r.tight_lb_per_site_mev:.5f}!"
            )
    else:
        details["tight_bounds_skipped"] = "optional cvxpy extra not installed"

    # 6c. P1-MED-03: tensor_sdp.py has_field alignment
    sdp_src_10 = (root / "src/flow4spin/tensor/tensor_sdp.py").read_text(encoding="utf-8", errors="ignore")
    if "np.any(b_cell != 0.0)" not in sdp_src_10:
        evidence.append("tensor_sdp.py `has_field` threshold not aligned to `np.any(b_cell != 0.0)`!")

    # 7. Positive sanity: valid periodic chiral skyrmion verifies cleanly
    p_ok = build_chiral_skyrmion_2d(6, 6, J_fm=1.0, D=0.8, Kz=0.1, Bz=0.4, dmi_type="neel")
    sdp = solve_tensor_periodic_sdp(p_ok)
    cert_ok = certify_tensor_dual(p_ok, sdp.dual_lam, sdp.dual_mu)
    if not cert_ok.verified:
        evidence.append("certify_tensor_dual failed to verify a valid periodic chiral skyrmion Hamiltonian!")

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: Exact periodicity (atol=0, NaN), exact Fraction anisotropy, quadrant trig, and tight-bounds soundness verified." if passed else f"FAIL: {len(evidence)} certificate/bounds soundness issues.",
        evidence=evidence,
        details=details,
    )


# ---------------------------------------------------------------------------
# CHK-11: Optional Local Bibliography DOI & Citation Integrity Check
# ---------------------------------------------------------------------------
def check_p0_11_references_and_manuscript_bib(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = "CHK-11", "CORE", "Optional Local references.bib DOI & Citation Integrity Check"
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    root = _repo_root(repo_root)
    evidence: list[str] = []
    details: dict[str, Any] = {}

    bib_candidates = [root / "references.bib"]
    found_bibs = [p for p in bib_candidates if p.exists()]
    if not found_bibs:
        details["bib_found"] = False
        return DiagnosticResult(
            issue_id=issue_id,
            severity=sev,
            title=title,
            passed=True,
            summary="PASS (N/A): references.bib not co-located with code repository.",
            details=details,
        )

    details["bib_paths"] = [str(p) for p in found_bibs]
    for bib_path in found_bibs:
        txt = bib_path.read_text(encoding="utf-8", errors="ignore")
        rel_lbl = bib_path.name
        if "10.1007/s12532-024-00275-x" in txt or "10.1007/s12532-024-00263-x" in txt:
            evidence.append(f"{rel_lbl} contains invalid Clarabel DOI entry.")
        if "lyons" not in txt.lower() or "kaplan" not in txt.lower():
            evidence.append(f"{rel_lbl} omits Lyons & Kaplan (Phys. Rev. 120, 1580, 1960) generalized LT citation.")

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: Local references.bib passed DOI and citation checks." if passed else f"FAIL: {len(evidence)} bibliography integrity issues.",
        evidence=evidence,
        details=details,
    )


# ---------------------------------------------------------------------------
# CHK-12: Provenance Hash Consistency, Private Path Hygiene & Packaging Check
# ---------------------------------------------------------------------------
def check_p0_12_provenance_hashes_and_repo_hygiene(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = "CHK-12", "CORE", "Checkpoint SHA256 Consistency, Private Path Hygiene & Release Packaging"
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    root = _repo_root(repo_root)
    evidence: list[str] = []
    details: dict[str, Any] = {}

    ckpt = _resolve_release_ckpt(root)
    if ckpt.exists():
        actual_sha = _sha256_file(ckpt)
        details["checkpoint_sha256"] = actual_sha
        ef_path = root / "data/figure_data/external_field_summary.json"
        if ef_path.exists():
            ef_txt = ef_path.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r'"(?:checkpoint_sha256|model_sha256|sha256)"\s*:\s*"([0-9a-fA-F]{16,64})"', ef_txt)
            if m:
                rec_sha = m.group(1).lower()
                details["external_field_recorded_sha256"] = rec_sha
                if not actual_sha.startswith(rec_sha) and rec_sha != actual_sha:
                    evidence.append(f"Checkpoint SHA256 mismatch: disk={actual_sha[:16]}... vs external_field_summary={rec_sha[:16]}...")

    leaked_paths: list[str] = []
    _priv_path_re = re.compile(r"(?:[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+/)")
    for sub in ("src", "scripts", "tests"):
        d = root / sub
        if not d.exists():
            continue
        for pyf in d.rglob("*.py"):
            txt = pyf.read_text(encoding="utf-8", errors="ignore")
            m_priv = _priv_path_re.search(txt)
            if m_priv:
                leaked_paths.append(f"{pyf.relative_to(root)} contains {m_priv.group(0)!r}")
    details["private_path_leaks"] = leaked_paths
    for lp in leaked_paths:
        evidence.append(f"Private local path leaked: {lp}")

    # Raw string check: actual TAB character or corrupted `3B\times` -> `3B<TAB>imes`!
    readme = root / "README.md"
    if readme.exists():
        rm_txt = readme.read_text(encoding="utf-8", errors="ignore")
        if "\t" in rm_txt:
            evidence.append("README.md contains raw Tab control character (`3B\\times` corrupted to `3B<TAB>imes`).")

    if not (root / "scripts/build_dataset_v4_certified.py").exists():
        evidence.append("Missing certified v4 dataset builder: scripts/build_dataset_v4_certified.py")
    if not (root / "scripts/refine_dataset_v4.py").exists():
        evidence.append("Missing v4.1 dataset refiner: scripts/refine_dataset_v4.py")
    if not (root / "dataset/synthetic_certified_224/dataset_v4_1_certified_224.pt").exists():
        evidence.append("Missing curated certified v4.1 training dataset under dataset/synthetic_certified_224/")
    if not (root / "doc/_config.yml").exists() or not (root / "doc/_toc.yml").exists():
        evidence.append("Missing Jupyter Book configuration under doc/")
    if not (root / "scripts/run_verified_benchmarks.py").exists():
        evidence.append("Missing reproducible verified benchmark driver: scripts/run_verified_benchmarks.py")
    if (root / "figures_3d_preview").exists():
        evidence.append("Temporary preview directory `figures_3d_preview/` is present in repository root.")

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: Repository hashes, reproducibility scripts, and hygiene checks passed." if passed else f"FAIL: {len(evidence)} provenance/hygiene issues.",
        evidence=evidence,
        details=details,
    )


# ---------------------------------------------------------------------------
# OPT-01: Optimizer Correctness, Antipodal Geometry, Batch-Invariant SDE & DDP Safety
# ---------------------------------------------------------------------------
def check_p1_algorithmic_honesty_and_baselines(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = (
        "OPT-01",
        "OPT",
        "Baselines (PT+OR, R-LBFGS), Anti-Livelock Polish, Antipodal log_map, Batch-Invariant SDE & DDP Safety",
    )
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    root = _repo_root(repo_root)
    from flow4spin.neural.geometry import log_map_s2
    from flow4spin.neural.network import (
        SpinFlowNet,
        SpinFlowProposal,
        polish_riemannian_torch,
        problem_to_torch_graph,
    )
    from flow4spin.tensor.baselines import solve_pt_overrelaxation, solve_riemannian_lbfgs
    from flow4spin.tensor.datasets import build_chiral_skyrmion_2d
    from flow4spin.tensor.schema import TensorSpinProblem

    evidence: list[str] = []
    details: dict[str, Any] = {}

    # 1. Antipodal log_map_s2 + NaN-free exp_map_s2 autograd at v == 0 (Stage-B ODE safety!)
    from flow4spin.neural.geometry import exp_map_s2

    s0_a = torch.tensor([[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]], dtype=torch.float32)
    s1_a = -s0_a
    v_anti = log_map_s2(s0_a, s1_a)
    norms_a = torch.linalg.norm(v_anti, dim=-1)
    dots_a = (v_anti * s0_a).sum(dim=-1).abs()
    details["antipodal_log_map_norms"] = norms_a.tolist()
    if float((norms_a - np.pi).abs().max().item()) > 1e-4 or float(dots_a.max().item()) > 1e-4:
        evidence.append(f"log_map_s2 collapsed on antipodal points (norms={norms_a.tolist()}, dots={dots_a.tolist()}).")

    v_zero = torch.zeros_like(s0_a, requires_grad=True)
    s_exp0 = exp_map_s2(s0_a, v_zero)
    (s_exp0[..., 0].sum()).backward()
    if v_zero.grad is None or not bool(torch.isfinite(v_zero.grad).all()):
        evidence.append("CRITICAL: exp_map_s2 produces NaN gradient at v == 0 (poisons Stage-B ODE backprop)!")

    # 2. Polish anti-livelock monotone descent on stiff Hamiltonian
    p_stiff = build_chiral_skyrmion_2d(6, 6, J_fm=1.0, D=1.2, Kz=0.4, Bz=0.5, dmi_type="neel")
    g_stiff = problem_to_torch_graph(p_stiff, use_weighted_topk=True, topk_edges=24)
    rng = np.random.default_rng(11)
    s_init = rng.standard_normal((2, p_stiff.n_sites, 3)).astype(np.float32)
    s_init /= np.linalg.norm(s_init, axis=-1, keepdims=True)
    e0 = float(p_stiff.energy(s_init[0].astype(np.float64)) / p_stiff.n_sites)
    _, e_pol = polish_riemannian_torch(g_stiff, torch.from_numpy(s_init), max_steps=60)
    if float(e_pol[0].item()) >= e0 - 0.5:
        evidence.append(f"polish_riemannian_torch stalled/livelocked on stiff problem: e0={e0:.4f} -> e_pol={float(e_pol[0].item()):.4f}")

    # 3. R-LBFGS convergence + PT+OR cold-replica median (not hot-replica!) + J=0 e_scale
    res_lb = solve_riemannian_lbfgs(p_stiff, num_samples=2, max_steps=80, seed=0)
    if not np.isfinite(res_lb.best_energy_per_site_mev) or res_lb.best_energy_per_site_mev > -2.0:
        evidence.append(f"solve_riemannian_lbfgs failed to descend properly: E={res_lb.best_energy_per_site_mev:.4f}")

    p_zeeman = TensorSpinProblem(
        problem_id="pure_zeeman_j0",
        n_sites=8, repeat=(8, 1, 1), basis_size=1,
        u=np.zeros(0, dtype=np.int32), v=np.zeros(0, dtype=np.int32),
        J=np.zeros((0, 3, 3), dtype=np.float64),
        Kz=np.zeros(8, dtype=np.float64),
        B=np.tile(np.array([[0.0, 0.0, 5.0]]), (8, 1)),
    )
    res_pt = solve_pt_overrelaxation(p_zeeman, num_replicas=4, n_sweeps=15, final_lbfgs_steps=20, seed=0, num_runs=2)
    details["pt_or_zeeman"] = {"best": res_pt.best_energy_per_site_mev, "median": res_pt.median_energy_per_site_mev}
    if abs(res_pt.median_energy_per_site_mev - (-5.0)) > 1e-2:
        evidence.append(
            f"solve_pt_overrelaxation median polluted by hot replicas or zero e_scale: median={res_pt.median_energy_per_site_mev:.4f} (expected -5.0)."
        )

    # 4. Batch-size-invariant SDE sampling (`batch_size=1` == `batch_size=4`)
    torch.manual_seed(0)
    tiny_net = SpinFlowNet(hidden_s=32, hidden_v=8, num_layers=2, use_weighted_topk=True, topk_edges=24).eval()
    prop_b1 = SpinFlowProposal(tiny_net, device="cpu", num_steps=4, sampler_mode="sde", gpu_polish_steps=0, batch_size=1)
    prop_b4 = SpinFlowProposal(tiny_net, device="cpu", num_steps=4, sampler_mode="sde", gpu_polish_steps=0, batch_size=4)
    b1 = prop_b1.propose(p_stiff, num_samples=4, seed=7)
    b4 = prop_b4.propose(p_stiff, num_samples=4, seed=7)
    batch_diff = float(np.max(np.abs(b1.spins - b4.spins)))
    details["sde_batch_size_invariance_max_diff"] = batch_diff
    if batch_diff > 1e-5:
        evidence.append(f"SpinFlowProposal SDE depends on batch_size (max diff={batch_diff:.3e})!")

    # 5. Trainer DDP shard padding + barriers + --so3-augment + K_tensor + resume-safe + Stage-B multi-GPU sync
    tr_src = (root / "scripts/train_flow4spin_ddp.py").read_text(encoding="utf-8", errors="ignore")
    for token in (
        "make_equal_ddp_shard",
        "--so3-augment",
        "rotate_item_so3",
        'rec.get("K_tensor")',
        "dist.barrier()",
        '"broadcast_buffers": False',
        "so3_covariant_anisotropy",
        "_sync_ddp_grads",
        "_all_ranks_finite",
    ):
        if token not in tr_src:
            evidence.append(f"train_flow4spin_ddp.py missing required hardening token `{token}`.")

    # 6. Primal-Dual coupling + vectorized periodicity check in solver.py & tensor_sdp.py
    solver_src = (root / "src/flow4spin/neural/solver.py").read_text(encoding="utf-8", errors="ignore")
    if "use_sdp_spectral_prior" not in solver_src:
        evidence.append("Flow4SpinSolver lacks optional Right-to-Left Bloch SDP spectral prior coupling.")
    if "exact_edge_vs_kernel_l1_residual" not in solver_src:
        evidence.append("Flow4SpinSolver still uses slow periodicity loop instead of exact_edge_vs_kernel_l1_residual().")
    sdp_src = (root / "src/flow4spin/tensor/tensor_sdp.py").read_text(encoding="utf-8", errors="ignore")
    if "exact_edge_vs_kernel_l1_residual" not in sdp_src:
        evidence.append("tensor_sdp.py still uses slow check_translation_invariance() instead of exact_edge_vs_kernel_l1_residual().")

    # 7. Benchmark float64 spin renorm, live rhoQ, percolating FFT shape, continuous BB history & static-aux provenance
    bench_src = (root / "scripts/run_verified_benchmarks.py").read_text(encoding="utf-8", errors="ignore")
    for btok in ("_unit_f64", "_berg_luscher_density_2d", "_fourier_anisotropy_metrics", "return_history=True", "is_static_auxiliary=True", "flow_E_best"):
        if btok not in bench_src:
            evidence.append(f"run_verified_benchmarks.py missing required integrity fix `{btok}`.")
    f03 = root / "scripts/figures/generate_fig03_skyrmion_evolution.py"
    if f03.exists():
        f03_src = f03.read_text(encoding="utf-8", errors="ignore")
        if "ax_q.set_ylim(-10.2, 2.4)" in f03_src:
            evidence.append("generate_fig03 still hardcodes `ax_q.set_ylim(-10.2, 2.4)` which clips Q=-12!")

    # 7b. Constant-offset invariance check: polish_riemannian_torch under offset_mev=1e7
    p_off0 = build_chiral_skyrmion_2d(4, 4, J_fm=1.0, D=0.6, Kz=0.2, Bz=0.3, dmi_type="neel")
    p_off7 = TensorSpinProblem(
        problem_id="off_1e7", n_sites=p_off0.n_sites, repeat=p_off0.repeat, basis_size=1,
        u=p_off0.u.copy(), v=p_off0.v.copy(), J=p_off0.J.copy(), Kz=p_off0.Kz.copy(), B=p_off0.B.copy(),
        offset_mev=1.0e7,
    )
    rng_off = np.random.default_rng(7)
    s_off_init = rng_off.standard_normal((2, p_off0.n_sites, 3)).astype(np.float32)
    s_off_init /= np.linalg.norm(s_off_init, axis=-1, keepdims=True)
    s_p0, _ = polish_riemannian_torch(problem_to_torch_graph(p_off0), torch.from_numpy(s_off_init), max_steps=60)
    s_p7, _ = polish_riemannian_torch(problem_to_torch_graph(p_off7), torch.from_numpy(s_off_init), max_steps=60)
    e_phys0 = p_off0.energy(s_p0[0].numpy().astype(np.float64)) / p_off0.n_sites
    e_phys7 = p_off0.energy(s_p7[0].numpy().astype(np.float64)) / p_off0.n_sites
    if abs(e_phys0 - e_phys7) > 1e-4:
        evidence.append(f"polish_riemannian_torch broke constant-offset invariance at offset=1e7: {e_phys0:.5f} vs {e_phys7:.5f}!")

    # 8. P3-MED-04: spirit_baseline must reject anisotropic/K_tensor Hamiltonians instead of silently truncating
    from flow4spin.tensor.spirit_baseline import _write_spirit_files
    p_sp_bad = build_chiral_skyrmion_2d(4, 4, J_fm=1.0, D=0.2, Kz=0.0, Bz=0.0, dmi_type="neel")
    p_sp_bad.K_tensor = np.tile(np.diag([0.5, 0.0, -0.5])[None, :, :], (p_sp_bad.n_sites, 1, 1))
    with tempfile.TemporaryDirectory() as _td:
        sp_rejected = False
        try:
            _write_spirit_files(p_sp_bad, Path(_td))
        except ValueError:
            sp_rejected = True
        if not sp_rejected:
            evidence.append("spirit_baseline._write_spirit_files silently truncated K_tensor instead of raising ValueError!")

    # 9. AST per-function verification that all 8 3D functions in hofmann_magnetism_utils call _require_3d_deps()
    hmu_file = root / "scripts/figures/hofmann_magnetism_utils.py"
    if hmu_file.exists():
        hmu_tree = ast.parse(hmu_file.read_text(encoding="utf-8", errors="ignore"))
        req_3d_fns = {
            "reconstruct_c4v_bilayer_from_patch",
            "reconstruct_pdfeir111_trilayer_from_patch",
            "reconstruct_d4_bloch_trilayer_from_patch",
            "parse_tb2j_unitcell",
            "build_tb2j_ase_with_spins",
            "overlay_hofmann_3d_spins",
            "render_crystal_with_spins_hofmann",
            "render_local_spin_patch_hofmann",
        }
        fn_map = {n.name: n for n in hmu_tree.body if isinstance(n, ast.FunctionDef)}
        for fn_nm in sorted(req_3d_fns):
            fn_node = fn_map.get(fn_nm)
            if fn_node is None:
                continue
            calls_guard = any(
                isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "_require_3d_deps"
                for c in ast.walk(fn_node)
            )
            if not calls_guard:
                evidence.append(f"hofmann_magnetism_utils.py function `{fn_nm}` missing `_require_3d_deps()` guard!")

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: Baselines, anti-livelock polish, antipodal geometry, batch-invariant SDE, and DDP trainer checks passed." if passed else f"FAIL: {len(evidence)} P1 algorithmic/trainer defects.",
        evidence=evidence,
        details=details,
    )


# ---------------------------------------------------------------------------
# SECURITY / PROVENANCE: R/W Permission Whitelist & Read-Only Guard Verification
# ---------------------------------------------------------------------------
def check_rw_whitelist_provenance_guard(repo_root: str | Path | None = None) -> DiagnosticResult:
    issue_id, sev, title = "PROV-01", "SECURITY", "R/W Permission Whitelist, Read-Only Guard & Cryptographic Data Provenance"
    if not is_test_mode():
        return _skip_result(issue_id, sev, title)

    root = _repo_root(repo_root)
    evidence: list[str] = []
    details: dict[str, Any] = {}

    guard_mod = root / "src/flow4spin/provenance/rw_guard.py"
    policy_file = root / "src/flow4spin/provenance/policy.json"
    manifest_file = root / "provenance/DATA_PROVENANCE_MANIFEST.json"

    if not guard_mod.exists():
        evidence.append("Missing R/W permission guard module: src/flow4spin/provenance/rw_guard.py")
    if not policy_file.exists():
        evidence.append("Missing declarative R/W whitelist policy: src/flow4spin/provenance/policy.json")
    if not manifest_file.exists():
        evidence.append("Missing cryptographic data provenance ledger: provenance/DATA_PROVENANCE_MANIFEST.json")

    if guard_mod.exists() and policy_file.exists():
        import flow4spin.provenance.rw_guard as rwg
        from flow4spin.provenance.rw_guard import (
            ProvenanceWriteViolationError,
            VerifiedDataStore,
            verify_caller_write_permission,
        )

        # 1. Verify mutable globals (`_ACTIVE_READONLY_GUARD`, `_INSTALLED_HOOK_KEYS`) are GONE
        if hasattr(rwg, "_ACTIVE_READONLY_GUARD"):
            evidence.append("SECURITY BUG: Mutable global `_ACTIVE_READONLY_GUARD` kill-switch still exists in rw_guard.py!")
        if hasattr(rwg, "_INSTALLED_HOOK_KEYS"):
            evidence.append("SECURITY BUG: Mutable global `_INSTALLED_HOOK_KEYS` registry still exposed in rw_guard.py!")

        # 2. Verify policy includes protected_code_zones (`src`, `scripts`) and NO library dir on write_whitelist
        pol = json.loads(policy_file.read_text(encoding="utf-8"))
        if "src" not in pol.get("protected_code_zones", []) or "scripts" not in pol.get("protected_code_zones", []):
            evidence.append("SECURITY BUG: policy.json lacks `protected_code_zones` protecting `src` and `scripts`!")
        wl_rules = pol.get("write_whitelist", [])
        for bad_lib in ("src/flow4spin/provenance/", "src/flow4spin/neural/", "src/flow4spin/tensor/"):
            if bad_lib in wl_rules:
                evidence.append(f"SECURITY BUG: Library directory `{bad_lib}` on write_whitelist enables self-frame producer bypass!")
        rwg_src = guard_mod.read_text(encoding="utf-8", errors="ignore")
        for sec_tok in (
            "shutil.copyfile",
            "_winapi.CopyFile2",
            "_winapi.CreateProcess",
            "_winapi.CreateFile",
            "sqlite3.connect",
            "_GuardedSQLiteConnection",
            "_unquote_fn",
            "ctypes.dlsym",
            "getprocaddress",
            "ntcreatefile",
            "ldrgetprocedureaddress",
            "ldrloaddll",
            "SourceFileLoader",
            "_authentic_code_objects",
            "PYTHONPLATLIBDIR",
            "_frozen_user_env_keys",
            "0x02000000",
            "0x00000100",
            "__dict__",
            "_strip_win_extended_prefix",
            "is_static_auxiliary",
            "include_ancestors",
        ):
            if sec_tok not in rwg_src:
                evidence.append(f"SECURITY BUG: rw_guard.py missing required hardening `{sec_tok}`!")

        # 3. Verify whitelist exact-boundary rule (prefix collision MUST be denied!)
        core_ok = verify_caller_write_permission(root / "scripts/run_verified_benchmarks.py", repo_root=root)
        spoof_prefix_ok = verify_caller_write_permission(root / "scripts/run_verified_benchmarks.py_spoof.py", repo_root=root)
        fig_ok = verify_caller_write_permission(root / "scripts/figures/generate_fig03_frustrated_chiral_glass.py", repo_root=root)
        details["permissions"] = {"core": core_ok, "spoof_prefix": spoof_prefix_ok, "figure": fig_ok}
        if not core_ok:
            evidence.append("Whitelisted core producer `scripts/run_verified_benchmarks.py` denied write permission.")
        if spoof_prefix_ok:
            evidence.append("SECURITY BUG: Prefix-spoofed `scripts/run_verified_benchmarks.py_spoof.py` passed whitelist!")
        if fig_ok:
            evidence.append("SECURITY BUG: Plotting script granted write permission!")

        # 4. Verify spoofed `producer` string from a read-only module (checks.py) is BLOCKED!
        store = VerifiedDataStore(repo_root=root)
        spoof_blocked = False
        try:
            store.write_json(
                "data/figure_data/_spoof_attempt.json",
                {"spoof": True},
                producer=root / "scripts/run_verified_benchmarks.py",
            )
        except ProvenanceWriteViolationError:
            spoof_blocked = True
        details["spoofed_producer_blocked"] = spoof_blocked
        if not spoof_blocked:
            evidence.append("SECURITY BUG: Spoofed `producer` string bypassed VerifiedDataStore call-stack check!")

        # 5. Verify EVERY figure script BOTH installs readonly guard AND reads via VerifiedDataStore
        fig_dir = root / "scripts/figures"
        unguarded: list[str] = []
        unverified_readers: list[str] = []
        if fig_dir.exists():
            for pyf in sorted(fig_dir.glob("generate_fig*.py")):
                src = pyf.read_text(encoding="utf-8", errors="ignore")
                if "install_readonly_guard" not in src:
                    unguarded.append(pyf.name)
                if "VerifiedDataStore" not in src:
                    unverified_readers.append(pyf.name)
            apa = fig_dir / "audit_panel_alignment.py"
            if apa.exists() and "install_readonly_guard" not in apa.read_text(encoding="utf-8", errors="ignore"):
                unguarded.append(apa.name)
        details["unguarded_figure_scripts"] = unguarded
        details["unverified_reader_figure_scripts"] = unverified_readers
        if unguarded:
            evidence.append(f"Figure scripts missing `install_readonly_guard`: {', '.join(unguarded)}")
        if unverified_readers:
            evidence.append(f"Figure scripts bypassing `VerifiedDataStore.read_*`: {', '.join(unverified_readers)}")

        # 6. Verify manifest SHA256 integrity, checkpoint_sha256 match, and static auxiliary separation
        if manifest_file.exists():
            verify_report = store.verify_all_manifest_entries()
            details["manifest_verification"] = verify_report
            for err in verify_report.get("errors", []):
                evidence.append(f"Manifest integrity error: {err}")
            m_doc = json.loads(manifest_file.read_text(encoding="utf-8"))
            allowed_static_aux = {
                "data/inputs/MnPS3_detailed_Jij.json",
            }
            for rel_m, ent_m in m_doc.get("entries", {}).items():
                if ent_m.get("artifact_kind") == "static_auxiliary_preexisting":
                    if ent_m.get("checkpoint_sha256") is not None:
                        evidence.append(f"Static auxiliary `{rel_m}` unexpectedly carries checkpoint_sha256.")
                    if rel_m not in allowed_static_aux:
                        evidence.append(f"Unexpected static auxiliary entry `{rel_m}` in manifest.")

    passed = len(evidence) == 0
    return DiagnosticResult(
        issue_id=issue_id,
        severity=sev,
        title=title,
        passed=passed,
        summary="PASS: Hardened R/W whitelist, closure audit hook, call-stack producer check, VerifiedDataStore readers, and manifest verified." if passed else f"FAIL: {len(evidence)} R/W provenance guard gaps.",
        evidence=evidence,
        details=details,
    )


def run_all_diagnostics(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Execute the complete Flow4Spin physics, numerics, provenance, and security diagnostic suite (requires `test == on`)."""
    root = _repo_root(repo_root)
    checks = [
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
    ]
    results = [fn(root) for fn in checks]
    n_pass = sum(1 for r in results if r.passed and not r.skipped)
    n_fail = sum(1 for r in results if not r.passed)
    n_skip = sum(1 for r in results if r.skipped)
    return {
        "test_mode": test_mode_label(),
        "repo_root": str(root),
        "summary": {
            "total": len(results),
            "passed": n_pass,
            "failed": n_fail,
            "skipped": n_skip,
            "all_passed": (n_fail == 0 and n_skip == 0),
        },
        "results": [r.to_dict() for r in results],
    }
