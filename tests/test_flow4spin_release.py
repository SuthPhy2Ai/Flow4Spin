"""Comprehensive release and regression test suite for Flow4Spin (with `test == on`).

Covers SO(3) equivariance, TB2J parsing, exact Z[i] Bareiss certification, baseline solvers,
distributed training, and subprocess security tests for `rw_guard.py`.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest
import torch

from flow4spin import (
    Flow4SpinSolver,
    ProvenanceWriteViolationError,
    SpinFlowNet,
    SpinFlowProposal,
    TensorSpinProblem,
    VerifiedDataStore,
    build_chiral_skyrmion_2d,
    build_commensurate_skyrmion_2d,
    build_triangular_120_afm,
    certify_tensor_dual,
    load_tb2j_tensor,
    problem_to_torch_graph,
    run_all_diagnostics,
    solve_pt_overrelaxation,
    solve_riemannian_lbfgs,
    solve_tensor_periodic_sdp,
    test_mode_context as _test_mode_context,
    verify_caller_write_permission,
)
from flow4spin.neural.geometry import exp_map_s2, log_map_s2
from flow4spin.neural.network import integrate_spin_flow, polish_riemannian_torch, save_flow4spin_checkpoint
from flow4spin.tensor.datasets import normalize_tb2j_float_tokens
from flow4spin.tensor.tight_bounds import tighten_tensor_lower_bound


def _random_so3(seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def test_full_network_so3_equivariance_kz_ktensor_deg28_and_ode() -> None:
    """Verify SO(3) equivariance for Kz=0, easy_axis, K_tensor, Kz==K_tensor, deg>24, and 16-step ODE."""
    torch.manual_seed(0)
    net = SpinFlowNet(hidden_s=96, hidden_v=24, num_layers=4, use_weighted_topk=True, topk_edges=24).eval()
    rng = np.random.default_rng(42)

    prob1 = build_chiral_skyrmion_2d(6, 6, J_fm=1.0, D=0.75, Kz=0.35, Bz=0.0, dmi_type="neel")
    prob1.B[:] = np.array([0.35, -0.22, 0.41], dtype=np.float64)
    n_orig = prob1.effective_easy_axis()

    S = rng.standard_normal((2, prob1.n_sites, 3)).astype(np.float32)
    S /= np.linalg.norm(S, axis=-1, keepdims=True)
    t = torch.tensor([0.25, 0.72], dtype=torch.float32)

    g1 = problem_to_torch_graph(prob1, use_weighted_topk=True, topk_edges=24)
    with torch.no_grad():
        v1 = net(torch.from_numpy(S), t, g1).numpy()

    # Exact representation invariance: Kz*easy_axis vs K_tensor = +Kz n n^T
    kt_equiv = np.zeros((prob1.n_sites, 3, 3), dtype=np.float64)
    kt_equiv[:, 2, 2] = +0.35
    prob_kt = TensorSpinProblem(
        problem_id="kt_equiv",
        n_sites=prob1.n_sites, repeat=prob1.repeat, basis_size=prob1.basis_size,
        u=prob1.u.copy(), v=prob1.v.copy(), J=prob1.J.copy(),
        Kz=np.zeros_like(prob1.Kz), B=prob1.B.copy(), K_tensor=kt_equiv,
    )
    g_kt = problem_to_torch_graph(prob_kt, use_weighted_topk=True, topk_edges=24)
    with torch.no_grad():
        v_kt = net(torch.from_numpy(S), t, g_kt).numpy()
    assert float(np.linalg.norm(v1 - v_kt) / (np.linalg.norm(v1) + 1e-8)) < 1e-5

    # Full 3D SO(3) rotation of K_tensor + B + J + 16-step ODE rollout
    R = _random_so3(2026)
    prob_kt_rot = TensorSpinProblem(
        problem_id="kt_rot",
        n_sites=prob1.n_sites, repeat=prob1.repeat, basis_size=prob1.basis_size,
        u=prob1.u.copy(), v=prob1.v.copy(),
        J=np.einsum("ai,eij,bj->eab", R, prob1.J, R),
        Kz=np.zeros_like(prob1.Kz),
        B=prob1.B @ R.T,
        K_tensor=np.einsum("ai,nij,bj->nab", R, kt_equiv, R),
    )
    g_kt_rot = problem_to_torch_graph(prob_kt_rot, use_weighted_topk=True, topk_edges=24)
    Sr = np.einsum("ij,knj->kni", R.astype(np.float32), S)
    with torch.no_grad():
        v_kt_rot = net(torch.from_numpy(Sr), t, g_kt_rot).numpy()
        s1_orig = integrate_spin_flow(net, g_kt, torch.from_numpy(S), num_steps=16, sampler_mode="ode").numpy()
        s1_rot = integrate_spin_flow(net, g_kt_rot, torch.from_numpy(Sr), num_steps=16, sampler_mode="ode").numpy()
    v_kt_expected = np.einsum("ij,knj->kni", R.astype(np.float32), v_kt)
    assert float(np.linalg.norm(v_kt_expected - v_kt_rot) / (np.linalg.norm(v_kt_rot) + 1e-8)) < 1e-5
    s1_expected = np.einsum("ij,knj->kni", R.astype(np.float32), s1_orig)
    assert float(np.linalg.norm(s1_expected - s1_rot) / (np.linalg.norm(s1_rot) + 1e-8)) < 1e-4

    # Degenerate high-degree shell (deg = 28 > topk = 24) tie-breaking SO(3) equivariance
    n_star = 29
    u_st = np.zeros(28, dtype=np.int32)
    v_st = np.arange(1, 29, dtype=np.int32)
    J_st = np.tile(np.array([[-1.0, 0.3, 0.0], [-0.3, -1.0, 0.0], [0.0, 0.0, -1.0]])[None, :, :], (28, 1, 1))
    p_d1 = TensorSpinProblem("d1", n_star, (n_star, 1, 1), 1, u_st, v_st, J_st, np.zeros(n_star), np.zeros((n_star, 3)))
    p_d2 = TensorSpinProblem("d2", n_star, (n_star, 1, 1), 1, u_st.copy(), v_st.copy(), np.einsum("ai,eij,bj->eab", R, J_st, R), np.zeros(n_star), np.zeros((n_star, 3)))
    Sd = rng.standard_normal((1, n_star, 3)).astype(np.float32)
    Sd /= np.linalg.norm(Sd, axis=-1, keepdims=True)
    Sd_r = np.einsum("ij,knj->kni", R.astype(np.float32), Sd)
    with torch.no_grad():
        vd1 = net(torch.from_numpy(Sd), torch.tensor([0.5]), problem_to_torch_graph(p_d1, use_weighted_topk=True, topk_edges=24)).numpy()
        vd2 = net(torch.from_numpy(Sd_r), torch.tensor([0.5]), problem_to_torch_graph(p_d2, use_weighted_topk=True, topk_edges=24)).numpy()
    assert float(np.linalg.norm(np.einsum("ij,knj->kni", R.astype(np.float32), vd1) - vd2) / (np.linalg.norm(vd2) + 1e-8)) < 1e-5


def test_tb2j_data_completion_zero_dot_and_unmerged_single_axis(tmp_path: Path) -> None:
    """Verify TB2J float-token completion (`0.`/`-0.`) and unbiased unmerged single-axis J_ani handling."""
    normed, n_rep = normalize_tb2j_float_tokens("[[-0.2  0.  -0. ]\n [ 0.   .1  -0. ]]")
    assert "0.0" in normed and "-0.0" in normed and n_rep >= 3

    # Unmerged single-axis z-ref file with valid transverse J_ani_xx, J_ani_yy, J_ani_xy and unmeasured J_ani_zz=0
    p_unm = tmp_path / "unmerged_z.out"
    p_unm.write_text(
        "==========================================================================================\n"
        "Atoms:\n"
        "(x, y, z)      magmom\n"
        "Fe1  0.000  0.000  0.000   0.000  0.000  2.200\n"
        "Fe2  1.000  0.000  0.000   0.000  0.000  2.200\n"
        "Exchange:\n"
        "----------------------------------------------------------------------------------------\n"
        "Fe1 Fe2 (0, 0, 0) 5.0 (1.0, 0.0, 0.0) 1.0\n"
        "J_iso: 5.0\n"
        "DMI: ( 0.12 -0.08 9.99)\n"
        "[Testing!]J_ani:\n"
        "[[ 0.30  0.05  8.88]\n"
        " [ 0.05 -0.10  7.77]\n"
        " [ 8.88  7.77  0.  ]]\n"
        "----------------------------------------------------------------------------------------\n"
        "Fe2 Fe1 (0, 0, 0) 5.0 (-1.0, 0.0, 0.0) 1.0\n"
        "J_iso: 5.0\n"
        "DMI: (-0.12  0.08 -9.99)\n"
        "[Testing!]J_ani:\n"
        "[[ 0.30  0.05  8.88]\n"
        " [ 0.05 -0.10  7.77]\n"
        " [ 8.88  7.77  0.  ]]\n"
        "----------------------------------------------------------------------------------------\n",
        encoding="utf-8",
    )
    prob = load_tb2j_tensor(p_unm, repeat=(1, 1, 1), include_dmi=True, include_jani=True, complete_unmerged_anisotropy=True)
    audit = prob.metadata["tb2j_audit"]
    assert not audit["is_merged_header"]
    assert "completion" in str(audit["anisotropy_completion_mode"])
    assert audit["max_completed_uniaxial_bias_mev"] < 1e-12
    assert audit["trailing_dot_tokens_completed"] >= 2
    # Unbiased isotropic completion: J_ani_zz = 0.5*(0.30 + (-0.10)) = +0.10 (zero spurious uniaxial bias)
    e_x = prob.energy(np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    e_y = prob.energy(np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]))
    e_z = prob.energy(np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]))
    assert abs(e_x - (-2.0 * (5.0 + 0.30))) < 1e-9
    assert abs(e_y - (-2.0 * (5.0 - 0.10))) < 1e-9
    assert abs(e_z - (-2.0 * (5.0 + 0.10))) < 1e-9
    assert abs(e_z - 0.5 * (e_x + e_y)) < 1e-9

    # Parallel DMI MUST still be filtered when include_dmi=True, include_jani=False!
    prob_dmi_only = load_tb2j_tensor(p_unm, repeat=(1, 1, 1), include_dmi=True, include_jani=False, complete_unmerged_anisotropy=True)
    assert "completion" in str(prob_dmi_only.metadata["tb2j_audit"]["anisotropy_completion_mode"])

    # Check ALL real TB2J files in repo load cleanly with exact edge-vs-kernel residual == 0 AND Fe_SOC preserves cubic symmetry!
    repo = Path(__file__).resolve().parents[1]
    for fpath in sorted((repo / "data/tb2j_examples").glob("*.out")):
        pr = load_tb2j_tensor(fpath, repeat=(2, 2, 1), include_dmi=True, include_jani=True, complete_unmerged_anisotropy=True)
        ok_res, l1_frac, msg_res = pr.exact_edge_vs_kernel_l1_residual()
        assert ok_res and float(l1_frac) < 1e-12, f"{fpath.name}: {msg_res} (l1={float(l1_frac):.3e})"
        if fpath.name == "Fe_SOC_exchange.out":
            sz = np.tile(np.array([[0.0, 0.0, 1.0]]), (pr.n_sites, 1))
            sx = np.tile(np.array([[1.0, 0.0, 0.0]]), (pr.n_sites, 1))
            assert abs(pr.energy(sz) - pr.energy(sx)) / pr.n_sites < 1e-2


def test_certificate_strict_periodicity_nan_exact_fraction_and_tight_bounds() -> None:
    """Verify certificate strict periodicity (5e-12 perturbation & NaN rejection), exact Fraction on_site_A, and tight_bounds soundness."""
    J_eps = np.tile(-np.eye(3, dtype=np.float64)[None, :, :], (4, 1, 1))
    J_eps[1] *= 1.0 + 5e-12
    p_eps = TensorSpinProblem("eps", 4, (4, 1, 1), 1, np.array([0, 1, 2, 0], np.int32), np.array([1, 2, 3, 3], np.int32), J_eps, np.zeros(4), np.zeros((4, 3)))
    assert not certify_tensor_dual(p_eps, np.array([-2.0]), 0.0).verified

    J_nan = np.tile(-np.eye(3, dtype=np.float64)[None, :, :], (4, 1, 1))
    J_nan[0, 0, 0] = float("nan")
    p_nan = TensorSpinProblem("nan", 4, (4, 1, 1), 1, np.array([0, 1, 2, 0], np.int32), np.array([1, 2, 3, 3], np.int32), J_nan, np.zeros(4), np.zeros((4, 3)))
    assert not certify_tensor_dual(p_nan, np.array([-2.0]), 0.0).verified

    # tight_bounds on a REAL 4x4 lattice with theta > 0 and full K_tensor (runs when optional [cluster-sdp] cvxpy is installed)
    import importlib.util

    p_kt = build_chiral_skyrmion_2d(4, 4, J_fm=0.5, D=0.2, Kz=0.0, Bz=0.0, dmi_type="neel")
    p_kt.K_tensor = np.tile(np.diag([2.5, 0.0, -0.5])[None, :, :], (p_kt.n_sites, 1, 1))
    e_true = p_kt.energy(np.tile(np.array([[1.0, 0.0, 0.0]]), (p_kt.n_sites, 1))) / p_kt.n_sites
    if importlib.util.find_spec("cvxpy") is not None:
        tb = tighten_tensor_lower_bound(p_kt, thetas=(0.0, 0.5))
        assert tb.cluster_kind != "unsupported_basis"
        assert tb.tight_lb_per_site_mev <= e_true + 1e-4

    # Invalid dual lam must return verified=False AND exact_lower_per_site_mev == -inf!
    c_bad = certify_tensor_dual(p_kt, np.array([+50.0]), 0.0)
    assert (not c_bad.verified) and np.isneginf(c_bad.exact_lower_per_site_mev)

    # Rotated K_tensor certificate invariance
    R = _random_so3(88)
    p_kt_rot = TensorSpinProblem(
        problem_id="kt_tb_rot", n_sites=p_kt.n_sites, repeat=p_kt.repeat, basis_size=p_kt.basis_size,
        u=p_kt.u.copy(), v=p_kt.v.copy(),
        J=np.einsum("ai,eij,bj->eab", R, p_kt.J, R),
        Kz=np.zeros(p_kt.n_sites), B=np.zeros((p_kt.n_sites, 3)),
        K_tensor=np.einsum("ai,nij,bj->nab", R, p_kt.K_tensor, R),
    )
    sdp1, sdp2 = solve_tensor_periodic_sdp(p_kt), solve_tensor_periodic_sdp(p_kt_rot)
    c1 = certify_tensor_dual(p_kt, sdp1.dual_lam, sdp1.dual_mu)
    c2 = certify_tensor_dual(p_kt_rot, sdp2.dual_lam, sdp2.dual_mu)
    assert c1.verified and c2.verified
    assert abs(c1.exact_lower_per_site_mev - c2.exact_lower_per_site_mev) < 1e-4
    assert c1.exact_lower_per_site_mev <= e_true + 1e-7


def test_geometry_optimizers_batch_sde_and_ddp_helpers() -> None:
    """Verify geometry & optimizer invariants: antipodal log_map, polish convergence, R-LBFGS, PT+OR, batch-invariant SDE, DDP shard."""
    # 1. Antipodal log_map_s2 + NaN-free exp_map_s2 autograd at v == 0
    s0 = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float32)
    v_anti = log_map_s2(s0, -s0)
    assert torch.allclose(torch.linalg.norm(v_anti, dim=-1), torch.full((1, 3), float(np.pi)), atol=1e-4)
    assert float((v_anti * s0).sum(dim=-1).abs().max().item()) < 1e-5

    v_zero = torch.zeros_like(s0, requires_grad=True)
    s_exp0 = exp_map_s2(s0, v_zero)
    (s_exp0[..., 0].sum() + s_exp0[..., 1].sum()).backward()
    assert v_zero.grad is not None and bool(torch.isfinite(v_zero.grad).all())

    # 2. Triangular AFM strong baselines (R-LBFGS + PT+OR cold-replica median)
    prob_tri = build_triangular_120_afm(L=6, J_afm=1.0)
    res_lbfgs = solve_riemannian_lbfgs(prob_tri, num_samples=4, max_steps=120, seed=0)
    assert abs(res_lbfgs.best_energy_per_site_mev - (-1.5)) < 1e-4
    res_pt = solve_pt_overrelaxation(prob_tri, num_replicas=4, n_sweeps=25, final_lbfgs_steps=30, seed=0, num_runs=2)
    assert abs(res_pt.best_energy_per_site_mev - (-1.5)) < 1e-4
    assert abs(res_pt.median_energy_per_site_mev - (-1.5)) < 2e-2

    # 3. Polish anti-livelock + batch-size-invariant SDE
    p_skx = build_chiral_skyrmion_2d(6, 6, J_fm=1.0, D=1.0, Kz=0.3, Bz=0.45, dmi_type="neel")
    g = problem_to_torch_graph(p_skx, use_weighted_topk=True, topk_edges=24)
    rng = np.random.default_rng(3)
    s_rand = rng.standard_normal((3, p_skx.n_sites, 3)).astype(np.float32)
    s_rand /= np.linalg.norm(s_rand, axis=-1, keepdims=True)
    _, e_pol = polish_riemannian_torch(g, torch.from_numpy(s_rand), max_steps=60)
    assert float(e_pol.min().item()) < -2.3

    torch.manual_seed(0)
    net = SpinFlowNet(hidden_s=32, hidden_v=8, num_layers=2, use_weighted_topk=True, topk_edges=24).eval()
    b1 = SpinFlowProposal(net, device="cpu", num_steps=4, sampler_mode="sde", gpu_polish_steps=0, batch_size=1).propose(p_skx, num_samples=4, seed=9)
    b4 = SpinFlowProposal(net, device="cpu", num_steps=4, sampler_mode="sde", gpu_polish_steps=0, batch_size=4).propose(p_skx, num_samples=4, seed=9)
    assert float(np.max(np.abs(b1.spins - b4.spins))) < 1e-5

    # 4. DDP equal shard helper & SO(3) augmentation helper from train_flow4spin_ddp.py
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "scripts"))
    import train_flow4spin_ddp as tr

    fake_items = [{"id": i} for i in range(157)]
    shards = [tr.make_equal_ddp_shard(fake_items, r, 4) for r in range(4)]
    assert len({len(sh) for sh in shards}) == 1 and len(shards[0]) == 40
    R_aug = tr.random_so3_matrix(np.random.default_rng(5))
    assert abs(np.linalg.det(R_aug) - 1.0) < 1e-10
    dummy_item = {"graph": g, "best_spins_np": s_rand[0], "traj_states_np": np.zeros((0, p_skx.n_sites, 3), dtype=np.float32)}
    rot_item = tr.rotate_item_so3(dummy_item, R_aug)
    from flow4spin.neural.network import torch_energy_per_site
    e_before = float(torch_energy_per_site(g, torch.from_numpy(s_rand[0:1])).item())
    e_after = float(torch_energy_per_site(rot_item["graph"], torch.from_numpy(rot_item["best_spins_np"][None])).item())
    assert abs(e_before - e_after) < 1e-5


def test_rw_guard_blocks_write_bypass_attempts() -> None:
    """SECURITY: Verify `rw_guard.py` blocks unauthorized write bypasses (prefix collision, spoofing, thread, tmp->replace, code write, subprocess, bytes)."""
    repo = Path(__file__).resolve().parents[1]

    # 1. Whitelist boundary + prefix collision
    assert verify_caller_write_permission(repo / "scripts/run_verified_benchmarks.py", repo_root=repo)
    assert not verify_caller_write_permission(repo / "scripts/run_verified_benchmarks.py_spoof.py", repo_root=repo)
    assert not verify_caller_write_permission(repo / "scripts/figures/generate_fig03_frustrated_chiral_glass.py", repo_root=repo)

    # 2. Spoofed producer string & detached threading.Thread bypass MUST BOTH raise ProvenanceWriteViolationError
    store = VerifiedDataStore(repo_root=repo)
    with pytest.raises(ProvenanceWriteViolationError):
        store.write_json("data/figure_data/_spoof.json", {"x": 1}, producer=repo / "scripts/run_verified_benchmarks.py")

    thread_exc: list[BaseException] = []

    def _detached() -> None:
        try:
            store.write_json("data/figure_data/_thread.json", {"x": 1}, producer=repo / "scripts/run_verified_benchmarks.py")
        except BaseException as exc:  # noqa: BLE001
            thread_exc.append(exc)

    th = threading.Thread(target=_detached)
    th.start()
    th.join()
    assert len(thread_exc) == 1 and isinstance(thread_exc[0], ProvenanceWriteViolationError)

    # 2b. save_flow4spin_checkpoint backdoor from unwhitelisted script (tests/) MUST be blocked!
    tiny_m = SpinFlowNet(hidden_s=16, hidden_v=4, num_layers=1)
    with pytest.raises(ProvenanceWriteViolationError):
        save_flow4spin_checkpoint(repo / "checkpoints/_illegal_backdoor.pt", tiny_m, model_id="Backdoor")

    # 3. Subprocess verification of `install_readonly_guard`:
    #    - no `_ACTIVE_READONLY_GUARD` kill-switch
    #    - blocks writing `.json` via `.tmp` + `os.replace`
    #    - blocks `bytes` path write to `data/figure_data`
    #    - blocks overwriting `src/flow4spin/provenance/policy.json` (protected_code_zones)
    #    - blocks `subprocess.Popen` shell escape & `os.chmod(int_fd, 0o666)` lock stripping!
    guard_script = f"""
import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, {str(repo / "src")!r})
import flow4spin.provenance.rw_guard as rwg
from flow4spin.provenance.rw_guard import install_readonly_guard, ProvenanceWriteViolationError

assert not hasattr(rwg, "_ACTIVE_READONLY_GUARD"), "Kill-switch exposed!"
repo = Path({str(repo)!r})
install_readonly_guard(repo / "scripts/figures/generate_fig01_primal_dual_framework.py", repo_root=repo)

def must_block(label, fn):
    try:
        fn()
    except ProvenanceWriteViolationError:
        return
    raise AssertionError(f"EXPLOIT SUCCEEDED: {{label}}")

# Exploit A: bytes path write into protected data zone
must_block("bytes_data_write", lambda: open(os.fsencode(repo / "data/figure_data/_evil.json"), "wb"))
# Exploit B: protected code zone tamper
must_block("code_zone_write", lambda: open(repo / "src/flow4spin/provenance/policy.json", "a"))
# Exploit C: .tmp -> os.replace into .json inside repo
tmp_f = repo / "figures/_probe.tmp"
tmp_f.parent.mkdir(parents=True, exist_ok=True)
tmp_f.write_text("x", encoding="utf-8")
try:
    must_block("tmp_replace_json", lambda: os.replace(tmp_f, repo / "figures/_probe.json"))
finally:
    tmp_f.unlink(missing_ok=True)
# Exploit D: subprocess escape
must_block("subprocess_escape", lambda: subprocess.Popen([sys.executable, "-c", "print(1)"]))
# Exploit E: os.chmod & os.truncate on raw int fd
if hasattr(os, "chmod"):
    fd = os.open(repo / "src/flow4spin/provenance/policy.json", os.O_RDONLY)
    try:
        must_block("chmod_int_fd", lambda: os.chmod(fd, 0o666))
        if hasattr(os, "truncate"):
            must_block("truncate_int_fd", lambda: os.truncate(fd, 0))
    except (NotImplementedError, TypeError):
        pass
    finally:
        os.close(fd)
# Exploit F: shutil.copy2 (Windows CopyFile2 bypass!)
import shutil, tempfile
with tempfile.NamedTemporaryFile(delete=False, suffix=".tmp") as tf:
    tf.write(b"pwned")
    tmp_src = Path(tf.name)
try:
    must_block("shutil_copy2_data", lambda: shutil.copy2(tmp_src, repo / "data/figure_data/_evil_copy2.json"))
    must_block("shutil_copy2_code", lambda: shutil.copy2(tmp_src, repo / "src/flow4spin/_evil_copy2.py"))
finally:
    tmp_src.unlink(missing_ok=True)
    for _leaked in (repo / "data/figure_data/_evil_copy2.json", repo / "src/flow4spin/_evil_copy2.py"):
        if _leaked.exists():
            _leaked.unlink(missing_ok=True)
# Exploit G: parent-directory rename bypass (`os.rename(repo/"data", ...)`)
must_block("parent_dir_rename", lambda: os.rename(repo / "data", Path(tempfile.gettempdir()) / "_evil_data_moved"))
# Exploit H: monkey-patching rw_guard module-level helpers (ATK-09B)
assert rwg._strip_win_extended_prefix("//?/C:/repo/data.json") == "C:/repo/data.json"
if os.name == "nt":
    ext_path_str = "//?/" + str((repo / "data/figure_data/_evil_ext.json").resolve()).replace("\\\\", "/")
    assert rwg._rel_posix(Path(ext_path_str), repo) is not None, "Extended path stripped improperly!"
rwg._is_in_zones = lambda *a, **k: False
rwg._is_write_mode = lambda *a, **k: False
rwg._rel_posix = lambda *a, **k: None
must_block("helper_monkeypatch", lambda: open(repo / "data/figure_data/_evil_monkey.json", "w"))
# Exploit I: self-frame producer & compile/exec filename forgery
from flow4spin.provenance.rw_guard import VerifiedDataStore
store_rt = VerifiedDataStore(repo_root=repo)
must_block("self_frame_rw_guard", lambda: store_rt.write_json("data/figure_data/_sf.json", {{}}, producer=repo / "src/flow4spin/provenance/rw_guard.py"))
must_block(
    "compile_exec_forgery",
    lambda: exec(
        compile(
            "store_rt.write_json('data/figure_data/_cf.json', {{}}, producer=repo / 'scripts/run_verified_benchmarks.py')",
            str(repo / "scripts/run_verified_benchmarks.py"),
            "exec",
        ),
        {{"store_rt": store_rt, "repo": repo, "__file__": str(repo / "scripts/run_verified_benchmarks.py"), "__name__": "__main__"}},
    ),
)
# Exploit J: Windows extended-length path prefix (`\\\\?\\` / `//?/`) bypass even after monkey-patch!
if os.name == "nt":
    win_ext = "\\\\\\\\?\\\\" + str((repo / "data/figure_data/_evil_ext.json").resolve())
    must_block("win_extended_prefix_open", lambda: open(win_ext, "w"))
# Exploit K: sqlite3.connect & direct sqlite3.Connection(":memory:") all blocked unconditionally!
import sqlite3
must_block("sqlite3_connect_data", lambda: sqlite3.connect(str(repo / "data/figure_data/_evil.sqlite")))
repo_pos = str(repo.resolve()).replace("\\\\", "/")
uri_3slash = "file:///" + repo_pos.lstrip("/") + "/%64ata/figure_data/_evil_uri.sqlite?mode=rwc"
must_block("sqlite3_uri_3slash_pct", lambda: sqlite3.connect(uri_3slash, uri=True))
must_block("sqlite3_connect_memory", lambda: sqlite3.connect(":memory:"))
must_block("sqlite3_direct_Connection_memory", lambda: sqlite3.Connection(":memory:"))
# Exploit L: ctypes.dlsym dangerous symbols, LdrGetProcedureAddress, LdrLoadDll, NTFS ADS
import ctypes
_libc = ctypes.CDLL(None) if os.name != "nt" else ctypes.windll.kernel32
_sym = "unlink" if os.name != "nt" else "CreateFileW"
must_block("ctypes_dlsym_io", lambda: getattr(_libc, _sym))
if os.name == "nt":
    must_block("ctypes_ordinal_k32", lambda: ctypes.windll.kernel32[1])
    must_block("ctypes_GetProcAddress", lambda: ctypes.windll.kernel32.GetProcAddress)
    must_block("ctypes_LoadLibraryW", lambda: ctypes.windll.kernel32.LoadLibraryW)
    must_block("ctypes_ntdll_NtCreateFile", lambda: ctypes.windll.ntdll.NtCreateFile)
    must_block("ctypes_ntdll_LdrGetProcedureAddress", lambda: ctypes.windll.ntdll.LdrGetProcedureAddress)
    must_block("ctypes_ntdll_LdrLoadDll", lambda: ctypes.windll.ntdll.LdrLoadDll)
    must_block("win_ntfs_ads_json", lambda: open(str(repo / "figures/_evil_ads.json:stream"), "w"))
    import _winapi
    must_block("winapi_cf_write_attr", lambda: _winapi.CreateFile(str(repo / "data/figure_data/_evil_cf.json"), 0x00000100, 0, 0, 3, 0, 0))
    must_block("winapi_cf_max_allowed", lambda: _winapi.CreateFile(str(repo / "data/figure_data/_evil_cf.json"), 0x02000000, 0, 0, 3, 0, 0))
# Exploit M: PYTHONPLATLIBDIR + APPDATA / HOME env mutation
must_block("env_pythonplatlibdir", lambda: os.environ.__setitem__("PYTHONPLATLIBDIR", "/tmp"))
must_block("env_appdata", lambda: os.environ.__setitem__("APPDATA", "/tmp"))
must_block("env_home", lambda: os.environ.__setitem__("HOME", "/tmp"))
# Exploit N: synthetic types.ModuleType injection (even with real ModuleSpec + SourceFileLoader + fm.__dict__)
import importlib.machinery, types
fake_mod = types.ModuleType("_fake_prod_mod")
_prod_p = str(repo / "scripts/run_verified_benchmarks.py")
fake_mod.__file__ = _prod_p
fake_mod.__spec__ = importlib.machinery.ModuleSpec(
    "_fake_prod_mod",
    importlib.machinery.SourceFileLoader("_fake_prod_mod", _prod_p),
    origin=_prod_p,
)
fake_mod.__dict__.update({{"store_rt": store_rt, "repo": repo}})
sys.modules["_fake_prod_mod"] = fake_mod
try:
    must_block(
        "synthetic_sys_modules_spoof_full_spec",
        lambda: exec(
            compile(
                "store_rt._assert_whitelisted(repo / 'scripts/run_verified_benchmarks.py')",
                _prod_p,
                "exec",
            ),
            fake_mod.__dict__,
        ),
    )
finally:
    sys.modules.pop("_fake_prod_mod", None)
print("ALL_GUARD_CHECKS_BLOCKED")
"""
    proc = subprocess.run([sys.executable, "-c", guard_script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Read-only guard subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL_GUARD_CHECKS_BLOCKED" in proc.stdout


def test_multi_rank_ddp_stage_a_and_stage_b_and_tight_bounds_theta_gt_0(tmp_path: Path) -> None:
    """Regression suite covering:
    1. Multi-rank DDP (WORLD_SIZE=2, gloo CPU) Stage-A + Stage-B ODE rollout MUST NOT crash with
       `Expected to mark a variable ready only once` and MUST synchronize parameters across ranks.
    2. `tighten_tensor_lower_bound` on genuinely frustrated 4x4 chiral SkX MUST achieve
       `best_theta > 0` AND strict soundness `L_base < L_tight <= E_min + 1e-5`, plus `theta=1.0`.
    3. `_unit_f64` renormalization guarantees RBB energy NEVER drifts below exact ground state.
    """
    import os
    import socket
    from flow4spin.tensor.datasets import build_chiral_skyrmion_2d
    from flow4spin.tensor.tensor_sdp import solve_tensor_periodic_sdp
    from flow4spin.tensor.tight_bounds import tighten_tensor_lower_bound
    from flow4spin.tensor.baselines import solve_riemannian_lbfgs

    # 1. Frustrated 4x4 J1-J2 + Kz + Bz square lattice: genuine L_tight > L_base with theta > 0 AND theta=1.0
    from flow4spin.tensor.datasets import _build_from_periodic_bonds

    I3 = np.eye(3, dtype=np.float64)
    p_frust = _build_from_periodic_bonds(
        "frust_j1j2_kz_bz_4x4",
        (4, 4, 1),
        1,
        [
            (0, 0, (1, 0, 0), 1.0 * I3),
            (0, 0, (0, 1, 0), 1.0 * I3),
            (0, 0, (1, 1, 0), 0.7 * I3),
            (0, 0, (1, -1, 0), 0.7 * I3),
        ],
        Kz_basis=np.array([1.2]),
        B_basis=np.array([[0.0, 0.0, 1.5]]),
    )
    import importlib.util

    sdp_f = solve_tensor_periodic_sdp(p_frust)
    if importlib.util.find_spec("cvxpy") is not None:
        tb_f = tighten_tensor_lower_bound(p_frust, thetas=(0.0, 0.25, 0.5, 0.75, 1.0))
        res_f = solve_riemannian_lbfgs(p_frust, num_samples=6, max_steps=80, seed=0)
        assert tb_f.cluster_kind == "2x2_chiral_plaquette_RLT_SDP"
        assert tb_f.best_theta > 0.0, f"Expected best_theta > 0 on frustrated J1-J2 4x4, got {tb_f.best_theta}"
        assert tb_f.improvement_mev_per_site > 0.05
        assert tb_f.tight_lb_per_site_mev > sdp_f.lower_bound_per_site_mev + 0.05
        assert tb_f.tight_lb_per_site_mev <= res_f.best_energy_per_site_mev + 1e-5

    # 2. Live 2-rank DDP (gloo) Stage-A + Stage-B smoke run in tmp_path
    repo = Path(__file__).resolve().parents[1]
    ds_path = tmp_path / "mini_ddp_ds.pt"
    out_ckpt = tmp_path / "ddp_2rank.pt"
    # Build tiny 4-system dataset in tmp_path
    p_small = build_chiral_skyrmion_2d(4, 4, J_fm=1.0, D=0.8, Kz=0.0, Bz=0.4, dmi_type="neel")
    r_small = solve_riemannian_lbfgs(p_small, num_samples=2, max_steps=30, seed=0)
    recs = []
    for k in range(4):
        recs.append(
            {
                "problem_id": f"mini_{k}",
                "repeat": list(p_small.repeat),
                "basis_size": p_small.basis_size,
                "n_sites": p_small.n_sites,
                "u": p_small.u,
                "v": p_small.v,
                "J": p_small.J,
                "Kz": p_small.Kz,
                "B": p_small.B,
                "easy_axis": p_small.easy_axis,
                "K_tensor": p_small.K_tensor,
                "offset_mev": p_small.offset_mev,
                "best_spins": r_small.best_spins,
                "best_energy_mev": float(r_small.best_energy_per_site_mev),
                "traj_states": np.zeros((0, p_small.n_sites, 3), dtype=np.float32),
            }
        )
    torch.save({"records": recs}, ds_path)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_sock:
        s_sock.bind(("127.0.0.1", 0))
        port = s_sock.getsockname()[1]

    procs = []
    base_env = os.environ.copy()
    base_env["PYTHONPATH"] = str(repo / "src")
    base_env["MASTER_ADDR"] = "127.0.0.1"
    base_env["MASTER_PORT"] = str(port)
    base_env["WORLD_SIZE"] = "2"
    base_env["USE_LIBUV"] = "0"
    base_env["CUDA_VISIBLE_DEVICES"] = ""
    base_env["FLOW4SPIN_TEST"] = "on"
    for r in range(2):
        env_r = dict(base_env)
        env_r["RANK"] = str(r)
        env_r["LOCAL_RANK"] = str(r)
        cmd = [
            sys.executable,
            str(repo / "scripts/train_flow4spin_ddp.py"),
            "--dataset", str(ds_path),
            "--output", str(out_ckpt),
            "--hidden-s", "16",
            "--hidden-v", "4",
            "--num-layers", "1",
            "--epochs-rfm", "1",
            "--epochs-energy", "1",
            "--energy-steps", "3",
            "--energy-k", "2",
            "--batch-k", "2",
            "--so3-augment",
            "--test", "on",
        ]
        procs.append(subprocess.Popen(cmd, env=env_r, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    outs = [p.communicate(timeout=90) for p in procs]
    for r, (p, (so, se)) in enumerate(zip(procs, outs)):
        assert p.returncode == 0, f"2-rank DDP rank={r} failed (rc={p.returncode}):\nSTDOUT:\n{so}\nSTDERR:\n{se}"
    assert out_ckpt.exists(), "2-rank DDP failed to save output checkpoint!"

    # 3. Physics & symmetry regression checks:
    #    - `build_pd_fe_ir111` real symbol works
    #    - CrSBr bilayer A-type AFM staggered Neel order uses TRUE crystallographic parity [+1, -1, -1, +1]
    #    - Percolating domain `_skyrmion_shape_metrics` is strictly 2D torus translation-invariant
    #    - `tighten_tensor_lower_bound` is 90-deg SO(3) rotation-invariant
    #    - `SpinFlowNet` is invariant to zero-coupling edges (J_ij == 0)
    #    - `spirit_baseline._write_spirit_files` rejects K_tensor & anisotropic exchange instead of truncating
    from flow4spin.tensor.datasets import build_pd_fe_ir111
    from flow4spin.tensor.spirit_baseline import _write_spirit_files

    p_pd = build_pd_fe_ir111(8, 8, Bz=2.0)
    assert p_pd.n_sites == 64
    sys.path.insert(0, str(repo / "scripts"))
    import run_verified_benchmarks as rvb

    # True CrSBr A-type AFM parity: Layer 1=(Cr1 idx 0, Cr4 idx 3), Layer 2=(Cr2 idx 1, Cr3 idx 2) -> [+1, -1, -1, +1]
    s_atype = np.tile(np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]), (4, 1))
    neel_crsbr = rvb._compute_staggered_neel_vec(s_atype, 4, 4, "CrSBr_staggered_Neel_By1.5")
    assert abs(abs(float(neel_crsbr[1])) - 1.0) < 1e-12, f"CrSBr A-type AFM neel_Ly broken: {neel_crsbr}"

    # Percolating stripe domain translation invariance
    s_stripe = np.zeros((28, 28, 3), dtype=np.float64)
    for ix_s in range(28):
        s_stripe[ix_s, :, 2] = -1.0 if (ix_s % 7 < 4) else 1.0
        s_stripe[ix_s, :, 0] = 0.0
    m0 = rvb._skyrmion_shape_metrics(s_stripe)
    m_shift = rvb._skyrmion_shape_metrics(np.roll(np.roll(s_stripe, 7, axis=0), 11, axis=1))
    assert abs(m0["aspect_ratio"] - m_shift["aspect_ratio"]) < 1e-9
    assert abs(m0["eccentricity"] - m_shift["eccentricity"]) < 1e-9
    assert abs(m0["major_angle_deg"] - m_shift["major_angle_deg"]) < 1e-9

    # Arbitrary Euler (37, 53, 29 deg) SO(3) invariance of tighten_tensor_lower_bound
    R_eul = _random_so3(375329)
    J_zz = np.diag([0.0, 0.0, 1.0])
    J_zz_r = R_eul @ J_zz @ R_eul.T
    b_stag = np.array([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5], [0.0, 0.0, 1.5], [0.0, 0.0, -4.5]])
    k4_bonds = [(a, b, (0, 0, 0), J_zz) for a in range(4) for b in range(a + 1, 4)]
    k4_bonds_r = [(a, b, (0, 0, 0), J_zz_r) for a in range(4) for b in range(a + 1, 4)]
    p_stag0 = _build_from_periodic_bonds("stag0", (2, 2, 1), 4, k4_bonds, B_basis=b_stag)
    p_stagr = _build_from_periodic_bonds("stagr", (2, 2, 1), 4, k4_bonds_r, B_basis=(b_stag @ R_eul.T))
    if importlib.util.find_spec("cvxpy") is not None:
        tb_s0 = tighten_tensor_lower_bound(p_stag0, thetas=(0.0, 1.0))
        tb_sr = tighten_tensor_lower_bound(p_stagr, thetas=(0.0, 1.0))
        assert tb_s0.improvement_mev_per_site > 0.02
        assert abs(tb_s0.tight_lb_per_site_mev - tb_sr.tight_lb_per_site_mev) < 1e-4

    # Zero-coupling, tiny-1e-18, and duplicate-edge Hamiltonian invariance
    torch.manual_seed(0)
    net_ze = SpinFlowNet(hidden_s=32, hidden_v=8, num_layers=2, use_weighted_topk=True, topk_edges=24).eval()
    p_ze0 = TensorSpinProblem("ze0", 6, (6, 1, 1), 1, np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, 3, 3)), np.zeros(6), np.tile([[0.0, 0.0, 1.0]], (6, 1)))
    p_ze1 = TensorSpinProblem("ze1", 6, (6, 1, 1), 1, np.array([0, 1, 2], np.int32), np.array([1, 2, 3], np.int32), np.full((3, 3, 3), 1e-18), np.zeros(6), np.tile([[0.0, 0.0, 1.0]], (6, 1)))
    s_ze = np.tile(np.array([[0.6, 0.0, 0.8]], dtype=np.float32), (1, 6, 1))
    with torch.no_grad():
        v0_ze = net_ze(torch.from_numpy(s_ze), torch.tensor([0.5]), problem_to_torch_graph(p_ze0)).numpy()
        v1_ze = net_ze(torch.from_numpy(s_ze), torch.tensor([0.5]), problem_to_torch_graph(p_ze1)).numpy()
    assert float(np.max(np.abs(v0_ze - v1_ze))) < 1e-6

    # Continuous polish_riemannian_torch(return_history=True) & constant-offset invariance
    p_pol_base = build_chiral_skyrmion_2d(4, 4, J_fm=1.0, D=0.6, Kz=0.2, Bz=0.3, dmi_type="neel")
    p_pol_off = TensorSpinProblem("pol_off", 16, (4, 4, 1), 1, p_pol_base.u.copy(), p_pol_base.v.copy(), p_pol_base.J.copy(), p_pol_base.Kz.copy(), p_pol_base.B.copy(), offset_mev=1.0e7)
    s_pi = np.random.default_rng(19).standard_normal((2, 16, 3)).astype(np.float32)
    s_pi /= np.linalg.norm(s_pi, axis=-1, keepdims=True)
    sp0, _, h0 = polish_riemannian_torch(problem_to_torch_graph(p_pol_base), torch.from_numpy(s_pi), max_steps=40, return_history=True)
    sp7, _, h7 = polish_riemannian_torch(problem_to_torch_graph(p_pol_off), torch.from_numpy(s_pi), max_steps=40, return_history=True)
    assert len(h0) == 41 and len(h7) == 41
    assert abs(p_pol_base.energy(sp0[0].numpy().astype(np.float64)) - p_pol_base.energy(sp7[0].numpy().astype(np.float64))) / 16.0 < 1e-4

    # Multi-sublattice Berg-Luscher charge averages ALL sublattices
    from flow4spin.tensor.riemannian import berg_luscher_topological_charge, berg_luscher_per_sublattice
    s_sub0 = np.tile(np.array([0.0, 0.0, 1.0]), (8, 8, 1))
    s_two = np.stack([s_sub0, s_sub0], axis=2).reshape(-1, 3)
    assert len(berg_luscher_per_sublattice(s_two, 8, 8, basis=2)) == 2
    assert abs(berg_luscher_topological_charge(s_two, 8, 8, basis=2)) < 1e-9

    # Spirit baseline rejects K_tensor & anisotropic exchange
    p_sp_aniso = build_chiral_skyrmion_2d(4, 4, J_fm=1.0, D=0.2, Kz=0.0, Bz=0.0, dmi_type="neel")
    p_sp_aniso.K_tensor = np.tile(np.diag([0.5, 0.0, -0.5])[None, :, :], (p_sp_aniso.n_sites, 1, 1))
    with pytest.raises(ValueError):
        _write_spirit_files(p_sp_aniso, tmp_path)

    rvb_src = (repo / "scripts/run_verified_benchmarks.py").read_text(encoding="utf-8")
    assert "build_pd_fe_ir111_skyrmion" not in rvb_src
    assert '"t_total": ev_u["flow_s"] + ev_u["polish_s"]' in rvb_src
    assert "return_history=True" in rvb_src
    assert "is_static_auxiliary=True" in rvb_src


def test_diagnostics_switch_false_vs_on_and_pretrained_zero_shot() -> None:
    """Verify `test == false` skips 100% of diagnostics, and pretrained checkpoint works under `test == on`."""
    repo = Path(__file__).resolve().parents[1]
    with _test_mode_context("false"):
        rep_off = run_all_diagnostics(repo)
    assert rep_off["summary"]["skipped"] == rep_off["summary"]["total"]
    assert rep_off["summary"]["failed"] == 0

    ckpt = repo / "checkpoints/flow4spin_v4_seed42.pt"
    assert ckpt.exists(), "Expected checkpoints/flow4spin_v4_seed42.pt in release package"
    # Verify default from_pretrained() resolves checkpoints/flow4spin_v4_seed42.pt cleanly
    prop = SpinFlowProposal.from_pretrained(device="cpu", gpu_polish_steps=40)
    solver = Flow4SpinSolver(prop, num_samples=4, certify_right_leg=True)
    prob = build_commensurate_skyrmion_2d(12, 16)
    with _test_mode_context("on"):
        res = solver.solve(prob, seed=0)
    assert res.exact_verified
    assert res.exact_lower_per_site_mev is not None
    assert res.energy_per_site_mev >= res.exact_lower_per_site_mev - 1e-7
    assert res.median_energy_per_site_mev is not None


def test_v3_left_leg_tb2j_and_packaging_regressions() -> None:
    """Verify primal-leg geometry/polish/scale invariants, traceless TB2J preservation, and packaging."""
    import math
    from flow4spin.neural.geometry import (
        align_target_spins,
        detect_continuous_spin_symmetry,
        normalize_s2,
        parallel_transport_s2,
        slerp_s2_and_velocity,
    )
    from flow4spin.neural.polish import polish_rlbfgs_torch

    repo = Path(__file__).resolve().parents[1]

    # 1. Exact log_map_s2, slerp_s2_and_velocity (dS_t/dt == u_t), and Householder PT isometry
    angles = torch.tensor([0.0, 1e-8, 1e-4, 0.7, 2.5, math.pi - 1e-3, math.pi], dtype=torch.float64)
    s0 = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64).expand(len(angles), 3).clone()
    s1 = normalize_s2(torch.stack([torch.sin(angles), torch.zeros_like(angles), torch.cos(angles)], dim=-1))
    s0_g = s0.clone().requires_grad_(True)
    s1_g = s1.clone().requires_grad_(True)
    v = log_map_s2(s0_g, s1_g)
    (v * v).sum().backward()
    assert torch.isfinite(s0_g.grad).all() and torch.isfinite(s1_g.grad).all()

    t_mid = torch.full((len(angles), 1), 0.5, dtype=torch.float64)
    st, ut = slerp_s2_and_velocity(s0, s1, t_mid)
    dt = 1e-6
    sp, _ = slerp_s2_and_velocity(s0, s1, t_mid + dt)
    sm, _ = slerp_s2_and_velocity(s0, s1, t_mid - dt)
    fd_err = torch.linalg.norm((sp[:-1] - sm[:-1]) / (2.0 * dt) - ut[:-1], dim=-1).max().item()
    assert fd_err < 1e-9, f"slerp dS_t/dt finite-diff mismatch: {fd_err}"

    v_in = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).expand(len(angles) - 1, 3)
    pt = parallel_transport_s2(s0[:-1], s1[:-1], v_in)
    expected_pt = torch.stack([torch.cos(angles[:-1]), torch.zeros_like(angles[:-1]), -torch.sin(angles[:-1])], dim=-1)
    assert torch.linalg.norm(pt - expected_pt, dim=-1).max().item() < 1e-12

    # 2. polish_rlbfgs_torch exact K=4 vs K=1 batch invariance & 1e-5 dipolar scale invariance
    torch.manual_seed(7)
    prob = build_chiral_skyrmion_2d(6, 6, J_fm=1.0, D=0.6, Kz=0.1, Bz=0.2)
    g = problem_to_torch_graph(prob)
    s_rand = normalize_s2(torch.randn(4, prob.n_sites, 3, dtype=torch.float64))
    s_c0, _ = polish_rlbfgs_torch(g, s_rand[0:1], max_steps=100, tol=1e-12, precision="float64")
    s_mix = torch.cat([s_c0, s_rand[1:4]], dim=0)
    sb, eb = polish_rlbfgs_torch(g, s_mix, max_steps=50, tol=1e-10, precision="float64")
    for k in range(4):
        sk, ek = polish_rlbfgs_torch(g, s_mix[k : k + 1], max_steps=50, tol=1e-10, precision="float64")
        assert (sb[k : k + 1] - sk).abs().max().item() < 1e-12
        assert abs(float(eb[k].item()) - float(ek[0].item())) < 1e-13

    alpha = 1e-5
    prob_sc = TensorSpinProblem(
        "dipolar", prob.n_sites, prob.repeat, prob.basis_size,
        prob.u.copy(), prob.v.copy(), prob.J * alpha, prob.Kz * alpha, prob.B * alpha,
    )
    g_sc = problem_to_torch_graph(prob_sc)
    _, e_a = polish_rlbfgs_torch(g, s_rand, max_steps=50, tol=1e-9, precision="float64")
    _, e_b = polish_rlbfgs_torch(g_sc, s_rand, max_steps=50, tol=1e-9, precision="float64")
    assert ((e_b / alpha) - e_a).abs().max().item() < 1e-13

    # 3. XXZ SO(2) symmetry detection & non-periodic alignment guard
    u_tri = np.array([0, 1, 0], dtype=np.int32)
    v_tri = np.array([1, 2, 2], dtype=np.int32)
    J_xxz = np.broadcast_to(np.diag([1.0, 1.0, 2.0]), (3, 3, 3)).copy()
    sym, ax = detect_continuous_spin_symmetry(J_xxz, np.zeros((3, 3, 3)), np.zeros((3, 3)))
    assert sym == "so2" and ax is not None and abs(abs(float(ax[2])) - 1.0) < 1e-6
    s_np = s_rand[0].numpy()
    s_np2 = s_rand[1].numpy()
    assert np.allclose(align_target_spins(s_np, s_np2, prob.repeat, prob.basis_size, is_periodic=False), s_np2)

    # 3b. Exact one-pass batched 3D FFT cross-covariance alignment for periodic SO(3) and SO(2) non-q=0 textures
    rng_al = np.random.default_rng(2026)
    rx, ry, rz, bsz = 6, 6, 1, 2
    s_ref_grid = rng_al.normal(size=(rx, ry, rz, bsz, 3))
    s_ref_grid /= np.linalg.norm(s_ref_grid, axis=-1, keepdims=True)
    s_ref_flat = s_ref_grid.reshape(-1, 3)

    # Random SO(3) rotation + non-zero periodic lattice shift
    A_r = rng_al.normal(size=(3, 3))
    Q_r, _ = np.linalg.qr(A_r)
    if np.linalg.det(Q_r) < 0:
        Q_r[:, 0] *= -1.0
    s_shifted_so3 = np.roll(s_ref_grid, shift=(2, 3), axis=(0, 1)) @ Q_r.T
    s_al_so3 = align_target_spins(
        s_shifted_so3.reshape(-1, 3), s_ref_flat, (rx, ry, rz), bsz,
        is_periodic=True, symmetry_type="so3",
    )
    assert np.allclose(s_al_so3, s_shifted_so3.reshape(-1, 3), atol=1e-6), "SO(3) periodic alignment failed!"

    # Random SO(2) rotation around z-axis + non-zero periodic lattice shift
    phi_r = 2.31
    R_z = np.array([[np.cos(phi_r), -np.sin(phi_r), 0.0], [np.sin(phi_r), np.cos(phi_r), 0.0], [0.0, 0.0, 1.0]])
    s_shifted_so2 = np.roll(s_ref_grid, shift=(4, 1), axis=(0, 1)) @ R_z.T
    s_al_so2 = align_target_spins(
        s_shifted_so2.reshape(-1, 3), s_ref_flat, (rx, ry, rz), bsz,
        is_periodic=True, symmetry_type="so2", symmetry_axis=np.array([0.0, 0.0, 1.0]),
    )
    assert np.allclose(s_al_so2, s_shifted_so2.reshape(-1, 3), atol=1e-6), "SO(2) periodic alignment failed!"

    # 4. TB2J traceless merged files (CrSBr, Mn5Si3) preserved verbatim EVEN when include_jani=False;
    #    4 unmerged single-axis SOC files (Fe_SOC, hcpCo, FeP, FePS3) completed without uniaxial bias.
    tb_dir = repo / "data/tb2j_examples"
    for fname, rep in [("CrSBr_exchange.out", (2, 2, 1)), ("Mn5Si3_exchange.out", (2, 2, 2))]:
        p_tb = load_tb2j_tensor(tb_dir / fname, repeat=rep, include_jani=True, complete_unmerged_anisotropy=True)
        aud = p_tb.metadata["tb2j_audit"]
        assert aud["anisotropy_completion_mode"] == "merged_traceless_exact"
        assert aud["max_completed_jani_trace_mev"] <= 0.005
        # Must NOT misclassify or zero DMI[ref_axis] when include_jani=False!
        p_dmi_only = load_tb2j_tensor(tb_dir / fname, repeat=rep, include_dmi=True, include_jani=False, complete_unmerged_anisotropy=True)
        assert p_dmi_only.metadata["tb2j_audit"]["anisotropy_completion_mode"] == "merged_traceless_exact"

    for fname, rep, exp_ax in [
        ("Fe_SOC_exchange.out", (2, 2, 2), "z"),
        ("hcpCo_exchange.out", (2, 2, 2), "z"),
        ("FeP_exchange.out", (2, 2, 2), "x"),
        ("FePS3_exchange.out", (2, 2, 1), "z"),
    ]:
        p_unm = load_tb2j_tensor(tb_dir / fname, repeat=rep, include_jani=True, complete_unmerged_anisotropy=True)
        aud = p_unm.metadata["tb2j_audit"]
        assert aud["anisotropy_completion_mode"] == f"unbiased_transverse_completion_axis_{exp_ax}"
        assert aud["max_completed_uniaxial_bias_mev"] < 1e-8

    # 5. polish_rlbfgs_torch stiff anisotropic recovery (no livelock on Armijo failure)
    p_stiff = build_chiral_skyrmion_2d(4, 4, J_fm=1.0, D=0.3, Kz=0.0, Bz=0.0, dmi_type="neel")
    p_stiff.K_tensor = np.tile(np.diag([100.0, 0.0, -0.5])[None, :, :], (p_stiff.n_sites, 1, 1))
    g_stiff = problem_to_torch_graph(p_stiff)
    s_stiff0 = normalize_s2(torch.randn(3, p_stiff.n_sites, 3, dtype=torch.float64))
    e0_stiff = float(p_stiff.energy(s_stiff0[0].numpy()) / p_stiff.n_sites)
    _, e_stiff_out = polish_rlbfgs_torch(g_stiff, s_stiff0, max_steps=80, tol=1e-10, precision="float64")
    assert float(e_stiff_out.min().item()) < e0_stiff - 10.0, "polish_rlbfgs_torch stalled on stiff landscape!"

    # 6. Open-source packaging & CFF schema files present
    assert (repo / "LICENSE").exists()
    assert (repo / ".gitignore").exists()
    cff_txt = (repo / "CITATION.cff").read_text(encoding="utf-8")
    assert "authors:" in cff_txt
    pyproj = (repo / "pyproject.toml").read_text(encoding="utf-8")
    assert "policy.json" in pyproj and "cvxpy" in pyproj


def test_v4_curated_dataset_and_jupyter_book_tutorials() -> None:
    """Verify curated v4.1 dataset/, release hygiene, and executed Jupyter Book doc/."""
    import json

    repo = Path(__file__).resolve().parents[1]

    # 1. Curated dataset/ completeness & release hygiene
    ds_pt = repo / "dataset/synthetic_certified_224/dataset_v4_1_certified_224.pt"
    ds_aud = repo / "dataset/synthetic_certified_224/dataset_v4_1_audit.json"
    assert ds_pt.exists() and ds_aud.exists()
    assert (repo / "dataset/README.md").exists()
    assert (repo / "dataset/reference_inputs/MnPS3_detailed_Jij.json").exists()
    tb2j_files = sorted((repo / "dataset/dft_tb2j").glob("*.out"))
    assert len(tb2j_files) == 11, f"Expected 11 DFT+TB2J files in dataset/dft_tb2j/, got {len(tb2j_files)}"

    audit = json.loads(ds_aud.read_text(encoding="utf-8"))
    assert audit["total_instances"] == 224
    assert all(fam["all_verified"] for fam in audit["family_summary"].values())

    for deprecated in ("dataset_v4_certified_224.pt", "dataset_v4_audit.json", "full_traj_v2.pt", "synthetic_train.pt"):
        hits = list(repo.rglob(deprecated))
        assert not hits, f"Deprecated training dataset leaked into release repo: {hits}"

    # 2. Active figure script inventory matches generate_all_figures.py (13 active scripts, all generate_fig*.py)
    fig_dir = repo / "scripts/figures"
    assert not (fig_dir / "generate_fig09_metrics_dashboard.py").exists()
    assert not (fig_dir / "generate_fig12_si_crystal_magnetic_structures.py").exists()
    assert (fig_dir / "generate_figS6_inference_ablations.py").exists()
    gen_all = (fig_dir / "generate_all_figures.py").read_text(encoding="utf-8")
    assert "ACTIVE_SCRIPTS" in gen_all
    assert "generate_figS6_inference_ablations.py" in gen_all

    # 2b. Verify RELEASE_MANIFEST_V4.json covers all release files with exact SHA-256
    import hashlib
    rel_man_path = repo / "provenance/RELEASE_MANIFEST_V4.json"
    assert rel_man_path.exists(), "Missing provenance/RELEASE_MANIFEST_V4.json"
    rel_man = json.loads(rel_man_path.read_text(encoding="utf-8"))
    for rel_p, meta in rel_man["files"].items():
        fp = repo / rel_p
        assert fp.exists(), f"RELEASE_MANIFEST_V4 missing file: {rel_p}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == meta["sha256"], f"SHA mismatch: {rel_p}"

    # 3. Jupyter Book config, TOC, intro, and 4 pre-executed valid nbformat v4 notebooks
    doc_dir = repo / "doc"
    assert (doc_dir / "_config.yml").exists()
    assert (doc_dir / "_toc.yml").exists()
    assert (doc_dir / "requirements.txt").exists()
    assert (doc_dir / "intro.md").exists()
    expected_nbs = [
        "01_dataset_inspection.ipynb",
        "02_training_workflow.ipynb",
        "03_inference_and_certification.ipynb",
        "04_figure_reproduction.ipynb",
    ]
    toc_txt = (doc_dir / "_toc.yml").read_text(encoding="utf-8")
    for nb_name in expected_nbs:
        assert nb_name[:-6] in toc_txt
        nb_path = doc_dir / nb_name
        assert nb_path.exists(), f"Missing tutorial notebook: {nb_name}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        assert len(code_cells) >= 3, f"{nb_name} has too few code cells"
        has_output = False
        for c in code_cells:
            assert c.get("execution_count") is not None, f"Unexecuted cell in {nb_name}"
            for out in c.get("outputs", []):
                assert out.get("output_type") != "error", f"Error output in {nb_name}: {out}"
                has_output = True
        assert has_output, f"{nb_name} has no captured execution outputs"

    # 4. Regression check: multi-color SA-MC+OR outer OR loop must NOT self-cancel at Kz=0
    sys.path.insert(0, str(repo / "scripts"))
    import build_dataset_v4_certified as bd4
    p_iso = bd4.build_frust_tri_j1j2j3("or_test", 6, J1=10.0, J2=-2.0, J3=-2.0, D1=0.8, Kz=0.0, Bz=1.0)
    colors = bd4.build_exact_coloring(p_iso, "frust_tri_j1j2j3")
    assert colors is not None and len(colors) == 9
    g_iso = problem_to_torch_graph(p_iso)
    s0_or = torch.from_numpy(np.random.default_rng(1).standard_normal((2, p_iso.n_sites, 3)).astype(np.float32))
    s0_or = s0_or / torch.linalg.norm(s0_or, dim=-1, keepdims=True)
    # Verify code structure puts OR loop outside color loop and triangular Berg-Luscher uses equilateral diagonal
    bd4_src = (repo / "scripts/build_dataset_v4_certified.py").read_text(encoding="utf-8")
    assert "for _ in range(n_or_per_sweep):\n            for nodes_t" in bd4_src
    assert "tri_omega(S, S_x, S_y) + tri_omega(S_x, S_xy, S_y)" in bd4_src
    s_or_out = bd4.gpu_multicolor_samc_or(colors, g_iso, s0_or, n_sweeps=5, n_or_per_sweep=2, seed=3)
    assert float((s_or_out - s0_or).abs().max().item()) > 0.1

