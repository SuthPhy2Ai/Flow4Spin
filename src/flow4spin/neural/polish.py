"""Batched GPU/CPU Riemannian manifold refinement on (S^2)^N (RBB and R-LBFGS).

Built from first principles for exact batch-size invariance (K=1 == K>1), Hamiltonian scale
invariance, isometric spherical parallel transport, and machine-precision convergence:
  - Uses exact unnormalized float64 couplings (`J_raw`, `aniso_A_raw`, `B_raw`) in `float64`
    for N <= 4096 (`precision="auto"`), falling back to `float32` for N > 4096.
  - Maintains independent per-trajectory L-BFGS history slots so trajectories in a batch
    NEVER interfere with or evict each other's curvature pairs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from flow4spin.neural.geometry import exp_map_s2, normalize_s2, parallel_transport_s2, project_tangent_s2

if TYPE_CHECKING:
    from flow4spin.neural.network import TorchSpinGraph


def _resolve_work_dtype(n_sites: int, precision: str) -> torch.dtype:
    p = str(precision).strip().lower()
    if p == "float64":
        return torch.float64
    if p == "float32":
        return torch.float32
    if p == "auto":
        return torch.float64 if n_sites <= 4096 else torch.float32
    raise ValueError(f"Unsupported polish precision `{precision}`; expected 'auto', 'float64', or 'float32'.")


def _raw_energy_per_site(
    graph: "TorchSpinGraph",
    S: torch.Tensor,
    J_raw: torch.Tensor,
    A_raw: torch.Tensor,
    B_raw: torch.Tensor,
) -> torch.Tensor:
    """Exact offset-free per-site energy (E(S) - offset_mev) / N in `S.dtype`."""
    E = int(graph.u_raw.numel())
    if E > 0:
        chunk = 120_000
        if E <= chunk:
            su = S[:, graph.u_raw, :]
            sv = S[:, graph.v_raw, :]
            js = torch.einsum("mij,kmj->kmi", J_raw, sv)
            pair_e = (su * js).sum(dim=(-1, -2))
        else:
            pair_e = torch.zeros(S.shape[0], device=S.device, dtype=S.dtype)
            for start in range(0, E, chunk):
                end = min(start + chunk, E)
                su = S[:, graph.u_raw[start:end], :]
                sv = S[:, graph.v_raw[start:end], :]
                js = torch.einsum("mij,kmj->kmi", J_raw[start:end], sv)
                pair_e = pair_e + (su * js).sum(dim=(-1, -2))
    else:
        pair_e = torch.zeros(S.shape[0], device=S.device, dtype=S.dtype)
    as_vec = torch.einsum("nij,knj->kni", A_raw, S)
    aniso_e = -(S * as_vec).sum(dim=(-1, -2))
    field_e = -(B_raw[None, :, :] * S).sum(dim=(-1, -2))
    return (pair_e + aniso_e + field_e) / float(graph.n_sites)


def _raw_effective_field(
    graph: "TorchSpinGraph",
    S: torch.Tensor,
    J_raw: torch.Tensor,
    A_raw: torch.Tensor,
    B_raw: torch.Tensor,
) -> torch.Tensor:
    """Exact unnormalized physical effective field h_i = -dE/dS_i in `S.dtype`."""
    K, N, _ = S.shape
    h = B_raw[None, :, :].expand(K, N, 3).clone()
    h = h + 2.0 * torch.einsum("nij,knj->kni", A_raw, S)
    E = int(graph.u_raw.numel())
    if E == 0:
        return h
    chunk = 120_000
    if E <= chunk:
        msg_u = torch.einsum("mij,kmj->kmi", J_raw, S[:, graph.v_raw, :])
        msg_v = torch.einsum("mji,kmj->kmi", J_raw, S[:, graph.u_raw, :])
        h.index_add_(1, graph.u_raw, -msg_u)
        h.index_add_(1, graph.v_raw, -msg_v)
    else:
        for start in range(0, E, chunk):
            end = min(start + chunk, E)
            u_c = graph.u_raw[start:end]
            v_c = graph.v_raw[start:end]
            J_c = J_raw[start:end]
            msg_u = torch.einsum("mij,kmj->kmi", J_c, S[:, v_c, :])
            msg_v = torch.einsum("mji,kmj->kmi", J_c, S[:, u_c, :])
            h.index_add_(1, u_c, -msg_u)
            h.index_add_(1, v_c, -msg_v)
    return h


@torch.no_grad()
def polish_riemannian_torch(
    graph: "TorchSpinGraph",
    S_init: torch.Tensor,
    *,
    max_steps: int = 80,
    tol: float = 1e-7,
    precision: str = "auto",
    return_history: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, list[float]]:
    """Batched (S^2)^N Riemannian Barzilai-Borwein polish with exact scale-invariant Armijo safeguard."""
    work_dtype = _resolve_work_dtype(graph.n_sites, precision)
    J_raw = graph.J_raw.to(dtype=work_dtype)
    A_raw = graph.aniso_A_raw.to(dtype=work_dtype)
    B_raw = graph.B_raw.to(dtype=work_dtype)

    S = normalize_s2(S_init.to(dtype=work_dtype).clone())
    K = S.shape[0]
    e_scale = max(float(graph.energy_scale), 1e-30)
    inv_scale = 1.0 / e_scale
    offset_ps = float(graph.offset_mev) / float(graph.n_sites)
    ulp_coeff = 1e-13 if work_dtype == torch.float64 else 1e-6

    cur_e = _raw_energy_per_site(graph, S, J_raw, A_raw, B_raw)
    best_S = S.clone()
    best_e = cur_e.clone()
    e_hist: list[float] = [float(best_e.min().item()) + offset_ps]
    if max_steps <= 0:
        out_e = best_e + offset_ps
        return (best_S, out_e, e_hist) if return_history else (best_S, out_e)

    step = torch.full((K, 1, 1), 0.35, device=S.device, dtype=work_dtype)
    prev_S = S.clone()
    prev_g = torch.zeros_like(S)
    has_prev = torch.zeros(K, dtype=torch.bool, device=S.device)

    for it in range(max_steps):
        g_neg = project_tangent_s2(S, _raw_effective_field(graph, S, J_raw, A_raw, B_raw)) * inv_scale
        g_sq_mean = (g_neg * g_neg).sum(dim=-1).mean(dim=-1)
        gnorm = torch.sqrt(g_sq_mean)
        active = gnorm >= tol
        if not bool(active.any()):
            if return_history:
                rem_steps = max_steps - it
                e_hist.extend([float(best_e.min().item()) + offset_ps] * rem_steps)
            break

        if bool(has_prev.any()):
            ds = S - prev_S
            dg = prev_g - g_neg
            denom = (ds * dg).sum(dim=(-1, -2))
            num = (ds * ds).sum(dim=(-1, -2))
            valid_bb = has_prev & (denom > 1e-14)
            neg_curv = has_prev & (denom <= 1e-14)
            bb = num / denom.clamp_min(1e-14)
            step = torch.where(valid_bb.view(K, 1, 1), bb.clamp(1e-6, 2.5).view(K, 1, 1), step)
            step = torch.where(neg_curv.view(K, 1, 1), (step * 1.25).clamp(1e-6, 2.0), step)

        cand = normalize_s2(S + step * g_neg)
        e_cand = _raw_energy_per_site(graph, cand, J_raw, A_raw, B_raw)
        e_ulp = ulp_coeff * cur_e.abs().clamp_min(e_scale)
        armijo_tol = 1e-4 * step.view(K) * g_sq_mean * e_scale

        for _bt in range(8):
            bad = active & (e_cand > (cur_e - armijo_tol + e_ulp))
            if not bool(bad.any()):
                break
            step = torch.where(bad.view(K, 1, 1), (step * 0.4).clamp_min(1e-8), step)
            armijo_tol = 1e-4 * step.view(K) * g_sq_mean * e_scale
            cand_bt = normalize_s2(S + step * g_neg)
            e_bt = _raw_energy_per_site(graph, cand_bt, J_raw, A_raw, B_raw)
            cand = torch.where(bad.view(K, 1, 1), cand_bt, cand)
            e_cand = torch.where(bad, e_bt, e_cand)

        accept = active & (e_cand <= (cur_e + e_ulp))
        prev_S = torch.where(accept.view(K, 1, 1), S, prev_S)
        prev_g = torch.where(accept.view(K, 1, 1), g_neg, prev_g)
        has_prev = accept
        step = torch.where(accept.view(K, 1, 1), step, (step * 0.25).clamp_min(1e-8))

        S = torch.where(accept.view(K, 1, 1), cand, S)
        cur_e = torch.where(accept, e_cand, cur_e)

        improved = cur_e < best_e
        best_e = torch.where(improved, cur_e, best_e)
        best_S = torch.where(improved.view(K, 1, 1), S, best_S)
        if return_history:
            e_hist.append(float(best_e.min().item()) + offset_ps)

    out_e = best_e + offset_ps
    return (best_S, out_e, e_hist) if return_history else (best_S, out_e)


@torch.no_grad()
def polish_rlbfgs_torch(
    graph: "TorchSpinGraph",
    S_init: torch.Tensor,
    *,
    max_steps: int = 120,
    history_size: int = 10,
    tol: float = 1e-8,
    precision: str = "auto",
    return_history: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, list[float]]:
    """Batched GPU/CPU Riemannian L-BFGS on (S^2)^N with isometric parallel transport.

    Guarantees exact batch-size independence (`K=1` matches any slice of `K>1`):
      - Each trajectory k in {0..K-1} owns independent history slots shifted ONLY when `ok_new[k]` holds.
      - Initial Hessian scaling `gamma[k]` selects strictly the most recent valid pair for trajectory k.
      - Uses exact isometric spherical parallel transport (`parallel_transport_s2`), avoiding any
        sign flip for step angles theta > pi/2.
    """
    work_dtype = _resolve_work_dtype(graph.n_sites, precision)
    J_raw = graph.J_raw.to(dtype=work_dtype)
    A_raw = graph.aniso_A_raw.to(dtype=work_dtype)
    B_raw = graph.B_raw.to(dtype=work_dtype)

    S = normalize_s2(S_init.to(dtype=work_dtype).clone())
    K, N, _ = S.shape
    M = max(1, int(history_size))
    e_scale = max(float(graph.energy_scale), 1e-30)
    inv_scale = 1.0 / e_scale
    offset_ps = float(graph.offset_mev) / float(N)
    ulp_coeff = 1e-13 if work_dtype == torch.float64 else 1e-6

    cur_e = _raw_energy_per_site(graph, S, J_raw, A_raw, B_raw)
    grad = -project_tangent_s2(S, _raw_effective_field(graph, S, J_raw, A_raw, B_raw)) * inv_scale

    best_S = S.clone()
    best_e = cur_e.clone()
    e_hist: list[float] = [float(best_e.min().item()) + offset_ps]
    if max_steps <= 0:
        out_e = best_e + offset_ps
        return (best_S, out_e, e_hist) if return_history else (best_S, out_e)

    # Independent per-trajectory ordered history buffers: index 0 = oldest, M-1 = newest
    s_buf = torch.zeros((M, K, N, 3), device=S.device, dtype=work_dtype)
    y_buf = torch.zeros((M, K, N, 3), device=S.device, dtype=work_dtype)
    rho_buf = torch.zeros((M, K), device=S.device, dtype=work_dtype)
    valid_buf = torch.zeros((M, K), device=S.device, dtype=torch.bool)

    for it in range(max_steps):
        g_sq_mean = (grad * grad).sum(dim=-1).mean(dim=-1)
        gnorm = torch.sqrt(g_sq_mean)
        active = gnorm >= tol
        if not bool(active.any()):
            if return_history:
                rem_steps = max_steps - it
                e_hist.extend([float(best_e.min().item()) + offset_ps] * rem_steps)
            break

        # Batched two-loop L-BFGS recursion in T_S (S^2)^N (independent per trajectory k)
        q = grad.clone()
        alphas = torch.zeros((M, K), device=S.device, dtype=work_dtype)
        for i in range(M - 1, -1, -1):
            if not bool(valid_buf[i].any()):
                continue
            ai = rho_buf[i] * (s_buf[i] * q).sum(dim=(-1, -2))
            ai = torch.where(valid_buf[i], ai, torch.zeros_like(ai))
            alphas[i] = ai
            q = q - ai.view(K, 1, 1) * y_buf[i]

        # Select strictly the MOST RECENT valid curvature pair independently per trajectory k
        gamma = torch.full((K,), 0.35, device=S.device, dtype=work_dtype)
        found = torch.zeros(K, dtype=torch.bool, device=S.device)
        for i in range(M - 1, -1, -1):
            if not bool(valid_buf[i].any()):
                continue
            yy = (y_buf[i] * y_buf[i]).sum(dim=(-1, -2))
            sy = (s_buf[i] * y_buf[i]).sum(dim=(-1, -2))
            ok = valid_buf[i] & (yy > 1e-20) & (sy > 1e-20)
            use = ok & (~found)
            g_cand = (sy / yy.clamp_min(1e-20)).clamp(1e-4, 5.0)
            gamma = torch.where(use, g_cand, gamma)
            found = found | use
            if bool(found.all()):
                break

        r = gamma.view(K, 1, 1) * q
        for i in range(M):
            if not bool(valid_buf[i].any()):
                continue
            bi = rho_buf[i] * (y_buf[i] * r).sum(dim=(-1, -2))
            bi = torch.where(valid_buf[i], bi, torch.zeros_like(bi))
            r = r + (alphas[i] - bi).view(K, 1, 1) * s_buf[i]

        d = project_tangent_s2(S, -r)
        gd = (grad * d).sum(dim=(-1, -2))
        d_norm = torch.sqrt((d * d).sum(dim=(-1, -2)).clamp_min(1e-30))
        g_norm_tot = torch.sqrt((grad * grad).sum(dim=(-1, -2)).clamp_min(1e-30))
        bad_dir = gd >= (-1e-10 * g_norm_tot * d_norm)
        if bool(bad_dir.any()):
            # Clear corrupted curvature history for trajectories whose quasi-Newton direction is non-descent
            valid_buf = torch.where(bad_dir.view(1, K), torch.zeros_like(valid_buf), valid_buf)
            rho_buf = torch.where(bad_dir.view(1, K), torch.zeros_like(rho_buf), rho_buf)
            d = torch.where(bad_dir.view(K, 1, 1), -grad, d)
            gd = (grad * d).sum(dim=(-1, -2))

        # Monotone Armijo line search along exact spherical geodesic exp_map_s2(S, alpha * d)
        slope_ps = gd * (e_scale / float(N))
        alpha = torch.ones((K, 1, 1), device=S.device, dtype=work_dtype)
        cand = exp_map_s2(S, alpha * d)
        e_cand = _raw_energy_per_site(graph, cand, J_raw, A_raw, B_raw)
        e_ulp = ulp_coeff * cur_e.abs().clamp_min(e_scale)

        for _bt in range(12):
            bad = active & (e_cand > (cur_e + 1e-4 * alpha.view(K) * slope_ps + e_ulp))
            if not bool(bad.any()):
                break
            alpha = torch.where(bad.view(K, 1, 1), (alpha * 0.4).clamp_min(1e-10), alpha)
            cand_bt = exp_map_s2(S, alpha * d)
            e_bt = _raw_energy_per_site(graph, cand_bt, J_raw, A_raw, B_raw)
            cand = torch.where(bad.view(K, 1, 1), cand_bt, cand)
            e_cand = torch.where(bad, e_bt, e_cand)

        accept = active & (e_cand <= (cur_e + e_ulp))
        # On line-search failure: clear stale L-BFGS history for failed trajectories (preventing
        # deterministic livelock) and immediately retry steepest descent `-grad` on non-SD failures.
        failed = active & (~accept)
        if bool(failed.any()):
            valid_buf = torch.where(failed.view(1, K), torch.zeros_like(valid_buf), valid_buf)
            rho_buf = torch.where(failed.view(1, K), torch.zeros_like(rho_buf), rho_buf)
            retry_sd = failed & (~bad_dir)
            if bool(retry_sd.any()):
                d_sd = -grad
                slope_sd = (grad * d_sd).sum(dim=(-1, -2)) * (e_scale / float(N))
                alpha_sd = torch.full((K, 1, 1), 0.35, device=S.device, dtype=work_dtype)
                cand_sd = exp_map_s2(S, alpha_sd * d_sd)
                e_sd = _raw_energy_per_site(graph, cand_sd, J_raw, A_raw, B_raw)
                for _bt in range(12):
                    bad_sd = retry_sd & (e_sd > (cur_e + 1e-4 * alpha_sd.view(K) * slope_sd + e_ulp))
                    if not bool(bad_sd.any()):
                        break
                    alpha_sd = torch.where(bad_sd.view(K, 1, 1), (alpha_sd * 0.4).clamp_min(1e-10), alpha_sd)
                    cand_bt = exp_map_s2(S, alpha_sd * d_sd)
                    e_bt = _raw_energy_per_site(graph, cand_bt, J_raw, A_raw, B_raw)
                    cand_sd = torch.where(bad_sd.view(K, 1, 1), cand_bt, cand_sd)
                    e_sd = torch.where(bad_sd, e_bt, e_sd)
                sd_ok = retry_sd & (e_sd <= (cur_e + e_ulp))
                d = torch.where(sd_ok.view(K, 1, 1), d_sd, d)
                alpha = torch.where(sd_ok.view(K, 1, 1), alpha_sd, alpha)
                cand = torch.where(sd_ok.view(K, 1, 1), cand_sd, cand)
                e_cand = torch.where(sd_ok, e_sd, e_cand)
                accept = accept | sd_ok
        S_new = torch.where(accept.view(K, 1, 1), cand, S)
        e_new = torch.where(accept, e_cand, cur_e)
        grad_new = -project_tangent_s2(S_new, _raw_effective_field(graph, S_new, J_raw, A_raw, B_raw)) * inv_scale

        # Isometrically parallel-transport existing history pairs onto T_{S_new} (S^2)^N
        for i in range(M):
            if not bool(valid_buf[i].any()):
                continue
            s_tr = parallel_transport_s2(S, S_new, s_buf[i])
            y_tr = parallel_transport_s2(S, S_new, y_buf[i])
            s_buf[i] = torch.where(accept.view(K, 1, 1), s_tr, s_buf[i])
            y_buf[i] = torch.where(accept.view(K, 1, 1), y_tr, y_buf[i])
            sy_i = (s_buf[i] * y_buf[i]).sum(dim=(-1, -2))
            s_n = torch.sqrt((s_buf[i] * s_buf[i]).sum(dim=(-1, -2)).clamp_min(1e-30))
            y_n = torch.sqrt((y_buf[i] * y_buf[i]).sum(dim=(-1, -2)).clamp_min(1e-30))
            ok_i = valid_buf[i] & (sy_i > 1e-12 * s_n * y_n)
            valid_buf[i] = ok_i
            rho_buf[i] = torch.where(ok_i, 1.0 / sy_i.clamp_min(1e-30), torch.zeros_like(sy_i))

        # Exact parallel-transported new curvature pair (no sign flip for theta > pi/2)
        s_vec = parallel_transport_s2(S, S_new, alpha * d)
        y_vec = grad_new - parallel_transport_s2(S, S_new, grad)
        sy_new = (s_vec * y_vec).sum(dim=(-1, -2))
        s_n = torch.sqrt((s_vec * s_vec).sum(dim=(-1, -2)).clamp_min(1e-30))
        y_n = torch.sqrt((y_vec * y_vec).sum(dim=(-1, -2)).clamp_min(1e-30))
        ok_new = accept & (sy_new > 1e-12 * s_n * y_n)
        rho_new = torch.where(ok_new, 1.0 / sy_new.clamp_min(1e-30), torch.zeros_like(sy_new))

        # Shift history independently ONLY for trajectories where ok_new[k] is True!
        if bool(ok_new.any()):
            mask_vec = ok_new.view(1, K, 1, 1)
            mask_sc = ok_new.view(1, K)
            if M > 1:
                s_buf[:-1] = torch.where(mask_vec, s_buf[1:].clone(), s_buf[:-1])
                y_buf[:-1] = torch.where(mask_vec, y_buf[1:].clone(), y_buf[:-1])
                rho_buf[:-1] = torch.where(mask_sc, rho_buf[1:].clone(), rho_buf[:-1])
                valid_buf[:-1] = torch.where(mask_sc, valid_buf[1:].clone(), valid_buf[:-1])
            s_buf[-1] = torch.where(ok_new.view(K, 1, 1), s_vec, s_buf[-1])
            y_buf[-1] = torch.where(ok_new.view(K, 1, 1), y_vec, y_buf[-1])
            rho_buf[-1] = torch.where(ok_new, rho_new, rho_buf[-1])
            valid_buf[-1] = torch.where(ok_new, ok_new, valid_buf[-1])

        S = S_new
        cur_e = e_new
        grad = grad_new

        improved = cur_e < best_e
        best_e = torch.where(improved, cur_e, best_e)
        best_S = torch.where(improved.view(K, 1, 1), S, best_S)
        if return_history:
            e_hist.append(float(best_e.min().item()) + offset_ps)

    out_e = best_e + offset_ps
    return (best_S, out_e, e_hist) if return_history else (best_S, out_e)
