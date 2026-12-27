"""Clean Multi-GPU DDP / Single-Device Trainer for Flow4Spin (Pure SO(3) Primal Leg).

Designed from first principles:
  - Exact symmetry-verified target alignment (3D periodic FFT + exact SO(3)/SO(2) Procrustes).
  - Family-stratified train/val split so every crystal/model family is balanced in validation.
  - Scale-normalized validation excess energy (e - e_ref) / E_scale + per-family diagnostics
    so low-energy frustrated families (e.g. Kagome) carry equal weight to high-energy families.
  - Consistent Stage-A (RFM) -> Stage-B (differentiable rollout) dynamics with full cryptographic
    lineage logging (dataset SHA-256, hyperparameters, seed, PyTorch/device metadata).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from flow4spin.diagnostics import set_test_mode  # noqa: E402
from flow4spin.neural.geometry import (  # noqa: E402
    align_target_spins,
    detect_continuous_spin_symmetry,
    slerp_s2_and_velocity,
)
from flow4spin.neural.network import (  # noqa: E402
    RELEASE_TAG,
    SpinFlowNet,
    TorchSpinGraph,
    integrate_spin_flow,
    problem_to_torch_graph,
    save_flow4spin_checkpoint,
    torch_energy_per_site,
)
from flow4spin.provenance import VerifiedDataStore  # noqa: E402
from flow4spin.tensor.schema import TensorSpinProblem  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def random_so3_matrix(rng: np.random.Generator) -> np.ndarray:
    """Draw a Haar-uniform proper rotation matrix R in SO(3) (det(R) = +1)."""
    M = rng.normal(size=(3, 3))
    Q, R_tri = np.linalg.qr(M)
    signs = np.sign(np.diag(R_tri))
    signs[signs == 0.0] = 1.0
    Q = Q * signs[None, :]
    if np.linalg.det(Q) < 0.0:
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float64)


def rotate_item_so3(item: dict[str, Any], R_np: np.ndarray) -> dict[str, Any]:
    """Apply an exact global SO(3) rotation R to couplings, fields, anisotropy, symmetry axis, and spins."""
    g: TorchSpinGraph = item["graph"]
    R32_t = torch.as_tensor(R_np, dtype=g.B.dtype, device=g.B.device)
    RT32_t = R32_t.transpose(0, 1)
    R64_t = torch.as_tensor(R_np, dtype=g.B_raw.dtype, device=g.B_raw.device)
    RT64_t = R64_t.transpose(0, 1)

    J_dir_rot = torch.einsum("ab,ebc,cd->ead", R32_t, g.J_dir, RT32_t).contiguous() if g.J_dir.numel() else g.J_dir
    J_dir_full_rot = (
        torch.einsum("ab,ebc,cd->ead", R32_t, g.J_dir_full, RT32_t).contiguous()
        if g.J_dir_full.numel()
        else g.J_dir_full
    )
    J_raw_rot = torch.einsum("ab,ebc,cd->ead", R64_t, g.J_raw, RT64_t).contiguous() if g.J_raw.numel() else g.J_raw
    aniso_A_rot = torch.einsum("ab,nbc,cd->nad", R32_t, g.aniso_A, RT32_t).contiguous()
    aniso_A_raw_rot = torch.einsum("ab,nbc,cd->nad", R64_t, g.aniso_A_raw, RT64_t).contiguous()
    B_rot = (g.B @ RT32_t).contiguous()
    B_raw_rot = (g.B_raw @ RT64_t).contiguous()

    g_rot = replace(
        g,
        J_dir=J_dir_rot,
        J_dir_full=J_dir_full_rot,
        J_raw=J_raw_rot,
        aniso_A=aniso_A_rot,
        aniso_A_raw=aniso_A_raw_rot,
        B=B_rot,
        B_raw=B_raw_rot,
    )
    R32 = R_np.astype(np.float32)
    best_rot = (item["best_spins_np"] @ R32.T).astype(np.float32)
    traj_np = item["traj_states_np"]
    traj_rot = (traj_np @ R32.T).astype(np.float32) if len(traj_np) > 0 else traj_np
    sym_axis = item.get("symmetry_axis")
    sym_axis_rot = (R_np @ sym_axis).astype(np.float64) if sym_axis is not None else None
    return {
        **item,
        "graph": g_rot,
        "best_spins_np": best_rot,
        "traj_states_np": traj_rot,
        "symmetry_axis": sym_axis_rot,
    }


def stratified_split_indices(
    records: list[dict[str, Any]], *, val_frac: float = 0.15, seed: int = 42
) -> tuple[list[int], list[int]]:
    """Family-stratified train/val split guaranteeing proportional coverage of every model family."""
    rng = np.random.default_rng(seed)
    by_fam: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        fam = str(rec.get("family", "unknown"))
        by_fam.setdefault(fam, []).append(idx)

    train_idx: list[int] = []
    val_idx: list[int] = []
    for fam in sorted(by_fam.keys()):
        idxs = list(by_fam[fam])
        rng.shuffle(idxs)
        n_v = max(1, int(round(val_frac * len(idxs)))) if len(idxs) >= 2 else 0
        val_idx.extend(idxs[:n_v])
        train_idx.extend(idxs[n_v:])
    train_idx.sort()
    val_idx.sort()
    if not val_idx and len(train_idx) >= 2:
        val_idx.append(train_idx.pop())
    return train_idx, val_idx


def make_equal_ddp_shard(items: list[Any], rank: int, world_size: int) -> list[Any]:
    """Partition `items` across `world_size` ranks with exact equal length to prevent DDP deadlock."""
    if not items:
        return []
    n_total = len(items)
    per_rank = int(math.ceil(n_total / float(world_size)))
    padded_total = per_rank * world_size
    padded = [items[i % n_total] for i in range(padded_total)]
    return padded[rank::world_size]


def _to_np(x: Any, dtype: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(dtype)
    return np.asarray(x, dtype=dtype)


def _record_to_item(
    rec: dict[str, Any], use_weighted_topk: bool, topk_edges: int, device: torch.device
) -> dict[str, Any]:
    easy_axis = rec.get("easy_axis")
    K_tensor = rec.get("K_tensor")
    n_sites = int(rec["n_sites"])
    traj_raw = rec.get("traj_states")
    traj_np = _to_np(traj_raw, np.float32) if traj_raw is not None else np.zeros((0, n_sites, 3), dtype=np.float32)
    prob = TensorSpinProblem(
        problem_id=str(rec["problem_id"]),
        n_sites=n_sites,
        repeat=tuple(int(x) for x in rec["repeat"]),
        basis_size=int(rec["basis_size"]),
        u=_to_np(rec["u"], np.int32),
        v=_to_np(rec["v"], np.int32),
        J=_to_np(rec["J"], np.float64),
        Kz=_to_np(rec["Kz"], np.float64),
        B=_to_np(rec["B"], np.float64),
        offset_mev=float(rec.get("offset_mev", 0.0)),
        easy_axis=_to_np(easy_axis, np.float64) if easy_axis is not None else None,
        K_tensor=_to_np(K_tensor, np.float64) if K_tensor is not None else None,
    )
    is_periodic = bool(prob.exact_edge_vs_kernel_l1_residual()[0])
    sym_type, sym_axis = detect_continuous_spin_symmetry(
        prob.J, prob.on_site_anisotropy_matrices(), prob.B
    )
    graph = problem_to_torch_graph(
        prob, use_weighted_topk=use_weighted_topk, topk_edges=topk_edges, device=device
    )
    return {
        "problem_id": str(rec["problem_id"]),
        "family": str(rec.get("family", "unknown")),
        "repeat": tuple(int(x) for x in rec["repeat"]),
        "basis_size": int(rec["basis_size"]),
        "is_periodic": is_periodic,
        "symmetry_type": sym_type,
        "symmetry_axis": sym_axis,
        "graph": graph,
        "best_spins_np": _to_np(rec["best_spins"], np.float32),
        "best_energy_mev": float(rec["best_energy_mev"]),
        "traj_states_np": traj_np,
    }


def _sample_rfm_batch(
    item: dict[str, Any],
    batch_k: int,
    rng: np.random.Generator,
    device: torch.device,
    traj_prob: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = item["graph"].n_sites
    s1_raw = item["best_spins_np"]
    traj = item["traj_states_np"]
    s0_list, s1_list = [], []
    for _ in range(batch_k):
        if len(traj) > 0 and rng.random() < traj_prob:
            s0 = traj[int(rng.integers(0, len(traj)))].copy()
            s0 = s0 + 0.08 * rng.normal(size=s0.shape).astype(np.float32)
        else:
            s0 = rng.normal(size=(N, 3)).astype(np.float32)
        s0 /= np.linalg.norm(s0, axis=-1, keepdims=True) + 1e-12
        s1_al = align_target_spins(
            s0,
            s1_raw,
            item["repeat"],
            item["basis_size"],
            is_periodic=bool(item.get("is_periodic", True)),
            symmetry_type=item.get("symmetry_type", "none"),
            symmetry_axis=item.get("symmetry_axis"),
        ).astype(np.float32)
        s0_list.append(s0)
        s1_list.append(s1_al)
    s0_t = torch.from_numpy(np.stack(s0_list, axis=0)).to(device)
    s1_t = torch.from_numpy(np.stack(s1_list, axis=0)).to(device)
    t_t = torch.from_numpy(rng.uniform(0.0, 0.99, size=(batch_k,)).astype(np.float32)).to(device)
    s_t, u_t = slerp_s2_and_velocity(s0_t, s1_t, t_t[:, None, None])
    return s_t, t_t, u_t


@torch.no_grad()
def eval_val(
    model: SpinFlowNet,
    val_items: list[dict[str, Any]],
    device: torch.device,
    *,
    num_steps: int = 16,
    val_k: int = 8,
    sde_noise_scale: float = 0.25,
    guidance_scale: float = 0.0,
    traj_prob: float = 0.0,
) -> dict[str, Any]:
    """Evaluate validation RFM MSE, scale-normalized excess energy, raw meV excess, and per-family breakdown."""
    model.eval()
    rng = np.random.default_rng(999)
    mses, ex_ode_raw, ex_sde_raw, ex_ode_norm, ex_sde_norm = [], [], [], [], []
    per_fam_ode: dict[str, list[float]] = {}
    for i, item in enumerate(val_items):
        g: TorchSpinGraph = item["graph"]
        s_t, t_t, u_t = _sample_rfm_batch(item, 4, rng, device, traj_prob=traj_prob)
        mses.append(float(torch.mean((model(s_t, t_t, g) - u_t) ** 2).item()))

        s0_np = rng.normal(size=(val_k, g.n_sites, 3)).astype(np.float32)
        s0_np /= np.linalg.norm(s0_np, axis=-1, keepdims=True) + 1e-12
        s0 = torch.from_numpy(s0_np).to(device)

        s1_o = integrate_spin_flow(
            model, g, s0, num_steps=num_steps, sampler_mode="ode", guidance_scale=guidance_scale
        )
        s1_s = integrate_spin_flow(
            model,
            g,
            s0,
            num_steps=num_steps,
            sampler_mode="sde",
            sde_noise_scale=sde_noise_scale,
            guidance_scale=guidance_scale,
            sde_seeds=[999000 + i * 31 + k for k in range(val_k)],
        )
        e_o = float(torch_energy_per_site(g, s1_o.to(torch.float64)).min().item()) - item["best_energy_mev"]
        e_s = float(torch_energy_per_site(g, s1_s.to(torch.float64)).min().item()) - item["best_energy_mev"]
        scale = max(float(g.energy_scale), 1e-30)
        ex_ode_raw.append(e_o)
        ex_sde_raw.append(e_s)
        ex_ode_norm.append(e_o / scale)
        ex_sde_norm.append(e_s / scale)
        per_fam_ode.setdefault(item["family"], []).append(e_o / scale)
    model.train()
    return {
        "val_rfm_mse": float(np.mean(mses)),
        "val_excess_norm_ode": float(np.mean(ex_ode_norm)),
        "val_excess_norm_sde": float(np.mean(ex_sde_norm)),
        "val_excess_ode_mev": float(np.mean(ex_ode_raw)),
        "val_excess_sde_mev": float(np.mean(ex_sde_raw)),
        "val_family_norm_ode": {k: float(np.mean(v)) for k, v in sorted(per_fam_ode.items())},
    }


def _save_train_log(out_p: Path, log_payload: dict[str, Any]) -> None:
    import uuid
    from flow4spin.provenance.rw_guard import _is_in_protected_zone, _load_policy

    log_p = out_p.with_suffix(".train_log.json").resolve()
    if _is_in_protected_zone(log_p, REPO_ROOT, _load_policy()):
        store = VerifiedDataStore(repo_root=REPO_ROOT)
        store.write_json(
            log_p.relative_to(REPO_ROOT),
            log_payload,
            producer=Path(__file__).resolve(),
            checkpoint_path=out_p if out_p.exists() else None,
            metadata={"kind": "train_log", "model_id": log_payload.get("model_id")},
        )
    else:
        log_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = log_p.with_name(f".{log_p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")
        os.replace(tmp, log_p)


def _sync_ddp_grads(module: torch.nn.Module, world_size: int) -> None:
    """Average parameter gradients across all DDP ranks safely (supports multi-step Stage-B rollouts)."""
    if world_size <= 1 or not dist.is_available() or not dist.is_initialized():
        return
    inv_ws = 1.0 / float(world_size)
    for p in module.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.mul_(inv_ws)


def _all_ranks_finite(is_finite: bool, device: torch.device, is_ddp: bool) -> bool:
    """Consensus check so all DDP ranks step or skip together."""
    if not is_ddp:
        return bool(is_finite)
    flag = torch.tensor([1 if is_finite else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return int(flag.item()) == 1


def main() -> None:
    p = argparse.ArgumentParser(description="Train Flow4Spin v4.0 pure SO(3)-equivariant Riemannian Flow model.")
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--init-from", type=str, default=None, help="Optional v4.0 checkpoint to resume from.")
    p.add_argument("--model-id", type=str, default="Flow4Spin")
    p.add_argument("--hidden-s", type=int, default=96)
    p.add_argument("--hidden-v", type=int, default=24)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--topk-edges", type=int, default=24)
    p.add_argument("--use-weighted-topk", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--epochs-rfm", type=int, default=120)
    p.add_argument("--epochs-energy", type=int, default=40)
    p.add_argument("--batch-k", type=int, default=16)
    p.add_argument("--energy-k", type=int, default=6)
    p.add_argument("--energy-steps", type=int, default=12)
    p.add_argument("--rollout-sampler", type=str, default="ode", choices=["ode", "sde"])
    p.add_argument("--sde-noise", type=float, default=0.25)
    p.add_argument("--guidance-scale", type=float, default=0.0)
    p.add_argument("--cfm-weight", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr-energy", type=float, default=3e-4)
    p.add_argument("--traj-prob", type=float, default=0.0)
    p.add_argument("--so3-augment", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--test", type=str, default="false")
    args = p.parse_args()

    set_test_mode(args.test)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        backend = "nccl" if (torch.cuda.is_available() and os.name != "nt") else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed + rank)
    rng = np.random.default_rng(args.seed + rank)

    dataset_path = Path(args.dataset).resolve()
    dataset_sha256 = _sha256_file(dataset_path)
    data = torch.load(dataset_path, map_location="cpu", weights_only=False)
    records = data["records"]

    train_indices, val_indices = stratified_split_indices(records, val_frac=0.15, seed=args.split_seed)
    my_train_indices = make_equal_ddp_shard(train_indices, rank, world_size)
    my_train = [_record_to_item(records[i], args.use_weighted_topk, args.topk_edges, device) for i in my_train_indices]
    val_items = (
        [_record_to_item(records[i], args.use_weighted_topk, args.topk_edges, device) for i in val_indices]
        if rank == 0
        else []
    )

    fam_counts: dict[str, int] = {}
    for rec in records:
        fam = str(rec.get("family", "unknown"))
        fam_counts[fam] = fam_counts.get(fam, 0) + 1

    base = SpinFlowNet(
        hidden_s=args.hidden_s,
        hidden_v=args.hidden_v,
        num_layers=args.num_layers,
        use_weighted_topk=bool(args.use_weighted_topk),
        topk_edges=args.topk_edges,
    ).to(device)

    if args.init_from:
        init_ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
        base.load_state_dict(init_ckpt["state_dict"], strict=True)
        if rank == 0:
            print(f"[{args.model_id}] Resumed checkpoint from {args.init_from}", flush=True)

    n_params = sum(x.numel() for x in base.parameters())
    has_empty_edge_graph = any(int(it["graph"].src.numel()) == 0 for it in my_train)
    if is_ddp:
        has_empty_flag = torch.tensor([1 if has_empty_edge_graph else 0], dtype=torch.int32, device=device)
        dist.all_reduce(has_empty_flag, op=dist.ReduceOp.MAX)
        has_empty_edge_graph = int(has_empty_flag.item()) > 0
    ddp_kwargs: dict[str, Any] = {
        "broadcast_buffers": False,
        "find_unused_parameters": has_empty_edge_graph,
    }
    if device.type == "cuda":
        ddp_kwargs["device_ids"] = [local_rank]
    model: torch.nn.Module = DDP(base, **ddp_kwargs) if is_ddp else base
    # Decorrelate per-rank torch RNG streams AFTER identical model weight initialization
    if is_ddp and rank > 0:
        torch.manual_seed(args.seed + rank * 1009)
    out_p = Path(args.output).resolve()

    if rank == 0:
        print(
            f"[{args.model_id}] release={RELEASE_TAG} world_size={world_size} device={device} "
            f"params={n_params:,} topk={args.topk_edges} weighted={args.use_weighted_topk} "
            f"train={len(train_indices)} (per_rank={len(my_train)}) val={len(val_items)} "
            f"so3_augment={args.so3_augment} seed={args.seed}",
            flush=True,
        )

    best_norm_ex = float("inf")
    saved_best_stage_a = False
    saved_any_this_run = False
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _select_score(vs: dict[str, Any]) -> float:
        return float(vs["val_excess_norm_sde"] if args.rollout_sampler == "sde" else vs["val_excess_norm_ode"])

    if args.epochs_rfm > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_rfm, eta_min=args.lr * 0.05)
        for ep in range(1, args.epochs_rfm + 1):
            model.train()
            losses = []
            for idx in rng.permutation(len(my_train)):
                item = my_train[int(idx)]
                if args.so3_augment:
                    item = rotate_item_so3(item, random_so3_matrix(rng))
                s_t, t_t, u_t = _sample_rfm_batch(item, args.batch_k, rng, device, traj_prob=args.traj_prob)
                loss = torch.mean((model(s_t, t_t, item["graph"]) - u_t) ** 2)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                if _all_ranks_finite(bool(torch.isfinite(grad_norm)), device, is_ddp):
                    opt.step()
                losses.append(float(loss.item()))
            sched.step()
            if ep == 1 or ep % max(1, min(10, args.epochs_rfm)) == 0 or ep == args.epochs_rfm:
                if rank == 0:
                    vs = eval_val(
                        base,
                        val_items,
                        device,
                        sde_noise_scale=args.sde_noise,
                        guidance_scale=args.guidance_scale,
                        traj_prob=args.traj_prob,
                    )
                    el = time.perf_counter() - t0
                    history.append({"stage": "A", "ep": ep, "train_mse": float(np.mean(losses)), **vs, "elapsed_s": el})
                    print(
                        f"  [A {ep:3d}/{args.epochs_rfm}] tr={np.mean(losses):.4f} val_mse={vs['val_rfm_mse']:.4f} "
                        f"norm_ode={vs['val_excess_norm_ode']:+.5f} norm_sde={vs['val_excess_norm_sde']:+.5f} "
                        f"mev_ode={vs['val_excess_ode_mev']:+.4f} ({el:.1f}s)",
                        flush=True,
                    )
                    score = _select_score(vs)
                    if np.isfinite(score) and score < best_norm_ex:
                        best_norm_ex = score
                        saved_best_stage_a = True
                        saved_any_this_run = True
                        save_flow4spin_checkpoint(
                            out_p,
                            base,
                            model_id=args.model_id,
                            train_meta={
                                "stage": "A",
                                "ep": ep,
                                "best_val_excess_norm": best_norm_ex,
                                "dataset_sha256": dataset_sha256,
                                "seed": args.seed,
                                "history": history,
                            },
                            producer=Path(__file__).resolve(),
                        )
                if is_ddp:
                    dist.barrier()

    if args.epochs_energy > 0:
        reload_flag = torch.tensor([1 if saved_best_stage_a else 0], dtype=torch.int32, device=device)
        if is_ddp:
            dist.broadcast(reload_flag, src=0)
            dist.barrier()
        if int(reload_flag.item()) == 1:
            if rank == 0 and out_p.exists():
                best_ckpt = torch.load(out_p, map_location=device, weights_only=True)
                base.load_state_dict(best_ckpt["state_dict"], strict=True)
                print(f"  [Stage B] Reloaded best Stage-A checkpoint (best_norm_ex={best_norm_ex:+.5f})", flush=True)
            if is_ddp:
                for p_param in base.parameters():
                    dist.broadcast(p_param.data, src=0)
                for p_buf in base.buffers():
                    dist.broadcast(p_buf.data, src=0)
                dist.barrier()

        opt_e = torch.optim.AdamW(base.parameters(), lr=args.lr_energy, weight_decay=1e-4)
        sched_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=args.epochs_energy, eta_min=args.lr_energy * 0.1)
        for ep in range(1, args.epochs_energy + 1):
            base.train()
            elosses = []
            for idx in rng.permutation(len(my_train)):
                item = my_train[int(idx)]
                if args.so3_augment:
                    item = rotate_item_so3(item, random_so3_matrix(rng))
                g: TorchSpinGraph = item["graph"]
                ek = min(args.energy_k, 3) if g.n_sites >= 400 else args.energy_k
                s0_np = rng.normal(size=(ek, g.n_sites, 3)).astype(np.float32)
                s0_np /= np.linalg.norm(s0_np, axis=-1, keepdims=True) + 1e-12
                s1 = integrate_spin_flow(
                    base,
                    g,
                    torch.from_numpy(s0_np).to(device),
                    num_steps=args.energy_steps,
                    sampler_mode=args.rollout_sampler,
                    sde_noise_scale=args.sde_noise,
                    guidance_scale=args.guidance_scale,
                )
                e_loss = (torch_energy_per_site(g, s1) - item["best_energy_mev"]).mean() / max(g.energy_scale, 1e-30)
                s_t, t_t, u_t = _sample_rfm_batch(item, max(2, ek), rng, device, traj_prob=args.traj_prob)
                rfm_loss = torch.mean((base(s_t, t_t, g) - u_t) ** 2)
                loss = e_loss + float(args.cfm_weight) * rfm_loss
                opt_e.zero_grad(set_to_none=True)
                loss.backward()
                _sync_ddp_grads(base, world_size)
                grad_norm = torch.nn.utils.clip_grad_norm_(base.parameters(), 1.5)
                if _all_ranks_finite(bool(torch.isfinite(grad_norm)), device, is_ddp):
                    opt_e.step()
                elosses.append(float(e_loss.item()))
            sched_e.step()
            if ep == 1 or ep % max(1, min(5, args.epochs_energy)) == 0 or ep == args.epochs_energy:
                if rank == 0:
                    vs = eval_val(
                        base,
                        val_items,
                        device,
                        sde_noise_scale=args.sde_noise,
                        guidance_scale=args.guidance_scale,
                        traj_prob=args.traj_prob,
                    )
                    el = time.perf_counter() - t0
                    history.append({"stage": "B", "ep": ep, "train_e": float(np.mean(elosses)), **vs, "elapsed_s": el})
                    print(
                        f"  [B {ep:3d}/{args.epochs_energy}] tr_e={np.mean(elosses):+.4f} val_mse={vs['val_rfm_mse']:.4f} "
                        f"norm_ode={vs['val_excess_norm_ode']:+.5f} norm_sde={vs['val_excess_norm_sde']:+.5f} "
                        f"mev_ode={vs['val_excess_ode_mev']:+.4f} ({el:.1f}s)",
                        flush=True,
                    )
                    score = _select_score(vs)
                    if np.isfinite(score) and score < best_norm_ex:
                        best_norm_ex = score
                        saved_any_this_run = True
                        save_flow4spin_checkpoint(
                            out_p,
                            base,
                            model_id=args.model_id,
                            train_meta={
                                "stage": "B",
                                "ep": ep,
                                "best_val_excess_norm": best_norm_ex,
                                "dataset_sha256": dataset_sha256,
                                "seed": args.seed,
                                "history": history,
                            },
                            producer=Path(__file__).resolve(),
                        )
                if is_ddp:
                    dist.barrier()

    if rank == 0:
        if not saved_any_this_run:
            save_flow4spin_checkpoint(
                out_p,
                base,
                model_id=args.model_id,
                train_meta={
                    "best_val_excess_norm": best_norm_ex,
                    "dataset_sha256": dataset_sha256,
                    "seed": args.seed,
                    "history": history,
                },
                producer=Path(__file__).resolve(),
            )
        gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        log_payload = {
            "release": RELEASE_TAG,
            "model_id": args.model_id,
            "params": n_params,
            "dataset_name": dataset_path.name,
            "dataset_sha256": dataset_sha256,
            "init_from": args.init_from,
            "n_train": len(train_indices),
            "n_val": len(val_indices),
            "family_counts": fam_counts,
            "hidden_s": args.hidden_s,
            "hidden_v": args.hidden_v,
            "num_layers": args.num_layers,
            "topk_edges": args.topk_edges,
            "use_weighted_topk": bool(args.use_weighted_topk),
            "epochs_rfm": args.epochs_rfm,
            "epochs_energy": args.epochs_energy,
            "batch_k": args.batch_k,
            "energy_k": args.energy_k,
            "energy_steps": args.energy_steps,
            "rollout_sampler": args.rollout_sampler,
            "sde_noise": args.sde_noise,
            "guidance_scale": args.guidance_scale,
            "cfm_weight": args.cfm_weight,
            "lr": args.lr,
            "lr_energy": args.lr_energy,
            "traj_prob": args.traj_prob,
            "so3_augment": bool(args.so3_augment),
            "seed": args.seed,
            "split_seed": args.split_seed,
            "rms_field_normalization": True,
            "so3_covariant_anisotropy": True,
            "smooth_velocity_cap": True,
            "best_val_excess_norm": best_norm_ex,
            "elapsed_s": time.perf_counter() - t0,
            "world_size": world_size,
            "device": str(device),
            "hardware": gpu_name,
            "torch_version": torch.__version__,
            "history": history,
        }
        _save_train_log(out_p, log_payload)
        print(
            f"[{args.model_id}] TRAINING DONE in {time.perf_counter() - t0:.1f}s | best_val_norm={best_norm_ex:+.5f}",
            flush=True,
        )
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
