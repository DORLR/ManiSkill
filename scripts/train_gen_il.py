"""Offline Generative Imitation Learning Baselines: Diffusion Policy (`dm`) & Flow Matching (`fm`).

Trained on the EXACT same strictly causal successful `train` trajectories from `data/merged_train_states.npz`
as `il_bc_gru` (`scripts/train_il_bc.py`, 0 online real steps, zero `dev`/`test` leakage, zero `H*` shortcut
leakage via hover-anchored lateral/rotational `eps` + `CameraErrorBank` axial `eps[0]`).

Saves EMA-smoothed deployment checkpoints `ckpt_r{0..rounds-1}.pt` (`weights_only=True` safe, ZERO critic weights).
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path

for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thr_var] = "1"

import numpy as np
import torch
import torch.nn as nn

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)
sys.path.insert(0, str(CODE_ROOT))

from blindins.cam_goal import CameraErrorBank  # noqa: E402
from blindins.core import ACT_SCALE, HIST  # noqa: E402
from blindins.gen_policy import BlindChunkGenPolicy  # noqa: E402
from blindins.gru_policy import GRU_IN_DIM, compute_blind_coverage_seq  # noqa: E402
from scripts.train_il_bc import (  # noqa: E402
    UNIFORM_EPS_SCALE_MM,
    _append_jsonl,
    _atomic_torch_save,
    _atomic_write_json,
    _extract_offline_successful_trajs,
)


def _resolve(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (ROOT / p)


@torch.no_grad()
def _update_ema(ema_model: nn.Module, model: nn.Module, step: int, max_decay: float = 0.995) -> None:
    """Warmed-up exponential moving average (`diffusers.EMAModel` ramp `(1+s)/(10+s)`); exact buffer copy."""
    decay = min(float(max_decay), float(1 + step) / float(10 + step))
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


def _build_vectorized_offline_bank(
    trajs: list[dict],
    chunk_horizon: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-stack ALL causal `(N, HIST, 23)` hover-anchored windows, `(N, H_c, 6)` chunks, and `(N,)` port IDs on `device`.

    Pre-anchors lateral/rotational coordinates `x[:, 1:6]` by `-x_traj[0, 1:6]` once so per-step sampling
    needs ONLY vectorized axial `eps[0]` from `CameraErrorBank` + vectorized hover jitter (`0.04 mm` / `0.005 mm`),
    matching `_sample_bc_anchored_eps` algebraically with zero Python inner loop.
    """
    n_total = sum(int(tr["T"]) for tr in trajs)
    all_x23 = np.empty((n_total, HIST, GRU_IN_DIM), dtype=np.float32)
    all_u = np.empty((n_total, int(chunk_horizon), 6), dtype=np.float32)
    all_port = np.empty((n_total,), dtype=np.int64)

    pad_l = HIST - 1
    H_c = int(chunk_horizon)
    cursor = 0

    for tr in trajs:
        x = tr["x"]                # (T, 6)
        cp = tr["cmd_prev"]        # (T, 6)
        cp2 = tr["cmd_prev2"]      # (T, 6)
        u_tgt = tr["u_tgt"]        # (T, 6)
        T = int(tr["T"])
        pid = int(tr["port_id"])

        # Pre-anchor lateral/rotational dimensions `1:6` to `-x[0, 1:6]` (axial `0` receives `cam_bank` `eps[0]` per step)
        x_anc = x.copy()
        x_anc[:, 1:6] = x[:, 1:6] - x[0:1, 1:6]

        ug = (cp - x).astype(np.float32)
        da = (cp - cp2).astype(np.float32)
        # cov depends strictly on `xg[t] - xg[0] = x[t] - x[0]` (algebraically invariant to constant `eps`)
        f18_zero_eps = np.concatenate([x, ug, da], axis=-1)
        cov = compute_blind_coverage_seq(torch.from_numpy(f18_zero_eps[:, None, :])).squeeze(1).numpy().astype(np.float32)

        f23 = np.concatenate([x_anc, ug, da, cov], axis=-1)  # (T, 23)
        f23_pad = np.concatenate([np.repeat(f23[:1], pad_l, axis=0), f23], axis=0)

        # Pad u_tgt with 0.0 past T-1 (hold seated after strict insertion at T-1)
        u_pad = np.zeros((T + H_c, 6), dtype=np.float32)
        u_pad[:T] = u_tgt

        idx_win = np.arange(T)[:, None] + np.arange(HIST)[None, :]
        idx_u = np.arange(T)[:, None] + np.arange(H_c)[None, :]
        all_x23[cursor : cursor + T] = f23_pad[idx_win]
        all_u[cursor : cursor + T] = u_pad[idx_u]
        all_port[cursor : cursor + T] = pid
        cursor += T

    return (
        torch.from_numpy(all_x23).to(device),
        torch.from_numpy(all_u).to(device),
        torch.from_numpy(all_port).to(device),
    )


def _sample_augmented_x23(
    x23_base: torch.Tensor,
    port_b: torch.Tensor,
    cam_bank: CameraErrorBank,
) -> torch.Tensor:
    """Apply fresh per-sample axial `eps[0]` + live hover jitter (`0.04 mm` lat, `0.005 mm` rot) across all `HIST` frames."""
    B = x23_base.shape[0]
    dev = x23_base.device
    eps_add = torch.zeros((B, 1, 6), dtype=x23_base.dtype, device=dev)
    eps_add[:, 0, 0] = cam_bank.sample_torch(port_b)[:, 0]
    eps_add[:, 0, 1:3] = torch.randn((B, 2), dtype=x23_base.dtype, device=dev) * 0.04
    eps_add[:, 0, 3:6] = torch.randn((B, 3), dtype=x23_base.dtype, device=dev) * 0.005
    out = x23_base.clone()
    out[:, :, :6] = out[:, :, :6] + eps_add
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline Diffusion (`dm`) & Flow Matching (`fm`) Imitation Baselines")
    ap.add_argument("--method", choices=("dm", "fm"), required=True)
    ap.add_argument("--states", default="data/merged_train_states.npz")
    ap.add_argument("--cam-bank", default="data/cam_eps_bank.npz")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=18)
    ap.add_argument("--steps-per-round", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--chunk-horizon", type=int, default=8)
    ap.add_argument("--n-action-steps", type=int, default=2)
    ap.add_argument("--cond-dim", type=int, default=256)
    ap.add_argument("--noise-steps", type=int, default=100)
    ap.add_argument("--inference-steps", type=int, default=16)
    ap.add_argument("--emp-cam-prob", type=float, default=0.50)
    args = ap.parse_args()

    if args.rounds < 1 or args.steps_per_round < 1 or args.batch_size < 2:
        raise ValueError("rounds >= 1, steps_per_round >= 1, batch_size >= 2 required")
    if not (math.isfinite(float(args.lr)) and float(args.lr) > 0.0):
        raise ValueError(f"Invalid lr={args.lr}")
    if not (math.isfinite(float(args.weight_decay)) and float(args.weight_decay) >= 0.0):
        raise ValueError(f"weight_decay must be finite >= 0, got {args.weight_decay}")
    if not (0.0 <= float(args.ema_decay) < 1.0):
        raise ValueError(f"ema_decay must lie in [0, 1), got {args.ema_decay}")
    if not (0.0 <= float(args.emp_cam_prob) <= 1.0):
        raise ValueError(f"emp_cam_prob must lie in [0, 1], got {args.emp_cam_prob}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    np.random.seed(int(args.seed) & 0xFFFFFFFF)

    out_dir = _resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_path = _resolve(args.split)
    states_path = _resolve(args.states)
    cam_bank_path = _resolve(args.cam_bank)

    cam_bank = CameraErrorBank(
        cam_bank_path,
        device=device,
        empirical_prob=float(args.emp_cam_prob),
        uniform_scale_mm=UNIFORM_EPS_SCALE_MM,
        verify_split=True,
        split_path=split_path,
    )

    down_dims = (64, 128, 256)
    policy = BlindChunkGenPolicy(
        method=args.method,
        chunk_horizon=int(args.chunk_horizon),
        n_action_steps=int(args.n_action_steps),
        cond_dim=int(args.cond_dim),
        down_dims=down_dims,
        noise_steps=int(args.noise_steps),
        inference_steps=int(args.inference_steps),
        act_scale=ACT_SCALE,
    ).to(device)

    act_scale_np = policy.act_scale.detach().cpu().numpy().astype(np.float32)
    raw_trajs = _extract_offline_successful_trajs(states_path, split_path, act_scale_np)
    all_x23, all_u, all_port = _build_vectorized_offline_bank(raw_trajs, int(args.chunk_horizon), device)
    n_frames = int(all_x23.shape[0])
    print(
        f"[gen_il:{args.method}] Extracted {len(raw_trajs)} strictly causal train trajs ({n_frames} transitions) "
        f"| params={sum(p.numel() for p in policy.parameters()):,}",
        flush=True,
    )

    # Fit normalization stats strictly on hover-anchored offline blind frames (zero leakage)
    with torch.no_grad():
        stat_chunks = []
        for _ in range(4):
            aug = _sample_augmented_x23(all_x23[:, -1:, :], all_port, cam_bank).squeeze(1)
            stat_chunks.append(aug)
        policy.set_stats(torch.cat(stat_chunks, dim=0))

    ema_policy = copy.deepcopy(policy).eval()
    for p in ema_policy.parameters():
        p.requires_grad_(False)

    cfg_meta = vars(args).copy()
    cfg_meta["down_dims"] = list(down_dims)
    cfg_meta["n_train_trajs"] = len(raw_trajs)
    cfg_meta["n_train_transitions"] = n_frames
    cfg_meta["n_params"] = int(sum(p.numel() for p in policy.parameters()))
    _atomic_write_json(cfg_meta, out_dir / "config.json")

    opt = torch.optim.AdamW(policy.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    total_steps = int(args.rounds) * int(args.steps_per_round)
    warmup = min(200, max(1, total_steps // 20))

    def _lr_mult(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / float(warmup)
        prog = float(step_i - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.unlink(missing_ok=True)

    B = int(args.batch_size)
    H_c = int(args.chunk_horizon)
    t_all = time.time()
    global_step = 0
    for r_idx in range(int(args.rounds)):
        t_rd = time.time()
        policy.train()
        losses = []
        for _ in range(int(args.steps_per_round)):
            picks = torch.randint(0, n_frames, (B,), device=device)
            x23_t = _sample_augmented_x23(all_x23[picks], all_port[picks], cam_bank)
            u_t = all_u[picks]

            loss = policy.compute_loss(x23_t, u_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
            _update_ema(ema_policy, policy, global_step, max_decay=float(args.ema_decay))
            global_step += 1
            losses.append(float(loss.detach().item()))

        mean_loss = round(float(np.mean(losses)), 5)
        lr_now = float(opt.param_groups[0]["lr"])
        _atomic_torch_save(
            {
                "policy": {k: v.detach().cpu().clone() for k, v in ema_policy.state_dict().items()},
                "policy_type": args.method,
                "mode": f"il_{args.method}_offline",
                "seed": int(args.seed),
                "round": int(r_idx),
                "chunk_horizon": H_c,
                "n_action_steps": int(args.n_action_steps),
                "cond_dim": int(args.cond_dim),
                "down_dims": list(down_dims),
                "noise_steps": int(args.noise_steps),
                "inference_steps": int(args.inference_steps),
                "loss": mean_loss,
            },
            out_dir / f"ckpt_r{r_idx}.pt",
        )
        _append_jsonl(
            {
                "stage": "round",
                "round": int(r_idx),
                "mode": f"il_{args.method}_offline",
                "seed": int(args.seed),
                "global_step": global_step,
                "lr": round(lr_now, 6),
                "loss": mean_loss,
                "elapsed_round_s": round(time.time() - t_rd, 2),
                "elapsed_total_s": round(time.time() - t_all, 2),
            },
            metrics_path,
        )
        print(
            f"[R{r_idx:02d}/{args.rounds - 1:02d}] mode=il_{args.method}_offline s={args.seed} "
            f"loss={mean_loss:.5f} lr={lr_now:.5f} ({time.time() - t_rd:.1f}s)",
            flush=True,
        )

    _atomic_write_json(
        {"mode": f"il_{args.method}_offline", "seed": int(args.seed), "elapsed_s": round(time.time() - t_all, 1)},
        out_dir / "run_summary.json",
    )
    print(f"DONE il_{args.method}_offline seed={args.seed} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
