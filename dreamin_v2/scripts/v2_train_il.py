"""DreamIn v2 Offline Imitation Learning Baselines: BC (`bc`) and Diffusion Policy (`dm`) ONLY.

Strict scientific & zero-leakage guarantees:
  1. Only two user-mandated IL baselines:
     - `bc`: `BlindGRUPolicy(hidden_dim=192)` — identical policy architecture to `cat_ar_gru`, `cont_mse_gru`,
       and `modelfree_gru` — trained with full-episode BPTT MSE on normalized actions `u_tgt in [-1, 1]`.
     - `dm`: `BlindChunkGenPolicy(method="dm")` — 1D FiLM-conditioned UNet DDPM (`noise_steps=100`,
       `squaredcos_cap_v2` beta schedule, `chunk_horizon=8`, `n_action_steps=2`, 16-step DDIM sampling;
       Chi et al., RSS 2023) trained on the exact same blind transitions.
  2. Hard `V1 DATA GUARD` & `SPLIT LEAKAGE GUARD`: refuses any dataset without `protocol == "dreamin_v2_cadfree"`,
     `zero_v1_rows == True`, `rot_lever_mm == 17.0`, `act_scale == ACT_SCALE`, or with any non-`train` `gid`.
  3. Saves EMA deployment checkpoints `ckpt_r0.pt .. ckpt_r{rounds-1}.pt` (`weights_only=True` safe,
     `protocol="dreamin_v2_cadfree"`) directly compatible with `scripts/v2_eval_cadfree.py` & `scripts/v2_select_dev.py`.
"""
from __future__ import annotations

import argparse
import copy
import json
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
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)
sys.path.insert(0, str(CODE_ROOT))

from blindins.analysis_common import load_locked_split  # noqa: E402
from blindins.core import ACT_SCALE, HIST, ROT_LEVER_MM  # noqa: E402
from blindins.gen_policy import BlindChunkGenPolicy  # noqa: E402
from blindins.gru_policy import BlindGRUPolicy, GRU_IN_DIM, compute_blind_coverage_seq  # noqa: E402


def _resolve(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (ROOT / p)


def _atomic_torch_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _append_jsonl(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj) + "\n")


@torch.no_grad()
def _update_ema(ema_model: nn.Module, model: nn.Module, step: int, max_decay: float = 0.995) -> None:
    decay = min(float(max_decay), float(1 + step) / float(10 + step))
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


def _load_v2_demos(demos_path: Path, split_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split_gids = load_locked_split(split_path)
    with np.load(demos_path, allow_pickle=False) as z:
        if "protocol" not in z or str(z["protocol"].item()) != "dreamin_v2_cadfree":
            raise ValueError(f"V1 DATA GUARD: {demos_path} missing protocol='dreamin_v2_cadfree'")
        if "zero_v1_rows" not in z or not bool(z["zero_v1_rows"].item()):
            raise ValueError(f"V1 DATA GUARD: {demos_path} missing zero_v1_rows=True")
        if "rot_lever_mm" not in z or not math.isclose(float(z["rot_lever_mm"].item()), float(ROT_LEVER_MM), abs_tol=1e-4):
            raise ValueError(f"ROT_LEVER GUARD: {demos_path} rot_lever_mm != {ROT_LEVER_MM}")
        if "act_scale" not in z or not np.allclose(z["act_scale"], ACT_SCALE, atol=1e-6):
            raise ValueError(f"ACT_SCALE GUARD: {demos_path} act_scale != v2 ACT_SCALE")
        f18 = np.asarray(z["f18"], dtype=np.float32)
        u_tgt = np.asarray(z["u_tgt"], dtype=np.float32)
        gids = np.asarray(z["gid"], dtype=np.int64)
    if f18.ndim != 3 or f18.shape[2] != 18 or u_tgt.shape != (f18.shape[0], f18.shape[1], 6):
        raise ValueError(f"Bad demo tensor shapes: f18={f18.shape}, u_tgt={u_tgt.shape}")
    if not (bool(np.all(np.isfinite(f18))) and bool(np.all(np.isfinite(u_tgt)))):
        raise ValueError("Non-finite values in demo dataset")
    bad_gids = set(np.unique(gids).tolist()) - split_gids["train"]
    if bad_gids:
        raise ValueError(f"SPLIT LEAKAGE GUARD: non-train gids in {demos_path}: {sorted(bad_gids)[:5]}")
    return f18, u_tgt, gids


def _build_f23_episodes(f18_np: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert `(N, T, 18)` blind frames into `(N, T, 23)` by appending exact causal 5D coverage."""
    f18_t = torch.from_numpy(f18_np).to(device=device, dtype=torch.float32)
    cov_tn5 = compute_blind_coverage_seq(f18_t.transpose(0, 1))  # (T, N, 5)
    return torch.cat([f18_t, cov_tn5.transpose(0, 1)], dim=-1).contiguous()


def _build_dm_windows(f23: torch.Tensor, u_tgt: torch.Tensor, chunk_horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact left-padded `(N*T, HIST, 23)` windows and `(N*T, H_c, 6)` chunks matching `BlindChunkGenPolicy.act`."""
    N, T, D = f23.shape
    H_c = int(chunk_horizon)
    pad_l = HIST - 1
    f23_pad = torch.cat([f23[:, :1, :].expand(N, pad_l, D), f23], dim=1)  # (N, T+HIST-1, 23)
    # unfold(dim=1, size=HIST, step=1) -> (N, T, D, HIST) -> permute to (N, T, HIST, D)
    win = f23_pad.unfold(1, HIST, 1).permute(0, 1, 3, 2).reshape(N * T, HIST, D).contiguous()
    # Pad target chunks past T-1 with final hold action (0.0)
    u_pad = torch.cat([u_tgt, torch.zeros((N, H_c - 1, 6), dtype=u_tgt.dtype, device=u_tgt.device)], dim=1)
    chunks = u_pad.unfold(1, H_c, 1).permute(0, 1, 3, 2).reshape(N * T, H_c, 6).contiguous()
    return win, chunks


def main() -> None:
    ap = argparse.ArgumentParser(description="DreamIn v2 Offline IL: BC (`bc`) and Diffusion Policy (`dm`) ONLY")
    ap.add_argument("--method", choices=("bc", "dm"), required=True)
    ap.add_argument("--demos", default="data_v2/v2_il_demos.npz")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=18)
    ap.add_argument("--steps-per-round", type=int, default=0, help="0 = auto (200 for bc, 600 for dm)")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto (64 eps for bc, 256 windows for dm)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--gru-hidden", type=int, default=192)
    ap.add_argument("--chunk-horizon", type=int, default=8)
    ap.add_argument("--n-action-steps", type=int, default=2)
    ap.add_argument("--cond-dim", type=int, default=256)
    ap.add_argument("--noise-steps", type=int, default=100)
    ap.add_argument("--inference-steps", type=int, default=16)
    args = ap.parse_args()

    steps_per_round = int(args.steps_per_round) or (200 if args.method == "bc" else 600)
    batch_size = int(args.batch_size) or (64 if args.method == "bc" else 256)
    if args.rounds < 1 or steps_per_round < 1 or batch_size < 2:
        raise ValueError("rounds >= 1, steps_per_round >= 1, batch_size >= 2 required")
    if not (math.isfinite(float(args.lr)) and float(args.lr) > 0.0):
        raise ValueError(f"Invalid lr={args.lr}")
    if not (0.0 <= float(args.ema_decay) < 1.0):
        raise ValueError(f"ema_decay must lie in [0, 1), got {args.ema_decay}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    np.random.seed(int(args.seed) & 0xFFFFFFFF)

    out_dir = _resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    f18_np, u_np, _gids = _load_v2_demos(_resolve(args.demos), _resolve(args.split))
    N_ep, T_ep, _ = f18_np.shape
    f23 = _build_f23_episodes(f18_np, device)
    u_tgt = torch.from_numpy(u_np).to(device=device, dtype=torch.float32)

    down_dims = (64, 128, 256)
    if args.method == "bc":
        policy: nn.Module = BlindGRUPolicy(hidden_dim=int(args.gru_hidden), act_scale=ACT_SCALE).to(device)
        policy.set_stats(f23.reshape(-1, GRU_IN_DIM))
        dm_win = dm_chunks = None
    else:
        policy = BlindChunkGenPolicy(
            method="dm",
            chunk_horizon=int(args.chunk_horizon),
            n_action_steps=int(args.n_action_steps),
            cond_dim=int(args.cond_dim),
            down_dims=down_dims,
            noise_steps=int(args.noise_steps),
            inference_steps=int(args.inference_steps),
            act_scale=ACT_SCALE,
        ).to(device)
        policy.set_stats(f23.reshape(-1, GRU_IN_DIM))
        dm_win, dm_chunks = _build_dm_windows(f23, u_tgt, int(args.chunk_horizon))

    ema_policy = copy.deepcopy(policy).eval()
    for p in ema_policy.parameters():
        p.requires_grad_(False)

    n_params = int(sum(p.numel() for p in policy.parameters()))
    print(
        f"[v2_il:{args.method}] seed={args.seed} demos={N_ep} eps ({N_ep * T_ep:,} transitions) "
        f"params={n_params:,} device={device}",
        flush=True,
    )

    cfg_meta = vars(args).copy()
    cfg_meta["protocol"] = "dreamin_v2_cadfree"
    cfg_meta["steps_per_round_eff"] = steps_per_round
    cfg_meta["batch_size_eff"] = batch_size
    cfg_meta["n_demo_episodes"] = int(N_ep)
    cfg_meta["n_demo_transitions"] = int(N_ep * T_ep)
    cfg_meta["n_params"] = n_params
    if args.method == "dm":
        cfg_meta["down_dims"] = list(down_dims)
    _atomic_write_json(cfg_meta, out_dir / "config.json")

    opt = torch.optim.AdamW(policy.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    total_steps = int(args.rounds) * steps_per_round
    warmup = min(200, max(1, total_steps // 20))

    def _lr_mult(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / float(warmup)
        prog = float(step_i - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.unlink(missing_ok=True)

    t_all = time.time()
    global_step = 0
    for r_idx in range(int(args.rounds)):
        t_rd = time.time()
        policy.train()
        losses = []
        for _ in range(steps_per_round):
            if args.method == "bc":
                idx = torch.randint(0, N_ep, (batch_size,), device=device)
                # forward_seq expects time-major (T, B, 23)
                obs_tb = f23[idx].transpose(0, 1)
                tgt_tb = u_tgt[idx].transpose(0, 1)
                pred_u = torch.tanh(policy.forward_seq(obs_tb))
                loss = F.mse_loss(pred_u, tgt_tb)
            else:
                assert dm_win is not None and dm_chunks is not None
                idx = torch.randint(0, dm_win.shape[0], (batch_size,), device=device)
                loss = policy.compute_loss(dm_win[idx], dm_chunks[idx])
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
        ck_obj = {
            "protocol": "dreamin_v2_cadfree",
            "policy": {k: v.detach().cpu().clone() for k, v in ema_policy.state_dict().items()},
            "policy_type": "gru" if args.method == "bc" else "dm",
            "mode": f"il_{args.method}_v2",
            "seed": int(args.seed),
            "round": int(r_idx),
            "loss": mean_loss,
        }
        if args.method == "bc":
            ck_obj["gru_hidden"] = int(args.gru_hidden)
        else:
            ck_obj.update({
                "chunk_horizon": int(args.chunk_horizon),
                "n_action_steps": int(args.n_action_steps),
                "cond_dim": int(args.cond_dim),
                "down_dims": list(down_dims),
                "noise_steps": int(args.noise_steps),
                "inference_steps": int(args.inference_steps),
            })
        _atomic_torch_save(ck_obj, out_dir / f"ckpt_r{r_idx}.pt")
        _append_jsonl(
            {
                "stage": "round",
                "round": int(r_idx),
                "mode": f"il_{args.method}_v2",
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
            f"[R{r_idx:02d}/{args.rounds - 1:02d}] mode=il_{args.method}_v2 s={args.seed} "
            f"loss={mean_loss:.5f} lr={lr_now:.5f} ({time.time() - t_rd:.1f}s)",
            flush=True,
        )

    _atomic_write_json(
        {
            "protocol": "dreamin_v2_cadfree",
            "complete": True,
            "mode": f"il_{args.method}_v2",
            "seed": int(args.seed),
            "elapsed_s": round(time.time() - t_all, 1),
        },
        out_dir / "run_summary.json",
    )
    print(f"DONE il_{args.method}_v2 seed={args.seed} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
