"""ONE converter, ONE seeded output file: DreamIn's offline pool -> episodes as DreamIn's POLICY would have seen them.

Input  data_v2/v2_train_states.npz (1280 trajectories x 120 rows; x in the true-pose frame, xc = executed command).
Output (npz, float32 unless noted), N = number of trajectories, T = 120:
  o23    (N, T+1, 23)   o23_0..o23_T built with the same `_make_o23` logic as the online env (O23Tracker)
  stack8 (N, T+1, 184)  [o23_{t-7}..o23_t], frames before t=0 repeat o23_0 (same as the env)
  act    (N, T, 6)      a_t = clip((c_t - c_{t-1}) / ACT_SCALE, -1, 1), c_{-1} = x_0
  rew    (N, T)         r_t = step_reward(...) with DreamIn's initial anchor (wm_r0.pt), the env's exact reward
  eps    (N, 6)         policy-frame offset per trajectory. start_frame (default, option C): eps[1:6] = -x_0[1:6]
                        (start at lateral/rotation 0 as online), eps[0] ~ DiskErrorSampler U(-1.5, 1.5) mm;
                        independent (superseded): all of eps from DiskErrorSampler (quadrant cycling)
  eps_in_range (N,) bool  eps inside DiskErrorSampler's support
  strict_end (N,) bool  strict_pose(x_T) (the success criterion on the final state)
  traj_id, grasp (N,)   source ids
Per trajectory: is_first at t=0, the last step is a time-limit truncation (not terminal); x_T = x_{T-1} + dx_{T-1}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from baselines.blind_env_core import DEFAULT_ANCHOR, O23_DIM, STACK, O23Tracker, load_fixed_anchor, step_reward  # noqa: E402
from blindins.core import ACT_SCALE, RewardCfg, strict_pose  # noqa: E402
from blindins.v2_sim import DiskErrorSampler  # noqa: E402
from scripts.train_cam_dyna import load_grasp_metadata  # noqa: E402


def convert_traj(x_traj: np.ndarray, xc_traj: np.ndarray, eps: np.ndarray, L_mm: float, A, B, rc):
    """x_traj (T+1, 6) float32, xc_traj (T, 6) float32 -> o23 (T+1, 23), stack8 (T+1, 184), raw actions (T, 6), rewards (T,)."""
    T = int(xc_traj.shape[0])
    x64 = x_traj.astype(np.float64)
    c64 = xc_traj.astype(np.float64)
    act_scale = ACT_SCALE.astype(np.float64)
    o23 = np.zeros((T + 1, O23_DIM), np.float32)
    stack = np.zeros((T + 1, O23_DIM * STACK), np.float32)
    # same history convention as the env (hist_x / hist_xc start with x_0 repeated)
    trk = O23Tracker(x64[0] + eps)
    frames: deque = deque(maxlen=STACK)
    for t in range(T + 1):
        x_t = x64[t]
        c_prev = x64[0] if t == 0 else c64[t - 1]  # c_{t-1}
        c_prev2 = x64[0] if t <= 1 else c64[t - 2]  # c_{t-2}
        o = trk.make(x_t + eps, c_prev - x_t, c_prev - c_prev2)
        if t == 0:
            frames.extend([o] * STACK)
        else:
            frames.append(o)
        o23[t] = o
        stack[t] = np.concatenate(list(frames))
    c_m1 = np.vstack([x64[0:1], c64[:-1]])  # c_{-1} = x_0
    a_raw = (c64 - c_m1) / act_scale
    rew = np.array([step_reward(x_traj, xc_traj, t, L_mm, A, B, rc) for t in range(T)], np.float32)
    return o23, stack, a_raw, rew


def normalize_pool(src: str, out: str, consts_path: str | None) -> None:
    """HANDOFF 31 P1: copy of a converted (raw) pool with o23 and stack8 standardised by baselines/obs_norm.py
    (identical function to the env and the evaluator); everything else byte-identical; meta records the sha256."""
    from baselines.obs_norm import load, normalize_o23, normalize_stack8

    outp = Path(out)
    if outp.exists():
        raise FileExistsError(f"{outp} exists; never overwrite")
    consts = load(consts_path)
    with np.load(src, allow_pickle=False) as z:
        arrs = {k: z[k] for k in z.files}
    meta = json.loads(str(arrs["meta"]))
    if meta.get("obs_norm_sha256"):
        raise ValueError("source pool is already normalised")
    raw_o23, raw_st = arrs["o23"], arrs["stack8"]
    arrs["o23"] = normalize_o23(raw_o23, consts)
    arrs["stack8"] = normalize_stack8(raw_st, consts)
    # the stack8 frames are the o23 frames (newest = o23_t): must stay consistent after normalisation
    assert np.array_equal(arrs["stack8"][..., -O23_DIM:], arrs["o23"])
    meta.update(obs_norm_sha256=consts[2], obs_norm_source=os.path.basename(src),
                obs_norm_source_sha256=hashlib.sha256(Path(src).read_bytes()).hexdigest())
    arrs["meta"] = json.dumps(meta)
    np.savez(outp, **arrs)
    Path(str(outp) + ".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--normalize_from", default=None,
                    help="HANDOFF 31 P1: write a standardised copy of this converted pool to --out and exit")
    ap.add_argument("--obs_norm", default=None, help="constants file (default baselines/obs_norm_o23.json)")
    ap.add_argument("--states", default="data_v2/v2_train_states.npz")
    ap.add_argument("--anchor", default=DEFAULT_ANCHOR)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eps_mode", choices=["independent", "start_frame"], default="start_frame",
                    help="independent: eps drawn independently of the start pose (first conversion). start_frame: "
                         "lateral/rotation eps = -x0 so every start is at lateral/rotation 0 in the policy frame, as "
                         "in every online/eval episode and in the collector's own g frame; axial eps from the sampler.")
    args = ap.parse_args()
    if args.normalize_from:
        normalize_pool(args.normalize_from, args.out, args.obs_norm)
        return
    out = Path(args.out)
    if out.suffix != ".npz":
        raise ValueError("--out must end with .npz")
    if out.exists():
        raise FileExistsError(f"{out} exists; never overwrite")

    _m, train_list = load_grasp_metadata(ROOT / "data/split.json", ROOT / "data/wm_v1_src")
    train_gids = {r["gid"] for r in train_list}
    port_id_by_gid = {r["gid"]: r["port_id"] for r in train_list}
    z = np.load(ROOT / args.states, allow_pickle=False)
    if str(z["protocol"].item()) != "dreamin_v2_cadfree" or abs(float(z["rot_lever_mm"].item()) - 17.0) > 1e-4:
        raise ValueError("not a DreamIn v2 pool")
    x_all, xc_all, dx_all = z["x"], z["xc"], z["dx"]
    traj_all, t_all, grasp_all, pin_all = z["traj"], z["t"], z["grasp"], z["pin_mm"]
    if not set(np.unique(grasp_all).tolist()) <= train_gids:
        raise ValueError("pool contains non-train grasps")

    A, B = load_fixed_anchor(args.anchor)
    rc = RewardCfg()
    sampler = DiskErrorSampler()
    rng = np.random.default_rng(args.seed)

    traj_ids = np.unique(traj_all)
    N, T = len(traj_ids), 120
    o23 = np.zeros((N, T + 1, O23_DIM), np.float32)
    stack = np.zeros((N, T + 1, O23_DIM * STACK), np.float32)
    act = np.zeros((N, T, 6), np.float32)
    rew = np.zeros((N, T), np.float32)
    eps_arr = np.zeros((N, 6), np.float32)
    strict_end = np.zeros(N, bool)
    eps_in_range = np.zeros(N, bool)  # eps inside the online sampler's support (lateral disk, rotation ball)
    grasp_out = np.zeros(N, np.int16)
    n_clip_any = 0
    n_clip_dim = np.zeros(6, np.int64)
    pre_clip_absmax = np.zeros(6)

    for i, tid in enumerate(traj_ids):
        rows = np.nonzero(traj_all == tid)[0]
        rows = rows[np.argsort(t_all[rows])]
        if len(rows) != T or not np.array_equal(t_all[rows], np.arange(T)):
            raise ValueError(f"traj {tid}: bad t sequence")
        g = int(grasp_all[rows[0]])
        if not np.all(grasp_all[rows] == g) or not np.all(pin_all[rows] == pin_all[rows[0]]):
            raise ValueError(f"traj {tid}: mixed grasp/pin")
        L_mm = float(pin_all[rows[0]])
        # x trajectory (T+1) in float32 exactly like the online env's x_traj buffer
        x_traj = np.zeros((T + 1, 6), np.float32)
        x_traj[:T] = x_all[rows]
        x_traj[T] = x_all[rows[-1]] + dx_all[rows[-1]]
        if not np.allclose(x_traj[1:T], x_all[rows[:-1]] + dx_all[rows[:-1]], atol=1e-4):
            raise ValueError(f"traj {tid}: dx inconsistent with x")
        xc_traj = xc_all[rows].astype(np.float32)
        eps = sampler.sample_np(port_id_by_gid[g], rng, quad_id=i % 4)
        if args.eps_mode == "start_frame":
            eps = np.asarray(eps, np.float64).copy()
            eps[1:6] = -x_traj[0, 1:6].astype(np.float64)
        eps_arr[i] = eps
        eps_in_range[i] = bool(np.linalg.norm(eps[1:3]) <= sampler.lat_radius_mm + 1e-6
                               and np.linalg.norm(eps[3:6]) <= sampler.rot_mm + 1e-6
                               and abs(eps[0]) <= sampler.ax_mm + 1e-6)
        grasp_out[i] = g

        o23[i], stack[i], a_raw, rew[i] = convert_traj(x_traj, xc_traj, eps, L_mm, A, B, rc)
        pre_clip_absmax = np.maximum(pre_clip_absmax, np.abs(a_raw).max(0))
        clipped = np.abs(a_raw) > 1.0
        n_clip_any += int(clipped.any(1).sum())
        n_clip_dim += clipped.sum(0)
        act[i] = np.clip(a_raw, -1.0, 1.0).astype(np.float32)
        strict_end[i] = bool(strict_pose(torch.tensor(x_traj[T]), torch.tensor(L_mm)).item())

    meta = {
        "source": args.states,
        "source_sha256": hashlib.sha256((ROOT / args.states).read_bytes()).hexdigest(),
        "anchor": args.anchor,
        "seed": args.seed,
        "eps_mode": args.eps_mode,
        "eps_in_range": int(eps_in_range.sum()),
        "eps_in_range_and_strict_end": int((eps_in_range & strict_end).sum()),
        "n_traj": N,
        "steps_per_traj": T,
        "total_steps": N * T,
        "strict_end_trajs": int(strict_end.sum()),
        "action_steps_clipped_any_dim": n_clip_any,
        "action_steps_clipped_frac": round(n_clip_any / (N * T), 5),
        "action_clipped_per_dim": n_clip_dim.tolist(),
        "action_pre_clip_absmax": np.round(pre_clip_absmax, 4).tolist(),
        "reward_mean": float(rew.mean()),
        "reward_min": float(rew.min()),
        "reward_max": float(rew.max()),
        "return_mean_undiscounted": float(rew.sum(1).mean()),
    }
    np.savez(out, o23=o23, stack8=stack, act=act, rew=rew, eps=eps_arr, strict_end=strict_end, eps_in_range=eps_in_range,
             traj_id=traj_ids.astype(np.int32), grasp=grasp_out, meta=json.dumps(meta))
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
