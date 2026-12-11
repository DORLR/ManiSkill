"""Smoke: the shared env reproduces `_dv3_rollout_worker` (o23, rewards, x trajectory) on identical specs/actions."""
from __future__ import annotations

import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from baselines.blind_env_client import BlindEnvClient  # noqa: E402
from baselines.blind_env_core import load_fixed_anchor  # noqa: E402
from blindins.core import RewardCfg  # noqa: E402
from blindins.dreamerv3 import DreamerV3Cfg, DreamerV3DeployPolicy  # noqa: E402
from blindins.v2_sim import DiskErrorSampler, sample_fixed_grasp  # noqa: E402
from scripts.train_cam_dyna import load_grasp_metadata  # noqa: E402
from scripts.v2_train_dreamerv3 import _dv3_rollout_worker  # noqa: E402


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    _m, train_list = load_grasp_metadata(ROOT / "data/split.json", ROOT / "data/wm_v1_src")
    train_gids = frozenset(r["gid"] for r in train_list)
    A, B = load_fixed_anchor("runs_v2_cadfree/cont_mse_s0/wm_r0.pt")
    rc = RewardCfg()
    rew_cfg_dict = dict(w_p=rc.w_p, w_r=rc.w_r, bonus=rc.bonus, w_c=rc.w_c, gamma=rc.gamma, lam=rc.lam)
    cfg = DreamerV3Cfg(discount=float(rc.gamma), discount_lambda=float(rc.lam))
    pol_path = out_dir / "dummy_policy.pt"
    torch.save(DreamerV3DeployPolicy(cfg=asdict(cfg)).state_dict(), pol_path)
    rng = np.random.default_rng(123)
    sampler = DiskErrorSampler()
    client = BlindEnvClient(seed=0, obs_mode="o23", log_path=str(out_dir / "server.log"))
    n_bad = 0
    for gi in (0, 13, 31):
        rec = train_list[gi]
        gv2 = sample_fixed_grasp(rng)
        specs = []
        for k in range(2):
            specs.append({"seed": int(rng.integers(0, 1 << 30)), "eps": sampler.sample_np(rec["port_id"], rng, quad_id=k).tolist(),
                          "u_cap": float(rng.uniform(1.25, 2.0)), "stochastic": True})
        t0 = time.time()
        res = _dv3_rollout_worker((rec, gv2, specs, str(pol_path), asdict(cfg), A, B, 240, train_gids, rew_cfg_dict, True, True))
        t_ref = time.time() - t0
        assert "error" not in res, res.get("traceback")
        t0 = time.time()
        for k, sp in enumerate(specs):
            ref = res["replay_eps"][k]
            obs = [client.reset({"grasp_idx": gi, "grasp_v2": list(gv2), "eps": sp["eps"], "u_cap": sp["u_cap"]})]
            a_rng = np.random.default_rng(int(sp["seed"]) & 0xFFFFFFFF)
            rews, info = [], None
            for t in range(240):
                a = a_rng.uniform(-1.0, 1.0, size=6).astype(np.float64)
                o, r, done, info = client.step(a)
                obs.append(o)
                rews.append(r)
                assert done == (t == 239)
            obs = np.stack(obs)
            d_obs = float(np.abs(obs - ref["obs"]).max())
            d_rew = float(np.abs(np.asarray(rews, np.float32) - ref["rew"][1:]).max())
            ep_ref = res["episodes"][k]
            same_end = (info["strict"] == ep_ref["strict"]) and abs(info["depth_end"] - ep_ref["depth_end"]) < 1e-9
            print(f"grasp {rec['grasp']} ep{k}: max|obs diff|={d_obs:.3g} max|rew diff|={d_rew:.3g} "
                  f"end same={same_end} strict={info['strict']} sum_r={float(np.sum(rews)):.3f}", flush=True)
            n_bad += int(d_obs != 0.0 or d_rew != 0.0 or not same_end)
        print(f"  time: reference worker {t_ref:.1f}s, shared env {time.time() - t0:.1f}s (2 episodes + setup each)", flush=True)
    print("stats", client.stats())
    client.close()
    print("RESULT", "PASS" if n_bad == 0 else f"FAIL ({n_bad} episodes differ)")


if __name__ == "__main__":
    main()
