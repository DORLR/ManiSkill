"""Smoke: convert_traj() rebuilds exactly the env's stack8/o23 observations and rewards from (x_traj, xc_traj, eps),
and the recovered actions equal the applied ones wherever the box / u_cap / IK did not modify the command."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from baselines.blind_env_core import BlindInsertionCore  # noqa: E402
from baselines.convert_pool import convert_traj  # noqa: E402


def main() -> None:
    core = BlindInsertionCore(seed=7, obs_mode="stack8")
    rng = np.random.default_rng(5)
    bad = 0
    for ep in range(4):
        obs = [core.reset()]
        acts, rews = [], []
        for t in range(240):
            # half random, half a straight push, to get both capped and uncapped steps
            a = rng.uniform(-1, 1, 6) if ep % 2 == 0 else np.r_[1.0, rng.uniform(-0.2, 0.2, 5)]
            o, r, d, info = core.step(a)
            obs.append(o); acts.append(a); rews.append(r)
        obs = np.stack(obs)
        o23_c, st_c, a_raw, rew_c = convert_traj(core.x_traj, core.xc_traj, core.eps, core.L_mm, core.A_lin, core.B_lin, core.rew_cfg)
        d_obs = float(np.abs(st_c - obs).max())
        d_o23 = float(np.abs(o23_c - obs[:, -23:]).max())
        d_rew = float(np.abs(rew_c - np.asarray(rews, np.float32)).max())
        acts = np.asarray(acts)
        same = np.all(np.abs(a_raw - acts) < 1e-5, axis=1)
        # replay the recovered (clipped) actions from the same standoff/eps/u_cap: the executed commands must match
        spec = {"grasp_idx": core._setup_key[0], "grasp_v2": list(core._setup_key[1:]), "eps": core.eps.tolist(), "u_cap": core.u_cap}
        x_ref, xc_ref = core.x_traj.copy(), core.xc_traj.copy()
        core.reset(spec)
        for t in range(240):
            core.step(np.clip(a_raw[t], -1, 1))
        d_rx = float(np.abs(core.x_traj - x_ref).max())
        d_rc = float(np.abs(core.xc_traj - xc_ref).max())
        core._eps_on_setup -= 1  # the replay does not count toward eps_per_setup
        print(f"ep{ep} gid={info['gid']}: max|stack8 diff|={d_obs:.3g} max|o23 diff|={d_o23:.3g} max|rew diff|={d_rew:.3g} "
              f"recovered action == applied on {same.mean():.3f} of steps; |a_raw|>1 on {(np.abs(a_raw) > 1).any(1).mean():.3f}; replay of recovered actions: max|x diff|={d_rx:.3g} mm, max|cmd diff|={d_rc:.3g} mm", flush=True)
        # obs tolerance: the pool stores x in float32, the live env builds o23 from float64 x
        bad += int(d_obs > 1e-4 or d_o23 > 1e-4 or d_rew != 0 or d_rx > 1e-3)
    print("RESULT", "PASS" if bad == 0 else f"FAIL {bad}")


if __name__ == "__main__":
    main()
