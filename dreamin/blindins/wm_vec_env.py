"""HANDOFF 17-Y (b): a FROZEN world model exposed as a vectorised environment (Stable-Baselines3 `VecEnv`), so that
other learners (sb3-contrib RecurrentPPO, SB3 SAC) can be trained inside it with no sim step and no WM update.

One `step` = one imagined step of `train_cam_dyna.collect_imagined_rollout`, copied line by line (same start sampler,
same action path, same WM call, same 5-reading stop rule incl. the run's own 17-T stop margin, same reward incl. the
absorbing-end scaling r_T / (1 - gamma), same horizon). Differences that are inherent to an environment interface:
  - the action is given by the learner (u in [-1, 1]^6, as the run's PPO `u_act` before `act_scale`);
  - an episode that ends (success / stop) or reaches the horizon is reset at once (SB3 auto-reset), its last
    observation is passed in `info["terminal_observation"]`, and a horizon end is a truncation
    (`info["TimeLimit.truncated"] = True`, bootstrapped by the learner like the run's PPO bootstraps at t = H).
Observation = the run policy's normalised input [(x_g - mu) / sd, W_obs / w_scale] (12,), with mu / sd / w_scale
taken from the run's own policy buffers, so every learner sees the same numbers as the co-trained policy.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

_TCD = None


def tcd():
    """The trainer module (scripts/train_cam_dyna.py), loaded once: the step helpers and constants come from there."""
    global _TCD
    if _TCD is None:
        if "train_cam_dyna" in sys.modules:
            _TCD = sys.modules["train_cam_dyna"]
        else:
            p = Path(__file__).resolve().parents[1] / "scripts" / "train_cam_dyna.py"
            spec = importlib.util.spec_from_file_location("train_cam_dyna", p)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["train_cam_dyna"] = mod
            spec.loader.exec_module(mod)
            _TCD = mod
    return _TCD


class FrozenWMVecEnv(VecEnv):
    def __init__(self, wm, sampler, n_envs: int, horizon: int, rew_cfg, min_p: float, device,
                 obs_mu, obs_sd, w_scale, act_scale, stop_margin: tuple[float, float] | None = None,
                 force_pen: bool = False):
        T = tcd()
        self.T = T
        self.wm, self.sampler, self.H, self.rew_cfg = wm, sampler, int(horizon), rew_cfg
        self.min_p, self.device = float(min_p), torch.device(device)
        self.B = int(n_envs)
        f = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=self.device)
        self.mu, self.sd, self.w_scale, self.act_scale = f(obs_mu), f(obs_sd), f(w_scale), f(act_scale)
        self.stop_margin = None if stop_margin is None else (float(stop_margin[0]), float(stop_margin[1]))
        self.force_pen = bool(force_pen)
        self.box = torch.tensor(T.BOX, dtype=torch.float32, device=self.device)
        self.term_scale = 1.0 / (1.0 - float(rew_cfg.gamma))
        obs_space = gym.spaces.Box(-np.inf, np.inf, (T.POLICY_OBS_DIM,), np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        super().__init__(self.B, obs_space, act_space)
        self.wm.eval()
        self._actions = None
        self.ep_ret = np.zeros(self.B, np.float64)
        # outcome counters since the last `pop_stats`
        self._stats = {"episodes": 0, "success": 0, "force_stop": 0, "torque_stop": 0, "timeout": 0}
        self._alloc_all()

    # ------------------------------------------------------------------ state
    def _fresh(self, n: int) -> dict:
        T = self.T
        st = self.sampler.sample(n, randomize_u_cap=True)
        w_sigma, w_bias = T.sample_wrench_sensor(n, self.device)
        w_obs = T.imagined_w_obs(torch.zeros((n, T.W_DIM), device=self.device), w_sigma, w_bias)
        return {"hx": st["hist_x"].clone(), "hxc": st["hist_xc"].clone(), "cmd": st["hist_xc"][:, -1, :].clone(),
                "eps": st["eps"], "pin": st["pin"], "u_cap": st["u_cap"], "w_sigma": w_sigma, "w_bias": w_bias,
                "w_obs": w_obs, "t": torch.zeros((n,), dtype=torch.int64, device=self.device)}

    def _alloc_all(self):
        self.s = self._fresh(self.B)

    def _reset_idx(self, idx: torch.Tensor):
        if idx.numel() == 0:
            return
        new = self._fresh(int(idx.numel()))
        for k, v in new.items():
            self.s[k][idx] = v

    def _obs(self) -> torch.Tensor:
        xg = self.s["hx"][:, -1] + self.s["eps"]
        return torch.cat([(xg - self.mu) / self.sd, self.s["w_obs"] / self.w_scale], dim=-1)

    # ------------------------------------------------------------------ VecEnv API
    def reset(self):
        self._alloc_all()
        self.ep_ret[:] = 0.0
        return self._obs().cpu().numpy()

    def step_async(self, actions):
        self._actions = actions

    @torch.no_grad()
    def step_t(self, u_act: torch.Tensor):
        """One imagined step for all envs on a (B, 6) tensor u (the run's `u_act`). Returns tensors
        (obs_next (B, 12) before auto-reset, reward (B,), terminated (B,), truncated (B,), outcome codes (B,):
        0 running, 1 success, 2 force stop, 3 torque stop, 4 time-out)."""
        T, s = self.T, self.s
        x_cur = s["hx"][:, -1]
        a_exec = T.limit_action_t(u_act * self.act_scale)
        cmd_new = T.apply_cmd_limits(s["cmd"], a_exec, x_cur, s["eps"], self.box, u_cap=s["u_cap"])
        xn_new, rp, mi, f_hat = self.wm.step(s["hx"][:, -4:], s["hxc"][:, -3:], cmd_new, s["w_obs"], s["pin"],
                                             min_p=self.min_p, return_mi=True, return_force=True)
        w_hat = f_hat[:, :T.W_DIM]
        f_mag = torch.linalg.norm(w_hat[:, :3], dim=-1)
        f_lim, m_lim = float(T.F_STOP_N), float(T.TORQUE_STOP_NM)
        if self.stop_margin is not None:
            f_lim, m_lim = f_lim - self.stop_margin[0], m_lim - self.stop_margin[1]
        fstop_t, tstop_t, w_read = T.tick_reading_stops(w_hat, s["w_sigma"], s["w_bias"], f_lim, m_lim)
        if T.WM_PEAK:
            fstop_t = T.imagined_peak_stop(f_hat[:, T.W_DIM], s["w_sigma"], s["w_bias"], f_lim)
        fail_t = fstop_t | tstop_t
        strict_t = T.strict_pose(xn_new, s["pin"])
        succ_t = strict_t & ~fail_t
        done_t = succ_t | fail_t
        r_t = T.reward(xn_new, rp, s["pin"], self.rew_cfg) - float(self.rew_cfg.w_f) * f_mag
        if self.force_pen:
            r_t = r_t - float(T.FPEN_W) * (f_mag - float(T.FPEN_SAFE_N)).clamp(min=0.0) / (
                float(T.F_STOP_N) - float(T.FPEN_SAFE_N))
        r_t = torch.where(fail_t, r_t - float(self.rew_cfg.bonus) * strict_t.float(), r_t)
        r_t = torch.where(done_t, r_t * self.term_scale, r_t)
        r_t = torch.where(done_t & fail_t, r_t - float(self.rew_cfg.stop_pen) * self.term_scale, r_t)
        # advance
        s["cmd"] = cmd_new
        s["w_obs"] = w_read
        s["hx"] = torch.cat([s["hx"][:, 1:], xn_new[:, None]], dim=1)
        s["hxc"] = torch.cat([s["hxc"][:, 1:], cmd_new[:, None]], dim=1)
        s["t"] = s["t"] + 1
        trunc_t = ~done_t & (s["t"] >= self.H)
        code = torch.zeros_like(s["t"])
        code = torch.where(succ_t, torch.ones_like(code), code)
        code = torch.where(fstop_t, torch.full_like(code, 2), code)
        code = torch.where(tstop_t & ~fstop_t, torch.full_like(code, 3), code)
        code = torch.where(trunc_t, torch.full_like(code, 4), code)
        return self._obs(), r_t, done_t, trunc_t, code

    def step_wait(self):
        u = torch.as_tensor(np.asarray(self._actions, np.float32), device=self.device).reshape(self.B, 6)
        obs_t, r_t, term_t, trunc_t, code = self.step_t(u)
        end_t = term_t | trunc_t
        rew = r_t.cpu().numpy().astype(np.float32)
        end = end_t.cpu().numpy()
        trunc = trunc_t.cpu().numpy()
        code_np = code.cpu().numpy()
        self.ep_ret += rew
        infos = [{} for _ in range(self.B)]
        idx = np.flatnonzero(end)
        if idx.size:
            term_obs = obs_t[torch.as_tensor(idx, device=self.device)].cpu().numpy()
            lens = self.s["t"][torch.as_tensor(idx, device=self.device)].cpu().numpy()
            for j, i in enumerate(idx):
                infos[i] = {"terminal_observation": term_obs[j], "TimeLimit.truncated": bool(trunc[i]),
                            "episode": {"r": float(self.ep_ret[i]), "l": int(lens[j])},
                            "outcome": int(code_np[i])}
                self._count(int(code_np[i]))
            self.ep_ret[idx] = 0.0
            self._reset_idx(torch.as_tensor(idx, device=self.device))
        return self._obs().cpu().numpy(), rew, end.copy(), infos

    def _count(self, c: int):
        self._stats["episodes"] += 1
        self._stats[{1: "success", 2: "force_stop", 3: "torque_stop", 4: "timeout"}[c]] += 1

    def pop_stats(self) -> dict:
        st = dict(self._stats)
        n = max(1, st["episodes"])
        out = {"episodes": st["episodes"], **{k: round(st[k] / n, 4) for k in ("success", "force_stop", "torque_stop",
                                                                               "timeout")}}
        self._stats = {k: 0 for k in self._stats}
        return out

    # ------------------------------------------------------------------ unused VecEnv plumbing
    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * (self.B if indices is None else len(list(indices)))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self, method_name)(*args, **kwargs)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.B

    def seed(self, seed=None):
        if seed is not None:
            torch.manual_seed(int(seed))
        return [seed] * self.B


@torch.no_grad()
def imagined_eval(env: FrozenWMVecEnv, act_fn, n_episodes: int, reset_fn=None) -> dict:
    """Run `act_fn(obs (B, 12) tensor, first (B,) bool tensor) -> u (B, 6) tensor` in the frozen WM until
    `n_episodes` episodes have ended (env auto-reset; `first` marks the first step of an episode so a recurrent
    policy can reset its state). Returns success / force stop / torque stop / time-out rates and mean length."""
    env._alloc_all()
    first = torch.ones((env.B,), dtype=torch.bool, device=env.device)
    obs = env._obs()
    counts = {1: 0, 2: 0, 3: 0, 4: 0}
    lens = []
    while sum(counts.values()) < n_episodes:
        u = act_fn(obs, first)
        _, _, term_t, trunc_t, code = env.step_t(u.clamp(-1.0, 1.0))
        end_t = term_t | trunc_t
        idx = torch.nonzero(end_t).flatten()
        for c in code[idx].tolist():
            counts[c] += 1
        lens += env.s["t"][idx].tolist()
        env._reset_idx(idx)
        obs = env._obs()
        first = end_t
    n = sum(counts.values())
    return {"episodes": n, "success": round(counts[1] / n, 4), "force_stop": round(counts[2] / n, 4),
            "torque_stop": round(counts[3] / n, 4), "timeout": round(counts[4] / n, 4),
            "mean_len": round(float(np.mean(lens)), 2)}
