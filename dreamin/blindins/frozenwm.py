"""HANDOFF 17-Y (b): shared set-up for the frozen-WM policy test.

`load_setup(run_dir, wm_file)` rebuilds a Section 17 run's imagination exactly as its own training used it:
start sampler (the 32 train grasps, the 5 mm disc goal error, the start box, u_cap range), reward config, horizon,
min_p, the run's own imagined-stop rule (variant A: the margin the run would have used next, i.e. the last round's
`stop_margin.next`; baseline: no margin), the run policy's observation normalisation (mu, sd, w_scale) and
act_scale, and loads the frozen WM ensemble. `run_budget_steps(run_dir)` = imagined steps its PPO consumed.
`SB3Controller` runs a trained SB3 model in the sim through piper_eval's controller interface.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
import torch

from blindins.wm_vec_env import FrozenWMVecEnv, tcd

FRAME_STACK_SAC = 4


def _rounds(run_dir: Path) -> list[dict]:
    out = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines()]
    return sorted([r for r in out if r.get("stage") == "round"], key=lambda r: r["round"])


def final_ckpt(run_dir: Path) -> Path:
    rs = _rounds(run_dir)
    return run_dir / f"ckpt_r{rs[-1]['round']}.pt"


def final_wm(run_dir: Path) -> Path:
    """The WM after the last round's update (wm_r{last + 1}.pt): the final ensemble of the run."""
    rs = _rounds(run_dir)
    return run_dir / f"wm_r{rs[-1]['round'] + 1}.pt"


def run_budget_steps(run_dir: Path) -> dict:
    """Imagined steps the run's PPO consumed: per round ppo_iters x ppo_batch x mean imagined episode length
    (`img.img_ep_len`, the round's last PPO iteration), summed over rounds."""
    cfg = json.loads((run_dir / "config.json").read_text())
    per = [int(cfg["ppo_iters"]) * int(cfg["ppo_batch"]) * float(r["img"]["img_ep_len"]) for r in _rounds(run_dir)]
    return {"rounds": len(per), "ppo_iters": int(cfg["ppo_iters"]), "ppo_batch": int(cfg["ppo_batch"]),
            "steps": int(round(sum(per)))}


def load_setup(run_dir, wm_file=None, device="cuda", n_envs=1024) -> dict:
    T = tcd()
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    if not str(cfg["reward"]).startswith("r_t = r_t(v2)"):
        raise ValueError(f"{run_dir}: only the v2 reward is supported here (Section 17 runs), got {cfg['reward']!r}")
    dev = torch.device(device)
    root = Path(__file__).resolve().parents[2]
    split_path = (root / "dreamin" / cfg["split"]) if not Path(cfg["split"]).is_absolute() else Path(cfg["split"])
    if not split_path.is_file():
        split_path = root / cfg["split"]
    train_list = T.load_split_grasps(split_path)["train"]
    pin_by_gid = {r["gid"]: 1000.0 * float(T.port_spec(r["port"]).pin_length_m) for r in train_list}
    sampler = T.TrainStandoffSampler(train_list, pin_by_gid, T.DiskErrorSampler(device=dev), dev)
    rew_cfg = T.RewardCfg(insert_pose=False, entry_depth=str(cfg["entry_depth"]))
    wm_path = Path(wm_file) if wm_file else final_wm(run_dir)
    bundle = torch.load(wm_path, map_location="cpu", weights_only=True)
    wm = T.ContMSEWorldModelEnsemble.from_bundle(bundle, device=dev)
    wm.eval()
    for p_ in wm.parameters():
        p_.requires_grad_(False)
    v = cfg.get("variant_17t") or {}
    if v.get("force_pen"):
        raise ValueError("force-pen runs are not part of the frozen-WM test")
    stop_margin = None
    if v.get("stop_margin"):
        nxt = _rounds(run_dir)[-1]["stop_margin"]["next"]
        stop_margin = (float(nxt[0]), float(nxt[1]))
    ck = torch.load(final_ckpt(run_dir), map_location="cpu", weights_only=True)
    sd = ck["policy"]
    setup = {
        "run_dir": str(run_dir), "wm_file": str(wm_path), "cfg": cfg, "wm": wm, "sampler": sampler,
        "rew_cfg": rew_cfg, "horizon": int(cfg["horizon"]), "min_p": float(cfg["min_p"]), "device": dev,
        "obs_mu": sd["mu"].numpy(), "obs_sd": sd["sd"].numpy(), "w_scale": sd["w_scale"].numpy(),
        "act_scale": sd["act_scale"].numpy(), "stop_margin": stop_margin, "gru_hidden": int(cfg["gru_hidden"]),
        "ref_ckpt": str(final_ckpt(run_dir)),
    }
    setup["make_env"] = lambda n=n_envs: FrozenWMVecEnv(
        wm, sampler, n, setup["horizon"], rew_cfg, setup["min_p"], dev, setup["obs_mu"], setup["obs_sd"],
        setup["w_scale"], setup["act_scale"], stop_margin=stop_margin)
    return setup


def sidecar(setup: dict, algo: str) -> dict:
    """What a sim controller needs besides the SB3 zip: the observation normalisation and the frame stack."""
    return {"algo": algo, "obs_mu": [float(v) for v in setup["obs_mu"]], "obs_sd": [float(v) for v in setup["obs_sd"]],
            "w_scale": [float(v) for v in setup["w_scale"]], "act_scale": [float(v) for v in setup["act_scale"]],
            "frame_stack": FRAME_STACK_SAC if algo == "sac" else 1, "run_dir": setup["run_dir"],
            "wm_file": setup["wm_file"], "stop_margin": setup["stop_margin"]}


class SB3Controller:
    """piper_eval controller around an SB3 model (RecurrentPPO or SAC): `reset(n)`, `act(obs (1, 12) raw [x_g, W_obs],
    noise=False) -> (a (1, 6) in mm / lever-mm, None)`, `act_scale`. Observation normalised as in training; SAC sees
    the last 4 normalised observations stacked (zeros before the episode start, as SB3 VecFrameStack); RecurrentPPO
    carries its LSTM state and resets it at the episode start. Deterministic actions."""

    def __init__(self, zip_path: Path):
        meta = json.loads(Path(str(zip_path).replace(".zip", ".json")).read_text())
        self.algo = meta["algo"]
        if self.algo == "rppo":
            from sb3_contrib import RecurrentPPO
            self.model = RecurrentPPO.load(str(zip_path), device="cpu")
        elif self.algo == "sac":
            from stable_baselines3 import SAC
            self.model = SAC.load(str(zip_path), device="cpu")
        else:
            raise ValueError(f"unknown algo {self.algo!r}")
        self.mu, self.sd = np.asarray(meta["obs_mu"], np.float32), np.asarray(meta["obs_sd"], np.float32)
        self.w_scale = np.asarray(meta["w_scale"], np.float32)
        self.act_scale = torch.as_tensor(np.asarray(meta["act_scale"], np.float32))
        self.k = int(meta["frame_stack"])
        self.reset(1)

    def reset(self, batch_size: int = 1):
        self.state = None
        self.first = True
        self.frames = deque([np.zeros(12, np.float32)] * self.k, maxlen=self.k)

    def act(self, obs: torch.Tensor, noise: bool = False):
        o = obs.detach().cpu().numpy().reshape(-1).astype(np.float32)
        on = np.concatenate([(o[:6] - self.mu) / self.sd, o[6:] / self.w_scale]).astype(np.float32)
        if self.algo == "sac":
            self.frames.append(on)
            a, _ = self.model.predict(np.concatenate(list(self.frames))[None, :], deterministic=True)
        else:
            a, self.state = self.model.predict(on[None, :], state=self.state,
                                               episode_start=np.array([self.first]), deterministic=True)
        self.first = False
        u = torch.as_tensor(np.clip(np.asarray(a, np.float32).reshape(1, 6), -1.0, 1.0))
        return u * self.act_scale, None
