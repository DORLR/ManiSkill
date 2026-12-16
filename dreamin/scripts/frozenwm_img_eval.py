"""HANDOFF 17-Y (b): success / force stop / torque stop / time-out of policies INSIDE a run's frozen world model
(the "imagined" column of the frozen-WM table). Deterministic actions, the run's own imagined-stop rule, the same
start sampler and horizon as its training. Controllers: `name=<ckpt_rNN.pt>` (our GRU policy) or `name=<model.zip>`
(SB3 RecurrentPPO / SAC with its model.json sidecar).
Usage: frozenwm_img_eval.py --run-dir RUN [--wm WM] --episodes 4096 --ctrl name=spec ... --out OUT.json"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from blindins.frozenwm import FRAME_STACK_SAC, load_setup  # noqa: E402
from blindins.wm_vec_env import imagined_eval  # noqa: E402


def gru_act_fn(env, ckpt: Path):
    from blindins.gru_policy import POLICY_OBS_DIM, BlindGRUPolicy
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)["policy"]
    pi = BlindGRUPolicy(obs_dim=POLICY_OBS_DIM, hidden_dim=int(sd["gru.weight_hh"].shape[1]))
    pi.load_state_dict(sd, strict=True)
    pi = pi.to(env.device).eval()
    pi.reset(env.B)

    def f(obs_n, first):
        raw = torch.cat([env.s["hx"][:, -1] + env.s["eps"], env.s["w_obs"]], dim=-1)   # the policy's own input
        if pi._h is not None:
            pi._h = torch.where(first[:, None], torch.zeros_like(pi._h), pi._h)
        pre, _ = pi.step_blind(raw)
        return torch.tanh(pre)
    return f


def sb3_act_fn(env, zip_path: Path):
    meta = json.loads(Path(str(zip_path).replace(".zip", ".json")).read_text())
    if meta["algo"] == "rppo":
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(str(zip_path), device=env.device)
        st = {"s": None}

        def f(obs_n, first):
            a, st["s"] = model.predict(obs_n.cpu().numpy(), state=st["s"], episode_start=first.cpu().numpy(),
                                       deterministic=True)
            return torch.as_tensor(np.asarray(a, np.float32), device=env.device)
        return f
    from stable_baselines3 import SAC
    model = SAC.load(str(zip_path), device=env.device)
    k = int(meta["frame_stack"])
    assert k == FRAME_STACK_SAC
    buf = torch.zeros((env.B, k, 12), device=env.device)

    def f(obs_n, first):
        nonlocal buf
        buf = torch.where(first[:, None, None], torch.zeros_like(buf), buf)
        buf = torch.cat([buf[:, 1:], obs_n[:, None]], dim=1)
        a, _ = model.predict(buf.reshape(env.B, -1).cpu().numpy(), deterministic=True)
        return torch.as_tensor(np.asarray(a, np.float32), device=env.device)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--wm", default="")
    ap.add_argument("--episodes", type=int, default=4096)
    ap.add_argument("--n-envs", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--ctrl", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    setup = load_setup(a.run_dir, a.wm or None, device="cuda", n_envs=a.n_envs)
    res = {"run_dir": a.run_dir, "wm_file": setup["wm_file"], "stop_margin": setup["stop_margin"],
           "episodes": a.episodes, "seed": a.seed, "controllers": {}}
    for c in a.ctrl:
        name, spec = (s.strip() for s in c.split("=", 1))
        env = setup["make_env"](a.n_envs)
        torch.manual_seed(a.seed)
        fn = sb3_act_fn(env, Path(spec)) if spec.endswith(".zip") else gru_act_fn(env, Path(spec))
        res["controllers"][name] = {"spec": spec, **imagined_eval(env, fn, a.episodes)}
        print(name, res["controllers"][name], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
