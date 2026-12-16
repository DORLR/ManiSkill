"""HANDOFF 17-Y (b) P2 / P3: train an SB3 learner from scratch inside a Section 17 run's FROZEN world model.

  P2 `--algo rppo`: sb3-contrib RecurrentPPO, MlpLstmPolicy; library defaults except the network size = the run's
     policy (LSTM hidden = the run's GRU hidden 192, one 128-unit layer for the actor and the critic heads) and the
     two settings in DECISIONS (n_envs, batch_size) that make the same step budget runnable.
  P3 `--algo sac`: Stable-Baselines3 SAC, MlpPolicy, the last 4 observations stacked (VecFrameStack), library
     defaults; n_envs as in DECISIONS.
The environment is `blindins.wm_vec_env.FrozenWMVecEnv` (no sim step, no WM update). Budget = the imagined steps the
run's own PPO consumed (`frozenwm.run_budget_steps`) unless `--budget-steps` is given (smoke).
Writes OUT/model.zip, OUT/model.json (sidecar for the sim controller), OUT/progress.jsonl (imagined outcome rates
per logging interval), OUT/summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from blindins.frozenwm import FRAME_STACK_SAC, load_setup, run_budget_steps, sidecar  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402


class _Log(BaseCallback):
    def __init__(self, env, path: Path, every_steps: int, t0: float):
        super().__init__()
        self.env, self.path, self.every, self.t0, self.next = env, path, int(every_steps), t0, int(every_steps)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.next += self.every
            rec = {"steps": int(self.num_timesteps), "elapsed_s": round(time.time() - self.t0, 1),
                   "img": self.env.pop_stats()}
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{rec['elapsed_s']:.0f}s] steps={rec['steps']:,} img={rec['img']}", flush=True)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--wm", default="", help="default: the run's final WM (wm_r{last+1}.pt)")
    ap.add_argument("--algo", choices=("rppo", "sac"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, required=True)
    ap.add_argument("--rppo-batch-size", type=int, default=0, help="0 = library default (128)")
    ap.add_argument("--budget-steps", type=int, default=0, help="0 = the run's own PPO imagined steps")
    ap.add_argument("--log-every", type=int, default=2_000_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    setup = load_setup(a.run_dir, a.wm or None, device="cuda", n_envs=a.n_envs)
    budget = run_budget_steps(Path(a.run_dir))
    steps = int(a.budget_steps) or int(budget["steps"])
    env = setup["make_env"](a.n_envs)
    env.seed(a.seed)
    if a.algo == "rppo":
        from sb3_contrib import RecurrentPPO
        kw = {} if not a.rppo_batch_size else {"batch_size": int(a.rppo_batch_size)}
        model = RecurrentPPO("MlpLstmPolicy", env, seed=a.seed, device="cuda", verbose=0,
                             policy_kwargs={"lstm_hidden_size": int(setup["gru_hidden"]), "net_arch": [128]}, **kw)
        venv = env
    else:
        from stable_baselines3 import SAC
        from stable_baselines3.common.vec_env import VecFrameStack
        venv = VecFrameStack(env, FRAME_STACK_SAC)
        model = SAC("MlpPolicy", venv, seed=a.seed, device="cuda", verbose=0)
    meta = {"algo": a.algo, "seed": a.seed, "n_envs": a.n_envs, "budget": budget, "steps": steps,
            "rppo_batch_size": a.rppo_batch_size or None, "wm_file": setup["wm_file"],
            "stop_margin": setup["stop_margin"], "sb3_hparams": {k: (v if isinstance(v, (int, float, str, bool, type(None)))
                                                                     else str(v)) for k, v in model.__dict__.items()
                                                               if k in ("learning_rate", "n_steps", "batch_size",
                                                                        "n_epochs", "gamma", "gae_lambda", "ent_coef",
                                                                        "buffer_size", "learning_starts", "tau",
                                                                        "train_freq", "gradient_steps", "clip_range")}}
    (out / "summary.json").write_text(json.dumps({**meta, "complete": False}, indent=1))
    print(f"[17-Y] {a.algo} seed={a.seed} steps={steps:,} n_envs={a.n_envs} wm={setup['wm_file']} "
          f"margin={setup['stop_margin']}", flush=True)
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=_Log(env, out / "progress.jsonl", a.log_every, t0))
    model.save(str(out / "model.zip"))
    (out / "model.json").write_text(json.dumps(sidecar(setup, a.algo), indent=1))
    (out / "summary.json").write_text(json.dumps({**meta, "complete": True, "elapsed_s": round(time.time() - t0, 1),
                                                  "timesteps_done": int(model.num_timesteps)}, indent=1))
    print(f"[17-Y] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
