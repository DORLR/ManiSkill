"""DreamIn PiPER evaluator: port of `v2_eval_cadfree.py` to the PiPER sim (Handoff 1.2 episode, 1.3 rules).

Differences to v2 (Handoff 1.2: no look/hover phase, no camera):
  * Each episode starts directly in the start box (piper_sim.insertion.sample_episode_spec); the camera error eps
    (H* relative to the policy frame g) is drawn from v2's DiskErrorSampler (axial +-1.5 mm, area-uniform lateral
    disk r <= 5 mm, 4-quadrant balanced, rotation <= 0.75 lever-mm) with a per-episode deterministic seed.
  * Every controller sees the bit-identical episode: same EpisodeSpec (start pose, grasp jitter, cell params,
    k_ep, noise seed, eps), rebuilt from the plan's seeds for each controller.
  * Rollout: deterministic policy (noise=False) through `PiperEpisode.step` (0.9 mm limit -> rules -> BOX/u_cap
    -> IK -> 5 ticks) for at most --steps (240); early termination on success (strict pose held 10 steps) or force
    stop (> 14.7 N). Observation exactly as v2 / the training worker: 8-frame window of
    [x + eps, cmd_exec - x, cmd_exec - cmd_exec_prev].
  * `*_inj` suites (integrator's interpretation of v2 semantics on top of the error): as v2, INDEPENDENT scenes with
    the base suite's grasp groups (ep_seed / cam_seed from rng [seed, SUITE_CODE[suite], i, 1 / 2], hole offset
    redrawn from that ep_seed, spec / eps seeds [seed, SUITE_CODE[suite], i, 5 / 6]) plus a deterministic
    area-uniform 4-quadrant-balanced lateral offset 0..--inject-radius-mm (v2 formula: rng
    [seed, SUITE_CODE[suite], i, 4], quadrant i % 4) ADDED to eps[1:3].
    The base eps quadrant is (i + i // 4) % 4, so the eps and injection quadrants are decorrelated (all 16
    combinations every 16 episodes) while each stays balanced.

Plans and seeds as v2 (`eval_live_cam._build_episode_plan` + `build_v2_plan`): dev 10 / test 15 episodes per grasp
(split.json order; ep_seed = base_seed for k = 0, base_seed + 100000 k + 17 otherwise), unseen_g / unseen_f 6
episodes per shape (blindins.piper_unseen, draw-identical to v2). The board hole offset of an episode is
WMInsertion-v2's `sample_hole_offset(ep_seed)`, as v2's `robot.reset(ep_seed)` (`--hole-from grasp` uses the
grasp's own hole for all its episodes instead).

Handoff Section 7 acceptance (per controller, all eval steps): rule 2 (F >= 3 & not entered) and rule 1 (F >= 1 & not
entered) decided from the sim force (noisy Bota f_ax, and noise-free = previous step's f_true_ax_next) vs from the
logged F_hat; recall / precision exact-step and within +-2 steps (`rule_agreement_counts`, `merge_agreement`,
`agreement_rates`, reusable). Stop block: sim force-stop steps vs F_stop_hat > 14.7 (`stop_agreement_counts`), with
F_stop_hat in imagination order (`stop_img`: f_stop(cmd_exec_t, latch after x_t+1)) and as logged on the same record
(`stop_rec`: f_stop(cmd_t, latch at x_t)); also episode-level recall / precision.

Output JSON keeps v2's shape (`suites.<s>.error_summary.total`, `episodes[i].group`, `episodes[i].roll[ctrl].strict`)
so `v2_select_dev.py` works; `roll[ctrl].strict` is the PiPER success (strict pose held 10 steps, Handoff 1.2).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thr_var] = "1"

import numpy as np
import torch

torch.set_num_threads(1)

CODE_ROOT = Path(__file__).resolve().parents[1]          # dreamin/
REPO_ROOT = CODE_ROOT.parent                             # dreamin_piper/
for _p in (str(REPO_ROOT), str(CODE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from blindins.contact_rules import STRICT_HOLD_STEPS  # noqa: E402
from blindins.core import ACT_SCALE, BOX, HIST, ROT_LEVER_MM, U_CAP, V2_STEPS  # noqa: E402

PROTOCOL = "dreamin_piper_v1"
CKPT_PROTOCOLS = ("dreamin_piper_v1", "dreamin_v2_cadfree")   # act_scale must equal the PiPER ACT_SCALE in any case
BASE_SUITES = ("dev", "test", "unseen_f", "unseen_g")
VALID_SUITES = BASE_SUITES + ("dev_inj", "test_inj")
EPISODES_PER_GRASP_BY_SUITE = {"dev": 10, "test": 15, "unseen_f": 6, "unseen_g": 6, "dev_inj": 10, "test_inj": 15}
SUITE_CODE = {"dev": 11, "test": 13, "unseen_f": 17, "unseen_g": 19, "dev_inj": 23, "test_inj": 29}
STRICT_DEPTH_MM, STRICT_LAT_MM, STRICT_DEG = 1.25, 2.0, 4.0
MAX_CACHED_CELLS = 4    # unseen suites: per-worker articulation cache bound (one PiperCell per shape)

ERR_BINS = (
    ("<1mm", 0.0, 1.0), ("1-2mm", 1.0, 2.0), ("2-3mm", 2.0, 3.0), ("3-4mm", 3.0, 4.0), ("4-5mm", 4.0, 5.0),
    (">=5mm(beyond_train)", 5.0, float("inf")),
)


def _atomic_write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------------------------------------------
# Controllers
# ---------------------------------------------------------------------------------------------------------------
def load_controller(spec: str, root: Path) -> tuple[str, object, str]:
    """`name=straight_push` or `name=<ckpt.pt>` (train_cam_dyna `ckpt_r{r}.pt`: actor state incl. act_scale)."""
    name, target = (s.strip() for s in spec.split("=", 1))
    if target == "straight_push":
        from blindins.closed_loop_spiral import StraightPushController
        ctrl, kind = StraightPushController(), "scripted"
    else:
        from blindins.core import MLPPolicy
        from blindins.gru_policy import BlindGRUPolicy
        p = Path(target) if Path(target).is_absolute() else root / target
        ck = torch.load(p.resolve(), map_location="cpu", weights_only=True)
        if ck.get("protocol") not in CKPT_PROTOCOLS:
            raise ValueError(f"CKPT GUARD: {name} ({p}) protocol={ck.get('protocol')!r} not in {CKPT_PROTOCOLS}")
        if "policy" not in ck:
            raise KeyError(f"{p} missing 'policy' state_dict")
        sd = ck["policy"]
        ptype = str(ck.get("policy_type", "")).lower()
        if ptype == "gru" or "gru.weight_ih" in sd:
            ctrl = BlindGRUPolicy(hidden_dim=int(ck.get("gru_hidden") or sd["gru.weight_hh"].shape[1]))
            kind = "gru"
        else:
            ctrl, kind = MLPPolicy(), "mlp"
        ctrl.load_state_dict(sd, strict=True)
        ctrl.eval()
    a_s = ctrl.act_scale
    a_np = a_s.detach().cpu().numpy() if isinstance(a_s, torch.Tensor) else np.asarray(a_s)
    if not np.allclose(a_np.astype(np.float64), ACT_SCALE.astype(np.float64), atol=1e-6):
        raise ValueError(f"Controller {name} act_scale {a_np.tolist()} != PiPER ACT_SCALE {ACT_SCALE.tolist()}")
    return name, ctrl, kind


# ---------------------------------------------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------------------------------------------
def _split_grasps_v2_order(split_name: str) -> list[dict]:
    """load_split_grasps() records in split.json order (v2's plan order)."""
    from blindins.piper_grasps import DEFAULT_SPLIT, load_split_grasps
    recs = {r["grasp"]: r for r in load_split_grasps()[split_name]}
    raw = json.loads(Path(DEFAULT_SPLIT).read_text(encoding="utf-8"))
    return [recs[str(g["grasp"])] for g in raw["splits"][split_name]]


def build_piper_plan(suite: str, seed: int, inject_radius_mm: float, hole_from: str = "episode") -> list[dict]:
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import geometry
    from blindins.v2_sim import DiskErrorSampler

    base = suite[:-4] if suite.endswith("_inj") else suite
    n_per = EPISODES_PER_GRASP_BY_SUITE[suite]
    if base in ("dev", "test"):
        plan = []
        for g in _split_grasps_v2_order(base):
            for k in range(n_per):
                ep_seed = (g["episode_seed"] if k == 0 else (g["episode_seed"] + 100_000 * k + 17)) % (1 << 32)
                hole = (tuple(float(v) for v in geometry.sample_hole_offset(int(ep_seed)))
                        if hole_from == "episode" else tuple(g["hole_yz_m"]))
                plan.append({
                    "ep_id": f"{base}_{g['grasp']}_e{k:02d}", "group": g["port"], "port": g["port"],
                    "grasp": g["grasp"], "cluster_id": g["grasp"], "ep_seed": int(ep_seed),
                    "cam_seed": (int(seed) * 1009 + int(g["gid"]) * 131 + k * 17) & 0xFFFFFFFF, "hole_yz_m": hole,
                })
        for i, ep in enumerate(plan):
            ep["plan_idx"] = i
    else:
        from blindins.piper_unseen import build_unseen_plan
        plan = build_unseen_plan(base, seed, n_per)

    code = SUITE_CODE[suite]
    sampler = DiskErrorSampler()
    for ep in plan:
        i = int(ep["plan_idx"])
        if suite != base:
            # v2 (`v2_eval_cadfree.py`): independent scenes / camera noise from the natural suite (same grasp groups)
            ep["ep_seed"] = int(np.random.default_rng([int(seed), code, i, 1]).integers(1_000_000, 2_000_000_000))
            ep["cam_seed"] = int(np.random.default_rng([int(seed), code, i, 2]).integers(0, 2**32 - 1))
            if base in ("dev", "test") and hole_from == "episode":
                ep["hole_yz_m"] = tuple(float(v) for v in geometry.sample_hole_offset(ep["ep_seed"]))
        # spec + eps seeds use the suite's own code (base suites: code == SUITE_CODE[base], unchanged)
        ep["spec_seed"] = [int(seed), code, i, 5]
        eps = sampler.sample_np(0, np.random.default_rng([int(seed), code, i, 6]), quad_id=(i + i // 4) % 4)
        if suite != base:
            ep["ep_id"] = ep["ep_id"].replace(base, suite, 1)
            rng_i = np.random.default_rng([int(seed), code, i, 4])
            r = float(inject_radius_mm) * math.sqrt(float(rng_i.random()))
            th = ((i % 4) + float(rng_i.random())) * 0.5 * math.pi
            inj = [r * math.cos(th), r * math.sin(th)]
        else:
            inj = [0.0, 0.0]
        ep["eps_base"] = [float(v) for v in eps]
        ep["inj_yz_mm"] = inj
        ep["inj_mm"] = round(float(math.hypot(*inj)), 3)
        eps_eff = eps.copy()
        eps_eff[1:3] += np.asarray(inj)
        ep["eps"] = [float(v) for v in eps_eff]
        ep["eps_lat_mm"] = round(float(np.hypot(eps_eff[1], eps_eff[2])), 3)
    return plan


def episode_spec(ep: dict, u_cap: float):
    from piper_sim.insertion import sample_episode_spec
    return sample_episode_spec(np.random.default_rng(ep["spec_seed"]), ep["port"], ep["hole_yz_m"],
                               np.asarray(ep["eps"], np.float64), float(u_cap))


# ---------------------------------------------------------------------------------------------------------------
# Handoff Section 7 acceptance: rules decided from the sim force vs from F_hat on the same steps
# ---------------------------------------------------------------------------------------------------------------
F7_RULES = (("rule2", 3.0), ("rule1", 1.0))     # condition: F >= thr and not entered
F7_TOL = 2


def rule_agreement_counts(f_sim, f_hat, entered, tol: int = F7_TOL) -> dict:
    """Counts for ONE episode (arrays over its steps). For each rule: sim fire = f_sim >= thr & ~entered, F_hat fire =
    f_hat >= thr & ~entered (same `entered` = the rule state of the step). Returns per rule n_sim, n_hat and how many
    sim fires are matched by an F_hat fire at the same step (`sim_hit_exact`) or within +-tol steps (`sim_hit_tol`),
    and vice versa (`hat_hit_exact`, `hat_hit_tol`). Combine episodes with merge_agreement, rates with agreement_rates."""
    f_sim = np.asarray(f_sim, np.float64)
    f_hat = np.asarray(f_hat, np.float64)
    ent = np.asarray(entered, bool)
    out = {}
    for name, thr in F7_RULES:
        s = (f_sim >= thr) & ~ent
        h = (f_hat >= thr) & ~ent

        out[name] = _fire_counts(s, h, tol)
    return out


def _dilate(b: np.ndarray, tol: int) -> np.ndarray:
    d = b.copy()
    for k in range(1, int(tol) + 1):
        d[k:] |= b[:-k]
        d[:-k] |= b[k:]
    return d


def _fire_counts(s: np.ndarray, h: np.ndarray, tol: int) -> dict:
    return {"n_sim": int(s.sum()), "n_hat": int(h.sum()),
            "sim_hit_exact": int((s & h).sum()), "sim_hit_tol": int((s & _dilate(h, tol)).sum()),
            "hat_hit_exact": int((h & s).sum()), "hat_hit_tol": int((h & _dilate(s, tol)).sum()),
            "ep_sim": int(s.any()), "ep_hat": int(h.any()), "ep_both": int(s.any() and h.any()), "ep": 1}


def stop_agreement_counts(stop_sim, f_stop_hat, tol: int = F7_TOL, thr: float = 14.7) -> dict:
    """ONE episode: sim force-stop steps (record `fail_force`; at most the last step) vs F_stop_hat > thr on the same
    steps. Same count layout as rule_agreement_counts (key "stop"), plus episode-level ep_sim / ep_hat / ep_both."""
    s = np.asarray(stop_sim, bool)
    h = np.asarray(f_stop_hat, np.float64) > float(thr)
    return {"stop": _fire_counts(s, h, tol)}


def merge_agreement(counts: list[dict]) -> dict:
    tot: dict = {}
    for c in counts:
        for rule, d in c.items():
            t = tot.setdefault(rule, {k: 0 for k in d})
            for k, v in d.items():
                t[k] += int(v)
    return tot


def agreement_rates(tot: dict) -> dict:
    """recall = matched sim fires / sim fires; precision = matched F_hat fires / F_hat fires (None if no fires)."""
    r = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    return {rule: {**d, "recall_exact": r(d["sim_hit_exact"], d["n_sim"]), "recall_tol": r(d["sim_hit_tol"], d["n_sim"]),
                   "precision_exact": r(d["hat_hit_exact"], d["n_hat"]), "precision_tol": r(d["hat_hit_tol"], d["n_hat"]),
                   "recall_episode": r(d.get("ep_both", 0), d.get("ep_sim", 0)),
                   "precision_episode": r(d.get("ep_both", 0), d.get("ep_hat", 0))}
            for rule, d in tot.items()}


# ---------------------------------------------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------------------------------------------
def run_episode(env, spec, ctrl, kind: str, steps: int, ep_rng_seed: int) -> dict:
    from blindins.piper_episode import PiperEpisode

    ep = PiperEpisode(env, spec)
    eps = np.asarray(spec.eps, np.float64)
    hist_x = [ep.x.copy()] * (HIST + 1)
    hist_xc = [ep.cmd.copy()] * (HIST + 1)
    xg_start = ep.x + eps
    if hasattr(ctrl, "reset"):
        ctrl.reset(1)
    torch.manual_seed(int(ep_rng_seed))
    fmax_ax = fmax_lat = f_true_max = 0.0
    n_r1 = n_r2 = n_retreats = n_touch = 0
    first_touch = None
    prev_r2 = False
    rec = None
    f_true_prev = float(env.force_port(noisy=False)[0])     # noise-free axial force before step 0
    f7 = {"f_noisy": [], "f_true": [], "f_hat": [], "entered": [], "stop": [], "f_stop_rec": []}
    for _t in range(int(steps)):
        frames = [np.concatenate([hist_x[-HIST + k] + eps, hist_xc[-HIST + k] - hist_x[-HIST + k],
                                  hist_xc[-HIST + k] - hist_xc[-HIST + k - 1]]) for k in range(HIST)]
        obs_t = torch.from_numpy(np.concatenate(frames).astype(np.float32)[None, :])
        with torch.no_grad():
            a_t, _ = ctrl.act(obs_t, noise=False)
        a = a_t.detach().cpu().numpy()[0].astype(np.float64)
        rec = ep.step(a)
        f7["f_noisy"].append(rec["f_ax"])
        f7["f_true"].append(f_true_prev)
        f7["f_hat"].append(rec["f_hat"])
        f7["entered"].append(rec["entered"])      # post-update rule state of the step (incl. near-seat entered)
        f7["stop"].append(bool(rec["fail_force"]))
        f7["f_stop_rec"].append(float(rec["f_stop_hat"]))
        f_true_prev = float(rec["f_true_ax_next"])
        hist_x.append(ep.x.copy())
        hist_xc.append(ep.cmd.copy())
        fmax_ax, fmax_lat = max(fmax_ax, rec["fmax_ax"]), max(fmax_lat, rec["fmax_lat"])
        f_true_max = max(f_true_max, rec["f_true_max"])
        n_r1 += int(rec["rule1"])
        n_r2 += int(rec["rule2"])
        n_retreats += int(rec["rule2"] and not prev_r2)
        prev_r2 = bool(rec["rule2"])
        if rec["touch_set"]:
            n_touch += 1
            if first_touch is None:
                first_touch = int(rec["t"])
        if ep.done:
            break
    # imagination order (INTERFACES 01:30): the stop of step t is f_stop(cmd_exec_t, aligned(latch updated with x_t+1))
    # = the NEXT record's f_stop_hat; for the last step compute it from the episode's final state.
    from blindins.contact_rules import f_stop_np, hole_latch_np
    _, _, al_end = hole_latch_np(ep.latch, ep.past, ep.x, ep.pins_yz_mm, ep.pin_mm)
    f_stop_img = f7["f_stop_rec"][1:] + [f_stop_np(ep.cmd, ep.pin_mm, ep.k_ep, al_end)]
    tr = env.truth()
    depth, lat, ang = float(tr["depth_left_mm"]), float(tr["lateral_mm"]), float(tr["angle_deg"])
    L = float(ep.pin_mm)
    if ep.success:
        reason = "ok"
    elif ep.fail_force:
        reason = "force_stop"
    elif depth >= L - 1.5:
        reason = "never_entered"
    elif abs(depth) < STRICT_DEPTH_MM:
        reason = "full_depth_misaligned"
    else:
        reason = "jam_or_shallow"
    n = int(ep.t)
    return {
        "strict": bool(ep.success),           # PiPER success: strict pose held STRICT_HOLD_STEPS steps
        "success": bool(ep.success),
        "fail_force": bool(ep.fail_force),
        "timeout": bool(not ep.success and not ep.fail_force),
        "reason": reason,
        "steps": n,
        "steps_to_success": n if ep.success else None,
        "strict_end": bool(tr["strict"]),
        "held_end": int(ep.held),
        "depth_end_mm": round(depth, 3), "lat_end_mm": round(lat, 3), "ang_end_deg": round(ang, 3),
        "max_f_ax_n": round(fmax_ax, 3), "max_f_lat_n": round(fmax_lat, 3), "max_f_true_n": round(f_true_max, 3),
        "max_force_n": round(max(fmax_ax, fmax_lat), 3),
        "rule1_steps": n_r1, "rule2_steps": n_r2, "n_retreats": n_retreats, "n_touch": n_touch,
        "first_touch_step": first_touch,
        "ik_fails": int(ep.ik_fails),
        "pin_mm": round(L, 3), "k_ep": round(float(ep.k_ep), 4),
        "xg_start": np.round(xg_start, 3).tolist(),
        "f7": {"noisy": rule_agreement_counts(f7["f_noisy"], f7["f_hat"], f7["entered"]),
               "true": rule_agreement_counts(f7["f_true"], f7["f_hat"], f7["entered"]),
               "stop_img": stop_agreement_counts(f7["stop"], f_stop_img),
               "stop_rec": stop_agreement_counts(f7["stop"], f7["f_stop_rec"])},
    }


# ---------------------------------------------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------------------------------------------
_WCTX: dict = {}


def _init_worker(root_s: str, suite: str, ctrl_specs: list[str], steps: int, u_cap: float) -> None:
    torch.set_num_threads(1)
    for _p in (str(REPO_ROOT), str(CODE_ROOT)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from piper_sim.insertion import PiperInsertion
    base = suite[:-4] if suite.endswith("_inj") else suite
    if base in ("unseen_f", "unseen_g"):
        from blindins.piper_unseen import register_unseen
        register_unseen(base)
    _WCTX["root"] = Path(root_s)
    _WCTX["controllers"] = [load_controller(s, Path(root_s)) for s in ctrl_specs]
    _WCTX["env"] = PiperInsertion()
    _WCTX["steps"] = int(steps)
    _WCTX["u_cap"] = float(u_cap)


def _evict_cells(env, keep: str) -> None:
    while len(env.cells) > MAX_CACHED_CELLS:
        victim = next(k for k in env.cells if k != keep)
        env.cells.pop(victim)


def _worker_job(job: tuple[str, list[dict]]) -> list[tuple[int, dict]]:
    port, ep_list = job
    env = _WCTX["env"]
    out = []
    for ep in ep_list:
        base_rec = {k: ep[k] for k in ("ep_id", "group", "port", "grasp", "cluster_id", "ep_seed", "inj_mm",
                                       "inj_yz_mm", "eps", "eps_lat_mm", "hole_yz_m")}
        try:
            spec = episode_spec(ep, _WCTX["u_cap"])
            base_rec["spec"] = {"xg0": np.round(spec.xg0, 4).tolist(), "k_ep": round(spec.k_ep_n_per_mm, 4),
                                "grasp_dpitch_deg": round(spec.grasp_dpitch_deg, 4),
                                "grasp_dpos_mm": round(1000.0 * spec.grasp_dpos_m, 4),
                                "delay_ms": round(1000.0 * spec.params.delay_s, 2), "seed": int(spec.seed)}
            ep_rng_seed = ((int(ep["ep_seed"]) * 1000003) ^ (int(ep["cam_seed"]) * 9176)) & 0x7FFFFFFF
            roll = {}
            for cname, ctrl, kind in _WCTX["controllers"]:
                roll[cname] = run_episode(env, episode_spec(ep, _WCTX["u_cap"]), ctrl, kind, _WCTX["steps"], ep_rng_seed)
            out.append((int(ep["plan_idx"]), {**base_rec, "stage": "ok", "reason": "ok", "roll": roll}))
        except Exception as exc:  # noqa: BLE001 - full denominator: an env failure is a failure for every controller
            out.append((int(ep["plan_idx"]), {**base_rec, "stage": "exception",
                                              "reason": f"{type(exc).__name__}: {exc}", "roll": {}}))
    _evict_cells(env, port)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------------------------
def _wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def _cluster_bootstrap_ci(ok: list[bool], clusters: list[str], seed: int = 20261208, n_boot: int = 2000) -> list[float] | None:
    """Clustered percentile bootstrap 95% CI (resamples grasp/shape clusters with replacement), as v2."""
    by_c: dict[str, tuple[int, int]] = {}
    for o, c in zip(ok, clusters):
        s, n = by_c.get(c, (0, 0))
        by_c[c] = (s + int(o), n + 1)
    if len(by_c) < 2:
        return None
    keys = sorted(by_c)
    s_arr = np.array([by_c[k][0] for k in keys], dtype=np.float64)
    n_arr = np.array([by_c[k][1] for k in keys], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(keys), size=(int(n_boot), len(keys)))
    rates = s_arr[idx].sum(axis=1) / np.maximum(n_arr[idx].sum(axis=1), 1.0)
    return [round(float(np.percentile(rates, 2.5)), 4), round(float(np.percentile(rates, 97.5)), 4)]


def _pct(v: list[float]) -> dict:
    if not v:
        return {"n": 0}
    a = np.asarray(v, dtype=np.float64)
    return {"n": int(a.size), "p50": round(float(np.median(a)), 2), "p90": round(float(np.percentile(a, 90)), 2),
            "max": round(float(a.max()), 2), "mean": round(float(a.mean()), 2)}


def summarize(recs: list[dict], ctrl_names: list[str]) -> dict:
    n_exc = sum(1 for r in recs if r["stage"] == "exception")
    err_summary = {
        "total": len(recs), "n_exceptions": n_exc, "stages": dict(Counter(r["stage"] for r in recs)),
        "eps_lat_mm": _pct([r["eps_lat_mm"] for r in recs]),
        "inj_mm": _pct([r["inj_mm"] for r in recs]),
        "eps_lat_bins": {b: sum(1 for r in recs if lo <= r["eps_lat_mm"] < hi) for b, lo, hi in ERR_BINS},
    }
    groups = sorted({r["group"] for r in recs})
    clusters = [str(r["cluster_id"]) for r in recs]
    ctrls = {}
    for c in ctrl_names:
        rolls = [r["roll"].get(c) for r in recs]
        ok = [bool(x and x["success"]) for x in rolls]
        ff = [bool(x and x["fail_force"]) for x in rolls]
        to = [bool(x and x["timeout"]) for x in rolls]
        done = [x for x in rolls if x]
        n, k = len(recs), int(sum(ok))
        g_rates = [float(np.mean([o for o, r in zip(ok, recs) if r["group"] == g])) for g in groups]
        tot_steps = sum(x["steps"] for x in done)
        by_bin = {}
        for b, lo, hi in ERR_BINS:
            sub = [o for o, r in zip(ok, recs) if lo <= r["eps_lat_mm"] < hi]
            by_bin[b] = {"n": len(sub), "rate": round(float(np.mean(sub)), 4) if sub else None,
                         "ci95": _wilson(int(sum(sub)), len(sub))}
        ctrls[c] = {
            "total": n, "strict": k, "success": k,
            "micro": round(k / n, 4) if n else 0.0,
            "micro_ci95_wilson": _wilson(k, n),
            "micro_ci95_cluster": _cluster_bootstrap_ci(ok, clusters),
            "macro_by_group": round(float(np.mean(g_rates)), 4) if g_rates else 0.0,
            "by_group": {g: round(r_, 4) for g, r_ in zip(groups, g_rates)},
            "by_eps_lat_bin": by_bin,
            "force_fail_rate": round(sum(ff) / n, 4) if n else 0.0,
            "force_fail_ci95_cluster": _cluster_bootstrap_ci(ff, clusters),
            "timeout_rate": round(sum(to) / n, 4) if n else 0.0,
            "fail_reasons": dict(Counter((x["reason"] if x else r["stage"]) for x, r, o in zip(rolls, recs, ok) if not o)),
            "steps_to_success": _pct([x["steps_to_success"] for x in done if x["success"]]),
            "steps_to_success_median": (float(np.median([x["steps_to_success"] for x in done if x["success"]]))
                                        if any(x["success"] for x in done) else None),
            "first_touch_step": _pct([x["first_touch_step"] for x in done if x["first_touch_step"] is not None]),
            "rule1_step_rate": round(sum(x["rule1_steps"] for x in done) / max(1, tot_steps), 4),
            "rule2_step_rate": round(sum(x["rule2_steps"] for x in done) / max(1, tot_steps), 4),
            "rule1_episode_rate": round(float(np.mean([x["rule1_steps"] > 0 for x in done])), 4) if done else None,
            "rule2_episode_rate": round(float(np.mean([x["n_retreats"] > 0 for x in done])), 4) if done else None,
            "retreats_per_episode": round(float(np.mean([x["n_retreats"] for x in done])), 3) if done else None,
            "max_f_ax_n": _pct([x["max_f_ax_n"] for x in done]),
            "max_f_lat_n": _pct([x["max_f_lat_n"] for x in done]),
            "force_n": _pct([x["max_force_n"] for x in done]),
            "ik_fails_mean": round(float(np.mean([x["ik_fails"] for x in done])), 3) if done else None,
            "f7_acceptance": {src: agreement_rates(merge_agreement([x["f7"][src] for x in done]))
                              for src in ("noisy", "true", "stop_img", "stop_rec")},
            "strict_end_rate": round(float(np.mean([x["strict_end"] for x in done])), 4) if done else None,
        }
    return {"error_summary": err_summary, "controllers": ctrls}


# ---------------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="DreamIn PiPER evaluation (no look/hover phase, no camera)")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--suites", nargs="+", choices=VALID_SUITES, required=True)
    ap.add_argument("--ctrl", action="append", default=[], help="name=spec; spec in {straight_push, <ckpt.pt>}")
    ap.add_argument("--inject-radius-mm", type=float, default=5.0)
    ap.add_argument("--hole-from", choices=("episode", "grasp"), default="episode",
                    help="board hole offset: v2 sample_hole_offset(ep_seed) (default) or the grasp's own hole")
    ap.add_argument("--steps", type=int, default=V2_STEPS)
    ap.add_argument("--u-cap", type=float, default=U_CAP)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="evenly spaced subset of N episodes per suite (smoke only)")
    ap.add_argument("--allow-test", action="store_true", help="required for test / unseen suites (final locked eval only)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.steps < 1 or args.workers < 1 or not (math.isfinite(args.u_cap) and args.u_cap > 0):
        raise ValueError("steps >= 1, workers >= 1, finite u_cap > 0 required")
    if not (math.isfinite(args.inject_radius_mm) and args.inject_radius_mm >= 0):
        raise ValueError("--inject-radius-mm must be finite >= 0")
    if not args.ctrl:
        raise ValueError("--ctrl required")
    if any(s not in ("dev", "dev_inj") for s in args.suites) and not args.allow_test:
        raise ValueError("LEAKAGE GUARD: test/unseen suites ALWAYS require --allow-test")
    names = [s.split("=", 1)[0].strip() for s in args.ctrl]
    if len(set(names)) != len(names) or any("=" not in s for s in args.ctrl):
        raise ValueError(f"--ctrl must be unique name=spec entries, got {args.ctrl}")
    root = Path(args.repo_root).resolve()
    for sp in args.ctrl:      # fail fast in the parent (protocol / act_scale guards)
        load_controller(sp, root)

    all_out = {
        "protocol": PROTOCOL, "complete": False,
        "seed": int(args.seed), "steps": int(args.steps), "u_cap_mm": float(args.u_cap), "limit": int(args.limit),
        "inject_radius_mm": float(args.inject_radius_mm), "inject_semantics": "independent_scenes_v2_plus_lateral_injection_on_eps",
        "hole_from": args.hole_from, "rot_lever_mm": float(ROT_LEVER_MM), "strict_hold_steps": int(STRICT_HOLD_STEPS),
        "act_scale": ACT_SCALE.tolist(), "box": BOX.tolist(), "controllers": args.ctrl, "diag_only": False,
        "suites": {},
    }
    out_p = Path(args.out) if Path(args.out).is_absolute() else root / args.out
    partial_p = out_p.with_suffix(".partial.json")
    t_all = time.time()
    for suite in args.suites:
        t0 = time.time()
        plan = build_piper_plan(suite, args.seed, args.inject_radius_mm, args.hole_from)
        if args.limit and args.limit < len(plan):
            idx = np.unique(np.linspace(0, len(plan) - 1, int(args.limit)).round().astype(int))
            plan = [plan[i] for i in idx]
            for j, ep in enumerate(plan):
                ep["plan_idx"] = j
        grouped: dict[str, list[dict]] = {}
        for ep in plan:
            grouped.setdefault(ep["port"], []).append(ep)
        chunk = min(5, EPISODES_PER_GRASP_BY_SUITE[suite])
        jobs = [(p, eps[o:o + chunk]) for p, eps in grouped.items() for o in range(0, len(eps), chunk)]
        merged: list[tuple[int, dict]] = []
        ex = concurrent.futures.ProcessPoolExecutor(
            max_workers=min(int(args.workers), len(jobs)), mp_context=mp.get_context("spawn"),
            initializer=_init_worker, initargs=(str(root), suite, args.ctrl, int(args.steps), float(args.u_cap)),
        )
        try:
            futs = [ex.submit(_worker_job, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                merged.extend(fut.result())
        except BaseException:
            ex.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            ex.shutdown(wait=True)
        merged.sort(key=lambda kv: kv[0])
        if [kv[0] for kv in merged] != list(range(len(plan))):
            raise RuntimeError(f"Episode index mismatch on {suite}: {len(merged)} vs {len(plan)}")
        recs = [r for _, r in merged]
        if [r["ep_id"] for r in recs] != [ep["ep_id"] for ep in plan]:
            raise RuntimeError(f"ep_id alignment mismatch on {suite}")
        summ = summarize(recs, names)
        n_exc = int(summ["error_summary"]["n_exceptions"])
        if n_exc > max(2, int(0.05 * len(plan))) or (len(plan) > 0 and n_exc >= len(plan)):
            raise RuntimeError(f"Systematic episode exceptions on {suite}: {n_exc}/{len(plan)} "
                               f"(sample={[r['reason'] for r in recs if r['stage'] == 'exception'][:3]})")
        summ["elapsed_s"] = round(time.time() - t0, 1)
        summ["episodes"] = recs
        all_out["suites"][suite] = summ
        es = summ["error_summary"]
        print(f"\n=== {suite} n={len(plan)} stages={es['stages']} {summ['elapsed_s']}s eps_lat={es['eps_lat_mm']} "
              f"inj={es['inj_mm']}", flush=True)
        for c in names:
            cs = summ["controllers"][c]
            print(f"  {c:28s} succ={cs['micro'] * 100:5.1f}% clCI={cs['micro_ci95_cluster']} "
                  f"force_fail={cs['force_fail_rate']:.3f} timeout={cs['timeout_rate']:.3f} "
                  f"t_succ50={cs['steps_to_success_median']} r1={cs['rule1_step_rate']} r2={cs['rule2_step_rate']} "
                  f"r2_ep={cs['rule2_episode_rate']} fax50={cs['max_f_ax_n'].get('p50')} ik={cs['ik_fails_mean']} "
                  f"reasons={cs['fail_reasons']}", flush=True)
            for src, rr in cs["f7_acceptance"].items():
                print(f"    F_hat vs {src:5s} force: " + "  ".join(
                    f"{rule}: n_sim={v['n_sim']} n_hat={v['n_hat']} recall={v['recall_exact']}/{v['recall_tol']} "
                    f"precision={v['precision_exact']}/{v['precision_tol']} "
                    f"ep_recall={v['recall_episode']} ep_precision={v['precision_episode']}" for rule, v in rr.items()),
                    flush=True)
        _atomic_write_json(all_out, partial_p)
    all_out["complete"] = True
    all_out["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_write_json(all_out, out_p)
    partial_p.unlink(missing_ok=True)
    print(f"\n[DONE] {out_p} in {all_out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
