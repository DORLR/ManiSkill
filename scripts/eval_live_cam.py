"""Stage 4: 100% H*-Free, 100% Zero-Skip Full-Denominator Live Camera Evaluation Suite.

Strict scientific & zero-leakage guarantees:
  1. ZERO `Expert`, ZERO `expert.run("insert")`, ZERO `H_star_true` anywhere during perception,
     hover/ready placement, or the 160-step blind control loop.
  2. Every episode starts strictly from `robot.reset(...)` -> autonomous two-stage D405 perception
     (`run_autonomous_two_stage_cam`: hardcoded workspace overview Look 1 -> autonomous 3.5 cm Look 2
     under per-episode constant hand-eye bias & 50%-80% metal-pin dropout) -> `place_at_cam_preinsert`
     (5 mm standoff strictly in camera frame) -> 160-step closed-loop control strictly in camera frame.
  3. 100% ZERO-SKIP FULL DENOMINATOR: any failure at Lift, Look 1, Look 2, `place_at_cam_preinsert`,
     or insertion is counted directly as `strict_success = False` in the full denominator (e.g., 180/180
     on `test`, 90/90 on `dev`, 100% of buildable unseen 46 `G00..G49` and 12 4-pin `F00..F11`, and 100%
     of the tight-clearance sweep).
  4. Ground-truth `diagnosis(_truth_rel(robot))` is called ONCE strictly AFTER step 160 completes.
  5. BIT-IDENTICAL PAIRED EVALUATION: `run_autonomous_two_stage_cam` + `place_at_cam_preinsert` execute
     ONCE per episode; the settled hover PhysX state is snapshotted via `get_state_dict()` and restored
     (`set_state_dict()` + `controller.reset()`) before EVERY controller (`c_idx = 0, 1, ...`), giving
     exact paired McNemar significance testing with zero order bias or cross-controller state leakage.
  6. Supports standard (`u_cap = 2.0 mm`) and gentle (`u_cap = 1.25 mm`) operating modes, locked `dev`,
     locked `test`, `unseen_g`, `unseen_f` (4-pin), `clearance` (`0.50 / 0.25 / 0.15 mm`), and `ood_err`
     (`2.0 / 3.0 / 4.0 / 5.0 / 6.0 mm` radial camera-plane OOD error) sweeps.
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

# Lock BLAS/OpenMP thread pools to 1 BEFORE importing NumPy/SciPy/OpenCV/PyTorch so both
# `--workers 1` and spawned `--workers N` workers have identical deterministic numerics and zero oversubscription.
for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thr_var] = "1"

import cv2
import numpy as np
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(ROOT / "third_party/ManiSkill/world_model/src"))

from blindins.analysis_common import load_locked_split, parse_gid  # noqa: E402
from blindins.cam_goal import (  # noqa: E402
    D405NoiseCfg,
    configure_vulkan_icd,
    local_dls_ik,
    place_at_cam_preinsert,
    run_autonomous_two_stage_cam,
)
from blindins.closed_loop_spiral import (  # noqa: E402
    ClosedLoopSpiralController,
    OpenLoopSpiralController,
    SpiralCfg,
    StraightPushController,
)
from blindins.core import BOX, HIST, MLPPolicy, U_CAP, clone_state_dict  # noqa: E402
from blindins.gen_policy import BlindChunkGenPolicy  # noqa: E402
from blindins.gru_policy import BlindGRUPolicy  # noqa: E402
from blindins.unseen_shapes import list_valid_unseen_shapes, register_unseen_4pin_shapes, set_socket_clearance_m  # noqa: E402

SUITES = ("dev", "test", "unseen_g", "unseen_f", "clearance", "ood_err")


def _resolve(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (ROOT / p)


def _atomic_write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def load_controller(
    spec: str, device: torch.device, allow_gen_cuda: bool = False, allow_v2: bool = False
) -> tuple[str, object, str]:
    """Load controller from `name=spec` string (`weights_only=True`, zero critic loaded)."""
    if "=" in spec:
        name, target = spec.split("=", 1)
    else:
        name, target = Path(spec).stem, spec
    name = name.strip()
    target = target.strip()
    if not name:
        raise ValueError(f"Empty controller name in spec {spec!r}")

    if target == "straight_push":
        return name, StraightPushController(), "scripted"
    if target == "open_spiral":
        return name, OpenLoopSpiralController(), "scripted"
    if target == "closed_spiral_default":
        return name, ClosedLoopSpiralController(SpiralCfg()), "scripted"
    if target.startswith("closed_spiral:"):
        cfg_p = _resolve(target.split(":", 1)[1])
        data = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg_d = data["best_cfg"] if "best_cfg" in data else data
        return name, ClosedLoopSpiralController(SpiralCfg(**cfg_d)), "scripted"

    ck_p = _resolve(target)
    if not ck_p.is_file():
        raise FileNotFoundError(f"Controller checkpoint not found: {ck_p}")
    ck = torch.load(ck_p, map_location="cpu", weights_only=True)
    if "policy" not in ck:
        raise KeyError(f"Checkpoint {ck_p} missing 'policy' state_dict")
    if (not allow_v2) and ck.get("protocol") == "dreamin_v2_cadfree":
        raise ValueError(
            f"Refusing to load DreamIn v2 checkpoint {ck_p} inside v1 eval_live_cam.py "
            "(v1 uses per-port pin_length rotation lever; use scripts/v2_eval_cadfree.py)"
        )
    ptype = str(ck.get("policy_type", "")).lower()
    sd = ck["policy"]
    if ptype in ("dm", "fm"):
        gen_dev = torch.device("cuda") if (allow_gen_cuda and torch.cuda.is_available()) else device
        pi = BlindChunkGenPolicy(
            method=ptype,
            chunk_horizon=int(ck.get("chunk_horizon", 8)),
            n_action_steps=int(ck.get("n_action_steps", 2)),
            cond_dim=int(ck.get("cond_dim", 256)),
            down_dims=tuple(int(d) for d in ck.get("down_dims", (64, 128, 256))),
            noise_steps=int(ck.get("noise_steps", 100)),
            inference_steps=int(ck.get("inference_steps", 16)),
        ).to(gen_dev)
        pi.load_state_dict(sd, strict=True)
        pi.eval()
        return name, pi, ptype
    if ptype == "external":
        # Baselines run with their official code in their own Python env (baselines/ext_controller.py)
        from baselines.ext_controller import ExternalController

        return name, ExternalController(ck), "external"
    if ptype == "dreamerv3":
        from blindins.dreamerv3 import DreamerV3DeployPolicy

        pi = DreamerV3DeployPolicy(cfg=ck.get("dv3_cfg")).to(device)
        pi.load_state_dict(sd, strict=True)
        pi.eval()
        return name, pi, "dreamerv3"
    if ptype == "gru" or ("gru.weight_ih" in sd):
        hdim = int(ck.get("gru_hidden", sd["gru.weight_hh"].shape[1]))
        pi = BlindGRUPolicy(hidden_dim=hdim).to(device)
        pi.load_state_dict(sd, strict=True)
        pi.eval()
        return name, pi, "gru"
    pi = MLPPolicy().to(device)
    pi.load_state_dict(sd, strict=True)
    pi.eval()
    return name, pi, "mlp"


def _run_blind_camera_rollout(
    robot,
    ctrl: object,
    ctrl_kind: str,
    H_star_cam: np.ndarray,
    R_cam: np.ndarray,
    L_mm: float,
    steps: int,
    u_cap_mm: float,
    device: torch.device,
    ep_rng_seed: int | None = None,
) -> dict:
    """Execute 100% blind `steps`-step insertion strictly in camera frame `(H_star_cam, R_cam)` (ZERO `H*`)."""
    from wm.data.outcome import diagnosis
    from wm.data.recorder import _truth_rel
    from wm.sim.geometry import pose_from_state, relative_state

    scale = np.r_[np.full(3, 1000.0), np.full(3, float(L_mm))]
    x_cam = relative_state(robot.hand_pose(), H_star_cam, R_cam) * scale
    cmd_cam = x_cam.copy()
    hist_x = [x_cam.copy()] * (HIST + 1)
    hist_xc = [cmd_cam.copy()] * (HIST + 1)

    if hasattr(ctrl, "reset"):
        if ctrl_kind in ("dm", "fm", "external") and ep_rng_seed is not None:
            ctrl.reset(1, seed=int(ep_rng_seed))
        else:
            ctrl.reset(1)

    ctrl_dev = (
        ctrl.act_scale.device
        if ctrl_kind in ("dm", "fm")
        else (device if ctrl_kind in ("gru", "mlp", "dreamerv3") else torch.device("cpu"))
    )
    ik_fails = 0
    max_force_n = 0.0
    mean_force_acc = 0.0
    base = robot.base

    for _t in range(int(steps)):
        frames = [
            np.concatenate(
                [
                    hist_x[-HIST + k],
                    hist_xc[-HIST + k] - hist_x[-HIST + k],
                    hist_xc[-HIST + k] - hist_xc[-HIST + k - 1],
                ]
            )
            for k in range(HIST)
        ]
        obs_np = np.concatenate(frames).astype(np.float32)[None, :]
        obs_t = torch.from_numpy(obs_np).to(device=ctrl_dev)
        with torch.no_grad():
            a_t, _ = ctrl.act(obs_t, noise=False)
        a = a_t.detach().cpu().numpy()[0].astype(np.float64)

        new_cmd = np.clip(cmd_cam + a, -BOX, BOX)
        lead = new_cmd - x_cam
        nl = float(np.linalg.norm(lead))
        if nl > float(u_cap_mm):
            lead *= float(u_cap_mm) / nl
        cmd_cand = x_cam + lead

        sol = local_dls_ik(robot, pose_from_state(cmd_cand / scale, H_star_cam, R_cam), robot.qpos())
        if sol is None:
            ik_fails += 1
            sol = np.array(robot.qpos(), dtype=np.float32, copy=True)
            cmd_exec = x_cam.copy()
        else:
            cmd_exec = cmd_cand

        robot._command(sol, 1)
        x_cam = relative_state(robot.hand_pose(), H_star_cam, R_cam) * scale
        cmd_cam = cmd_exec
        hist_x.append(x_cam.copy())
        hist_xc.append(cmd_exec.copy())

        # Purely physical post-step contact-force telemetry (NEVER fed to controller!)
        f_w = base.scene.get_pairwise_contact_forces(base.charger, base.receptacle)
        f_np = f_w.detach().cpu().numpy() if hasattr(f_w, "detach") else np.asarray(f_w)
        fn = float(np.linalg.norm(np.asarray(f_np, dtype=np.float64).reshape(3)))
        if fn > max_force_n:
            max_force_n = fn
        mean_force_acc += fn

    # Score strictly ONCE AFTER the entire blind rollout has finished!
    d = diagnosis(_truth_rel(robot))
    depth_end = float(d["depth_left_m"]) * 1000.0
    lat_end = float(d["lateral_m"]) * 1000.0
    ang_end = float(d["angle_deg"])
    strict = (abs(depth_end) < 1.25) and (lat_end < 2.0) and (ang_end < 4.0)
    return {
        "strict_success": bool(strict),
        "stage": "ok",
        "reason": "ok" if strict else ("panel_timeout" if depth_end >= float(L_mm) - 1.5 else "jam_or_shallow"),
        "depth_end_mm": round(depth_end, 3),
        "lat_end_mm": round(lat_end, 3),
        "ang_end_deg": round(ang_end, 3),
        "ik_fails": int(ik_fails),
        "max_force_n": round(max_force_n, 2),
        "mean_force_n": round(mean_force_acc / float(max(1, int(steps))), 2),
    }


def _build_episode_plan(
    suite: str,
    split_path: Path,
    episodes_per_grasp: int,
    clearances_mm: list[float],
    ood_radii_mm: list[float],
    seed: int,
) -> list[dict]:
    """Construct deterministic full-denominator evaluation episode plan with physically valid grasps."""
    plan: list[dict] = []

    if suite in ("dev", "test"):
        split_gids = load_locked_split(split_path)
        raw = json.loads(split_path.read_text(encoding="utf-8"))
        glist = list(raw["splits"][suite])
        for g in glist:
            gid = parse_gid(str(g["port"]), str(g["grasp"]))
            if gid not in split_gids[suite]:
                raise ValueError(f"Split integrity error: {g['grasp']} gid={gid} not in {suite}")
            base_seed = int(g["episode_seed"])
            for k in range(int(episodes_per_grasp)):
                ep_seed = (base_seed if k == 0 else (base_seed + 100_000 * k + 17)) % (1 << 32)
                plan.append({
                    "ep_id": f"{suite}_{g['grasp']}_e{k:02d}",
                    "group": str(g["port"]),
                    "port": str(g["port"]),
                    "grasp": str(g["grasp"]),
                    "ep_seed": ep_seed,
                    "pitch_deg": float(g["pitch_deg"]),
                    "grasp_pos_m": float(g["grasp_pos_m"]),
                    "clearance_m": None,
                    "cam_seed": (int(seed) * 1009 + gid * 131 + k * 17) & 0xFFFFFFFF,
                })
    elif suite == "clearance":
        split_gids = load_locked_split(split_path)
        raw = json.loads(split_path.read_text(encoding="utf-8"))
        glist = list(raw["splits"]["test"])
        for c_mm in clearances_mm:
            c_m = float(c_mm) / 1000.0
            for g in glist:
                gid = parse_gid(str(g["port"]), str(g["grasp"]))
                if gid not in split_gids["test"]:
                    raise ValueError(f"Split integrity error: {g['grasp']} gid={gid} not in test")
                base_seed = int(g["episode_seed"])
                for k in range(int(episodes_per_grasp)):
                    ep_seed = (base_seed if k == 0 else (base_seed + 100_000 * k + 17)) % (1 << 32)
                    plan.append({
                        "ep_id": f"clr_{c_mm:.2f}mm_{g['grasp']}_e{k:02d}",
                        "group": f"{c_mm:.2f}mm",
                        "port": str(g["port"]),
                        "grasp": str(g["grasp"]),
                        "ep_seed": ep_seed,
                        "pitch_deg": float(g["pitch_deg"]),
                        "grasp_pos_m": float(g["grasp_pos_m"]),
                        "clearance_m": c_m,
                        "cam_seed": (int(seed) * 1009 + gid * 131 + k * 17) & 0xFFFFFFFF,
                    })
    elif suite == "ood_err":
        split_gids = load_locked_split(split_path)
        raw = json.loads(split_path.read_text(encoding="utf-8"))
        glist = list(raw["splits"]["test"])
        for r_mm_raw in ood_radii_mm:
            r_mm = 0.0 if abs(float(r_mm_raw)) == 0.0 else float(r_mm_raw)
            r_m = r_mm / 1000.0
            r_um = int(round(r_mm * 1000.0))
            for g in glist:
                gid = parse_gid(str(g["port"]), str(g["grasp"]))
                if gid not in split_gids["test"]:
                    raise ValueError(f"Split integrity error: {g['grasp']} gid={gid} not in test")
                base_seed = int(g["episode_seed"])
                rng_ang = np.random.default_rng((int(seed) * 3001 + gid * 197 + r_um * 43) & 0xFFFFFFFF)
                # Stratified angles around [0, 2*pi) (covers all 4 quadrants uniformly when episodes_per_grasp >= 4)
                n_ep = int(episodes_per_grasp)
                phi0 = float(rng_ang.uniform(0.0, 2.0 * math.pi))
                for k in range(n_ep):
                    ep_seed = (base_seed if k == 0 else (base_seed + 100_000 * k + 17)) % (1 << 32)
                    theta = (phi0 + (2.0 * math.pi * (k + float(rng_ang.uniform(0.0, 1.0)))) / float(n_ep)) % (2.0 * math.pi)
                    plan.append({
                        "ep_id": f"ood_{r_mm:.1f}mm_{g['grasp']}_e{k:02d}",
                        "group": f"{r_mm:.1f}mm",
                        "port": str(g["port"]),
                        "grasp": str(g["grasp"]),
                        "ep_seed": ep_seed,
                        "pitch_deg": float(g["pitch_deg"]),
                        "grasp_pos_m": float(g["grasp_pos_m"]),
                        "clearance_m": None,
                        "ood_radius_m": r_m,
                        "ood_theta_rad": float(theta),
                        "cam_seed": (int(seed) * 1009 + gid * 131 + k * 17) & 0xFFFFFFFF,
                    })
    elif suite in ("unseen_g", "unseen_f"):
        from mani_skill.envs.tasks.tabletop.wminsertion_v2 import ports
        from wm.env.sampling import CONDITIONS, sample_grasp

        cond_names = list(CONDITIONS)
        if not cond_names:
            raise RuntimeError("Empty wm.env.sampling.CONDITIONS")
        valid_shapes = list_valid_unseen_shapes(include_4pin=(suite == "unseen_f"))
        shapes = [s for s in valid_shapes if s.startswith("G" if suite == "unseen_g" else "F")]
        if not shapes:
            raise RuntimeError(f"No valid unseen shapes found for suite {suite}")
        rng = np.random.default_rng((int(seed) + (111 if suite == "unseen_g" else 222)) & 0xFFFFFFFF)
        for s_idx, sh in enumerate(shapes):
            spec = ports.get_port_spec(sh)
            hx_m = float(spec.housing_half_size_m[0])
            g_min_m = max(-2.0 * hx_m + 0.008, -0.032)
            g_max_m = -0.008
            for k in range(int(episodes_per_grasp)):
                ep_seed = int(rng.integers(1_000_000, 900_000_000))
                cond_name = cond_names[(s_idx + k) % len(cond_names)]
                pitch_deg, grasp_pos_m = sample_grasp(rng, cond_name)
                grasp_pos_m = float(np.clip(grasp_pos_m, g_min_m, g_max_m))
                plan.append({
                    "ep_id": f"{suite}_{sh}_e{k:02d}",
                    "group": sh,
                    "port": sh,
                    "grasp": f"{sh}_e{k:02d}",
                    "ep_seed": ep_seed,
                    "pitch_deg": float(pitch_deg),
                    "grasp_pos_m": grasp_pos_m,
                    "clearance_m": None,
                    "cam_seed": (int(seed) * 2027 + s_idx * 97 + k * 31) & 0xFFFFFFFF,
                })
    else:
        raise ValueError(f"Unsupported suite {suite!r}")

    for i, ep in enumerate(plan):
        ep["plan_idx"] = i
    return plan


def _mcnemar_exact_p(a_ok: list[bool], b_ok: list[bool]) -> dict:
    """Two-sided exact binomial McNemar test computed in log-space (overflow-safe for any N)."""
    if len(a_ok) != len(b_ok):
        raise ValueError("Paired arrays must have identical length")
    b01 = sum(1 for a, b in zip(a_ok, b_ok) if (not a) and b)
    b10 = sum(1 for a, b in zip(a_ok, b_ok) if a and (not b))
    n_disc = b01 + b10
    if n_disc == 0:
        p = 1.0
    else:
        k = min(b01, b10)
        log2_n = n_disc * math.log(2.0)
        lg_n = math.lgamma(n_disc + 1)
        tail = sum(math.exp(lg_n - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) - log2_n) for i in range(k + 1))
        p = min(1.0, 2.0 * tail)
    return {"b10_a_only": b10, "b01_b_only": b01, "n_discordant": n_disc, "p_exact": round(float(p), 6)}


def _summarize_controller(records: list[dict], groups: list[str], suite: str) -> dict:
    n_total = len(records)
    n_strict = sum(1 for r in records if r["strict_success"])
    by_group: dict[str, dict] = {}
    raw_rates: list[float] = []
    for g in groups:
        sub = [r for r in records if r["group"] == g]
        n_g = len(sub)
        st_g = sum(1 for r in sub if r["strict_success"])
        rate_raw = float(st_g) / float(n_g) if n_g > 0 else 0.0
        entry: dict = {
            "strict": st_g,
            "total": n_g,
            "rate": round(rate_raw, 4),
        }
        if suite in ("clearance", "ood_err"):
            port_rates = []
            by_p = {}
            for p_code in "ABCD":
                psub = [r for r in sub if r["port"] == p_code]
                if psub:
                    pr = float(sum(1 for r in psub if r["strict_success"])) / float(len(psub))
                    port_rates.append(pr)
                    by_p[p_code] = round(pr, 4)
            port_macro_raw = float(np.mean(port_rates)) if port_rates else 0.0
            entry["port_macro_rate"] = round(port_macro_raw, 4)
            entry["by_port"] = by_p
            raw_rates.append(port_macro_raw)
        else:
            raw_rates.append(rate_raw)
        by_group[g] = entry

    macro = float(np.mean(raw_rates)) if raw_rates else 0.0
    fail_reasons = Counter(r["reason"] for r in records if not r["strict_success"])
    forces = [r["max_force_n"] for r in records if r.get("max_force_n") is not None]
    ik_f = [r["ik_fails"] for r in records if r.get("ik_fails") is not None]
    return {
        "strict": n_strict,
        "total": n_total,
        "micro_rate": round(float(n_strict) / float(n_total), 4) if n_total > 0 else 0.0,
        "macro_rate": round(macro, 4),
        "by_group": by_group,
        "fail_reasons": dict(fail_reasons),
        "max_force_p50_n": round(float(np.median(forces)), 2) if forces else None,
        "max_force_p90_n": round(float(np.quantile(forces, 0.90)), 2) if forces else None,
        "ik_fail_steps_mean": round(float(np.mean(ik_f)), 3) if ik_f else None,
    }


def _fail_record(ep: dict, stage: str, reason: str) -> dict:
    rec = {
        "ep_id": ep["ep_id"],
        "group": ep["group"],
        "port": ep["port"],
        "grasp": ep["grasp"],
        "strict_success": False,
        "stage": stage,
        "reason": reason,
        "hover_err_mm": None,
        "depth_end_mm": None,
        "lat_end_mm": None,
        "ang_end_deg": None,
        "ik_fails": None,
        "max_force_n": None,
        "mean_force_n": None,
    }
    if ep.get("ood_radius_m") is not None:
        rec["ood_radius_mm"] = round(float(ep["ood_radius_m"]) * 1000.0, 3)
        rec["ood_theta_rad"] = round(float(ep["ood_theta_rad"]), 4)
    return rec


def _run_chunk(
    port: str,
    clearance_m: float | None,
    ep_list: list[dict],
    controllers: list[tuple[str, object, str]],
    noise_cfg: D405NoiseCfg,
    steps: int,
    u_cap: float,
    device: torch.device,
    progress_cb=None,
) -> tuple[dict[str, list[tuple[int, dict]]], Counter]:
    """Run all episodes for a single `(port, clearance_m)` chunk with bit-identical paired controller evaluation."""
    from wm.env.robot import Robot

    ctrl_names = [c[0] for c in controllers]
    chunk_results: dict[str, list[tuple[int, dict]]] = {name: [] for name in ctrl_names}
    chunk_stages = Counter()

    robot = None
    try:
        robot = Robot(port)
        if clearance_m is not None:
            set_socket_clearance_m(robot, float(clearance_m))
        L_m = float(robot.port_spec.pin_length_m)
        L_mm = L_m * 1000.0
        for ep in ep_list:
            p_idx = int(ep["plan_idx"])
            robot.reset(int(ep["ep_seed"]), float(ep["pitch_deg"]), float(ep["grasp_pos_m"]))
            if clearance_m is not None:
                if (
                    abs(float(robot.base.port_spec.clearance_m) - float(clearance_m)) > 1e-9
                    or abs(float(robot.port_spec.clearance_m) - float(clearance_m)) > 1e-9
                ):
                    raise RuntimeError(
                        f"Clearance drift after robot.reset: expected {clearance_m}, "
                        f"got base={robot.base.port_spec.clearance_m}, robot={robot.port_spec.clearance_m}"
                    )

            # Step 1: Autonomous two-stage H*-free camera perception ONCE per episode
            rng_cam = np.random.default_rng(int(ep["cam_seed"]))
            est = run_autonomous_two_stage_cam(robot, rng_cam, noise_cfg=noise_cfg)
            cam_stage = str(est.get("stage", "failed"))

            if not est.get("ok"):
                chunk_stages[cam_stage] += 1
                rsn = str(est.get("reason", cam_stage))
                for cname in ctrl_names:
                    chunk_results[cname].append((p_idx, _fail_record(ep, cam_stage, rsn)))
                if progress_cb is not None:
                    progress_cb(ep, False)
                continue

            H_star_cam = np.asarray(est["H_star_cam"], dtype=np.float64).copy()
            axis_cam = np.asarray(est["axis_cam"], dtype=np.float64)
            R_cam = np.asarray(est["R_cam"], dtype=np.float64)

            # Optional OOD hand-eye / camera lateral bias strictly in camera faceplate plane (ZERO H*!)
            ood_r_m = ep.get("ood_radius_m")
            if ood_r_m is not None and float(ood_r_m) > 0.0:
                ood_th = float(ep["ood_theta_rad"])
                dy_m = float(ood_r_m) * math.cos(ood_th)
                dz_m = float(ood_r_m) * math.sin(ood_th)
                H_star_cam[:3, 3] = H_star_cam[:3, 3] + dy_m * R_cam[:, 1] + dz_m * R_cam[:, 2]

            # Step 2: Autonomous 5 mm pre-insert hover placement ONCE per episode (strictly camera frame)
            ok_place, hover_err_mm = place_at_cam_preinsert(
                robot, H_star_cam, axis_cam, L_m, hover_gap_m=0.005, approach_gap_m=0.015
            )
            if not ok_place:
                chunk_stages["place_fail"] += 1
                for cname in ctrl_names:
                    chunk_results[cname].append((p_idx, _fail_record(ep, "ready_move", "place_fail")))
                if progress_cb is not None:
                    progress_cb(ep, False)
                continue
            chunk_stages["ok"] += 1

            # Step 3: Snapshot settled hover PhysX state -> restore bit-identically before EVERY controller!
            snap_placed = clone_state_dict(robot.env.unwrapped.get_state_dict())
            ep_rng_seed = ((int(ep["ep_seed"]) * 1000003) ^ (int(ep["cam_seed"]) * 9176)) & 0x7FFFFFFF
            first_ok = False
            for c_i, (cname, ctrl, ckind) in enumerate(controllers):
                robot.env.unwrapped.set_state_dict(clone_state_dict(snap_placed))
                robot.base.agent.controller.reset()
                roll = _run_blind_camera_rollout(
                    robot,
                    ctrl,
                    ckind,
                    H_star_cam,
                    R_cam,
                    L_mm,
                    int(steps),
                    float(u_cap),
                    device,
                    ep_rng_seed=ep_rng_seed,
                )
                roll.update({
                    "ep_id": ep["ep_id"],
                    "group": ep["group"],
                    "port": ep["port"],
                    "grasp": ep["grasp"],
                    "hover_err_mm": round(float(hover_err_mm), 3),
                })
                if ood_r_m is not None:
                    roll["ood_radius_mm"] = round(float(ood_r_m) * 1000.0, 3)
                    roll["ood_theta_rad"] = round(float(ep["ood_theta_rad"]), 4)
                chunk_results[cname].append((p_idx, roll))
                if c_i == 0:
                    first_ok = bool(roll["strict_success"])
            if progress_cb is not None:
                progress_cb(ep, first_ok)
    finally:
        if robot is not None:
            in_exc = sys.exc_info()[0] is not None
            try:
                robot.env.close()
            except Exception as close_exc:
                if in_exc:
                    print(f"[WARN] robot.env.close() failed during unwind: {close_exc}", file=sys.stderr, flush=True)
                else:
                    raise

    return chunk_results, chunk_stages


_EVAL_WORKER_CTX: dict = {}


def _init_eval_worker(
    suite: str,
    ctrl_specs: list[str],
    noise_enabled: bool,
    steps: int,
    u_cap: float,
    vk_icd: str | None,
) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    configure_vulkan_icd(ROOT, vk_icd)
    if suite == "unseen_f":
        register_unseen_4pin_shapes()
    elif suite == "unseen_g":
        register_unseen_4pin_shapes(n_4pin=0)
    dev = torch.device("cpu")
    _EVAL_WORKER_CTX["controllers"] = [load_controller(sp, dev, allow_gen_cuda=True) for sp in ctrl_specs]
    _EVAL_WORKER_CTX["noise_cfg"] = D405NoiseCfg(enabled=bool(noise_enabled))
    _EVAL_WORKER_CTX["steps"] = int(steps)
    _EVAL_WORKER_CTX["u_cap"] = float(u_cap)
    _EVAL_WORKER_CTX["device"] = dev


def _eval_worker_job(job: tuple[str, float | None, list[dict]]) -> tuple[dict[str, list[tuple[int, dict]]], dict[str, int]]:
    port, clearance_m, ep_list = job
    res, stages = _run_chunk(
        port=port,
        clearance_m=clearance_m,
        ep_list=ep_list,
        controllers=_EVAL_WORKER_CTX["controllers"],
        noise_cfg=_EVAL_WORKER_CTX["noise_cfg"],
        steps=_EVAL_WORKER_CTX["steps"],
        u_cap=_EVAL_WORKER_CTX["u_cap"],
        device=_EVAL_WORKER_CTX["device"],
        progress_cb=None,
    )
    return res, dict(stages)


def main() -> None:
    ap = argparse.ArgumentParser(description="100% H*-free, 100% zero-skip live D405 camera evaluation")
    ap.add_argument("--suite", choices=SUITES, required=True)
    ap.add_argument("--controllers", nargs="+", required=True, help="List of `name=spec` controllers")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--episodes-per-grasp", type=int, default=15)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--u-cap", type=float, default=U_CAP, help="Compliance lead cap in mm (2.0 standard, 1.25 gentle)")
    ap.add_argument("--clearances-mm", nargs="+", type=float, default=[0.50, 0.25, 0.15])
    ap.add_argument("--ood-radii-mm", nargs="+", type=float, default=[2.0, 3.0, 4.0, 5.0, 6.0])
    ap.add_argument("--no-noise", action="store_true", help="Disable D405 noise (diagnostic ablation only)")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--workers", type=int, default=1, help="Parallel SAPIEN Vulkan evaluation workers (e.g. 4)")
    ap.add_argument("--vk-icd", type=str, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.episodes_per_grasp < 1 or args.steps < 1 or args.workers < 1 or not (math.isfinite(args.u_cap) and args.u_cap > 0.0):
        raise ValueError("Invalid episodes-per-grasp, steps, workers, or u-cap")
    if args.suite == "clearance":
        if not args.clearances_mm:
            raise ValueError("--clearances-mm must be non-empty for clearance suite")
        labels = []
        for c_mm in args.clearances_mm:
            if not (math.isfinite(c_mm) and 0.05 <= float(c_mm) <= 2.0):
                raise ValueError(f"Clearance {c_mm} mm out of valid range [0.05, 2.0] mm")
            labels.append(f"{c_mm:.2f}mm")
        if len(set(labels)) != len(labels):
            raise ValueError(f"Duplicate clearance labels in --clearances-mm: {labels}")
    if args.suite == "ood_err":
        if not args.ood_radii_mm:
            raise ValueError("--ood-radii-mm must be non-empty for ood_err suite")
        norm_radii = []
        labels = []
        for r_mm_raw in args.ood_radii_mm:
            if not (math.isfinite(r_mm_raw) and 0.0 <= float(r_mm_raw) <= 10.0):
                raise ValueError(f"OOD radius {r_mm_raw} mm out of valid range [0.0, 10.0] mm")
            r_mm = 0.0 if abs(float(r_mm_raw)) == 0.0 else float(r_mm_raw)
            norm_radii.append(r_mm)
            labels.append(f"{r_mm:.1f}mm")
        if len(set(labels)) != len(labels):
            raise ValueError(f"Duplicate OOD radius labels in --ood-radii-mm: {labels}")
        args.ood_radii_mm = norm_radii

    configure_vulkan_icd(ROOT, args.vk_icd)
    noise_cfg = D405NoiseCfg(enabled=not args.no_noise)
    # Single-step B=1 inference on CPU avoids per-step GPU sync and eliminates multi-worker CUDA VRAM overhead
    device = torch.device("cpu")

    # Validate controller specs upfront before importing ManiSkill/SAPIEN or spawning Vulkan workers
    # Keep multi-worker upfront validation strictly on CPU so the parent process allocates zero CUDA VRAM.
    controllers_main = [load_controller(sp, device, allow_gen_cuda=(int(args.workers) == 1)) for sp in args.controllers]
    ctrl_names = [c[0] for c in controllers_main]
    if len(set(ctrl_names)) != len(ctrl_names):
        raise ValueError(f"Duplicate controller names: {ctrl_names}")

    split_path = _resolve(args.split)
    out_path = _resolve(args.out)
    plan = _build_episode_plan(
        args.suite,
        split_path,
        int(args.episodes_per_grasp),
        list(args.clearances_mm),
        list(args.ood_radii_mm),
        int(args.seed),
    )
    if not plan:
        raise RuntimeError(f"Episode plan is empty for suite {args.suite!r}")

    grouped: dict[tuple[str, float | None], list[dict]] = {}
    for ep in plan:
        grouped.setdefault((ep["port"], ep["clearance_m"]), []).append(ep)

    indexed_by_ctrl: dict[str, list[tuple[int, dict]]] = {name: [] for name in ctrl_names}
    cam_stage_counts = Counter()
    t0 = time.time()
    done_eps = 0
    c0_strict = 0
    total_eps = len(plan)

    if int(args.workers) == 1:
        def _on_ep(ep: dict, ok0: bool) -> None:
            nonlocal done_eps, c0_strict
            done_eps += 1
            if ok0:
                c0_strict += 1
            if done_eps % 10 == 0 or done_eps == total_eps:
                print(
                    f"[{args.suite} | {done_eps:3d}/{total_eps:3d}] {ep['ep_id']} "
                    f"{ctrl_names[0]}={c0_strict}/{done_eps} ({100.0 * c0_strict / done_eps:.1f}%) "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

        for (port, clearance_m), ep_list in grouped.items():
            res, st = _run_chunk(
                port=port,
                clearance_m=clearance_m,
                ep_list=ep_list,
                controllers=controllers_main,
                noise_cfg=noise_cfg,
                steps=int(args.steps),
                u_cap=float(args.u_cap),
                device=device,
                progress_cb=_on_ep,
            )
            cam_stage_counts.update(st)
            for cname in ctrl_names:
                indexed_by_ctrl[cname].extend(res[cname])
    else:
        del controllers_main
        # Split large port groups into balanced <=15-episode chunks so workers stay evenly saturated
        jobs: list[tuple[str, float | None, list[dict]]] = []
        max_chunk = 15
        for (port, clearance_m), ep_list in grouped.items():
            for off in range(0, len(ep_list), max_chunk):
                jobs.append((port, clearance_m, ep_list[off : off + max_chunk]))
        n_workers = min(int(args.workers), len(jobs))
        ctx = mp.get_context("spawn")
        ex = concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_init_eval_worker,
            initargs=(args.suite, list(args.controllers), not args.no_noise, int(args.steps), float(args.u_cap), args.vk_icd),
        )
        try:
            futs = [ex.submit(_eval_worker_job, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                res, st = fut.result()
                cam_stage_counts.update(st)
                n_chunk = len(res[ctrl_names[0]])
                done_eps += n_chunk
                c0_strict += sum(1 for _, rec in res[ctrl_names[0]] if rec["strict_success"])
                for cname in ctrl_names:
                    indexed_by_ctrl[cname].extend(res[cname])
                print(
                    f"[{args.suite} | {done_eps:3d}/{total_eps:3d}] "
                    f"{ctrl_names[0]}={c0_strict}/{done_eps} ({100.0 * c0_strict / done_eps:.1f}%) "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
        except BaseException:
            ex.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            ex.shutdown(wait=True)

    results_by_ctrl: dict[str, list[dict]] = {}
    expected_ep_ids = [ep["ep_id"] for ep in plan]
    for cname in ctrl_names:
        pairs = sorted(indexed_by_ctrl[cname], key=lambda kv: kv[0])
        if len(pairs) != total_eps or [kv[0] for kv in pairs] != list(range(total_eps)):
            raise RuntimeError(f"Episode index integrity mismatch for controller {cname}")
        recs = [kv[1] for kv in pairs]
        if [r["ep_id"] for r in recs] != expected_ep_ids:
            raise RuntimeError(f"Episode ID alignment mismatch for controller {cname}")
        results_by_ctrl[cname] = recs

    groups = list(dict.fromkeys(ep["group"] for ep in plan))
    summaries = {cname: _summarize_controller(results_by_ctrl[cname], groups, args.suite) for cname in ctrl_names}

    mcnemar_vs_first: dict[str, dict] = {}
    if len(ctrl_names) >= 2:
        ref = ctrl_names[0]
        ref_ok = [r["strict_success"] for r in results_by_ctrl[ref]]
        for other in ctrl_names[1:]:
            oth_ok = [r["strict_success"] for r in results_by_ctrl[other]]
            mcnemar_vs_first[f"{ref}_vs_{other}"] = _mcnemar_exact_p(ref_ok, oth_ok)

    payload = {
        "suite": args.suite,
        "u_cap_mm": float(args.u_cap),
        "steps": int(args.steps),
        "noise_enabled": not args.no_noise,
        "total_episodes": total_eps,
        "zero_skip_full_denominator": True,
        "cam_stage_counts": dict(sorted(cam_stage_counts.items())),
        "summaries": summaries,
        "mcnemar_vs_first": mcnemar_vs_first,
        "episodes": results_by_ctrl,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if args.suite == "ood_err":
        payload["ood_radii_mm"] = [float(r) for r in args.ood_radii_mm]
    elif args.suite == "clearance":
        payload["clearances_mm"] = [float(c) for c in args.clearances_mm]
    _atomic_write_json(payload, out_path)
    print(f"=== EVAL COMPLETE ({args.suite}, u_cap={args.u_cap}mm, N={total_eps}) -> {out_path} ===", flush=True)
    for cname in ctrl_names:
        sm = summaries[cname]
        print(
            f"  {cname:24s} | micro={100.0 * sm['micro_rate']:5.1f}% ({sm['strict']:3d}/{sm['total']:3d}) "
            f"| macro={100.0 * sm['macro_rate']:5.1f}% | fails={sm['fail_reasons']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
