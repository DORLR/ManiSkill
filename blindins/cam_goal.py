"""Two-stage autonomous `H*`-free wrist D405 visual goal estimator & `CameraErrorBank`.

100% free of `H*`, `expert`, simulator actor poses, segmentation (`fr.seg`), and neural backbones.
Uses ONLY raw `640x480` wrist D405 depth frames + measured joint encoders `qpos` / `FK(qpos)` + CAD `PortSpec`:

Stage 1 — Fixed Workspace Overview (`estimate_board_coarse_from_overview`):
  - After `robot.reset`, lifts vertically in world `+Z` from proprioceptive `FK(qpos)` (checked kinematic lift)
    and moves ONLY to hardcoded fixed workspace overview TCP poses (`FIXED_OVERVIEW_TCP_POSES`) pitched so the
    entire tabletop receptacle spawn zone projects into the unoccluded upper-left half of the D405 frustum.
  - Captures 1 noisy D405 depth frame, excludes hand/plug (`||p_hand|| <= 10.5 cm`) and tabletop (`z_world <= 2.2 cm`),
    and fits the front-most vertical socket board `(p_board_coarse, n_coarse)` via RANSAC + SVD.

Stage 2 — Autonomous 3.5 cm Close-Up (`estimate_cam_goal`):
  - Moves autonomously to `3.5 cm` nominal pin-tip standoff (`-16 mm` vertical sightline offset so the held plug
    never occludes socket apertures across `[-60, -20] deg` pitch and `+-20 mm` hole offsets) using fixed preset
    wrist pitches (`-45/-42/-48 deg` — zero `H*`!).
  - Captures 1 noisy `640x480` D405 depth frame sharing the SAME per-episode constant hand-eye calibration bias
    as Stage 1, plus fresh per-frame D405 stereo/bias/quantization/edge noise AND 50%-80% specular metal-pin
    depth dropout (isolated in 3D via board-plane exclusion + parallel-jaw housing width invariant).
  - Solves `(axis_cam, R_cam, p_hole_cam)` via depth-void ray-plane CAD template matching (with oblique tunnel-rim
    grazing compensation and per-pin non-occlusion verification) and registers `T_hand_to_plug` via full CAD
    box-union SDF + pose-invariant outer-housing distal shoulder anchor + parallel-jaw regularized 6-DoF fit.
"""
from __future__ import annotations

import ctypes
import json
import math
import operator
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.signal import fftconvolve
from scipy.spatial.transform import Rotation

DEPTH_MIN_M = 0.070        # RealSense D405 minimum range (70 mm)
DEPTH_MAX_M = 0.500        # RealSense D405 close-range cutoff (500 mm)
DEPTH_UNIT_M = 1e-4        # D405 depth unit (0.1 mm)
SAPIEN_PIXEL_CENTER = 0.5  # Verified <= 0.0005 mm on SAPIEN Vulkan Position buffer

# Nominal Panda wrist-camera mount translation in TCP frame (used ONLY to define constant FIXED_OVERVIEW_TCP_POSES)
_NOMINAL_P_TCP_CAM = np.array([0.0465, -0.0200, -0.0674], dtype=np.float64)


def _port_axes_np(axis: np.ndarray) -> np.ndarray:
    """Pure-NumPy port axes `[e_x, e_y, e_z]` matching `wm.sim.geometry.port_axes` without SAPIEN/mplib imports."""
    ex = np.asarray(axis, dtype=np.float64)
    n_ex = float(np.linalg.norm(ex))
    if n_ex < 1e-12:
        raise ValueError("Zero-norm axis in _port_axes_np")
    ex = ex / n_ex
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ez = up - float(np.dot(up, ex)) * ex
    n_ez = float(np.linalg.norm(ez))
    if n_ez < 1e-12:
        raise ValueError("Axis collinear with world +Z in _port_axes_np")
    ez = ez / n_ez
    ey = np.cross(ez, ex)
    return np.stack([ex, ey, ez], axis=1)


def _build_fixed_overview_tcp_pose(cam_pos_w: tuple[float, float, float], pitch_down_deg: float, yaw_deg: float) -> np.ndarray:
    """Construct a constant 4x4 TCP pose in world frame viewing the tabletop workspace (zero scene dependence)."""
    th = math.radians(float(pitch_down_deg))
    yw = math.radians(float(yaw_deg))
    cy, sy = math.cos(yw), math.sin(yw)
    ct, st = math.cos(th), math.sin(th)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_tcp = Rz @ np.array([[st, 0.0, ct], [0.0, -1.0, 0.0], [ct, 0.0, -st]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_tcp
    T[:3, 3] = np.asarray(cam_pos_w, dtype=np.float64) - R_tcp @ _NOMINAL_P_TCP_CAM
    return T


# Hardcoded fixed workspace overview TCP poses (pitched ~50 deg down with slight lateral offset so the
# receptacle board projects cleanly into the unoccluded upper-left D405 quadrant above the held plug).
FIXED_OVERVIEW_TCP_POSES: tuple[np.ndarray, ...] = (
    _build_fixed_overview_tcp_pose((-0.135, +0.035, 0.255), pitch_down_deg=50.0, yaw_deg=-9.0),
    _build_fixed_overview_tcp_pose((-0.135, -0.035, 0.255), pitch_down_deg=50.0, yaw_deg=9.0),
    _build_fixed_overview_tcp_pose((-0.135, 0.000, 0.260), pitch_down_deg=50.0, yaw_deg=0.0),
)

CLOSEUP_STANDOFF_M = 0.035          # 3.5 cm nominal pin-tip standoff for Look 2
CLOSEUP_NOMINAL_GRASP_M = 0.020     # Fixed mid-range housing grasp offset (20 mm)
CLOSEUP_Z_OFFSET_M = -0.016         # -16 mm vertical offset keeps held plug below camera-to-hole sightline
CLOSEUP_PITCH_CANDIDATES_DEG: tuple[float, ...] = (-45.0, -42.0, -48.0)


def configure_vulkan_icd(repo_root: Path, explicit_icd: str | None = None) -> str:
    """Ensure VK_ICD_FILENAMES points to a working EGL/Vulkan ICD BEFORE importing sapien/wm."""
    if explicit_icd:
        parts = [str(Path(p).expanduser().resolve()) for p in explicit_icd.split(os.pathsep) if p]
        if not parts:
            raise ValueError(f"Empty --vk-icd value: {explicit_icd!r}")
        for resolved in parts:
            if not os.path.isfile(resolved):
                raise FileNotFoundError(f"VK ICD file not found: {resolved}")
        joined = os.pathsep.join(parts)
        os.environ["VK_ICD_FILENAMES"] = joined
        return joined

    cur = os.environ.get("VK_ICD_FILENAMES", "").strip()
    if cur:
        entries = [p for p in cur.split(os.pathsep) if p]
        if entries and all(os.path.isfile(p) for p in entries):
            return cur

    for rel in ("egl_nvidia_icd.json", "logs/nvidia_egl_icd.json"):
        candidate = Path(repo_root) / rel
        if candidate.is_file():
            os.environ["VK_ICD_FILENAMES"] = str(candidate)
            return str(candidate)

    candidate = Path(repo_root) / "egl_nvidia_icd.json"
    try:
        lib = ctypes.CDLL("libEGL_nvidia.so.0")
        fn = getattr(lib, "vk_icdGetInstanceProcAddr", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            fn.restype = ctypes.c_void_p
            if fn(None, b"vkCreateInstance"):
                candidate.parent.mkdir(parents=True, exist_ok=True)
                tmp = candidate.with_name(f"{candidate.stem}.{os.getpid()}.tmp")
                tmp.write_text(
                    json.dumps(
                        {
                            "file_format_version": "1.0.1",
                            "ICD": {"library_path": "libEGL_nvidia.so.0", "api_version": "1.4.329"},
                        },
                        indent=4,
                    )
                )
                os.replace(tmp, candidate)
                os.environ["VK_ICD_FILENAMES"] = str(candidate)
                return str(candidate)
    except OSError as exc:
        print(f"[cam_goal] EGL Vulkan ICD auto-setup skipped: {exc}", file=sys.stderr, flush=True)

    for sys_icd in ("/etc/vulkan/icd.d/nvidia_icd.json", "/usr/share/vulkan/icd.d/nvidia_icd.json"):
        if os.path.isfile(sys_icd):
            os.environ["VK_ICD_FILENAMES"] = sys_icd
            return sys_icd
    return cur


@dataclass(frozen=True)
class D405NoiseCfg:
    """Realistic Intel RealSense D405 depth noise + per-episode constant hand-eye bias + pin dropout."""

    enabled: bool = True
    sigma_z_at_10cm_m: float = 0.00022     # ~0.22 mm at 10 cm, scales quadratically with range z^2
    frame_bias_std_m: float = 0.00015      # 0.15 mm per-frame stereo depth bias
    edge_grad_thresh_m: float = 0.005      # 5 mm local discontinuity triggers edge dropout
    edge_drop_prob: float = 0.35
    speckle_drop_prob: float = 0.015
    # Per-episode constant hand-eye calibration residual (drawn ONCE per episode, shared across Look 1 & Look 2)
    hand_eye_rot_min_deg: float = 0.30
    hand_eye_rot_max_deg: float = 0.50
    hand_eye_trans_min_mm: float = 0.30
    hand_eye_trans_max_mm: float = 0.60
    # Specular thin metal-pin depth dropout stress test (wipes 50%..80% of foreground thin-pin pixels)
    pin_dropout_enabled: bool = True
    pin_drop_min_frac: float = 0.50
    pin_drop_max_frac: float = 0.80

    def __post_init__(self) -> None:
        if self.sigma_z_at_10cm_m < 0.0 or self.frame_bias_std_m < 0.0 or self.edge_grad_thresh_m < 0.0:
            raise ValueError("D405NoiseCfg standard deviations and edge_grad_thresh_m must be >= 0")
        if not (0.0 <= self.edge_drop_prob <= 1.0 and 0.0 <= self.speckle_drop_prob <= 1.0):
            raise ValueError("D405NoiseCfg drop probabilities must lie in [0, 1]")
        if not (0.0 <= self.hand_eye_rot_min_deg <= self.hand_eye_rot_max_deg):
            raise ValueError("Invalid hand_eye_rot_min/max_deg")
        if not (0.0 <= self.hand_eye_trans_min_mm <= self.hand_eye_trans_max_mm):
            raise ValueError("Invalid hand_eye_trans_min/max_mm")
        if not (0.0 <= self.pin_drop_min_frac <= self.pin_drop_max_frac <= 1.0):
            raise ValueError("pin_drop_min_frac/max_frac must satisfy 0 <= min <= max <= 1")


@dataclass
class FullD405Frame:
    """Full 640x480 wrist D405 depth frame (zero segmentation, zero simulator truth)."""

    depth_m: np.ndarray        # (H, W) float64 depth in metres (0.0 = invalid / outside [70, 500] mm)
    K: np.ndarray              # (3, 3) full-frame intrinsics
    cam_T_world: np.ndarray    # (4, 4) world -> camera (OpenCV) from FK + hand-eye mount
    hand: np.ndarray           # (4, 4) TCP pose in world frame from FK(qpos)
    qpos: np.ndarray           # (9,) measured joint angles (7 arm + 2 finger joints)


def sample_episode_hand_eye_bias(rng: np.random.Generator, cfg: D405NoiseCfg) -> np.ndarray:
    """Sample a constant per-episode 4x4 hand-eye mount bias `B` (`cam_T_world_calib = B @ cam_T_world_true`)."""
    B = np.eye(4, dtype=np.float64)
    if not cfg.enabled:
        return B

    if cfg.hand_eye_rot_max_deg > 0.0:
        u_r = rng.normal(size=3)
        n_r = float(np.linalg.norm(u_r))
        u_r = (u_r / n_r) if n_r > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        ang_rad = math.radians(float(rng.uniform(cfg.hand_eye_rot_min_deg, cfg.hand_eye_rot_max_deg)))
        B[:3, :3] = Rotation.from_rotvec(u_r * ang_rad).as_matrix()

    if cfg.hand_eye_trans_max_mm > 0.0:
        u_t = rng.normal(size=3)
        n_t = float(np.linalg.norm(u_t))
        u_t = (u_t / n_t) if n_t > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        tr_m = float(rng.uniform(cfg.hand_eye_trans_min_mm, cfg.hand_eye_trans_max_mm)) * 1e-3
        B[:3, 3] = u_t * tr_m
    return B


def capture_full_d405_depth(robot) -> FullD405Frame:
    """Capture full native 640x480 float depth from SAPIEN's wrist D405 twin camera (zero truth/seg)."""
    _, comp = robot._camera()
    twin = getattr(robot, "_twin", None)
    if twin is None or getattr(twin, "entity", None) is not comp.entity:
        robot._attach_twin()
        twin = getattr(robot, "_twin", None)
        if twin is None:
            raise RuntimeError("Failed to attach wrist D405 twin camera before capture_full_d405_depth")
    robot.base.scene.update_render()
    twin.take_picture()
    depth_m = -np.asarray(twin.get_picture("Position"))[..., 2].astype(np.float64)
    depth_m[~np.isfinite(depth_m) | (depth_m < DEPTH_MIN_M) | (depth_m > DEPTH_MAX_M)] = 0.0
    ext = np.eye(4, dtype=np.float64)
    ext[:3, :] = np.asarray(twin.get_extrinsic_matrix(), dtype=np.float64)
    K = np.asarray(twin.get_intrinsic_matrix(), dtype=np.float64).copy()
    return FullD405Frame(
        depth_m=depth_m,
        K=K,
        cam_T_world=ext,
        hand=robot.hand_pose(),
        qpos=robot.qpos(),
    )


def _plug_hand_mask(ph: np.ndarray, finger_half_gap: float, max_r_m: float = 0.088) -> np.ndarray:
    """Strictly exclude Panda rubber finger-pad tips (`z_tcp <= 8.90 mm, |x_tcp| <= 8.93 mm` in `finger.dae`)."""
    in_jaw_gap = (
        (np.abs(ph[:, 1]) < max(finger_half_gap - 0.0011, 0.004))
        & (ph[:, 0] > -0.025)
        & (ph[:, 2] > -0.020)
    )
    outside_pads = ((ph[:, 2] > 0.0096) & (ph[:, 0] > -0.015)) | ((ph[:, 0] > 0.0105) & (ph[:, 2] > -0.015))
    return (
        (np.linalg.norm(ph, axis=1) < float(max_r_m))
        & (np.abs(ph[:, 1]) <= finger_half_gap + 0.004)
        & (in_jaw_gap | outside_pads)
    )


def fit_board_plane_ransac(
    pts_w_flat: np.ndarray,
    cam_pos_w: np.ndarray,
    rng: np.random.Generator,
    iters: int = 1200,
    thresh_m: float = 0.0012,
    max_up: float = 0.5,
) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    """Fit vertical/near-vertical socket board plane via vectorized RANSAC + SVD least-squares refit."""
    n_pts = len(pts_w_flat)
    if n_pts < 120:
        return None, None, 0.0
    max_sub = min(n_pts, 8000)
    idx_sub = rng.choice(n_pts, size=max_sub, replace=False) if n_pts > max_sub else np.arange(n_pts)
    sub = pts_w_flat[idx_sub]
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    triplets = rng.integers(0, len(sub), size=(iters, 3))
    p0, p1, p2 = sub[triplets[:, 0]], sub[triplets[:, 1]], sub[triplets[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1)
    good = norms > 1e-9
    if not np.any(good):
        return None, None, 0.0
    normals = normals[good] / norms[good, None]
    p0 = p0[good]
    keep = np.abs(normals @ up) <= float(max_up)
    if not np.any(keep):
        return None, None, 0.0
    normals, p0 = normals[keep], p0[keep]

    best_cnt, best_n, best_p0 = 0, None, None
    for s0 in range(0, len(normals), 128):
        nc, ac = normals[s0 : s0 + 128], p0[s0 : s0 + 128]
        offsets = np.einsum("ci,ci->c", ac, nc)
        cnts = (np.abs(nc @ sub.T - offsets[:, None]) < thresh_m).sum(axis=1)
        j = int(np.argmax(cnts))
        if int(cnts[j]) > best_cnt:
            best_cnt, best_n, best_p0 = int(cnts[j]), nc[j].copy(), ac[j].copy()

    if best_n is None or best_cnt < 80:
        return None, None, 0.0

    inl_mask = np.abs((pts_w_flat - best_p0) @ best_n) < thresh_m
    if int(inl_mask.sum()) < 80:
        return None, None, 0.0
    inl = pts_w_flat[inl_mask]
    c0 = inl.mean(axis=0)
    _, _, vt = np.linalg.svd(inl - c0, full_matrices=False)
    n = vt[-1].copy()
    n /= np.linalg.norm(n)
    if abs(float(n @ up)) > min(0.90, float(max_up) + 0.08):
        return None, None, 0.0
    if float((c0 - cam_pos_w) @ n) < 0.0:
        n = -n
    return n, c0, float(inl_mask.mean())


def _detect_thin_pin_pixels_geometric(
    depth_m: np.ndarray,
    K: np.ndarray,
    cam_T_world: np.ndarray,
    hand: np.ndarray,
    qpos: np.ndarray,
) -> np.ndarray:
    """Isolate 3D protruding metal-pin pixels on the held plug (zero seg, zero truth).

    1. Rejects tabletop (`z_w <= 2.0 cm`) and fits the vertical receptacle board plane `(n_b, c_b)` in 3D so
       close-up board pixels (`~75..105 mm` from hand) NEVER contaminate the foreground plug mask.
    2. Applies `_plug_hand_mask` in TCP coordinates (`z_tcp > 9.6 mm` outside jaws, excluding finger tips).
    3. Separates protruding pins (including `12 mm`-wide flat blades) from the plastic housing in the TCP
       jaw symmetry plane `(x_h, z_h)` via the exact parallel-jaw width invariant: every pin has
       `|y_h| <= finger_half_gap - 2.5 mm`, whereas every visible housing cross-section reaches
       `|y_h| >= finger_half_gap - 2.2 mm` across the jaw span (preserving `< 7.6 mm` housing slivers).
    """
    valid = (depth_m >= DEPTH_MIN_M) & (depth_m <= 0.220)
    if int(valid.sum()) < 40:
        return np.zeros(depth_m.shape, dtype=bool)

    H, W = depth_m.shape
    vy, ux = np.nonzero(valid)
    zv = depth_m[vy, ux]
    xc = (ux.astype(np.float64) + SAPIEN_PIXEL_CENTER - K[0, 2]) * zv / K[0, 0]
    yc = (vy.astype(np.float64) + SAPIEN_PIXEL_CENTER - K[1, 2]) * zv / K[1, 1]
    R_cw = cam_T_world[:3, :3].astype(np.float64)
    t_cw = cam_T_world[:3, 3].astype(np.float64)
    R_wc = R_cw.T
    cam_pos_w = -R_wc @ t_cw
    pw = (np.stack([xc, yc, zv], axis=1) - t_cw[None, :]) @ R_cw
    ph = (pw - hand[:3, 3][None, :]) @ hand[:3, :3]

    finger_half_gap = float(min(qpos[7], qpos[8])) if len(qpos) >= 9 else 0.015
    plug_cand = _plug_hand_mask(ph, finger_half_gap, max_r_m=0.088) & (pw[:, 2] > 0.020)

    # Fit vertical receptacle board on non-plug points (`z_w > 2.2 cm`) and exclude board (`signed_d >= -8 mm`)
    board_pool = pw[(~plug_cand) & (pw[:, 2] > 0.022)]
    if len(board_pool) < 150:
        board_pool = pw[pw[:, 2] > 0.022]
    n_b, c_b, _ = fit_board_plane_ransac(
        board_pool, cam_pos_w, np.random.default_rng(0), iters=350, thresh_m=0.0020, max_up=0.45
    )
    if n_b is not None and c_b is not None:
        plug_cand &= ((pw - c_b[None, :]) @ n_b) < -0.008

    fg_idx = np.flatnonzero(plug_cand)
    if len(fg_idx) < 12:
        return np.zeros((H, W), dtype=bool)

    ph_fg = ph[fg_idx]
    wide_thresh = max(finger_half_gap - 0.0022, 0.006)
    is_wide = np.abs(ph_fg[:, 1]) >= wide_thresh
    if int(is_wide.sum()) >= 6:
        # Mark every (x_h, z_h) cross-section within 3.2 mm of wide outer-housing points as plastic housing
        xz_all = ph_fg[:, [0, 2]]
        xz_wide = xz_all[is_wide]
        if len(xz_wide) > 400:
            xz_wide = xz_wide[np.linspace(0, len(xz_wide) - 1, 400, dtype=np.int64)]
        is_hous_fg = np.zeros(len(ph_fg), dtype=bool)
        for s0 in range(0, len(xz_all), 512):
            diff = xz_all[s0 : s0 + 512, None, :] - xz_wide[None, :, :]
            min_d2 = np.min(np.sum(diff * diff, axis=2), axis=1)
            is_hous_fg[s0 : s0 + 512] = min_d2 <= (0.0032 ** 2)
        pin_fg = ~is_hous_fg
    else:
        # Housing lies inside D405 < 70 mm blind zone -> all surviving foreground plug pixels are protruding pins
        pin_fg = np.ones(len(ph_fg), dtype=bool)

    out = np.zeros((H, W), dtype=bool)
    sel = fg_idx[pin_fg]
    out[vy[sel], ux[sel]] = True
    return out


def apply_d405_noise(
    frame: FullD405Frame,
    rng: np.random.Generator,
    cfg: D405NoiseCfg,
    hand_eye_bias: np.ndarray | None = None,
) -> tuple[FullD405Frame, dict]:
    """Apply D405 depth noise, 50%-80% specular metal-pin dropout, and constant episode hand-eye bias."""
    d = frame.depth_m.copy()
    ext_true = frame.cam_T_world.copy()
    pin_cand_px = 0
    pin_drop_px = 0

    if hand_eye_bias is not None:
        B_chk = np.asarray(hand_eye_bias, dtype=np.float64)
        if B_chk.shape != (4, 4) or not np.all(np.isfinite(B_chk)):
            raise ValueError(f"hand_eye_bias must be a finite (4, 4) matrix, got shape={B_chk.shape}")

    if cfg.enabled:
        # 1. Specular thin metal-pin depth dropout (50%..80% patchy + unbiased stochastic quota)
        if cfg.pin_dropout_enabled and cfg.pin_drop_max_frac > 0.0:
            pin_mask = _detect_thin_pin_pixels_geometric(d, frame.K, ext_true, frame.hand, frame.qpos)
            pin_cand_px = int(pin_mask.sum())
            if pin_cand_px > 0:
                target_frac = float(rng.uniform(cfg.pin_drop_min_frac, cfg.pin_drop_max_frac))
                seed_p = 1.0 - (1.0 - min(target_frac, 0.95)) ** (1.0 / 16.0)
                patch = cv2.dilate(
                    (rng.random(d.shape) < seed_p).astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                ) > 0
                py, px = np.nonzero(pin_mask)
                scores = patch[py, px].astype(np.float64) * 0.5 + rng.random(pin_cand_px)
                n_drop = int(np.clip(math.floor(target_frac * pin_cand_px + float(rng.random())), 0, pin_cand_px))
                if n_drop > 0:
                    drop_sel = np.argpartition(scores, -n_drop)[-n_drop:]
                    d[py[drop_sel], px[drop_sel]] = 0.0
                pin_drop_px = int(n_drop)

        valid = (d >= DEPTH_MIN_M) & (d <= DEPTH_MAX_M)
        if np.any(valid):
            # 2. Edge-discontinuity & speckle dropout
            d32 = d.astype(np.float32)
            k3 = np.ones((3, 3), dtype=np.uint8)
            d_max = cv2.dilate(d32, k3)
            d_pos = np.where(valid, d32, 10.0).astype(np.float32)
            d_min = cv2.erode(d_pos, k3)
            border_invalid = cv2.erode(valid.astype(np.uint8), k3) == 0
            edge = valid & (((d_max - d_min) > cfg.edge_grad_thresh_m) | border_invalid)
            drop = (edge & (rng.random(d.shape) < cfg.edge_drop_prob)) | (
                valid & (rng.random(d.shape) < cfg.speckle_drop_prob)
            )
            d[drop] = 0.0
            valid = (d >= DEPTH_MIN_M) & (d <= DEPTH_MAX_M)

        if np.any(valid):
            # 3. Quadratic stereo range noise + per-frame bias + 0.1 mm uint16 quantization
            dv = d[valid]
            sigma = cfg.sigma_z_at_10cm_m * ((dv / 0.10) ** 2)
            bias = float(rng.normal(0.0, cfg.frame_bias_std_m))
            dv_noisy = dv + bias + rng.normal(0.0, 1.0, size=dv.shape) * sigma
            dv_q = np.round(dv_noisy / DEPTH_UNIT_M) * DEPTH_UNIT_M
            dv_q[(dv_q < DEPTH_MIN_M) | (dv_q > DEPTH_MAX_M)] = 0.0
            d[valid] = dv_q

        # 4. Constant per-episode hand-eye calibration bias (or sample one if standalone single-frame call)
        B = sample_episode_hand_eye_bias(rng, cfg) if hand_eye_bias is None else np.asarray(hand_eye_bias, dtype=np.float64)
        ext = B @ ext_true
    else:
        valid = (d >= DEPTH_MIN_M) & (d <= DEPTH_MAX_M)
        d[valid] = np.round(d[valid] / DEPTH_UNIT_M) * DEPTH_UNIT_M
        ext = ext_true

    noisy_frame = FullD405Frame(
        depth_m=d,
        K=frame.K.copy(),
        cam_T_world=ext,
        hand=frame.hand.copy(),
        qpos=frame.qpos.copy(),
    )
    return noisy_frame, {
        "pin_cand_px": pin_cand_px,
        "pin_drop_px": pin_drop_px,
        "pin_drop_frac": round(pin_drop_px / pin_cand_px, 4) if pin_cand_px > 0 else 0.0,
    }


def backproject_depth(depth_m: np.ndarray, K: np.ndarray, cam_T_world: np.ndarray):
    """Backproject full-frame depth_m to (H, W, 3) world points, valid mask, unit world rays, cam_pos."""
    H, W = depth_m.shape
    valid = (depth_m >= DEPTH_MIN_M) & (depth_m <= DEPTH_MAX_M)
    v, u = np.mgrid[0:H, 0:W]
    uf = u.astype(np.float64) + SAPIEN_PIXEL_CENTER
    vf = v.astype(np.float64) + SAPIEN_PIXEL_CENTER
    x_c = (uf - K[0, 2]) * depth_m / K[0, 0]
    y_c = (vf - K[1, 2]) * depth_m / K[1, 1]
    pts_cam = np.stack([x_c, y_c, depth_m], axis=-1)

    R_cw = cam_T_world[:3, :3].astype(np.float64)
    t_cw = cam_T_world[:3, 3].astype(np.float64)
    R_wc = R_cw.T
    cam_pos_w = -R_wc @ t_cw

    pts_w = np.einsum("ij,hwj->hwi", R_wc, pts_cam) + cam_pos_w[None, None, :]
    rays_c = np.stack([(uf - K[0, 2]) / K[0, 0], (vf - K[1, 2]) / K[1, 1], np.ones_like(depth_m)], axis=-1)
    rays_c /= np.linalg.norm(rays_c, axis=-1, keepdims=True)
    rays_w = np.einsum("ij,hwj->hwi", R_wc, rays_c)
    return pts_w, valid, rays_w, cam_pos_w


def estimate_board_coarse_from_overview(
    raw_overview_frame: FullD405Frame,
    rng: np.random.Generator,
    noise_cfg: D405NoiseCfg | None = None,
    hand_eye_bias: np.ndarray | None = None,
    socket_half_z_m: float = 0.050,
) -> dict:
    """Stage-1 Look-1 coarse board detector from fixed workspace overview depth (zero `H*`, zero seg)."""
    cfg = D405NoiseCfg() if noise_cfg is None else noise_cfg
    fr, ninfo = apply_d405_noise(raw_overview_frame, rng, cfg, hand_eye_bias=hand_eye_bias)
    pts_w, valid, _, cam_pos_w = backproject_depth(fr.depth_m, fr.K, fr.cam_T_world)
    if int(valid.sum()) < 250:
        return {"ok": False, "reason": "look1:too_few_valid_px"}

    pw = pts_w[valid]
    ph = (pw - fr.hand[:3, 3][None, :]) @ fr.hand[:3, :3]
    # Pure FK self-exclusion (`||p_hand|| > 10.5 cm`) + tabletop rejection (`z_w > 2.2 cm`) + workspace bounds
    ws_mask = (
        (np.linalg.norm(ph, axis=1) > 0.105)
        & (pw[:, 2] > 0.022)
        & (pw[:, 2] < 0.220)
        & (pw[:, 0] > -0.050)
        & (pw[:, 0] < 0.220)
        & (np.abs(pw[:, 1]) < 0.220)
    )
    cand = pw[ws_mask]
    if len(cand) < 200:
        return {"ok": False, "reason": "look1:too_few_board_candidates", "n_cand": int(len(cand))}

    # Fit dominant vertical plane; then verify no front-most parallel faceplate sits 15-28 mm in front of a back wall
    n_coarse, c0, inl_frac = fit_board_plane_ransac(
        cand, cam_pos_w, rng, iters=1200, thresh_m=0.0032, max_up=0.30
    )
    if n_coarse is None or c0 is None:
        return {"ok": False, "reason": "look1:ransac_failed"}

    sd_all = (cand - c0[None, :]) @ n_coarse
    front_parallel = cand[(sd_all < -0.012) & (sd_all > -0.030)]
    if len(front_parallel) >= 180:
        n_f, c_f, inl_f = fit_board_plane_ransac(
            front_parallel, cam_pos_w, rng, iters=500, thresh_m=0.0032, max_up=0.30
        )
        if n_f is not None and c_f is not None and abs(float(n_f @ n_coarse)) > 0.96:
            n_coarse, c0, inl_frac = n_f, c_f, inl_f

    inl = cand[np.abs((cand - c0[None, :]) @ n_coarse) < 0.0035]
    if len(inl) < 150:
        return {"ok": False, "reason": "look1:too_few_inliers"}

    # Estimate coarse board center in board frame `(e_y, e_z)`: anchor `z` from unoccluded top edge `p98(z) - h_z`
    # whenever lower board is partially clipped by tabletop cutoff `z_w > 2.2 cm`!
    R_b = _port_axes_np(n_coarse)
    yz = (inl - c0[None, :]) @ R_b[:, 1:3]
    y_c = 0.5 * (float(np.percentile(yz[:, 0], 4.0)) + float(np.percentile(yz[:, 0], 96.0)))
    z_lo, z_hi = float(np.percentile(yz[:, 1], 3.0)), float(np.percentile(yz[:, 1], 98.0))
    if (z_hi - z_lo) >= 1.65 * float(socket_half_z_m):
        z_c = 0.5 * (z_lo + z_hi)
    else:
        z_c = z_hi - float(socket_half_z_m)
    p_board_coarse = c0 + R_b[:, 1] * y_c + R_b[:, 2] * z_c
    return {
        "ok": True,
        "p_board_coarse": p_board_coarse,
        "n_coarse": n_coarse,
        "inlier_frac": float(inl_frac),
        "n_inliers": int(len(inl)),
        "noise": ninfo,
    }


def _nominal_T_hp(pitch_deg: float, grasp_pos_mm: float, grip_z_mm: float = 0.0) -> np.ndarray:
    """Parallel-jaw hand->plug transform `Ry(+pitch_deg) @ Rx(pi)` with TCP at `(grasp_pos_mm, 0, grip_z_mm)`."""
    th = math.radians(-pitch_deg)
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, 0.0, s], [0.0, -1.0, 0.0], [s, 0.0, -c]], dtype=np.float64)
    p = -R @ np.array([grasp_pos_mm * 1e-3, 0.0, grip_z_mm * 1e-3], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3], T[:3, 3] = R, p
    return T


def build_closeup_tcp_candidates(
    p_board_coarse: np.ndarray,
    n_coarse: np.ndarray,
    pin_length_m: float,
    standoff_m: float = CLOSEUP_STANDOFF_M,
    z_offset_m: float = CLOSEUP_Z_OFFSET_M,
) -> list[np.ndarray]:
    """Build preset 3.5 cm close-up TCP poses purely from `(p_board_coarse, n_coarse)` + CAD `pin_length_m`."""
    R_c = _port_axes_np(n_coarse)
    n_unit = R_c[:, 0]
    tcp_dist = float(standoff_m) + CLOSEUP_NOMINAL_GRASP_M + float(pin_length_m)
    p_tcp = np.asarray(p_board_coarse, dtype=np.float64) - n_unit * tcp_dist + R_c[:, 2] * float(z_offset_m)
    out: list[np.ndarray] = []
    for pitch_nom in CLOSEUP_PITCH_CANDIDATES_DEG:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_c @ _nominal_T_hp(pitch_nom, -CLOSEUP_NOMINAL_GRASP_M * 1000.0)[:3, :3].T
        T[:3, 3] = p_tcp
        out.append(T)
    return out


# Canonical Panda 7-DOF kinematic seeds for multi-branch corridor IK selection (pure URDF joint angles, zero task truth)
PANDA_CORRIDOR_SEEDS: tuple[np.ndarray, ...] = (
    np.array([0.0, -0.40, 0.0, -2.20, 0.0, 2.00, 0.785], dtype=np.float64),
    np.array([0.0, -0.78, 0.0, -2.35, 0.0, 1.57, 0.785], dtype=np.float64),
    np.array([0.0, 0.15, 0.0, -2.10, 0.0, 2.25, 0.785], dtype=np.float64),
    np.array([0.0, -0.40, 0.0, -2.20, 0.0, 2.00, -0.785], dtype=np.float64),
    np.array([0.0, -0.40, 0.0, -2.20, 0.0, 2.00, 2.356], dtype=np.float64),
    np.array([0.30, -0.35, -0.30, -2.15, 0.0, 1.95, 0.785], dtype=np.float64),
    np.array([-0.30, -0.35, 0.30, -2.15, 0.0, 1.95, 0.785], dtype=np.float64),
)


def _arm_max_qvel(robot) -> float:
    """Proprioceptive max |qvel| across the 7 Panda arm joints (safe for torch/numpy, 1D/2D)."""
    qv = robot.base.agent.robot.get_qvel()
    arr = qv.detach().cpu().numpy() if hasattr(qv, "detach") else np.asarray(qv)
    arr = np.asarray(arr, dtype=np.float64)
    v = arr[0] if arr.ndim >= 2 else arr
    return float(np.abs(v[:7]).max())


def _robot_base_pose_T(robot) -> np.ndarray:
    """Fixed factory robot base pose in world frame (matches `Robot.hand_pose()`, safe for 1D/2D tensors)."""
    from wm.sim.geometry import pose_to_T

    base = robot.base.agent.robot.pose
    bp = base.p.detach().cpu().numpy() if hasattr(base.p, "detach") else np.asarray(base.p)
    bq = base.q.detach().cpu().numpy() if hasattr(base.q, "detach") else np.asarray(base.q)
    p = np.asarray(bp, dtype=np.float64).reshape(-1, 3)[0]
    q = np.asarray(bq, dtype=np.float64).reshape(-1, 4)[0]
    return pose_to_T(p, q)


def local_dls_ik(
    robot,
    T_target: np.ndarray,
    seed_q: np.ndarray,
    max_iters: int = 30,
    pos_tol: float = 1e-4,
    rot_tol: float = 1e-3,
    damping: float = 1e-3,
    max_dq_total: float = 0.25,
) -> np.ndarray | None:
    """Deterministic body-local Damped Least-Squares IK on the bare Panda URDF (Pinocchio).

    Eliminates random-restart nullspace branch jumps from `mplib.planner.IK(n_init_qpos=20)` while
    enforcing the exact same `<= max_dq_total` (0.25 rad) no-branch-jump bound and joint limits.
    Uses ONLY URDF kinematics + fixed robot base mount (`robot.base.agent.robot.pose`, same as FK).
    """
    from wm.sim.geometry import pose_to_T

    T_tgt = np.asarray(T_target, dtype=np.float64)
    if T_tgt.shape != (4, 4) or (not np.all(np.isfinite(T_tgt))):
        return None
    if not (
        int(max_iters) >= 0
        and math.isfinite(float(pos_tol)) and float(pos_tol) > 0.0
        and math.isfinite(float(rot_tol)) and float(rot_tol) > 0.0
        and math.isfinite(float(damping)) and float(damping) >= 0.0
        and math.isfinite(float(max_dq_total)) and float(max_dq_total) >= 0.0
    ):
        return None

    pl = robot.planner
    pm = pl.pinocchio_model
    link_idx = pl.user_link_names.index("panda_hand_tcp")
    jlim_all = pm.get_joint_limits()
    n_dof = len(jlim_all)
    if n_dof < 7:
        return None
    jlim = np.vstack(jlim_all[:7]).astype(np.float64)
    q_lo = jlim[:, 0] + 1e-4
    q_hi = jlim[:, 1] - 1e-4

    q_seed = np.asarray(seed_q, dtype=np.float64).copy()
    if q_seed.ndim != 1 or (not np.all(np.isfinite(q_seed))):
        return None
    if len(q_seed) == 7 and n_dof > 7:
        cur_q = np.asarray(robot.qpos(), dtype=np.float64)
        if cur_q.ndim != 1 or len(cur_q) < n_dof or (not np.all(np.isfinite(cur_q[:n_dof]))):
            return None
        q_seed = np.concatenate([q_seed, cur_q[7:n_dof]])
    if len(q_seed) != n_dof:
        return None
    q_init7 = q_seed[:7].copy()

    T_base = _robot_base_pose_T(robot)
    R_b, p_b = T_base[:3, :3], T_base[:3, 3]
    p_des = R_b.T @ (T_tgt[:3, 3] - p_b)
    R_des = R_b.T @ T_tgt[:3, :3]

    # Try nominal damping first, then slightly stronger damping for near-singular wrist poses
    damp_schedule = (float(damping), max(float(damping) * 5.0, 5e-3))
    eye6 = np.eye(6, dtype=np.float64)
    p_stop = min(float(pos_tol), 1e-5)
    r_stop = min(float(rot_tol), 1e-4)
    for lam in damp_schedule:
        q = q_seed.copy()
        q[:7] = np.clip(q[:7], q_lo, q_hi)
        lam2 = lam * lam
        aborted = False
        for _ in range(int(max_iters)):
            pm.compute_forward_kinematics(q)
            cur = pm.get_link_pose(link_idx)
            T_cur = pose_to_T(np.asarray(cur.p, dtype=np.float64), np.asarray(cur.q, dtype=np.float64))
            p_cur, R_cur = T_cur[:3, 3], T_cur[:3, :3]
            dp_local = R_cur.T @ (p_des - p_cur)
            dr_local = Rotation.from_matrix(R_cur.T @ R_des).as_rotvec()
            if float(np.linalg.norm(dp_local)) <= p_stop and float(np.linalg.norm(dr_local)) <= r_stop:
                if np.all(np.isfinite(q)) and float(np.abs(q[:7] - q_init7).max()) <= float(max_dq_total):
                    return q
                aborted = True
                break
            J = np.asarray(pm.compute_single_link_jacobian(q, link_idx, local=True), dtype=np.float64)[:, :7]
            err = np.concatenate([dp_local, dr_local])
            try:
                dq = J.T @ np.linalg.solve(J @ J.T + lam2 * eye6, err)
            except np.linalg.LinAlgError:
                aborted = True
                break
            if not np.all(np.isfinite(dq)):
                aborted = True
                break
            step_max = float(np.abs(dq).max())
            if step_max > 0.15:
                dq = dq * (0.15 / step_max)
            q[:7] = np.clip(q[:7] + dq, q_lo, q_hi)

        if aborted:
            continue
        pm.compute_forward_kinematics(q)
        cur = pm.get_link_pose(link_idx)
        T_cur = pose_to_T(np.asarray(cur.p, dtype=np.float64), np.asarray(cur.q, dtype=np.float64))
        p_err = float(np.linalg.norm(p_des - T_cur[:3, 3]))
        r_err = float(np.linalg.norm(Rotation.from_matrix(T_cur[:3, :3].T @ R_des).as_rotvec()))
        if (
            np.all(np.isfinite(q))
            and p_err <= float(pos_tol)
            and r_err <= float(rot_tol)
            and float(np.abs(q[:7] - q_init7).max()) <= float(max_dq_total)
        ):
            return q
    return None


def _plan_cartesian_dls(
    robot,
    T_goal: np.ndarray,
    max_lin: float,
    max_ang_deg: float,
) -> list[np.ndarray] | None:
    """Pre-compute continuous Cartesian DLS waypoints purely in URDF kinematics (zero physics stepping)."""
    from wm.sim.geometry import interpolate_T, pose_distance

    if not (math.isfinite(float(max_lin)) and float(max_lin) > 0.0 and math.isfinite(float(max_ang_deg)) and float(max_ang_deg) > 0.0):
        raise ValueError(f"max_lin and max_ang_deg must be finite > 0, got max_lin={max_lin}, max_ang_deg={max_ang_deg}")
    start = robot.hand_pose()
    dt, dr = pose_distance(start, T_goal)
    n = max(1, int(math.ceil(max(dt / float(max_lin), dr / math.radians(float(max_ang_deg))))))
    seed_q = robot.qpos()
    targets: list[np.ndarray] = []
    for k in range(1, n + 1):
        sol = local_dls_ik(robot, interpolate_T(start, T_goal, k / n), seed_q)
        if sol is None:
            return None
        targets.append(sol)
        seed_q = sol
    return targets


def _move_cartesian_dls(
    robot,
    T_goal: np.ndarray,
    max_lin: float,
    max_ang_deg: float,
    settle_steps: int,
) -> bool:
    """Deterministic continuous Cartesian interpolation using `local_dls_ik` (zero random restarts)."""
    from wm.sim.geometry import pose_distance

    if int(settle_steps) < 0:
        raise ValueError(f"settle_steps must be >= 0, got {settle_steps}")
    targets = _plan_cartesian_dls(robot, T_goal, max_lin=max_lin, max_ang_deg=max_ang_deg)
    if targets is None:
        return False
    for sol in targets:
        robot._command(sol, 2)
    q_end = targets[-1]
    for _ in range(int(settle_steps)):
        robot._command(q_end, 1)
        dt_c, dr_c = pose_distance(robot.hand_pose(), T_goal)
        if dt_c < 2e-4 and math.degrees(dr_c) < 0.15 and _arm_max_qvel(robot) < 2e-3:
            break
    return True


def _apply_fk_trim_dls(robot, T_goal: np.ndarray, fk_trim_iters: int) -> None:
    """Bounded (`<= 1.5 mm`) encoder-FK steady-state gravity-sag trim using deterministic `local_dls_ik`."""
    from wm.sim.geometry import pose_distance

    if int(fk_trim_iters) < 0:
        raise ValueError(f"fk_trim_iters must be >= 0, got {fk_trim_iters}")
    cmd = T_goal.copy()
    for _ in range(int(fk_trim_iters)):
        dt_cur, dr_cur = pose_distance(robot.hand_pose(), T_goal)
        if dt_cur <= 0.0003 and math.degrees(dr_cur) <= 0.25 and _arm_max_qvel(robot) < 2e-3:
            break
        raw_trim = (cmd[:3, 3] - T_goal[:3, 3]) + (T_goal[:3, 3] - robot.hand_pose()[:3, 3])
        tn = float(np.linalg.norm(raw_trim))
        if tn > 0.0015:
            raw_trim = raw_trim * (0.0015 / tn)
        cmd[:3, 3] = T_goal[:3, 3] + raw_trim
        sol = local_dls_ik(robot, cmd, robot.qpos(), max_dq_total=0.08)
        if sol is None:
            break
        robot._command(sol, 25)


def robust_kinematic_move(
    robot,
    T_goal: np.ndarray,
    max_lin: float = 0.0015,
    max_ang_deg: float = 1.0,
    settle_steps: int = 80,
    tol_m: float = 0.0015,
    tol_deg: float = 0.8,
    fk_trim_iters: int = 3,
    allow_rrt: bool = True,
) -> bool:
    """Move `robot` to `T_goal` using ONLY proprioceptive `FK(qpos)` + Panda URDF kinematics (zero scene truth).

    1. Attempts deterministic Cartesian interpolation via `local_dls_ik` (`max_lin`, `settle_steps`).
    2. Only when `allow_rrt=True` (free-air transport, NEVER near the 5 mm faceplate), falls back to joint-space
       `plan_pose` on the bare Panda URDF if single-branch Cartesian interpolation hits a joint limit.
    3. Applies bounded (`<= 1.5 mm`) encoder-FK steady-state trims to compensate PD gravity sag without wind-up.
    """
    from wm.sim.geometry import T_to_pose, pose_distance

    if not (
        math.isfinite(float(max_lin)) and float(max_lin) > 0.0
        and math.isfinite(float(max_ang_deg)) and float(max_ang_deg) > 0.0
        and int(settle_steps) >= 0 and int(fk_trim_iters) >= 0
    ):
        raise ValueError("Invalid kinematics move parameters in robust_kinematic_move")

    reached_coarse = False
    if _move_cartesian_dls(robot, T_goal, max_lin=max_lin, max_ang_deg=max_ang_deg, settle_steps=settle_steps):
        dt, dr = pose_distance(robot.hand_pose(), T_goal)
        if dt <= max(tol_m * 2.0, 0.0025) and math.degrees(dr) <= max(tol_deg * 1.5, 1.2):
            reached_coarse = True

    if not reached_coarse:
        if not allow_rrt:
            return False
        import mplib

        p, q = T_to_pose(T_goal)
        res = robot.planner.plan_pose(mplib.Pose(p, q), robot.qpos(), time_step=0.05, planning_time=2.0)
        if res.get("status") != "Success":
            return False
        path = np.asarray(res["position"], dtype=np.float64)
        if path.ndim != 2 or path.shape[0] == 0 or path.shape[1] < 7 or (not np.all(np.isfinite(path))):
            return False
        for qa in path:
            robot._command(qa[:7], 1)
        q_end = path[-1][:7].copy()
        for _ in range(int(settle_steps)):
            robot._command(q_end, 1)
            dt, dr = pose_distance(robot.hand_pose(), T_goal)
            if dt < 0.0015 and math.degrees(dr) < 0.5 and _arm_max_qvel(robot) < 2e-3:
                break

    _apply_fk_trim_dls(robot, T_goal, fk_trim_iters=fk_trim_iters)
    dt_f, dr_f = pose_distance(robot.hand_pose(), T_goal)
    return bool(dt_f <= float(tol_m) and math.degrees(dr_f) <= float(tol_deg))


def _ray_plane_intersect_yz(
    rays_w: np.ndarray,
    cam_pos_w: np.ndarray,
    n_cam: np.ndarray,
    c0: np.ndarray,
    R_cam: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    if not np.any(mask):
        return np.zeros((0, 2), dtype=np.float64)
    r = rays_w[mask]
    denom = r @ n_cam
    ok_r = denom > 0.15
    if not np.any(ok_r):
        return np.zeros((0, 2), dtype=np.float64)
    r, denom = r[ok_r], denom[ok_r]
    t = float((c0 - cam_pos_w) @ n_cam) / denom
    ok_t = t > 0.02
    if not np.any(ok_t):
        return np.zeros((0, 2), dtype=np.float64)
    p_hit = cam_pos_w[None, :] + t[ok_t, None] * r[ok_t]
    return (p_hit - c0[None, :]) @ R_cam[:, 1:3]


def estimate_hole_center_unseg(
    pts_w: np.ndarray,
    valid: np.ndarray,
    rays_w: np.ndarray,
    cam_pos_w: np.ndarray,
    n_cam: np.ndarray,
    c0: np.ndarray,
    R_cam: np.ndarray,
    port_spec,
    noisy: bool = True,
    grid_res_m: float = 0.00025,
) -> tuple[np.ndarray | None, dict]:
    """100% segmentation-free socket opening center estimation from depth-void ray-plane matching."""
    signed_d = np.einsum("hwi,i->hw", pts_w - c0[None, None, :], n_cam)

    z_valid = pts_w[..., 2][valid]
    if len(z_valid) > 200:
        z_p1, z_p10 = float(np.percentile(z_valid, 1.0)), float(np.percentile(z_valid, 10.0))
        has_table = (z_p10 - z_p1) < 0.004
        z_floor = z_p1
    else:
        z_floor, has_table = -1e9, False

    d_board = float(np.linalg.norm(c0 - cam_pos_w))
    sigma_local = 0.00022 * ((max(d_board, 0.10) / 0.10) ** 2)
    front_tol = max(0.0011, 2.5 * sigma_local) if noisy else 0.00045
    void_thresh = max(0.0011, 2.5 * sigma_local) if noisy else 0.00050

    front_board = valid & (np.abs(signed_d) < front_tol)
    if has_table:
        front_board &= pts_w[..., 2] > (z_floor + 0.004)
    if int(front_board.sum()) < 200:
        return None, {"reason": "too_few_board_px"}

    fb_c = cv2.morphologyEx(
        front_board.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    fb_o = cv2.morphologyEx(fb_c, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(fb_o.astype(np.uint8))
    if num_cc <= 1:
        num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(front_board.astype(np.uint8))
        if num_cc <= 1:
            return None, {"reason": "no_board_cc"}
    keep_ids = [cid for cid in range(1, num_cc) if int(stats_cc[cid, cv2.CC_STAT_AREA]) >= 2500]
    if not keep_ids:
        keep_ids = [1 + int(np.argmax(stats_cc[1:, cv2.CC_STAT_AREA]))]
    front_board_main = front_board & np.isin(labels_cc, keep_ids)
    if int(front_board_main.sum()) < 200:
        return None, {"reason": "too_few_board_px"}

    ys_px, xs_px = np.nonzero(front_board_main)
    hull = cv2.convexHull(np.stack([xs_px, ys_px], axis=1).astype(np.int32))
    board_interior = np.zeros(valid.shape, dtype=np.uint8)
    cv2.fillConvexPoly(board_interior, hull, 1)
    board_interior = cv2.erode(board_interior, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    board_deep_interior = cv2.erode(
        board_interior.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    ) > 0

    fg = valid & (signed_d < -0.004)
    fg_dil = cv2.dilate(fg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    # Open through-hole rays (hitting tunnel walls OR background behind the board) + enclosed dark-cavity dropouts
    valid_through = board_interior & (~fg_dil) & valid & (signed_d > void_thresh)
    dark_cand = board_deep_interior & (~fg_dil) & (~valid)
    dark_cavity = np.zeros_like(dark_cand)
    if np.any(dark_cand):
        d_num, d_lab, d_stats, _ = cv2.connectedComponentsWithStats(dark_cand.astype(np.uint8), connectivity=8)
        d_keep = [cid for cid in range(1, d_num) if 14 <= int(d_stats[cid, cv2.CC_STAT_AREA]) <= 4000]
        if d_keep:
            dark_cavity = np.isin(d_lab, d_keep)
    void_raw = valid_through | dark_cavity

    if noisy and np.any(void_raw):
        v_num, v_lab, v_stats, _ = cv2.connectedComponentsWithStats(void_raw.astype(np.uint8), connectivity=8)
        v_keep = [cid for cid in range(1, v_num) if 4 <= int(v_stats[cid, cv2.CC_STAT_AREA]) <= 9000]
        if not v_keep:
            v_keep = [cid for cid in range(1, v_num) if 3 <= int(v_stats[cid, cv2.CC_STAT_AREA]) <= 9000]
        void_mask = np.isin(v_lab, v_keep) if v_keep else np.zeros_like(void_raw)
    else:
        void_mask = void_raw

    n_void_px = int(void_mask.sum())
    if n_void_px < 10:
        return None, {"n_void_px": n_void_px, "reason": "too_few_void_px"}

    board_yz = _ray_plane_intersect_yz(rays_w, cam_pos_w, n_cam, c0, R_cam, front_board_main)
    void_yz = _ray_plane_intersect_yz(rays_w, cam_pos_w, n_cam, c0, R_cam, void_mask)
    fg_yz = _ray_plane_intersect_yz(rays_w, cam_pos_w, n_cam, c0, R_cam, fg_dil & board_interior)
    if len(board_yz) < 50 or len(void_yz) < 10:
        return None, {"n_void_px": n_void_px, "reason": "ray_intersect_empty"}

    pad = 0.015
    y_min = float(np.percentile(board_yz[:, 0], 0.5)) - pad
    y_max = float(np.percentile(board_yz[:, 0], 99.5)) + pad
    z_min = float(np.percentile(board_yz[:, 1], 0.5)) - pad
    z_max = float(np.percentile(board_yz[:, 1], 99.5)) + pad

    ny = int(math.ceil((y_max - y_min) / grid_res_m)) + 1
    nz = int(math.ceil((z_max - z_min) / grid_res_m)) + 1
    if ny > 1400 or nz > 1400:
        return None, {"n_void_px": n_void_px, "reason": "grid_too_large"}

    b_in = (board_yz[:, 0] >= y_min) & (board_yz[:, 0] <= y_max) & (board_yz[:, 1] >= z_min) & (board_yz[:, 1] <= z_max)
    v_in = (void_yz[:, 0] >= y_min) & (void_yz[:, 0] <= y_max) & (void_yz[:, 1] >= z_min) & (void_yz[:, 1] <= z_max)
    if int(v_in.sum()) < 10 or int(b_in.sum()) < 50:
        return None, {"n_void_px": n_void_px, "reason": "void_outside_bounds"}

    grid_board = np.zeros((ny, nz), dtype=np.uint8)
    grid_void = np.zeros((ny, nz), dtype=np.uint8)
    grid_fg = np.zeros((ny, nz), dtype=np.uint8)
    by_i = np.clip(np.round((board_yz[b_in, 0] - y_min) / grid_res_m).astype(np.int32), 0, ny - 1)
    bz_i = np.clip(np.round((board_yz[b_in, 1] - z_min) / grid_res_m).astype(np.int32), 0, nz - 1)
    grid_board[by_i, bz_i] = 1

    vy_i = np.clip(np.round((void_yz[v_in, 0] - y_min) / grid_res_m).astype(np.int32), 0, ny - 1)
    vz_i = np.clip(np.round((void_yz[v_in, 1] - z_min) / grid_res_m).astype(np.int32), 0, nz - 1)
    grid_void[vy_i, vz_i] = 1

    if len(fg_yz) > 0:
        f_in = (fg_yz[:, 0] >= y_min) & (fg_yz[:, 0] <= y_max) & (fg_yz[:, 1] >= z_min) & (fg_yz[:, 1] <= z_max)
        if np.any(f_in):
            fy_i = np.clip(np.round((fg_yz[f_in, 0] - y_min) / grid_res_m).astype(np.int32), 0, ny - 1)
            fz_i = np.clip(np.round((fg_yz[f_in, 1] - z_min) / grid_res_m).astype(np.int32), 0, nz - 1)
            grid_fg[fy_i, fz_i] = 1

    k3 = np.ones((3, 3), dtype=np.uint8)
    grid_board_d = (cv2.dilate(grid_board, k3) > 0).astype(np.float32)
    grid_void_d = (cv2.dilate(grid_void, k3) > 0).astype(np.float32)
    grid_fg_d = (cv2.dilate(grid_fg, k3) > 0).astype(np.float32)
    grid_board_clean = grid_board_d * (1.0 - grid_void_d)
    # Penalize foreground occlusion (`-1.0 * grid_fg_d`) so multi-pin templates never alias onto occluded shadow slots
    occ_map = 2.0 * grid_void_d - 1.5 * grid_board_clean - 1.0 * grid_fg_d * (1.0 - grid_void_d)

    c = float(port_spec.clearance_m)
    max_ext_y = max(abs(p.center_yz_m[0]) + p.half_size_yz_m[0] + c for p in port_spec.pins) + 0.002
    max_ext_z = max(abs(p.center_yz_m[1]) + p.half_size_yz_m[1] + c for p in port_spec.pins) + 0.002
    hy_t = int(math.ceil(max_ext_y / grid_res_m))
    hz_t = int(math.ceil(max_ext_z / grid_res_m))
    ty_coords = np.arange(-hy_t, hy_t + 1) * grid_res_m
    tz_coords = np.arange(-hz_t, hz_t + 1) * grid_res_m
    TY, TZ = np.meshgrid(ty_coords, tz_coords, indexing="ij")
    tmpl_in = np.zeros_like(TY, dtype=np.float32)
    for pin in port_spec.pins:
        cy, cz = pin.center_yz_m
        hy, hz = pin.half_size_yz_m[0] + c, pin.half_size_yz_m[1] + c
        tmpl_in[(np.abs(TY - cy) <= hy) & (np.abs(TZ - cz) <= hz)] = 1.0

    ring_px = max(2, int(round(0.0015 / grid_res_m)))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))
    tmpl_ring = ((cv2.dilate(tmpl_in.astype(np.uint8), k_ring) > 0) & (tmpl_in == 0)).astype(np.float32)

    score_in = fftconvolve(occ_map, tmpl_in[::-1, ::-1], mode="same")
    score_ring = fftconvolve(grid_board_clean, tmpl_ring[::-1, ::-1], mode="same")
    score = score_in + 0.35 * score_ring

    search_mask = np.zeros_like(score, dtype=bool)
    search_mask[
        max(0, int(vy_i.min()) - hy_t) : min(ny, int(vy_i.max()) + hy_t + 1),
        max(0, int(vz_i.min()) - hz_t) : min(nz, int(vz_i.max()) + hz_t + 1),
    ] = True
    score_masked = np.where(search_mask, score, -1e9)
    iy, iz = np.unravel_index(int(np.argmax(score_masked)), score_masked.shape)
    peak_score = float(score[iy, iz])
    peak_in = float(score_in[iy, iz])
    tmpl_area = max(1, int(tmpl_in.sum()))
    if peak_score <= 0.0 or peak_in < 0.50 * tmpl_area:
        return None, {"n_void_px": n_void_px, "peak_score": peak_score, "reason": "low_template_score"}

    dy_sub, dz_sub = 0.0, 0.0
    if 0 < iy < ny - 1:
        s_m, s_0, s_p = float(score[iy - 1, iz]), float(score[iy, iz]), float(score[iy + 1, iz])
        denom = s_m - 2.0 * s_0 + s_p
        if denom < -1e-6:
            dy_sub = float(np.clip(0.5 * (s_m - s_p) / denom, -0.5, 0.5))
    if 0 < iz < nz - 1:
        s_m, s_0, s_p = float(score[iy, iz - 1]), float(score[iy, iz]), float(score[iy, iz + 1])
        denom = s_m - 2.0 * s_0 + s_p
        if denom < -1e-6:
            dz_sub = float(np.clip(0.5 * (s_m - s_p) / denom, -0.5, 0.5))

    y_est = y_min + (iy + dy_sub) * grid_res_m
    z_est = z_min + (iz + dz_sub) * grid_res_m

    # Verify every individual pin aperture in multi-pin specs has genuine void support (blocks 14 mm slot aliasing)
    if len(port_spec.pins) >= 2:
        for pin in port_spec.pins:
            py_lo = max(0, int(round((y_est + pin.center_yz_m[0] - pin.half_size_yz_m[0] - c - y_min) / grid_res_m)))
            py_hi = min(ny, int(round((y_est + pin.center_yz_m[0] + pin.half_size_yz_m[0] + c - y_min) / grid_res_m)) + 1)
            pz_lo = max(0, int(round((z_est + pin.center_yz_m[1] - pin.half_size_yz_m[1] - c - z_min) / grid_res_m)))
            pz_hi = min(nz, int(round((z_est + pin.center_yz_m[1] + pin.half_size_yz_m[1] + c - z_min) / grid_res_m)) + 1)
            if py_hi <= py_lo or pz_hi <= pz_lo:
                return None, {"n_void_px": n_void_px, "reason": "pin_aperture_outside_grid"}
            pin_void_frac = float(np.mean(grid_void_d[py_lo:py_hi, pz_lo:pz_hi]))
            if pin_void_frac < 0.20:
                return None, {"n_void_px": n_void_px, "reason": "partial_pin_occluded"}

    # Compensate oblique ray-tunnel wall grazing truncation (`0 < signed_d <= void_thresh` on far inner tunnel wall)
    r_med = np.median(rays_w[void_mask], axis=0)
    r_norm = float(np.linalg.norm(r_med))
    if r_norm > 1e-9:
        r_med = r_med / r_norm
        rx = float(r_med @ n_cam)
        if rx > 0.25:
            ry = float(r_med @ R_cam[:, 1])
            rz = float(r_med @ R_cam[:, 2])
            y_est += 0.5 * void_thresh * float(np.clip(ry / rx, -1.5, 1.5))
            z_est += 0.5 * void_thresh * float(np.clip(rz / rx, -1.5, 1.5))

    p_hole_cam = c0 + R_cam[:, 1] * y_est + R_cam[:, 2] * z_est
    return p_hole_cam, {"n_void_px": n_void_px, "peak_score": peak_score}


def _voxel_downsample(pts: np.ndarray, voxel_m: float = 0.0012) -> np.ndarray:
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / voxel_m).astype(np.int64)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys_s, pts_s = keys[order], pts[order]
    diff = np.any(np.diff(keys_s, axis=0) != 0, axis=1)
    starts = np.r_[0, np.nonzero(diff)[0] + 1]
    ends = np.r_[starts[1:], len(pts_s)]
    out = np.empty((len(starts), 3), dtype=np.float64)
    for i, (a, b) in enumerate(zip(starts, ends)):
        out[i] = pts_s[a:b].mean(axis=0)
    return out


def _cad_boxes_for_port(port_spec) -> list[tuple[np.ndarray, np.ndarray]]:
    hb = port_spec.housing_box
    boxes = [(np.asarray(hb.center_m, dtype=np.float64), np.asarray(hb.half_size_m, dtype=np.float64))]
    for pb in port_spec.pin_boxes:
        boxes.append((np.asarray(pb.center_m, dtype=np.float64), np.asarray(pb.half_size_m, dtype=np.float64)))
    return boxes


def _sdf_union_boxes(pts_plug: np.ndarray, boxes: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    sdfs = []
    for c, h in boxes:
        q = np.abs(pts_plug - c[None, :]) - h[None, :]
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        sdfs.append(outside + inside)
    return np.min(np.stack(sdfs, axis=0), axis=0)


def _valid_neighbor_consistent(
    depth_m: np.ndarray, valid: np.ndarray, tol_m: float = 0.0045, min_nb: int = 2
) -> np.ndarray:
    """Keep valid pixels agreeing within `tol_m` with >= `min_nb` valid 8-neighbors."""
    H, W = depth_m.shape
    d_pad = np.pad(depth_m, 1, mode="constant", constant_values=0.0)
    v_pad = np.pad(valid, 1, mode="constant", constant_values=False)
    cnt = np.zeros((H, W), dtype=np.uint8)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nb_v = v_pad[1 + dr : H + 1 + dr, 1 + dc : W + 1 + dc]
            nb_d = d_pad[1 + dr : H + 1 + dr, 1 + dc : W + 1 + dc]
            cnt += (nb_v & (np.abs(nb_d - depth_m) < tol_m)).astype(np.uint8)
    return valid & (cnt >= min_nb)


def estimate_plug_in_hand_unseg(
    pts_w: np.ndarray,
    depth_m: np.ndarray,
    valid: np.ndarray,
    hand: np.ndarray,
    qpos: np.ndarray,
    n_cam: np.ndarray,
    c0: np.ndarray,
    port_spec,
) -> tuple[np.ndarray | None, dict]:
    """100% segmentation-free plug-in-hand registration with pose-invariant anchors & parallel-jaw regularization."""
    signed_d = np.einsum("hwi,i->hw", pts_w - c0[None, None, :], n_cam)
    fg = _valid_neighbor_consistent(depth_m, valid, tol_m=0.0045, min_nb=1) & (signed_d < -0.010)
    if int(fg.sum()) < 20:
        return None, {"n_pts_raw": int(fg.sum()), "reason": "too_few_fg_px"}

    pw = pts_w[fg]
    R_wh = hand[:3, :3].astype(np.float64)
    t_wh = hand[:3, 3].astype(np.float64)
    ph = (pw - t_wh[None, :]) @ R_wh  # world -> hand TCP frame

    finger_half_gap = float(min(qpos[7], qpos[8])) if len(qpos) >= 9 else float(port_spec.housing_half_size_m[1])
    is_plug = _plug_hand_mask(ph, finger_half_gap, max_r_m=0.085)
    pts_raw = ph[is_plug]
    if len(pts_raw) < 15:
        return None, {"n_pts_raw": int(len(pts_raw)), "reason": "plug_below_d405_min_range"}

    pts = _voxel_downsample(pts_raw, voxel_m=0.0012)
    if len(pts) > 500:
        pts = pts[np.linspace(0, len(pts) - 1, 500, dtype=np.int64)]

    boxes = _cad_boxes_for_port(port_spec)
    max_pin_y = max(abs(float(p.center_yz_m[0])) + float(p.half_size_yz_m[0]) for p in port_spec.pins)
    L_m = float(port_spec.pin_length_m)
    hx_m = float(port_spec.housing_half_size_m[0])
    n_pts = len(pts)

    # Pose-invariant voxel partition BEFORE optimization (zero trial-pose indicator switches, smooth Jacobians!):
    # Under parallel-jaw clamping (`|y_hand| == |y_plug|`), points with `|y_hand| > max_pin_y + 1.8 mm`
    # belong STRICTLY to the outer lateral strips of the plastic housing (`x_plug <= 0`, never any pin!).
    hous_outer_mask = np.abs(pts[:, 1]) > (max_pin_y + 0.0018)
    inner_mask = np.abs(pts[:, 1]) <= (max_pin_y + 0.0025)
    pts_hous = pts[hous_outer_mask]
    pts_inner = pts[inner_mask]
    n_hous_vox = int(len(pts_hous))
    n_inner_vox = int(len(pts_inner))

    if n_hous_vox < 6 and n_inner_vox < 8:
        return None, {
            "n_pts_raw": int(len(pts_raw)),
            "n_pts_vox": int(n_pts),
            "n_housing_vox": n_hous_vox,
            "n_pin_vox": n_inner_vox,
            "reason": "plug_below_d405_min_range",
        }
    if n_inner_vox < 8 and max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 2]))) < 0.0035:
        return None, {
            "n_pts_raw": int(len(pts_raw)),
            "n_pts_vox": int(n_pts),
            "n_housing_vox": n_hous_vox,
            "n_pin_vox": n_inner_vox,
            "reason": "plug_below_d405_min_range",
        }

    n_anc_rep = max(8, n_pts // 8)
    has_hous_stage1 = n_hous_vox >= 6

    def _stage1_residuals(u: np.ndarray) -> np.ndarray:
        T_hp = _nominal_T_hp(float(u[0]), float(u[1]), grip_z_mm=float(u[2]))
        R_hp, t_hp = T_hp[:3, :3], T_hp[:3, 3]
        p_plug = (pts - t_hp[None, :]) @ R_hp
        sdf_mm = _sdf_union_boxes(p_plug, boxes) * 1000.0
        # Mild physical prior toward PortSpec GRIP_HEIGHT_OFFSET_M = +1.5 mm
        z_prior = np.full(4, (float(u[2]) - 1.5) / 1.2, dtype=np.float64)
        if has_hous_stage1:
            hx_vals = ((pts_hous - t_hp[None, :]) @ R_hp)[:, 0]
            hous_err = (float(np.percentile(hx_vals, 96.0)) - (-0.00025)) * 1000.0
            return np.concatenate([sdf_mm, np.full(n_anc_rep, hous_err, dtype=np.float64), z_prior])
        # Housing < 70 mm D405 blind zone (e.g. D_g09): surviving inner points are protruding pins -> lock tip!
        px_vals = ((pts_inner - t_hp[None, :]) @ R_hp)[:, 0]
        tip_err = (float(np.percentile(px_vals, 95.0)) - (L_m - 0.0004)) * 1000.0
        return np.concatenate([sdf_mm, np.full(n_anc_rep, tip_err, dtype=np.float64), z_prior])

    g_min_mm = max(-2000.0 * hx_m + 6.0, -33.0)
    g_max_mm = -8.0
    best_3 = None
    for p0 in (-55.0, -42.0, -28.0):
        for g0_mm in (-27.0, -19.0, -12.0):
            g_init = float(np.clip(g0_mm, g_min_mm + 0.5, g_max_mm - 0.5))
            r = least_squares(
                _stage1_residuals,
                x0=np.array([p0, g_init, 1.5], dtype=np.float64),
                bounds=([-65.0, g_min_mm, -1.5], [-15.0, g_max_mm, 4.5]),
                x_scale="jac",
                loss="soft_l1",
                f_scale=0.6,
                max_nfev=80,
            )
            if best_3 is None or r.cost < best_3.cost:
                best_3 = r
    T_3dof = _nominal_T_hp(float(best_3.x[0]), float(best_3.x[1]), grip_z_mm=float(best_3.x[2]))
    R0, t0 = T_3dof[:3, :3], T_3dof[:3, 3]

    # Decide fixed Stage-2 pin-tip set ONCE at T_3dof (never switching masks inside least_squares!)
    p_3dof = (pts - t0[None, :]) @ R0
    pin_yz_boxes = [
        (float(p.center_yz_m[0]), float(p.center_yz_m[1]), float(p.half_size_yz_m[0]), float(p.half_size_yz_m[1]))
        for p in port_spec.pins
    ]
    in_pin_wide = np.zeros(n_pts, dtype=bool)
    for cy, cz, hy, hz in pin_yz_boxes:
        in_pin_wide |= (np.abs(p_3dof[:, 1] - cy) <= hy + 0.0032) & (np.abs(p_3dof[:, 2] - cz) <= hz + 0.0032)
    pin_mask_fixed = in_pin_wide & (p_3dof[:, 0] > 0.0020)
    pts_pin_fixed = pts[pin_mask_fixed]
    n_pin_vox = int(len(pts_pin_fixed))

    if has_hous_stage1:
        hous_x_3dof = float(np.percentile(((pts_hous - t0[None, :]) @ R0)[:, 0], 96.0))
        use_tip_stage2 = bool(
            n_pin_vox >= 10
            and (float(np.percentile(p_3dof[pin_mask_fixed, 0], 95.0)) - hous_x_3dof) >= (L_m - 0.0028)
        )
    else:
        use_tip_stage2 = True
        if n_pin_vox < 6:
            pts_pin_fixed = pts_inner
            n_pin_vox = int(len(pts_pin_fixed))

    # Parallel-jaw mechanics regularization around T_3dof (prevents planar SE(2) yaw/roll/dy gauge drift!)
    prior_sigma = (
        np.array([1.4, 0.45, 1.4, 0.50, 1.20, 0.50], dtype=np.float64)
        if use_tip_stage2
        else np.array([1.0, 0.35, 1.0, 0.35, 0.75, 0.35], dtype=np.float64)
    )
    n_prior_rep = max(2, n_pts // 40)

    def _stage2_residuals(v: np.ndarray) -> np.ndarray:
        dt = v[:3] * 1e-3
        dr = Rotation.from_rotvec(np.radians(v[3:])).as_matrix()
        R_hp, t_hp = dr @ R0, t0 + dt
        p_plug = (pts - t_hp[None, :]) @ R_hp
        sdf_mm = _sdf_union_boxes(p_plug, boxes) * 1000.0
        prior_vec = np.tile(v / prior_sigma, n_prior_rep)
        if has_hous_stage1 and use_tip_stage2:
            n_h = max(4, n_anc_rep // 2)
            n_t = max(4, n_anc_rep - n_h)
            h_err = (float(np.percentile(((pts_hous - t_hp[None, :]) @ R_hp)[:, 0], 96.0)) - (-0.00025)) * 1000.0
            t_err = (float(np.percentile(((pts_pin_fixed - t_hp[None, :]) @ R_hp)[:, 0], 95.0)) - (L_m - 0.0004)) * 1000.0
            return np.concatenate([
                sdf_mm,
                np.full(n_h, h_err, dtype=np.float64),
                np.full(n_t, t_err, dtype=np.float64),
                prior_vec,
            ])
        if has_hous_stage1:
            h_err = (float(np.percentile(((pts_hous - t_hp[None, :]) @ R_hp)[:, 0], 96.0)) - (-0.00025)) * 1000.0
            return np.concatenate([sdf_mm, np.full(n_anc_rep, h_err, dtype=np.float64), prior_vec])
        t_err = (float(np.percentile(((pts_pin_fixed - t_hp[None, :]) @ R_hp)[:, 0], 95.0)) - (L_m - 0.0004)) * 1000.0
        return np.concatenate([sdf_mm, np.full(n_anc_rep, t_err, dtype=np.float64), prior_vec])

    r6 = least_squares(
        _stage2_residuals,
        x0=np.zeros(6, dtype=np.float64),
        bounds=([-2.0, -1.2, -2.0, -1.5, -2.5, -1.5], [2.0, 1.2, 2.0, 1.5, 2.5, 1.5]),
        x_scale="jac",
        loss="soft_l1",
        f_scale=0.6,
        max_nfev=80,
    )
    T_6dof = np.eye(4, dtype=np.float64)
    T_6dof[:3, :3] = Rotation.from_rotvec(np.radians(r6.x[3:])).as_matrix() @ R0
    T_6dof[:3, 3] = t0 + r6.x[:3] * 1e-3
    return T_6dof, {
        "n_pts_raw": int(len(pts_raw)),
        "n_pts_vox": int(n_pts),
        "n_housing_vox": n_hous_vox,
        "n_pin_vox": n_pin_vox,
        "used_housing_fallback": bool(has_hous_stage1 and (not use_tip_stage2)),
        "used_pin_only_d405_near": bool(not has_hous_stage1),
        "rms_sdf_mm": float(np.sqrt(np.mean(r6.fun[:n_pts] ** 2))),
        "est_pitch_deg": float(best_3.x[0]),
        "est_pos_mm": float(best_3.x[1]),
    }


def estimate_cam_goal(
    frame: FullD405Frame,
    port_spec,
    rng: np.random.Generator,
    noise_cfg: D405NoiseCfg | None = None,
    hand_eye_bias: np.ndarray | None = None,
    max_plug_rms_sdf_mm: float = 2.5,
) -> dict:
    """Stage-2 Look-2 close-up estimator: `(axis_cam, R_cam, H_star_cam)` (zero seg, zero privilege)."""
    cfg = D405NoiseCfg() if noise_cfg is None else noise_cfg
    fr, ninfo = apply_d405_noise(frame, rng, cfg, hand_eye_bias=hand_eye_bias)
    pts_w, valid, rays_w, cam_pos_w = backproject_depth(fr.depth_m, fr.K, fr.cam_T_world)
    if int(valid.sum()) < 200:
        return {"ok": False, "reason": "too_few_valid_px", "noise": ninfo}

    # Exclude foreground hand/plug & tabletop BEFORE Look-2 board plane RANSAC
    pw_val = pts_w[valid]
    ph_val = (pw_val - fr.hand[:3, 3][None, :]) @ fr.hand[:3, :3]
    f_gap = float(min(fr.qpos[7], fr.qpos[8])) if len(fr.qpos) >= 9 else float(port_spec.housing_half_size_m[1])
    is_fg_hand = _plug_hand_mask(ph_val, f_gap, max_r_m=0.072) | (np.linalg.norm(ph_val, axis=1) < 0.052)
    board_pts = pw_val[(~is_fg_hand) & (pw_val[:, 2] > 0.020)]
    if len(board_pts) < 150:
        board_pts = pw_val[pw_val[:, 2] > 0.020]

    n_cam, c0, inl_frac = fit_board_plane_ransac(board_pts, cam_pos_w, rng, max_up=0.35)
    if n_cam is None or c0 is None:
        return {"ok": False, "reason": "board_ransac_failed", "noise": ninfo}
    R_cam = _port_axes_np(n_cam)

    p_hole_cam, hinfo = estimate_hole_center_unseg(
        pts_w, valid, rays_w, cam_pos_w, n_cam, c0, R_cam, port_spec, noisy=cfg.enabled
    )
    if p_hole_cam is None:
        return {"ok": False, "reason": f"hole:{hinfo.get('reason', 'failed')}", "axis_cam": n_cam, "noise": ninfo}

    T_hp_cam, pinfo = estimate_plug_in_hand_unseg(
        pts_w, fr.depth_m, valid, fr.hand, fr.qpos, n_cam, c0, port_spec
    )
    if T_hp_cam is None:
        return {"ok": False, "reason": f"plug:{pinfo.get('reason', 'failed')}", "axis_cam": n_cam, "noise": ninfo}
    rms_sdf = float(pinfo.get("rms_sdf_mm", -1.0))
    if not math.isfinite(rms_sdf) or rms_sdf > float(max_plug_rms_sdf_mm):
        return {
            "ok": False,
            "reason": "plug:high_sdf_rms",
            "plug_rms_sdf_mm": rms_sdf,
            "axis_cam": n_cam,
            "noise": ninfo,
        }

    goal_cam = np.eye(4, dtype=np.float64)
    goal_cam[:3, :3] = R_cam
    goal_cam[:3, 3] = p_hole_cam
    H_star_cam = goal_cam @ np.linalg.inv(T_hp_cam)
    return {
        "ok": True,
        "axis_cam": n_cam,
        "R_cam": R_cam,
        "p_hole_cam": p_hole_cam,
        "T_hp_cam": T_hp_cam,
        "H_star_cam": H_star_cam,
        "board_inlier_frac": inl_frac,
        "n_void_px": int(hinfo.get("n_void_px", 0)),
        "plug_rms_sdf_mm": rms_sdf,
        "plug_info": pinfo,
        "noise": ninfo,
    }


def run_autonomous_two_stage_cam(
    robot,
    rng: np.random.Generator,
    noise_cfg: D405NoiseCfg | None = None,
    standoff_m: float = CLOSEUP_STANDOFF_M,
) -> dict:
    """Execute the full `H*`-free two-stage perception & hover sequence right after `robot.reset`:

    1. Proprioceptive `+Z` table-clearance lift (checked, `allow_rrt=False`) -> `FIXED_OVERVIEW_TCP_POSES`.
    2. Look 1: Coarse vertical socket board detection `(p_board_coarse, n_coarse)` under constant `hand_eye_bias`.
    3. Autonomous move to `3.5 cm` close-up pose directly in front of `(p_board_coarse, n_coarse)` (zero `H*`!).
    4. Look 2: Fine `(axis_cam, R_cam, H_star_cam)` under the SAME `hand_eye_bias` + 50%-80% pin dropout.
    """
    cfg = D405NoiseCfg() if noise_cfg is None else noise_cfg
    ep_bias = sample_episode_hand_eye_bias(rng, cfg)

    # Step 1: Checked proprioceptive vertical lift off tabletop (`allow_rrt=False` near tabletop/board!)
    H0 = robot.hand_pose()
    T_lift = H0.copy()
    T_lift[2, 3] = max(float(H0[2, 3]) + 0.11, 0.17)
    lifted = robust_kinematic_move(
        robot, T_lift, max_lin=0.0025, settle_steps=40, tol_m=0.008, tol_deg=3.0, fk_trim_iters=0, allow_rrt=False
    )
    if not lifted and float(robot.hand_pose()[2, 3]) < 0.11:
        # Relaxed-pitch vertical lift fallback derived purely from proprioceptive FK jaw axis (`H0[:3, 1]`)
        fwd_xy = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), H0[:3, 1])
        yaw_h0 = math.degrees(math.atan2(float(fwd_xy[1]), float(fwd_xy[0]))) if float(np.linalg.norm(fwd_xy[:2])) > 1e-6 else 0.0
        R_relax = _build_fixed_overview_tcp_pose((0.0, 0.0, 0.0), pitch_down_deg=45.0, yaw_deg=yaw_h0)[:3, :3]
        T_lift_rel = T_lift.copy()
        T_lift_rel[:3, :3] = R_relax
        robust_kinematic_move(
            robot, T_lift_rel, max_lin=0.0025, max_ang_deg=1.5, settle_steps=45, tol_m=0.010, tol_deg=4.0, fk_trim_iters=0, allow_rrt=False
        )
    if float(robot.hand_pose()[2, 3]) < 0.10:
        return {"ok": False, "stage": "lift_failed", "reason": "lift_failed"}

    ov_idx_used = -1
    for ov_idx, T_ov in enumerate(FIXED_OVERVIEW_TCP_POSES):
        if robust_kinematic_move(robot, T_ov, max_lin=0.0020, settle_steps=60, tol_m=0.0025, tol_deg=1.2, fk_trim_iters=1):
            ov_idx_used = ov_idx
            break
    if ov_idx_used < 0:
        return {"ok": False, "stage": "look1_move_failed", "reason": "look1_move_failed"}

    # Step 2: Look 1 (Coarse board plane)
    raw_ov = capture_full_d405_depth(robot)
    rng_l1 = np.random.default_rng(int(rng.integers(1 << 30)))
    sock_hz = float(robot.port_spec.socket_half_size_m[2])
    coarse = estimate_board_coarse_from_overview(
        raw_ov, rng_l1, noise_cfg=cfg, hand_eye_bias=ep_bias, socket_half_z_m=sock_hz
    )
    if not coarse.get("ok"):
        return {
            "ok": False,
            "stage": "look1_ransac_failed",
            "reason": str(coarse.get("reason", "look1_failed")),
            "overview_idx": ov_idx_used,
        }

    # Step 3: Autonomous move to 3.5 cm close-up in front of (p_board_coarse, n_coarse) — ZERO H*!
    p_board_coarse = coarse["p_board_coarse"]
    n_coarse = coarse["n_coarse"]
    closeup_cands = build_closeup_tcp_candidates(
        p_board_coarse, n_coarse, float(robot.port_spec.pin_length_m), standoff_m=standoff_m
    )
    cl_idx_used = -1
    for cl_idx, T_cl in enumerate(closeup_cands):
        if robust_kinematic_move(robot, T_cl, max_lin=0.0015, settle_steps=70, tol_m=0.0020, tol_deg=1.0, fk_trim_iters=2):
            cl_idx_used = cl_idx
            break
    if cl_idx_used < 0:
        return {
            "ok": False,
            "stage": "look2_move_failed",
            "reason": "look2_move_failed",
            "overview_idx": ov_idx_used,
            "coarse": coarse,
        }

    # Step 4: Look 2 (Close-up hole & plug-in-hand solve with the EXACT SAME ep_bias)
    raw_cl = capture_full_d405_depth(robot)
    rng_l2 = np.random.default_rng(int(rng.integers(1 << 30)))
    est = estimate_cam_goal(raw_cl, robot.port_spec, rng_l2, noise_cfg=cfg, hand_eye_bias=ep_bias)
    est["overview_idx"] = ov_idx_used
    est["closeup_idx"] = cl_idx_used
    est["p_board_coarse"] = p_board_coarse
    est["n_coarse"] = n_coarse
    est["hand_eye_bias"] = ep_bias
    if not est.get("ok"):
        est["stage"] = "look2_solve_failed"
        return est
    est["stage"] = "ok"
    return est


def _check_joint_path_clearance(
    robot,
    path: np.ndarray,
    H_star_cam: np.ndarray,
    a_unit: np.ndarray,
    L_m: float,
    min_tcp_z_m: float = 0.065,
    min_board_clear_m: float = 0.006,
) -> bool:
    """Verify every waypoint of a planned joint path clears both tabletop and camera-estimated board plane.

    Pure Pinocchio URDF FK + camera-frame board plane `(H_star_cam, a_unit, L_m)` — ZERO `H*` or scene truth.
    """
    from wm.sim.geometry import pose_to_T

    pl = robot.planner
    pm = pl.pinocchio_model
    link_idx = pl.user_link_names.index("panda_hand_tcp")
    n_dof = len(pm.get_joint_limits())
    q_ref = np.asarray(robot.qpos(), dtype=np.float64)[:n_dof].copy()
    T_base = _robot_base_pose_T(robot)
    p_face_cam = H_star_cam[:3, 3] - a_unit * float(L_m)

    for qa in path:
        q_full = q_ref.copy()
        q_full[:7] = qa[:7]
        pm.compute_forward_kinematics(q_full)
        loc = pm.get_link_pose(link_idx)
        T_w = T_base @ pose_to_T(np.asarray(loc.p, dtype=np.float64), np.asarray(loc.q, dtype=np.float64))
        p_tcp = T_w[:3, 3]
        if float(p_tcp[2]) < float(min_tcp_z_m):
            return False
        if float((p_tcp - p_face_cam) @ a_unit) > -float(min_board_clear_m):
            return False
    return True


def _select_corridor_q_pre_candidates(
    robot,
    H_star_cam: np.ndarray,
    a_unit: np.ndarray,
    L_m: float,
    hover_gap_m: float,
    approach_gap_m: float,
) -> list[tuple[np.ndarray, float]]:
    """Rank 7-DOF IK branches at `T_pre` by continuous joint-limit margin along the camera-frame insertion stroke.

    Pure Panda URDF kinematics strictly in the camera frame `(H_star_cam, a_unit, L_m)` — ZERO `H*` or scene truth.
    Returns `(q_pre, min_margin)` sorted by saturating margin (`min(marg, 0.08)`) minus bounded distance penalty.
    """
    import mplib
    from wm.sim.geometry import T_to_pose

    pl = robot.planner
    pm = pl.pinocchio_model
    jlim_all = pm.get_joint_limits()
    n_dof = len(jlim_all)
    jlim = np.vstack(jlim_all[:7]).astype(np.float64)
    q_lo, q_hi = jlim[:, 0], jlim[:, 1]
    q_span = np.maximum(q_hi - q_lo, 1e-6)

    T_pre = H_star_cam.copy()
    T_pre[:3, 3] = H_star_cam[:3, 3] - a_unit * (L_m + approach_gap_m)
    p_pre, q_pre_quat = T_to_pose(T_pre)
    local_pre = pl._transform_goal_to_wrt_base(mplib.Pose(p_pre, q_pre_quat))

    q_now = robot.qpos()
    cands: list[np.ndarray] = []
    # Use n_init_qpos=25 once on q_now and n_init_qpos=1 per fixed Panda seed (avoids redundant fixed-seed restarts)
    seed_jobs = [(q_now, 25)] + [(np.r_[s, q_now[7:n_dof]], 1) for s in PANDA_CORRIDOR_SEEDS]
    for sd, n_init in seed_jobs:
        status, sols = pl.IK(local_pre, sd, n_init_qpos=n_init, threshold=1e-4, return_closest=False)
        if status != "Success" or sols is None:
            continue
        arr = np.asarray(sols, dtype=np.float64)
        if arr.size == 0:
            continue
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != n_dof:
            continue
        for s in arr:
            if np.all(np.isfinite(s)) and all(float(np.abs(s[:7] - u[:7]).max()) > 0.08 for u in cands):
                cands.append(s)
    if not cands:
        return []

    mid_gap = 0.5 * (approach_gap_m + hover_gap_m)
    # Strictly nested monotonic tiers: Tier 2 is an exact prefix of Tier 1 (never coarsening step size!)
    gap_tiers = (
        [L_m + mid_gap, L_m + hover_gap_m, L_m, 0.67 * L_m, 0.33 * L_m, 0.0, -0.002],
        [L_m + mid_gap, L_m + hover_gap_m, L_m, 0.67 * L_m, 0.33 * L_m, 0.0],
        [L_m + mid_gap, L_m + hover_gap_m],
    )
    for gaps in gap_tiers:
        corridor_T = []
        for gd in gaps:
            Tw = H_star_cam.copy()
            Tw[:3, 3] = H_star_cam[:3, 3] - a_unit * gd
            corridor_T.append(Tw)
        scored: list[tuple[bool, float, float, np.ndarray]] = []
        for q0 in cands:
            seq = [q0]
            sq = q0
            ok = True
            for Tw in corridor_T:
                sn = local_dls_ik(robot, Tw, sq)
                if sn is None:
                    ok = False
                    break
                seq.append(sn)
                sq = sn
            if not ok:
                continue
            arr = np.asarray([x[:7] for x in seq], dtype=np.float64)
            min_marg = float(np.min(np.minimum(arr - q_lo[None, :], q_hi[None, :] - arr) / q_span[None, :]))
            dist_now = float(np.linalg.norm(q0[:7] - q_now[:7]))
            # Rank healthy branches (min_marg >= 0.025) lexicographically ahead of pinned branches,
            # saturating margin at 8% with a small bounded distance tie-breaker (<= 0.012)
            score = min(min_marg, 0.08) - 0.004 * min(dist_now, 3.0)
            scored.append((min_marg >= 0.025, score, min_marg, q0))
        if scored:
            scored.sort(key=lambda kv: (kv[0], kv[1]), reverse=True)
            return [(q, marg) for _, _, marg, q in scored]
    return []


def place_at_cam_preinsert(
    robot,
    H_star_cam: np.ndarray,
    axis_cam: np.ndarray,
    pin_length_m: float,
    hover_gap_m: float = 0.005,
    approach_gap_m: float = 0.015,
) -> tuple[bool, float]:
    """Smoothly place held plug at `hover_gap_m` (5.0 mm) in front of `H_star_cam` purely in camera frame.

    1. Validates camera pose, axis, pin length, and strictly ordered standoff bounds (`approach_gap_m > hover_gap_m >= 0`).
    2. Selects corridor-verified 7-DOF IK branches at `T_pre` via pure Panda URDF kinematics (zero `H*`).
    3. Fast-path: if a pre-verified tabletop-clear Cartesian DLS path from Look 2 lands directly on a healthy
       corridor branch (`margin >= 0.025`), executes it smoothly with zero RRT branch flips.
    4. Otherwise retracts/lifts cleanly in free air (`allow_rrt=False`), plans a joint-space path (`plan_qpos` or
       direct linear joint interpolation for `< 0.08 rad` moves), verifies Pinocchio FK tabletop & board clearance
       for EVERY waypoint BEFORE commanding a single step, and executes `1.2 mm` DLS interpolation `T_pre -> T_hov`.
    """
    from wm.sim.geometry import pose_distance

    H_cam = np.asarray(H_star_cam, dtype=np.float64)
    if H_cam.shape != (4, 4) or (not np.all(np.isfinite(H_cam))):
        raise ValueError(f"Invalid H_star_cam shape/values: {H_cam.shape}")
    a_raw = np.asarray(axis_cam, dtype=np.float64)
    if a_raw.shape != (3,) or (not np.all(np.isfinite(a_raw))):
        raise ValueError(f"Invalid axis_cam shape/values: {a_raw}")
    a_norm = float(np.linalg.norm(a_raw))
    if a_norm < 1e-12:
        raise ValueError("axis_cam has near-zero norm")
    a_unit = a_raw / a_norm

    L_m = float(pin_length_m)
    hov_m = float(hover_gap_m)
    app_m = float(approach_gap_m)
    if not (math.isfinite(L_m) and L_m > 0.0 and math.isfinite(hov_m) and hov_m >= 0.0 and math.isfinite(app_m) and app_m > hov_m):
        raise ValueError(f"Invalid standoff geometry: L_m={L_m}, hover_gap_m={hov_m}, approach_gap_m={app_m}")

    T_pre = H_cam.copy()
    T_pre[:3, 3] = H_cam[:3, 3] - a_unit * (L_m + app_m)

    T_hov = H_cam.copy()
    T_hov[:3, 3] = H_cam[:3, 3] - a_unit * (L_m + hov_m)

    ranked_cands = _select_corridor_q_pre_candidates(robot, H_cam, a_unit, L_m, hov_m, app_m)
    if not ranked_cands:
        return False, float("inf")

    # Path A (Preferred): Pre-verify direct tabletop-clear Cartesian DLS move to T_pre WITHOUT stepping PhysX
    reached_pre = False
    board_clear_m = min(0.006, 0.5 * app_m)
    z_floor_a = max(0.025, min(0.065, float(T_pre[2, 3]) - 0.002, float(robot.hand_pose()[2, 3]) - 0.002))
    dls_targets = _plan_cartesian_dls(robot, T_pre, max_lin=0.0015, max_ang_deg=1.0)
    if dls_targets is not None:
        q_end = dls_targets[-1]
        matched_branch = any(
            marg >= 0.025 and float(np.abs(q_end[:7] - qc[:7]).max()) <= 0.15 for qc, marg in ranked_cands
        )
        dls_arr = np.asarray([q[:7] for q in dls_targets], dtype=np.float64)
        if matched_branch and _check_joint_path_clearance(
            robot, dls_arr, H_cam, a_unit, L_m, min_tcp_z_m=z_floor_a, min_board_clear_m=board_clear_m
        ):
            for sol in dls_targets:
                robot._command(sol, 2)
            for _ in range(60):
                robot._command(q_end, 1)
                dt_p, dr_p = pose_distance(robot.hand_pose(), T_pre)
                if dt_p < 2e-4 and math.degrees(dr_p) < 0.15 and _arm_max_qvel(robot) < 2e-3:
                    break
            _apply_fk_trim_dls(robot, T_pre, fk_trim_iters=1)
            dt_p, dr_p = pose_distance(robot.hand_pose(), T_pre)
            if dt_p <= 0.0020 and math.degrees(dr_p) <= 1.0 and float(np.abs(robot.qpos()[:7] - q_end[:7]).max()) <= 0.15:
                reached_pre = True
            else:
                # Physical execution failed after moving near T_pre — never launch bare-URDF RRT from contact!
                return False, float("inf")

    # Path B: Genuine branch reconfiguration — retract/lift clear in free air first, then FK-clearance-checked joint move
    if not reached_pre:
        H_cur = robot.hand_pose()
        T_clear = H_cur.copy()
        T_clear[:3, 3] = H_cur[:3, 3] - a_unit * 0.030
        T_clear[2, 3] = max(float(H_cur[2, 3]) + 0.045, 0.165)
        _move_cartesian_dls(robot, T_clear, max_lin=0.0025, max_ang_deg=1.5, settle_steps=20)

        z_floor_b = max(0.025, min(0.065, float(T_pre[2, 3]) - 0.002))
        chosen_path: np.ndarray | None = None
        chosen_q: np.ndarray | None = None
        q_start = robot.qpos()
        for q_cand, _ in ranked_cands[:4]:
            dq_max = float(np.abs(q_cand[:7] - q_start[:7]).max())
            if dq_max < 0.08:
                n_lin = max(2, int(math.ceil(dq_max / 0.01)))
                cand_path = np.linspace(q_start[:7], q_cand[:7], n_lin + 1)[1:]
            else:
                res = robot.planner.plan_qpos([q_cand], q_start, time_step=0.05, planning_time=2.0)
                if res.get("status") != "Success":
                    continue
                cand_path = np.asarray(res["position"], dtype=np.float64)
                if (
                    cand_path.ndim != 2
                    or cand_path.shape[0] == 0
                    or cand_path.shape[1] < 7
                    or (not np.all(np.isfinite(cand_path)))
                    or float(np.abs(cand_path[-1, :7] - q_cand[:7]).max()) > 0.05
                ):
                    continue
            if _check_joint_path_clearance(
                robot, cand_path, H_cam, a_unit, L_m, min_tcp_z_m=z_floor_b, min_board_clear_m=board_clear_m
            ):
                chosen_path = cand_path
                chosen_q = q_cand
                break

        if chosen_path is None or chosen_q is None:
            return False, float("inf")

        for qa in chosen_path:
            robot._command(qa[:7], 1)
        q_end7 = chosen_path[-1][:7].copy()
        for _ in range(60):
            robot._command(q_end7, 1)
            dt_p, dr_p = pose_distance(robot.hand_pose(), T_pre)
            if dt_p < 0.0015 and math.degrees(dr_p) < 0.5 and _arm_max_qvel(robot) < 2e-3:
                break
        _apply_fk_trim_dls(robot, T_pre, fk_trim_iters=1)
        dt_p, dr_p = pose_distance(robot.hand_pose(), T_pre)
        if not (
            dt_p <= 0.0020
            and math.degrees(dr_p) <= 1.0
            and float(np.abs(robot.qpos()[:7] - chosen_q[:7]).max()) <= 0.15
        ):
            return False, float("inf")

    if not robust_kinematic_move(
        robot, T_hov, max_lin=0.0012, settle_steps=80, tol_m=0.0015, tol_deg=0.8, fk_trim_iters=3, allow_rrt=False
    ):
        return False, float("inf")

    dt, _ = pose_distance(robot.hand_pose(), T_hov)
    return True, float(dt * 1000.0)


# =============================================================================
# Shared CameraErrorBank Sampler (50% Empirical `train` eps_cam + 50% 4-Quadrant Symmetric +-2 mm)
# =============================================================================

UNIFORM_SCALE_MM = np.array([1.0, 2.0, 2.0, 0.5, 0.5, 0.5], dtype=np.float32)


class CameraErrorBank:
    """50/50 Mixed Start Error Sampler strictly built on `train` (32 grasps ONLY):

    - `empirical_prob` (default 0.50): signed 6D `eps_cam` measured by the two-stage autonomous camera
      pipeline on `train` (matched by port, preserving physical camera bias & cross-axis correlations).
    - `1 - empirical_prob` (default 0.50): 4-quadrant balanced symmetric uniform `[-1, 1] * [1.0, 2.0, 2.0, 0.5, 0.5, 0.5]` mm
      so the policy searches all 4 quadrants without memorizing any single-sided training camera bias!
    """

    def __init__(
        self,
        bank_path: str | Path,
        device: torch.device | str = "cpu",
        empirical_prob: float = 0.50,
        uniform_scale_mm: np.ndarray = UNIFORM_SCALE_MM,
        allow_noiseless: bool = False,
        split_path: str | Path | None = None,
        verify_split: bool = True,
    ):
        if not (0.0 <= empirical_prob <= 1.0):
            raise ValueError(f"empirical_prob must be in [0, 1], got {empirical_prob}")
        usc = np.asarray(uniform_scale_mm, dtype=np.float64)
        if usc.shape != (6,) or (not np.all(np.isfinite(usc))) or np.any(usc < 0.0):
            raise ValueError(f"uniform_scale_mm must be finite non-negative (6,), got {usc}")
        p = Path(bank_path)
        if not p.is_file():
            raise FileNotFoundError(f"CameraErrorBank file not found: {p}")
        with np.load(p, allow_pickle=False) as z:
            split_name = str(z["split"]) if "split" in z else "unknown"
            if split_name != "train":
                raise ValueError(
                    f"LEAKAGE GUARD: CameraErrorBank must load split='train', got {split_name!r} from {p}"
                )
            if "noise_enabled" in z and (not bool(z["noise_enabled"])) and (not allow_noiseless):
                raise ValueError(
                    f"CameraErrorBank loaded a --no-noise bank ({p}); pass allow_noiseless=True only for ablations"
                )
            if "gid" not in z:
                raise KeyError(f"CameraErrorBank {p} missing required 'gid' provenance array")
            eps = np.asarray(z["eps_cam"], dtype=np.float32)
            port_ids = np.asarray(z["port_id"], dtype=np.int64)
            gids = np.asarray(z["gid"], dtype=np.int64)

        if verify_split:
            from blindins.analysis_common import load_locked_split

            sp_p = Path(split_path) if split_path is not None else (p.parent / "split.json")
            split_gids = load_locked_split(sp_p)
            bank_gid_set = set(np.unique(gids).tolist())
            leaked_gids = bank_gid_set - split_gids["train"]
            if leaked_gids:
                raise ValueError(f"LEAKAGE GUARD: CameraErrorBank {p} contains non-train gids: {sorted(leaked_gids)}")

        if eps.ndim != 2 or eps.shape[1] != 6 or len(eps) < 16 or (not np.all(np.isfinite(eps))):
            raise ValueError(f"Invalid eps_cam array shape/values in {p}: shape={eps.shape}")
        if len(port_ids) != len(eps) or len(gids) != len(eps) or (not np.all((port_ids >= 0) & (port_ids < 4))):
            raise ValueError(f"Invalid port_id/gid arrays in {p}: expected matching length and port_id in [0, 3]")

        self.device = torch.device(device)
        self.empirical_prob = float(empirical_prob)
        self.uniform_scale = torch.as_tensor(usc.astype(np.float32), device=self.device)
        self.by_port: list[torch.Tensor] = []
        for p_i in range(4):
            sub = eps[port_ids == p_i]
            if len(sub) < 4:
                raise ValueError(f"Port {p_i} has too few train eps_cam samples ({len(sub)}) in {p}")
            self.by_port.append(torch.as_tensor(sub, dtype=torch.float32, device=self.device))
        self.eps_np_by_port = [eps[port_ids == p_i].copy() for p_i in range(4)]
        self.uniform_scale_np = usc.copy()

    def sample_torch(self, port_assign: torch.Tensor, quad_assign: torch.Tensor | None = None) -> torch.Tensor:
        """Sample `(B, 6)` float32 `eps` mixing `empirical_prob` bank + `1 - empirical_prob` 4-quadrant uniform."""
        if port_assign.ndim != 1 or port_assign.is_floating_point() or port_assign.dtype == torch.bool:
            raise ValueError(f"port_assign must be 1D integer tensor, got shape={tuple(port_assign.shape)} dtype={port_assign.dtype}")
        if port_assign.device != self.device:
            port_assign = port_assign.to(self.device)
        B = int(port_assign.shape[0])
        if B == 0:
            return torch.empty((0, 6), dtype=torch.float32, device=self.device)
        if not bool(((port_assign >= 0) & (port_assign < 4)).all().item()):
            raise ValueError("CameraErrorBank.sample_torch received port_assign outside [0, 3]")

        out = (torch.rand((B, 6), device=self.device) * 2.0 - 1.0) * self.uniform_scale[None, :]
        if quad_assign is not None:
            if quad_assign.ndim != 1 or quad_assign.shape[0] != B or quad_assign.is_floating_point() or quad_assign.dtype == torch.bool:
                raise ValueError(
                    f"quad_assign must be 1D integer tensor of length {B}, got shape={tuple(quad_assign.shape)} dtype={quad_assign.dtype}"
                )
            q = torch.remainder(quad_assign.to(self.device), 4)
            sy = torch.where((q // 2) == 0, 1.0, -1.0)
            sz = torch.where((q % 2) == 0, 1.0, -1.0)
            out[:, 1] = sy * out[:, 1].abs()
            out[:, 2] = sz * out[:, 2].abs()
        elif B >= 4:
            q0 = int(torch.randint(0, 4, (), device=self.device).item())
            q = (torch.randperm(B, device=self.device) + q0) % 4
            sy = torch.where((q // 2) == 0, 1.0, -1.0)
            sz = torch.where((q % 2) == 0, 1.0, -1.0)
            out[:, 1] = sy * out[:, 1].abs()
            out[:, 2] = sz * out[:, 2].abs()

        if self.empirical_prob <= 0.0:
            return out
        use_emp = torch.rand((B,), device=self.device) < self.empirical_prob
        for p_i in range(4):
            m = use_emp & (port_assign == p_i)
            cnt = int(m.sum().item())
            if cnt > 0:
                pool = self.by_port[p_i]
                idx = torch.randint(0, len(pool), (cnt,), device=self.device)
                out[m] = pool[idx]
        return out

    def sample_np(self, port_id: int, rng: np.random.Generator, quad_id: int | None = None) -> np.ndarray:
        """Sample single `(6,)` float64 `eps` for real PhysX online collection worker."""
        if isinstance(port_id, bool):
            raise ValueError("port_id must be an integer in [0, 3], not bool")
        pid = operator.index(port_id)
        if not (0 <= pid < 4):
            raise ValueError(f"CameraErrorBank.sample_np received port_id={pid} outside [0, 3]")
        if rng.random() < self.empirical_prob:
            pool = self.eps_np_by_port[pid]
            return pool[int(rng.integers(0, len(pool)))].astype(np.float64).copy()
        u = rng.uniform(-1.0, 1.0, size=6) * self.uniform_scale_np
        if quad_id is not None:
            if isinstance(quad_id, bool):
                raise ValueError("quad_id must be an integer, not bool")
            q = operator.index(quad_id) % 4
            u[1] = (1.0 if (q // 2) == 0 else -1.0) * abs(u[1])
            u[2] = (1.0 if (q % 2) == 0 else -1.0) * abs(u[2])
        return u
