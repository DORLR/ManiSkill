# DreamIn v2 Cleanup & Data Provenance Record

## 1. Preserved v1 Artifacts (Untouched)
- Remote v1 directory `/root/autodl-tmp/blind_insertion/` (all v1 code, `data/`, `runs/`, `results/`, reports) was **NOT modified or deleted** (verified by SHA-256 diff against `/tmp/v1_sha_before.txt`).
- Local v1 mirror `/home/qingxin/projects/dreamIn/` was **NOT modified or deleted**.
- Only `data/split.json` (locked train/dev/test grasp split), `data/wm_v1_src/*/*/grasp.json` (port insertion axis metadata), `third_party/` (ManiSkill simulator), and `egl_nvidia_icd.json` are read-only symlinked into `/root/autodl-tmp/blind_insertion_v2/`.

## 2. Aborted & Wiped Trial Run (2026-12-08 05:32–05:40 CST)
- **What was stopped and deleted**:
  - Aborted the 5-minute Stage 1 pilot started at `2026-12-08 05:32:47` (master PID `106562`) and removed all partial files under:
    - `/root/autodl-tmp/blind_insertion_v2/runs_v2_cadfree/*`
    - `/root/autodl-tmp/blind_insertion_v2/logs_v2/*`
    - `/root/autodl-tmp/blind_insertion_v2/results_v2_cadfree/closed_spiral_v2_tuned.json` (partial)
    - `/root/autodl-tmp/blind_insertion_v2/results_v2_cadfree/smoke_test*.json` (pre-run smoke logs)
    - `/tmp/dev_diag_only.json`, `/tmp/check_32_grasps.py`, `/tmp/test_analytic_standoff.py`
  - **Kept**: `/root/autodl-tmp/blind_insertion_v2/results_v2_cadfree/T_hp_nominal.json` (pure v2 fixed-grasp `-35 deg, -20 mm` one-time nominal calibration on the 32 train aperture-placement entries; 0.000 mm spread across all 4 train ports & 8 sampled unseen shapes).
- **Reason**: That pilot initialized Round-0 world models from the v1 offline dataset `data/merged_train_states.npz`. Per user instruction, **zero v1 rows** may enter DreamIn v2 training; the offline exploration dataset is now collected 100% from scratch under the native v2 protocol (`scripts/v2_collect_offline_wm.py` -> `data_v2/v2_train_states.npz`), and `scripts/train_cam_dyna.py` hard-rejects any non-v2 dataset (`V1 DATA GUARD`).

## 3. Legacy Naming & Protocol Corrections (v1 `split.json` vs v2 Terminology)
- **Fixed board + randomized aperture offset (`FRONT_FIXED_SOCKET_POSE`)**:
  - The socket board itself is stationary (`board_actor_pose_fixed_across_episodes=True`); each `episode_seed` randomizes the **aperture `(dy, dz)` offset by `±20 mm`** on the fixed vertical board (Look-1 overview camera poses operate in this fixed workspace).
  - The 32 `train` / 9 `dev` / 12 `test` entries in `data/split.json` (legacy key `"grasp"`) index disjoint `port + episode_seed` aperture-placement entries. Legacy `"pitch_deg"` and `"grasp_pos_m"` columns in `data/split.json` are discarded everywhere; all v2 episodes use **ONE repeatable fixed grasp** (`-35° ± 2°, -20 ± 1 mm`) registered to the plug's front-shoulder mechanical datum (`x=0` in ManiSkill `PandaWristCamFixedCharger`, 0-DoF rigid mount, verified shape-independent across all 4 train ports and 8 sampled unseen shapes in `T_hp_nominal.json`).
- **Permanent baseline & metric updates (2026-12-08)**:
  - **Spiral permanently removed**: Deleted `scripts/tune_closed_spiral.py`, terminated the in-progress Stage 1 spiral tuning worker (`PID 112945`) and removed its partial logs/outputs, and removed spiral from `v2_eval_cadfree.py`, `v2_run_stage1.sh`, `v2_select_dev.py`, and `v2_smoke_test.py`.
  - **Imitation Learning scope**: Locked to **BC + DM (Diffusion)** only (no DAgger).
  - **Primary metric**: **4-port equal-weight macro strict success** (compute each port A/B/C/D's strict success rate first, then average the 4 ports equally), used for both `dev + dev_inj` selection (`v2_select_dev.py`) and primary reporting.
  - **Zero test-set HP leakage**: `cat_ar_mp03_s0` and `cat_ar_mp15_s0` are compared strictly on `dev + dev_inj` under variant `cat_ar_s0`, sending only the single dev-winning `(min_p, round)` checkpoint to locked `test / test_inj / unseen_f / unseen_g`.


