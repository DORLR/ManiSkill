# Code map: WMInsertion-v2 env + DreamIn-v2 consumers (for the Franka -> PiPER swap)

Read-only study, 2026-12-14. Path abbreviations:
- `MS`  = `third_party/ms_automate-autodl/mani_skill`
- `T`   = `MS/envs/tasks/tabletop/wminsertion_v2`
- `WM`  = `third_party/ms_automate-autodl/world_model/src/wm`
- `BL`  = `third_party/ms_dreamin-v2-baselines`
- `PIPER` = `inputs/ramy_rs5_snapshot_2026-12-14/stacks/piper`

Registered env id: `WMInsertionChargerRandomized-v2` (`T/env.py:49,104`, max_episode_steps 800; the consumers
override it with 1e6, `WM/env/robot.py:32,70`). Version gate: it raises unless mani_skill==3.0.0b4 and
sapien==3.0.0b1 (`T/env.py:177-184`).

---------------------------------------------------------------------------------------------------
## 1. How the env is built

### Class chain
`WMInsertionChargerEnvV2(PlugChargerEnv)` (`T/env.py:105`) -> `PlugChargerEnv(BaseEnv)` (`MS/envs/tasks/tabletop/plug_charger.py:21`).
The constructor (`T/env.py:116-213`) requires num_envs=1 and the CPU backend (`:133-137`), reconfiguration_freq=1
(the board is rebuilt every reset, `:145`), and robot_uids = `ROBOT_UID_BY_PORT[port]` (`:139-142`). Defaults are
`obs_mode="rgbd"` and `control_mode="pd_joint_pos"` (`:210-211`). The only camera is the robot's wrist camera
(`_default_sensor_configs` returns [] at `:215-217`). `_native_rgb256_config` (`T/common.py:50`) forces 256x256;
the consumers monkey-patch it to a 640x480, 87 deg HFOV D405 (`WM/sim/env_adapter.py:36-38`, `WM/sim/config.py:136`).

### Sim / control frequency
`PlugChargerEnv._default_sim_config` returns `SimConfig()` (`plug_charger.py:37-39`). Defaults: **sim_freq=100,
control_freq=20** (`MS/utils/structs/types.py:86,88`), so 5 physics substeps per control step
(`MS/envs/sapien_env.py:239,842-847`). SceneConfig defaults: solver_position_iterations=15, contact_offset=0.02,
enable_pcm, and default material friction 0.3/0.3 (`types.py:44-74`). The robot articulation is raised to
**>=128 position iterations** (`T/robot.py:93,152-171`).

### Scene, board, socket
- `_load_scene` (`T/env.py:254-270`): TableSceneBuilder (table top at z=0; the robot base is set at **(-0.615,0,0)**,
  `T/env.py:380`). Charger = the robot link `wm_charger` (`:269`). Receptacle = `_build_receptacle` (`:272-286`):
  one **kinematic** actor (`build_kinematic`, so it is perfectly rigid) made of boxes from `partition_socket`, with the
  same boxes used for collision and visuals.
- Fixed socket pose `FRONT_FIXED_SOCKET_POSE` = p (0.05573, -0.08228, **0.100**), q wxyz (0.06714, 0, 0, -0.99774)
  (`T/env.py:52-60`), i.e. socket yaw = -172.30 deg. It is set at `T/env.py:405-409`. Native random draws are still
  consumed for the RNG (`:382-402`) and then discarded.
- Goal (aligned plug-origin pose) = `board * T(0,dy,dz) * Rz(pi)` (`T/env.py:585-590`, documented in `T/ports.py:1-5`).
  Goal +X points **into** the board. **In world frame the insertion axis is horizontal, (0.991, 0.134, 0)**
  (yaw +7.70 deg). The board face is the socket-local X=0 plane at about x=0.056, y=-0.082. The board solid lies at
  socket-local X in [-2*rx, 0] (`T/ports.py:208-212,248`), which is world +x behind the face (A: 20 mm thick,
  100x100 mm, so z spans 0.05-0.15 m).
- Hole offset (dy,dz) ~ U(+-20 mm)^2 per episode (`T/geometry.py:273,387-396`, used at `T/env.py:255-266`). The
  exterior is fixed and only the apertures move.
- `socket_holes` (`T/ports.py:178-196`): each hole = pin cross-section + **clearance 0.5 mm per side**
  (`CLEARANCE_M`, `T/ports.py:18,101-102`). Hole y is mirrored (`dy - y`) because of the Rz(pi).

### Ports A-D (`T/ports.py:152-169`)
Pin length = 2 x pin_half_length: **A 16 mm, B 18, C 20, D 14**.
| port | housing half (m) | board half (m) | pins (center yz, half yz) |
|---|---|---|---|
| A | .020,.015,.012 | .010,.050,.050 | 2 blades (+-7,0) mm, 0.75x3.2 half |
| B | .025,.018,.014 | .010,.050,.045 | 1 flat (0,0), 6x1.8 half |
| C | .022,.018,.012 | .012,.060,.050 | 3 square pins, 1.6 half |
| D | .030,.022,.015 | .010,.055,.045 | 2 pins (one flat, one tall) |

Plug frame: origin at the pin roots, +X toward the tips. Pins are boxes at x in [0,L] (`pin_boxes`, `:110-113`) and
the housing is a box at x<0 (`:116-117`). Port A uses the native 5-box partition (`:199-213`). Others use a grid
partition (`:226-249`).

### Plug attachment: rigid, 0-DoF, inside the articulation
`PandaWristCamFixedCharger._load_articulation` (`T/robot.py:103-179`) parses the unchanged Panda URDF and adds a child
link `wm_charger` to **`panda_hand`** with a `"fixed"` joint (`:126-130`). Pin and housing boxes become its
collision and visual shapes (`:135-147`). There is no D6 constraint and no grasp DoF. At reset the joint anchor is
rewritten so the charger keeps its tabletop pose at the IK-reached hand pose: `joint.pose_in_parent = hand.inv()*plug`
(`T/env.py:478-482`). Gravity is re-enabled on the charger only (`T/robot.py:181-185`, `T/env.py:484`); BaseAgent
disables gravity on every robot link as "gravity compensation" (`MS/agents/base_agent.py:211-214`).
`FixedLinkGrasp` (`T/robot.py:214-294`) is only an audit facade. It asserts the joint is fixed and there are 9 active
DoF (`:226-229`).
The fingers are commanded closed on the housing (width = housing half-y, `T/env.py:469`; gripper action -1 ->
target -0.01 m). The finger-charger contact is internal (same articulation, self-collision on) and is why the
solver iterations are 128 (`T/robot.py:149-151`).
Per-port agents: `PandaWristCamFixedCharger{,B,C,D}` with uid `panda_wristcam_wminsertion_v2[_port_x]`
(`T/robot.py:96-211`).

### Reset (`_initialize_episode`, `T/env.py:343-683`)
1. Panda qpos rest keyframe (`:359-379`), base pose (`:380`), temporary uid swap to `"panda_wristcam"` for
   TableSceneBuilder (`:351-356`).
2. The plug pose is fixed on the table: `_front_fixed_charger_pose` = goal translated -(L+12 mm) along goal X, at
   z = housing half-z (`T/env.py:61-77,191`).
3. Grasp: top-down (approaching = (0,0,-1)) OBB grasp (`compute_grasp_info_by_obb`, `:416-428`). The grip center is
   at plug-local (grasp_position_m, 0, 1.5 mm) (`:429-431`). The canonical TCP comes from Panda
   `build_grasp_pose` (`:432-434`, `MS/agents/robots/panda/panda.py:269-279`). It is then rotated by the grasp pitch
   about TCP-y (`:436-453`). Pitch range [-60,-20] deg, grasp x [-30,-10] mm (`T/geometry.py:267-271`). v2 uses a
   fixed **-35 deg +- 2, -20 mm +- 1 mm** (`BL/blindins/core.py:57-60`, `BL/blindins/v2_sim.py:123-131`).
4. mplib IK to that TCP (`:454-475`, planner `move_group="panda_hand_tcp"`, 7-joint vel limits, `:288-305`). Then
   set_qpos, the fixed-joint anchor (above), and `controller.reset()` (`:485`).
5. The final goal_pose is set with the hole offset (`:585-590`).

### Controller, action and compliance
- Panda controller configs: `MS/agents/robots/panda/panda.py:77-212`. In `pd_joint_pos` the arm uses
  `PDJointPosControllerConfig(lower=None, upper=None, stiffness=1e3, damping=1e2, force_limit=100,
  normalize_action=False)` (`:69-71,82-90`). The gripper uses `PDJointPosMimicControllerConfig(-0.01, 0.04, 1e3, 1e2,
  100)` (`:170-177`), with normalize_action=True so -1 means -0.01.
- `PDJointPosController.set_action` (`MS/agents/controllers/pd_joint_pos.py:73-91`): absolute joint targets. With
  `interpolate=False` (the default, `:121`) the target is applied as a **step** at the first substep. With
  `interpolate=True` it ramps linearly from the *measured* qpos over the `_sim_steps` substeps (`:88-99`).
- **Compliance model:** the only compliance is the joint-space PD drive (K=1000 Nm/rad, D=100 Nms/rad, |tau|<=100 Nm
  per joint, drive mode "force") with gravity disabled. The effective Cartesian stiffness is J^-T K J^-1, with no
  Cartesian impedance. The socket is kinematic, the plug is rigidly fixed, and the PhysX contacts are rigid, so there
  is **no contact stiffness parameter**. The `pd_ee_delta_pose` configs exist (`panda.py:114-125`) but are
  **not used**.
- The consumers do not call `env.step`. `Robot._command(q7, n)` calls `base._step_action(np.r_[q7, -1.0])` n times
  (`WM/sim/env_adapter.py:149-152`). Each call runs 5 x 10 ms substeps, with no reward and no observation.

### Contact force readout
- `base.scene.get_pairwise_contact_forces(base.charger, base.receptacle)` = the pairwise impulse / timestep
  (`MS/envs/scene.py:584-596`). It reflects **only the last physics substep** of the control step. Used as telemetry
  only, never as a policy input: `BL/scripts/v2_eval_cadfree.py:507-509` (max_force_n),
  `BL/scripts/eval_live_cam.py:248-252` ("NEVER fed to controller").
- Per-substep version: `BL/scripts/v2_trace_force.py:105-121` (iterates `scene.px.get_contacts()`, impulse/dt).
- Expert guard: the sum of all contacts touching the receptacle, |impulse| x sim_freq, with an 80 N limit
  (`MS/examples/motionplanning/panda/solutions/wminsertion_v2/scripted.py:55,195-199,247`).

---------------------------------------------------------------------------------------------------
## 2. Observation / state API used by the consumers

### Robot wrapper
`WM/env/robot.py:59-132` `Robot(port)` -> `gym.make(ENV_ID, port_type, obs_mode="state")`. It inherits from
`WM/sim/env_adapter.py:74-225`:
- `reset(seed, pitch_deg, grasp_pos_m)` -> `env.reset(seed, options={grasp_pitch_deg, grasp_position_m})`, then caches
  `self.planner = base._planner()` (`env_adapter.py:84-90`). In no-render workers, `BL/blindins/wm_glue.py:10-17`
  replaces the twin-camera reset with this one.
- `qpos()` (9,), and `hand_pose()` = mplib/pinocchio FK of **`panda_hand_tcp`** composed with the robot base pose
  (`env_adapter.py:93-108`).
- `_ik` uses mplib IK with a 0.25 rad branch-jump guard on `[:7]` (`:132-147`). `_command` (`:149-152`). `move_to`
  (`:154-177`).
- `frame()` returns wrist RGB / float depth / segmentation, the "wm_charger" link is class plug (`WM/env/robot.py:82-132`).
- No-render patch: `BL/blindins/norender.py:55-173` (PhysX-only scene, no sensors, table box of 0.9196 m height).
  Enabled through `BL/scripts/train_cam_dyna.py:155-166` `_setup_worker`.

### Frames and state
- `H*` = inserted hand pose = `T_goal @ inv(T_hp0)`, where T_hp0 = hand->charger right after reset
  (`BL/blindins/v2_sim.py:184-186`). Truth: training/tuning only.
- Port axes `R = port_axes(axis)`: e_x = insertion axis, e_z = world up orthogonalized (`WM/sim/geometry.py:46-52`).
  The axis comes from `grasp.json["axis"]` (measured from expert hand motion; `BL/scripts/train_cam_dyna.py:276-285`).
  At eval the camera gives `axis_cam`, `R_cam`, `H_star_cam`.
- Policy state `x = relative_state(hand_pose, H*, R) * [1000,1000,1000,17,17,17]`: mm, and rotvec x
  ROT_LEVER_MM=17 (`WM/sim/geometry.py:55-60`, `BL/baselines/blind_env_core.py:160,250`). Policy-frame obs:
  `xg = x + eps`, `ug = cmd - x`, `da = cmd - cmd_prev`, 18 per frame x HIST=8 (`BL/blindins/core.py:255-269`). o23
  adds 5 search-coverage numbers (`blind_env_core.py:114-132`).
- `face_rel = x[0] + L_mm` (pin-tip axial position relative to the board face) is a WM input feature only
  (`BL/blindins/cont_wm.py:138`, `cat_wm.py:388`). The free-space gate is face_rel < -4 mm (`core.py:55`,
  `blind_env_core.py:96`).
- The contact force is **not** in the observation (see section 1).

### Action -> robot (identical in training `blind_env_core.py:303-328` and eval `v2_eval_cadfree.py:454-500`)
`a in [-1,1]^6` x `ACT_SCALE=[1.2,1,1 mm, 0.08,0.08,0.08 lever-mm]` (`core.py:29`) -> `cmd = clip(cmd+a, -eps+-BOX)`
(BOX = [55,14,14,3,3,3], `core.py:30`) -> lead = cmd - x capped at **u_cap** (training U(1.25,2.0) mm,
`train_cam_dyna.py:106-107`; eval 2.0) -> `pose_from_state(cmd/scale, H*, R)` -> `local_dls_ik` (7-DoF Pinocchio DLS
on `panda_hand_tcp`, |dq|<=0.25, `BL/blindins/cam_goal.py:635-745`) -> `robot._command(sol, 1)` (one 50 ms control
step, step target). If IK fails, the robot holds its current qpos. Horizon: V2_STEPS=240 (`core.py:46`).

### Success checks
- Consumer strict: `diagnosis(_truth_rel(robot))`, where `_truth_rel` = charger pose in the goal frame
  (`WM/data/recorder.py:233-236`). depth_left = -rel.x, lateral = hypot(y,z), angle
  (`WM/data/outcome.py:210-215`). **strict = |depth|<1.25 mm & lateral<2 mm & angle<4 deg**
  (`blind_env_core.py:347-351`, `v2_eval_cadfree.py:504-508`). The policy-frame reward analogue is `strict_pose`
  (`core.py:156-178`).
- Env `evaluate()`: dist<=5 mm & angle<=0.2 rad (`plug_charger.py:242-249`, unused). The detailed geometry metric is
  `T/metrics.py:102-189` (`depth_ok`, slot margins).

### Reset arguments / episode protocol
- Training (`blind_env_core.py:175-263`): pick a train grasp (port, episode_seed, axis), `sample_fixed_grasp`
  (pitch -35+-2, pos -20+-1 mm), `robot.reset(seed, pitch, pos)`, then `setup_standoff_v2` (`v2_sim.py:170-220`). That
  lifts +0.11 m (z>=0.17) and calls `place_at_cam_preinsert` to H* - axis*(L+12 mm) (`BACK_GAP_M`,
  `WM/collect/explore.py:72`). The state is snapshotted (`get_state_dict`). Per episode: restore the snapshot,
  `controller.reset()`, sample eps (`DiskErrorSampler`, `v2_sim.py:35-120`: lateral disk r<=5 mm, axial +-1.5 mm,
  rot<=0.75 lever-mm), and run `place_with_offset_v2` (`v2_sim.py:223-258`, `Explorer.place`
  `WM/collect/explore.py:229-260`). The start true tip gap is 35 - L + eps0 in [13.5, 22.5] mm (`v2_sim.py:146-154`).
  The `spec` override takes grasp_idx, grasp_v2, eps, u_cap (`blind_env_core.py:218-232`).
- Eval look/hover (`v2_eval_cadfree.py:290-423,628-713`; the same flow is `cam_goal.run_autonomous_two_stage_cam`,
  `cam_goal.py:1421-1513`):
  1. Lift: the TCP goes up +0.11 m.
  2. Look 1 from the fixed overview TCP poses (world (-0.135, +-0.035, 0.255-0.26), pitched 50 deg down,
     `cam_goal.py:68-89`): RANSAC fit of the board plane.
  3. Move to a 3.5 cm close-up with wrist pitch -45/-42/-48 (`cam_goal.py:570-600`).
  4. Look 2 gives `H_star_cam`, `axis_cam`, `R_cam`.
  5. `place_at_cam_preinsert` to hover at L_HOVER_NOM 20 + HOVER_GAP 15 mm, approach 25 mm (`core.py:48-51`,
     `cam_goal.py:1643-1790`).
  6. Snapshot, then paired 240-step rollouts per controller.

---------------------------------------------------------------------------------------------------
## 3. Unseen shapes and port geometry
- Ports are `PortSpec`s (`T/ports.py:78-147`): housing box, board half size, pin half length, and a list of
  `PinSpec(center_yz, half_size_yz)`. The holes and the board partition are derived from them (`socket_holes`,
  `partition_socket`). The agent class carries `port_spec`, so **each shape needs its own registered agent subclass**.
- `WM/sim/ports_ext.py:30-94`: G00..G149, 1-4 rectangular pins, pin length 14-20 mm, 0.5 mm clearance. At runtime it
  extends `ports.PORT_TYPES/PORT_SPECS` and creates subclasses of **`robot.PandaWristCamFixedCharger`**
  (`:88-93`), adding them to `ROBOT_UID_BY_PORT` and `SUPPORTED_ROBOTS`.
- `BL/blindins/unseen_shapes.py`: F00..F11 4-pin shapes, same generator plus a >=0.8 mm tile guard (`:52-97,100-169`,
  also subclassing `PandaWristCamFixedCharger`, `:157-163`). `list_valid_unseen_shapes` excludes G19/G42/G45/G49
  (`:172-207`). `set_socket_clearance_m` overrides clearance (0.05-2 mm) before reset and keeps the A 5-box topology
  (`:29-49,210-230`).

---------------------------------------------------------------------------------------------------
## 4. Plugging in PiPER: minimal change set

### Franka-specific assumptions found
| where | assumption |
|---|---|
| `T/robot.py:84,97,126,219,228` | `PandaWristCam` base, parent link `panda_hand`, 9 active DoF |
| `T/env.py:292-302` | mplib move_group `panda_hand_tcp`, `np.ones(7)` vel/acc limits, SRDF = urdf.replace(.urdf,.srdf) |
| `T/env.py:351-380` | Panda rest qpos (9), uid swap to `panda_wristcam`, **base at x=-0.615** |
| `T/env.py:420-434,469` | Panda `build_grasp_pose` convention (TCP z = approach, y = closing), finger width = housing half-y |
| `MS/agents/robots/panda/panda_wristcam.py:19-31` + `panda_v3.urdf:340-356` | wrist cam on `camera_link` (hand + (0.035,0,0.036), rpy (0,-pi/2,pi)) |
| `WM/sim/env_adapter.py:104,144-152,174` | FK link `panda_hand_tcp`, `[:7]` slicing, action `[q7, -1.0]` |
| `BL/blindins/cam_goal.py:44,603-611,614-620,667,672-741,866,1533-1772` | `_NOMINAL_P_TCP_CAM`, `PANDA_CORRIDOR_SEEDS`, 7-DoF DLS, `panda_hand_tcp`, `[:7]` |
| `WM/collect/explore.py:222-227` | `_joint_move` on `[:7]` |
| `WM/sim/ports_ext.py:89`, `BL/blindins/unseen_shapes.py:157-160` | subclass `PandaWristCamFixedCharger` |

**Geometry consequence.** Insertion is **horizontal along world (+0.991, +0.134, 0)** into a vertical board centered
at z = 0.10 m, x ~ 0.056. It is not straight down. The hand approaches from above and is pitched: the TCP z axis is
tilted by the grasp pitch (about -35 deg) from vertical in the plug's x-z plane, and the plug is level. The Panda base
sits 0.67 m horizontally from the board face. **That is beyond the PiPER reach (~0.63 m), so the PiPER base must move
closer** (e.g. x ~ -0.30 to -0.35; validate with IK over the hover, insertion, lift (z>=0.17) and overview poses).
The overview poses are world-fixed (x=-0.135, z~0.26) and must also be reachable with a downward-pitched wrist.

### Recommended minimal set
1. **New agent** `PiperFixedCharger(BaseAgent)` in a new `T/robot_piper.py` (keep `T/robot.py` unchanged).
   - URDF: expand `PIPER/piper_cell.urdf.xacro` (arm `piper_description/piper_arm.xacro` joint1-6 revolute; Bota
     chain link6 -> bota_lower_adapter -> bota_sensor -> bota_wrench -> bota_upper_adapter -> gripper `gripper_base`,
     joints 7/8 prismatic, link `tool`; `wrist_camera` box on gripper_base, `piper_cell.urdf.xacro:53-124`). Drop the
     cell's fixed obstacle boxes. Provide an SRDF for mplib or switch IK to pure Pinocchio.
   - `ee_link_name` = a TCP at the finger center. Copy `_load_articulation` from `T/robot.py:103-179` with the parent
     link changed to `gripper_base`; keep the fixed `wm_charger` child and port_spec subclasses.
   - Controller `pd_joint_pos`: arm = 6 joints, `normalize_action=False`, gains tuned to the PiPER. Gripper = 2-joint
     mimic, or hold it open and disable finger-charger collision.
   - Camera: `CameraConfig("hand_camera", mount=links_map["wrist_camera"])`. Consumers read
     `base._sensors["hand_camera"]` (`WM/env/robot.py:98-100`).
2. **Env**: add a `robot_family` kwarg (or a subclass `WMInsertionChargerEnvV2Piper`) that switches
   `ROBOT_UID_BY_PORT`, the rest qpos / base pose (`T/env.py:351-380`), the grasp-pose builder (`:420-434`), the finger
   width (`:469`), the hand link (`:478`) and the planner (`:288-305`). Override `_default_sim_config` with
   `SimConfig(sim_freq>=100 (e.g. 500), control_freq=20)`. Everything else stays as is: board, goal, ports, metrics,
   reset RNG and hole offsets.
3. **Timing / delay / interpolation**: write a custom `PDJointPosController` subclass. Policy at 20 Hz; on each
   `set_action`, push the target into a FIFO for the transport delay. A 100 Hz "servo tick" every sim_freq/100
   substeps updates the drive target by linear interpolation from the **previous commanded target** (not measured
   qpos as `pd_joint_pos.py:75,88-99` does) to the new one over 50 ms (5 ticks). Reset the FIFO in `reset()`.
   Snapshots (`get_state_dict`) do not include controller state, so paired evaluation must save and restore the FIFO
   too (`blind_env_core.py:209-210`, `v2_eval_cadfree.py:688-690`).
4. **Contact compliance 3-6 N/mm and stick-slip**: the kinematic board plus the rigid fixed joint gives no contact
   compliance. Options:
   - (a) Replace the fixed `wm_charger` joint (`T/robot.py:130`) with a prismatic (axial) joint, or a 6-DoF chain of
     joints, with drive K = 3e3-6e3 N/m and some damping. That models grasp / wrist compliance, and the drive force
     gives a Bota-like reading. Update the 0-DoF checks (`T/robot.py:226-229`), the qpos/action dims, and
     `local_dls_ik` slicing.
   - (b) Make the board a dynamic body spring-connected to the world. Option (a) is closer to the real compliance
     path.
   - Stick-slip: set a PhysX material with static > dynamic friction (e.g. 0.6/0.4) on the charger shapes
     (`T/robot.py:135-147`) and the board boxes (`T/env.py:280-285`). Optionally add joint friction through
     `PDJointPosControllerConfig.friction`.
5. **Bota sensor**: read either the compliant joint's drive force, or the per-substep sum of contact impulses on
   `wm_charger` (like `BL/scripts/v2_trace_force.py:105-121`) averaged over the 100 Hz tick, expressed in the
   `bota_wrench` frame. Do not use `get_pairwise_contact_forces` (it only covers the last substep).
6. **Consumer IK layer** (the policy's goal-frame deltas are unchanged): generalize `local_dls_ik`
   (`cam_goal.py:635-745`) and `env_adapter.Robot.{hand_pose,_ik,_command}` (`env_adapter.py:93-152`) to take
   `n_arm` (6) and `ee_link` from the agent, and replace `[:7]` everywhere in the table above. Re-generate the corridor
   seeds and `_NOMINAL_P_TCP_CAM` for the PiPER. Note that 6-DoF DLS is square: there is no nullspace, wrist
   singularities need damping, and the 0.25 rad branch guard still applies. `relative_state` / `pose_from_state` /
   `H*` work for any TCP as long as `hand_pose()` FK uses the same TCP link as reset.
7. Re-register the generated shapes with the PiPER base class (`ports_ext.py:89`, `unseen_shapes.py:157`).
