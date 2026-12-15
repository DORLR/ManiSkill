# HANDOFF: DreamIn v2 on the AgileX PiPER (sim-to-real version)

Written 2026-12-14 (Toronto) by the laptop session after a long design discussion with Qingxin.
Every decision below was made by Qingxin unless it is marked **PENDING**. Do not change any of them.
Anything that would change the model, its inputs/outputs, the reward, the rules, or the success
criterion beyond this document must be asked first (AskUserQuestion), not announced.

Working directory: `/mnt/storage3/qingxin/dreamin_piper` (storage2 is 100 % full; use storage3 only).
Inputs already copied to `inputs/`:

| Path | What |
|---|---|
| `inputs/maniskill_branches.bundle` | DORLR/ManiSkill branches `automate-autodl` @ ab26708 (contains `mani_skill/envs/tasks/tabletop/wminsertion_v2` and `world_model/`; this is what the AutoDL container used as `third_party/ManiSkill`), `dreamin-v2-baselines` @ 180f0cb (DreamIn v2 code = `blindins/`, `scripts/`, baselines, docs, ext patches), `dreamin-v2` @ ef46421 (older package layout, reference only). Clone with `git clone inputs/maniskill_branches.bundle -b <branch>` after `git init`; rs2 has no GitHub access. |
| `inputs/ramy_rs5_snapshot_2026-12-14/` | Read-only copy of Ramy's BRAID PiPER cell from rs5: `stacks/piper/**` (URDF/xacro, meshes, `piper_cell*.yaml`, calibration), `braid/**` (PiPER arm driver, Bota driver, force stop, skills), `braid_records/{contact_stiffness,table_force_check,free_motion_bota}_20261213/session_*/trace.jsonl`, `to_rs4.md`, `piper_lead_brief.txt`, `AGENTS.md`. |
| `inputs/my_analysis_scripts/` | Laptop analysis of Ramy's records (`realside/`, `rev_data/` = independent re-fit, `rev_plan/`, `simside/` = Franka sim force analysis). Use them to re-derive the numbers below. |
| `inputs/docs/` | DreamIn v2 paper draft (HTML) and the OLD sim2real draft (superseded by this file). |
| `/mnt/storage3/qingxin/dreamin_v2_container_backup_2026-12-13/` | Full AutoDL container backup: `blind_insertion_v2/` (data_v2, results, T_hp_nominal.json, data/cam_eps_bank.npz, runs). Read only; copy what you need. |

## 0. Hard rules (unchanged from the baseline handoff, plus new ones)

1. rs2 is Ramy's account. Never kill, pause, renice or modify any process you did not start. Never touch
   `~/.bashrc`, `~/.ssh`, `~/.npmrc`, `~/.claude`, other conda envs, `/mnt/storage2/qingxin/code/ManiSkill`
   (another project's checkout, 195 dirty files) or env `paf`.
2. **rs5 is strictly read-only** ("禁止动，只准查看"): if you ever need more from rs5, only read; never run,
   edit, start or stop anything there. Ramy's agents drive the real arm.
3. GPU: **GPU 0 only** (`CUDA_VISIBLE_DEVICES=0`). GPU 0 holds Ramy's `VLLM::EngineCore` (~14.4 GB) — never
   disturb it; keep our GPU 0 memory ≤ 60 GB. GPU 1 runs our AutoMate `wm320_v2` training (pid 3909961): do
   not touch it.
4. RAM: all our processes together inside a hard limit (`systemd-run --user --scope -p MemoryMax=48G -p
   MemorySwapMax=0 ...`). CPU ≤ 16 threads at `nice 19`. Start processes one at a time, ~1 min apart, check
   `free -g` and `nvidia-smi` first. Ask before raising any cap.
5. Disk: `/mnt/storage3` had 93 GB free on 2026-12-14. `df -h` before anything that writes > 5 GB.
6. Long jobs in tmux sessions named `qingxin-*`; check liveness by pid, never `pgrep -f`.
7. Code in a local git repo under the working directory; commit often, author `qingxin <dorl.robotics.2@gmail.com>`,
   **no Co-Authored-By / AI trailers**. No push (the laptop pushes via bundles when asked).
8. Docs and status files in English; messages to Qingxin in plain Chinese, conclusion first, every term
   explained, formulas in plain text, times in Toronto time.
9. Use mature libraries and the existing DreamIn code; hand-write only what is genuinely new.
10. Never shrink agreed work (episode counts, pool size, rounds, seeds, eval sets). If something does not fit,
    show numbers and ask.
11. Order of work (standing rule): write → multi-agent code review → fix → re-review until reviewers have no
    remaining issue → smoke → report to Qingxin → **stop**. No long run, no full collection, no training
    launch without Qingxin's explicit go.

## 1. What changes versus DreamIn v2 (Franka) — all decided

### 1.1 Robot: PiPER, strictly per piper_sdk and Ramy's cell

| Item | Value | Source |
|---|---|---|
| Model | PiPER arm + gripper + Bota MimX between flange and gripper | `stacks/piper/piper_description`, `piper_cell*.urdf.xacro`, `piper_cell_bota.yaml` |
| Control | position mode: joint targets (SDK `JointCtrl`, `MotionCtrl_2(0x01,0x01,100,0x00)`) | `braid/.../piper_arm.py`, `connections/piper_bus.py` |
| Timing | policy 20 Hz; each target linearly interpolated over 50 ms at 100 Hz (BRAID `Arm.send`); physics ≥ 100 Hz | `arm.py`, `servo_stream.py` |
| Joint limits | URDF limits, plus Bota cable: j5 ≥ −23.5°, \|j6\| ≤ 92.8° | `piper_cell_bota.yaml` |
| Tool speed cap | 18 mm/s (`max_speed_mps: 0.018`) | `piper_cell.yaml` |
| Force stop | 14.7 N (software stop; in sim: episode ends as failure if exceeded) | `piper_cell.yaml`, `force_stop.py` |
| Gripper | 69 mm max opening, 10 N per pad | `piper_cell.yaml` |

Randomised per episode, from Ramy's 2026-12-13 records (re-derive from the traces and report if your fit
disagrees; do not silently change ranges):

| Quantity | Range | Meaning |
|---|---|---|
| Transport delay | U[45, 125] ms, on top of the 50 ms interpolation | measured free-air lag 94–124 ms horizontal incl. the 50 ms interpolation; motion stands still 95–145 ms then jumps |
| Joint stick-slip | a joint moves only after its tracking error reaches ~1.5 mrad, then jumps 1.3–2.0 mrad (≈ 0.6–0.9 mm at the tool for j1–j3, 0.44–0.48 mm/mrad) | free-motion records |
| Rest error | target vs encoder at rest: median 0.41, p90 0.72, max 1.20 mm — the sim must reproduce this distribution | free-motion records |
| Axial contact stiffness k | U[3, 6] N/mm at the tool (Ramy: 8 axial presses 3.67–5.16 N/mm, mean 4.44 ± 0.53; force ≈ 3.95 N/mm × travel of the sent, delayed joint target past touch, R² 0.84) | `contact_stiffness_20261213` |
| Bota noise | σ ∈ U[0.1, 0.4] N | `table_force_check`, `piper_cell_bota.yaml` |

Rotational compliance: no real data exists. Use a wide range and state it in the report.
How compliance, delay and stick-slip are realised in PhysX (drive gains, a command queue, a joint-level
dead-band model) is your engineering choice, but it must be validated by **sim replicas of Ramy's three
recordings** (Section 4, step 1) before anything else is built on it.

### 1.2 Episode

- **No look/hover phase in sim.** The episode starts directly with the hand inside a box in frame g
  (axis 0 = insertion direction, hand pose relative to g):
  - axial x_g0 ∈ U[−35, −25] mm (true tip-to-face gap = |x_g0| − L ± 1.5 mm: C 5–15, B 7–17, A 9–19, D 11–21 mm);
  - lateral x_g1, x_g2 ∈ U[−2, +2] mm;
  - rotation 0 relative to g.
  Camera error ε on top, unchanged from v2: axial ±1.5 mm, lateral area-uniform disk r ≤ 5 mm (4-quadrant
  balanced), rotation ≤ 0.75 mm at the 17 mm lever (2.53°).
- Ports A–D (pins 16/18/20/14 mm, 0.5 mm clearance per side) as in WMInsertion-v2. Place the board where
  every start pose and the inserted pose are reachable by IK within all PiPER limits (tool straight down only
  reaches x ≈ 0.42 m); report the layout. Layout itself does not matter to the policy (it acts in g).
- Grasp: one fixed nominal grasp feasible for the PiPER gripper, small jitter (±2° pitch, ±1 mm position, as
  in v2). Report the nominal values.
- **Per-step translation command limit 0.9 mm** (= 18 mm/s × 50 ms; interpret as the norm of the 3-D
  translation change; rotation limit 0.08 per axis as before). Lead cap u_cap unchanged: U[1.25, 2.0] mm in
  training, 2.0 mm at evaluation.
- **Horizon 240 steps as a cap; the episode ends when seated**: strict pose (depth < 1.25 mm, lateral < 2 mm,
  tilt < 4°) held for 10 consecutive steps → success, terminate. 240 steps without that → failure.
- Force > 14.7 N at any step → terminate as failure (mirrors the real software stop).

### 1.3 Contact rules (identical in sim rollouts, in imagination, and on the real robot)

Symbols: F_t = force along the insertion axis (sim: PhysX contact force on the plug + Bota noise; real: Bota;
imagination: F̂_t below). z_touch = axial position where F first reached 1 N in the current approach (reset
after each retreat). Δ_t = x_t,ax − z_touch (advance since touch). "Entered" ⇔ Δ_t ≥ 2 mm.

1. **No sliding on the face:** if F_t ≥ 1 N and not entered → lateral (y, z) and rotation components of the
   action are set to 0 (axial only).
2. **Forced retreat:** if F_t ≥ 3 N and not entered → the environment overrides the action with axial
   −0.9 mm/step (lateral/rotation 0) until the axial position is ≤ z_touch − 1.5 mm; then the policy resumes.
3. Force is **only** a protection: it is NOT an input to the policy, the critic or the world model.
4. In imagination the rules use F̂_t = k_ep · u_t,ax · 1[d_t ≥ 0], where k_ep is the episode's stiffness,
   u_t,ax the axial lead (cmd − x), d_t the signed tip-to-face distance (already in the WM state).
   Log the true sim force during collection to check F̂ against it (report the agreement).
5. Data for the world model must store the **executed** (post-rule) action/command, not the policy's raw one.

### 1.4 World model and policy

- WM condition vector: **remove port one-hot and both grasp parameters** (the whole 6-D `cond` of
  `grasp_cond()` goes; the WM input becomes [x(6), face_rel(1), u_now(6)] unless the PENDING item below adds
  inputs).
- **No free-space linear law**: the WM predicts every step from the first (the existing "nogate" path,
  `cat_ar_nogate_s0` ablation, shows how).
- Policy inputs unchanged (o23 = xg, ug, da, cov; GRU hidden 192). Critic privileged state as v2 minus port/grasp
  identity if present (report what you remove).
- Everything else as DreamIn v2: offline pool size 1,280 × 120 = 153,600 steps, 18 rounds × 96 online
  episodes, WM ensemble of 5, PPO in imagination, Cont and Cat heads, 3 seeds each, same eval suites. Retrain
  from scratch (no warm start from Franka weights).

### 1.5 Offline data

Re-collect the whole offline pool in the PiPER sim. The old scripted collector sweeps and pushes on the
faceplate; it must be redesigned to obey Section 1.3 (touch → retreat → shift → touch again, no sliding),
with random offsets from the same ε distribution and starts from the Section 1.2 box. Log per-step force.

## 2. PENDING decisions (implement behind a flag; do not train until Qingxin answers)

1. **Terminal reward when the episode ends at seating.** Current reward per step:
   r = −0.05·|x_pos| − 0.025·|x_rot| + 1·[strict pose] − 0.0025·|r_pred|. With early termination the
   per-step +1 after seating disappears, so "seat earlier" earns less. Proposal: at the terminating step add
   1 × (remaining steps). Flag `--terminal_bonus remaining` (default) / `none`.
2. **Retreat penalty λ_b.** Proposal: do NOT add a new term at first (the existing −0.0025·|r_pred| contact
   term already penalises pushing into things); measure how often rule 2 fires on dev; only then decide.
   Implement the term behind `--retreat_penalty 0.0`.
3. **In-flight commands as WM input.** With 2–3 steps of delay the one-step WM state may not be Markov.
   Before changing anything, measure on smoke data the one-step WM error with and without the last 3 executed
   commands as extra input, and report both. Do not adopt it without Qingxin's yes.

## 3. Facts to keep in mind

- In v2 the plug really moved ≤ 0.33 × 2 mm = 0.66 mm per step axially (median 0.42–0.54 mm/step during the
  approach) although the command limit was 1.2 mm. Always state per-step numbers as actual motion, not
  command limit; measure the PiPER-sim actual per-step motion and re-check whether 240 steps suffice
  (v2 Cont: ~25 steps to first touch, 11–31 median search steps, ~18 steps to seat).
- v2 sim force: seating impact median ≈ 60 N (Franka, stiff), face search 4–9 N; with PiPER compliance and
  the lead cap the max force should be about k · u_cap ≤ 12 N — verify.
- Real hand-eye (wrist D405) held-out error: 2.92 mm / 0.41° (2026-12-13 calibration; the old 8.4 mm figure
  is from Nov 4 and obsolete). Real camera-on-socket error has never been measured; keep ε ranges.
- Real deployment (later, not your task): per grasp, one teach-mode insertion calibrates the hand pose relative
  to the camera's socket estimate; it only builds g and never enters the method.

## 4. Work plan and stop point

1. Set up: clone branches from the bundle into the working dir, make an own env (copy of the container's
   `wmins` recipe: torch for Blackwell CUDA ≥ 12.8, sapien 3.0.0b1, mani_skill from the cloned
   `automate-autodl`). Do not modify `paf`.
2. PiPER sim + controller model. **Validation gate**, sim replicas of Ramy's recordings, compared in a table
   with the real numbers: (a) axial press on a rigid surface → k and R² of force vs target travel; (b) free
   motion at ~6 mm/s → lag, stand-still time, jump sizes; (c) rest error distribution; (d) actual per-step
   motion under the 0.9 mm command limit. Stop and report if any is far off.
3. Rules (1.3), episode (1.2), WM/policy changes (1.4), collector (1.5), pending flags (2).
4. Multi-agent review: independent reviewers (spec fidelity line by line against this file; fidelity to the
   original DreamIn v2 code for everything that should be unchanged, with a provenance table; physics vs
   Ramy's data; sim/imagination/real rule parity and privileged-information leaks) + a referee. Fix, re-review
   until clean.
5. Smoke on GPU 0: a few collector episodes, short WM training, one short PPO round in imagination, a few eval
   episodes; report rule-fire rates, F̂-vs-true-force agreement, per-step motion, memory/GPU use.
6. Report to Qingxin (Chinese, tables) with the pending questions, then **stop**.

Status file: `STATUS_dreamin_piper.md` in the working directory, updated at each step.

## 5. Launch authorisation (Qingxin, 2026-12-14 ~23:55 Toronto) — replaces the stop point of Section 4 step 6

"你审核过试跑完你直接运行，如果没有重要的事情就不用报告了，你就直接开始"

1. After the multi-agent review loop is clean and the smoke run passes, **launch the full pipeline directly**
   (offline pool collection 153,600 steps → Stage 1/2 training: Cont and Cat, 3 seeds each, 18 rounds × 96 online
   episodes → dev selection → final evaluation on the same suites as v2). Do not wait for Qingxin.
2. Pending items of Section 2 take these defaults: terminal bonus = remaining steps (`--terminal_bonus remaining`);
   retreat penalty 0.0 (log how often rule 2 fires); WM input unchanged (no in-flight commands) — but measure the
   one-step WM error with vs without the last 3 executed commands in the smoke run; if the gap is large (say the
   error with them is < 0.7× the error without), that IS important: stop before the full launch and ask.
3. Report to Qingxin (AskUserQuestion or a clear message on screen) only for important things: a hard rule would be
   broken; a validation number is far off; a model / reward / rule change seems needed; a run crashes twice or shows
   confirmed harm; any conflict with other people's processes or resources. Otherwise just keep STATUS current.
4. The full run is long. Keep yourself awake: run jobs in tmux `qingxin-*`, and use a background watcher (by pid, not
   pgrep -f) that wakes you on job exit; check periodic dev evaluations; stop early only on confirmed harm.
5. Same resource caps as Section 0 (GPU 0 only, ≤ 60 GB there; ≤ 48 GB RAM hard limit; ≤ 16 threads, nice 19;
   storage3, check df). Ask before raising them.
6. When the final evaluation is done, write the results report (English file + Chinese summary on screen) and stop.

## 6. Work in parallel with sub-agents (Qingxin, 2026-12-15 ~00:10 Toronto)

"你最好干活也是几个智能体吧分工做了，一个智能体聚合，最后多智能体审核，加快开发进度"

1. You are the integrator. Split the remaining development (Section 4 step 3) into independent pieces with clear
   interfaces, e.g. (a) episode + contact-rule module in the sim, (b) the same rules + F̂ inside imagination and the
   terminal-bonus / termination logic in the learning code, (c) WM / critic input changes (cond removal, nogate),
   (d) the rule-obeying offline collector + force logging, (e) smoke and calibration scripts.
2. Run them as parallel sub-agents (Agent tool), each in its own git worktree or on disjoint files, each given the
   relevant handoff sections, the interface it must meet, and the hard rules of Section 0 (no touching others'
   processes, GPU 0 only, storage3 only, resource caps count for all sub-agents together, no model/reward/rule
   change beyond this file).
3. You merge, resolve conflicts, run the unit checks, then the multi-agent review (independent reviewers + referee,
   Section 4 step 4) on the merged code; fix → re-review until clean; then smoke; then Section 5.

## 7. Force inside imagination: new formula + acceptance check (Qingxin, 2026-12-15 ~00:40 Toronto) — replaces rule 4 of Section 1.3

Reason: the validation gate showed the visible lead u = cmd − reading barely tracks force on the PiPER (R² 0.11 real,
0.14 sim), so F̂ = k·u_ax·1[d ≥ 0] under-predicts. Force tracks the travel of the command past the touch point
(R² 0.84 real, 0.86 sim).

1. In imagination: **F̂_t = k_ep · max(0, c_t,ax − z_face) · 1[not entered]**, where c_t,ax is the axial command
   (same frame as x), z_face is the axial command/pose value at which the pin tips reach the faceplate (x_ax = −L,
   i.e. c_ax − z_face = c_ax + L in the H* frame), k_ep the episode stiffness, "entered" as in Section 1.3. Still a
   formula outside all networks; force is still not an input or output of the WM, policy or critic.
2. Acceptance check in the smoke run (sim rollouts, same steps): decide each rule from the true sim force and from F̂.
   For rule 2 (retreat) and rule 1 (no-slide) separately: recall = share of true-force firing steps where F̂ also fires,
   precision = share of F̂ firing steps where the true force also fires. Pass if both ≥ 0.8 for both rules. Report the
   four numbers in STATUS. Expected bias: F̂ fires ~1–2 steps earlier than the true force (delay); count a fire within
   ±2 steps as matched and report the exact-step numbers too.
3. If it fails: stop before the full launch and ask Qingxin. The fallback (needs her yes) is a force output head on the
   WM trained on the logged sim force.

### 7.4 Correction (Qingxin, 2026-12-15 ~01:15 Toronto): blocking position switches by alignment
F̂_t = k_ep · max(0, c_t,ax − z_block) · 1[not entered]. z_block = the faceplate (x_ax = −L) when the pins are NOT
aligned with their holes; the seated bottom (x_ax = 0) when they are. "Aligned" is checked **per pin**, using the
port's pin layout (privileged, available in imagination): every pin's lateral offset from its own hole, including the
offset caused by rotation about the insertion axis and by tilt, must be within the 0.5 mm clearance (the per-pin check
is used only inside this imagination formula). Still a formula outside all networks; the ≥ 0.8 precision/recall
acceptance check of 7.2 is unchanged.

### 7.5 "Entered" near the seated pose (Qingxin, 2026-12-15 ~01:30 Toronto)
Problem found by the agent: an aligned plug slides to the bottom with ~0 N; pushing at the bottom raises the force, the
rules took that as a first face touch and the 3 N retreat pulled the plug out every ~8 steps, so 10 held steps never
happened. Rule change: "entered" is ALSO true when the policy-visible axial position x_g,ax ≥ −6 mm (face contacts
always happen at x_g,ax ≤ −12.5 mm: shortest pin 14 mm minus 1.5 mm axial camera error). When entered, rules 1 and 2
are off; only the 14.7 N stop remains. This uses only x_g, so it is identical in sim, imagination and on the real robot.
(A geometric "tips ≥ 2 mm past the face" criterion was considered and dropped: it needs the true pose.)

### 7.6 Three rule fixes from the agent's tests (Qingxin, 2026-12-15 ~02:00 Toronto)
A. Alignment for F̂ is judged once, when the pin tips cross the face plane from outside, and locked until the tips are
   back outside the face (readings-based x is 0.5–0.7 mm off laterally inside the hole). Imagination-only.
B. The 14.7 N stop in imagination uses k_ep · max(0, c_ax − z_block) WITHOUT the "not entered" factor (seated over-push
   fails as in sim). Rules 1 and 2 keep the factor.
C. z_touch is set only when two consecutive control-step readings are ≥ 1 N (position of the first); rule 2 (≥ 3 N
   retreat) still fires on a single reading. Identical in sim, imagination and real.

### 7.7 Alignment tolerance in F̂ (Qingxin, 2026-12-15 ~02:30 Toronto)
Per-pin alignment tolerance inside F̂ = 0.8 mm (0.5 mm clearance + ~0.3 mm reading error). Chosen on the agent's first
check (0.5 mm: rule 2 R/P 0.96/0.63 fail; 0.8 mm: 0.88/0.97 and rule 1 0.90/0.99 pass). Because it was picked on that
data, the smoke re-check must use fresh data (new collector episodes + the policy's own trajectories); pass = recall and
precision ≥ 0.8 for both rules within ±2 steps; otherwise stop and ask.

## 8. Finish in one go (Qingxin, 2026-12-15 ~02:35 Toronto): "你一口气做完吧，审核完，然后告诉我你改了什么"

1. Stop asking about tuning-level choices. For thresholds, tolerances and formula details of the rules / F̂, pick the
   option your own measurements support (as you have been recommending), log each such decision with its numbers in
   `notes/DECISIONS_auto.md`, and keep going. Still stop and ask only for: a hard rule of Section 0; a method-level
   change (new network input/output, e.g. the WM force head; a reward term change; a success-criterion change); or a
   failed acceptance check that no tuning-level choice fixes.
2. Finish development, then the multi-agent review loop until clean.
3. Right after the review is clean, write `notes/CHANGES_after_review.md`: a complete list of every change versus DreamIn
   v2 (code, env, rules, reward, WM / policy / critic inputs and outputs, data, training settings), each with the reason
   and the file(s); plus every review finding and how it was fixed. Then print the line `CHANGE REPORT READY` on screen.
4. Then continue with the smoke run and Section 5 (launch) without waiting.

### 8.1 Review questions 1-4 (Qingxin chose the agent's four recommendations, 2026-12-15 Toronto)
1. Critic keeps fr (pin length is recoverable as fr − x); state it honestly in STATUS and the change report.
2. Terminal bonus stays "remaining steps"; report the critic's explained variance in the smoke run; ask if clearly poor.
3. No force-stop penalty yet; smoke gate: force-stop rate ≈ 0 in imagination, sim and evaluation; if clearly > 0, stop
   and ask (candidate fix: terminal r_t/(1−γ)).
4. Delay stays U[0,40] ms; document that the sim is 15–55 ms slower than the real arm along the 45° insertion axis.

## 9. SIMPLIFIED DESIGN (Qingxin, 2026-12-15 Toronto) — supersedes 1.3, 2.1, 2.2, 5.2 (bonus/penalty defaults), 7, 7.4–7.7, 8.1 items 2–3

Qingxin: "我特别反感你加了一堆补丁 ... 堆砌了一堆废物让系统看起来不够美观简洁". Root cause: hand-coded force rules
running inside an imagination that has no force, patched again and again. New design, as small as possible:

### 9.1 Two rules only (identical in sim, imagination and on the robot)
F_t = axial force at the end of step t (sim / robot: Bota axial reading at the last tick; imagination: WM output + noise).
- R1: F_t ≥ 1 N → the lateral and rotation components of the next action are set to 0 (axial only).
- R2: F_t ≥ 3 N → the next actions are replaced by (−0.9, 0, 0, 0, 0, 0) mm until the axial position is 1.5 mm behind
  the axial position at which R2 fired; then the policy resumes. No new R2 trigger while retreating.
No z_touch, no "entered", no alignment test, no consecutive-reading filter, no x_g threshold.

### 9.2 Episode end and reward
- Success: the strict pose (depth < 1.25 mm, lateral < 2 mm, tilt < 4°, true pose) at the end of a step → terminate.
  No 10-step hold.
- Force stop: sim/robot any tick |F_ax| or |F_lat| > 14.7 N; imagination predicted F > 14.7 N → terminate (failure).
  If both happen on one step, failure.
- Terminal step reward = r_T / (1 − γ), where r_T is the ordinary per-step reward of that step (v2 formula; it already
  contains +1 when strict). This treats the end as an absorbing state; one formula for success and force stop. No
  "remaining steps" bonus, no retreat penalty term. Time-limit truncation at 240 bootstraps as in v2.

### 9.3 World model: one extra output
- Input unchanged (13-D: x, face_rel, u_now). Outputs: dx (as now) + F_{t+1}, the noise-free axial contact force at the end
  of the step. Cont: one more regression output in the same MSE head (force normalised). Cat: one small regression
  output on the shared trunk (MSE), dx head unchanged. Train on the logged sim force.
- In imagination: use the same ensemble member choice as for dx (Cont TS1 member; Cat member mean), add N(0, σ_ep²)
  Bota noise, then apply R1/R2/force stop exactly as in sim.
- Delete: F_hat formula, per-pin alignment, latch, 0.8 mm tolerance, imagined-stop formula and their flags/tests.

### 9.4 Everything else unchanged
PiPER cell and randomisation (delay U[0,40] ms etc.), start box, 0.9 mm limit, WM/critic/policy inputs (Section 4 of the
change report), pool size, 7 runs × 18 rounds, eval suites. Data: re-collect under the two rules (smoke data from the old
rules is not reused for training).

### 9.5 Acceptance in the smoke run (fresh data, collector episodes + the policy's own trajectories)
- WM force: for R1 and R2 separately, firing from the WM-predicted force (one-step, given the true state, with noise)
  vs from the true reading: recall and precision ≥ 0.8 (±2 steps), exact-step numbers also reported.
- Force-stop rate ≈ 0 in imagination, sim online and evaluation; critic explained variance reported.
- **If anything fails: do not add a patch.** Stop, write the root cause, and ask Qingxin.

### 9.6 Process
Implement with sub-agents (Section 6), delete the obsolete code instead of leaving flags, multi-agent review until clean,
update notes/CHANGES_after_review.md (final, including what was deleted), then smoke. If the 9.5 gates pass, Section 5
(launch without waiting) applies again.

### 9.7 Policy input: pose + GRU (Qingxin, 2026-12-15 Toronto)
Policy observation = x_g only (6 numbers: pose of the plug relative to the goal, in the goal frame, as already
computed for o23). Drop the other 17 numbers of o23 (commanded pose, last executed action, and the rest). Keep the GRU
(192) and the action output (3 translation + 3 rotation, same limits). Observation normalisation as v2 over the 6 dims.
Critic unchanged (privileged, training only). WM unchanged. Delete the dropped-feature code paths rather than flagging
them. Record in CHANGES_after_review.md. Smoke training may start now.

### 9.8 Review answers (Qingxin, 2026-12-15 Toronto)
1. Success stays judged on the TRUE plug pose in sim and evaluation (imagination necessarily uses the WM-predicted
   encoder pose); the smoke run and training telemetry report how often true-pose and encoder-pose strict disagree.
2. On a force-stop terminal step, r_T excludes the strict +1 term (other v2 terms unchanged), still divided by (1 − γ).
3. Process from now on: review questions whose answer only makes the code match the agreed design (Section 9) or is a
   reporting choice are decided by the agent (conservative option), logged in notes/DECISIONS_auto.md and the change
   report. Stop and ask only if a 9.5 gate fails or a change would alter the design itself (rules, reward formula,
   network inputs/outputs).

## 10. NO HAND-WRITTEN RULES (Qingxin, 2026-12-15 Toronto) — supersedes 1.3, 7.x, 9.1, the rule parts of 9.2/9.3/9.5, 9.8
Qingxin: "手写规则一律不接受". The two pending smoke-gate questions (force-rule agreement, lateral force stop) are void.

### 10.1 Environment
- No contact rules anywhere (sim, imagination, robot). The executed action is the policy action after the 0.9 mm
  per-step translation limit (action range, unchanged). Delete contact_rules.py and every R1/R2 path, flag and test.
- Force stop is the environment's own (Ramy's cell): sim stops when any 100 Hz tick has |F_ax| or |F_lat| > 14.7 N
  (unchanged) → terminate, failure. Imagination: predicted F_{t+1} > 14.7 N → terminate, failure.
- Success as 9.2 (strict pose at the end of a step → terminate; both on one step → failure, r_T without the +1).

### 10.2 Reward (Qingxin chose "by reward" over rules)
r_t = r_t(v2) − c · F_t,  F_t = |F| = magnitude of the noise-free contact force vector at the end of step t (sim: true
contact force; imagination: WM prediction), c = 0.02 per N (3 N costs 0.06 per step ≈ the v2 position term at 1.2 mm;
14.7 N costs 0.29). Terminal step: r_T / (1 − γ) as 9.2, with the force term included. Time-limit truncation bootstraps.

### 10.3 World model
Force output target changes from axial force to |F| (noise-free vector magnitude). Everything else as 9.3/9.7.

### 10.4 Data
Re-collect the offline pool without rules (collector primitives may still press, back off and shift as scripted motions;
same size and mix as before unless the rules removal makes a primitive meaningless — then log the change).

### 10.5 Smoke gates (fresh data)
- Force-stop rate: imagination vs sim online vs eval reported; sim/eval ≈ 0 and imagination within a factor of 2 of sim.
- WM |F| prediction: RMSE on contact steps and the 14.7 N stop agreement (recall/precision ±2 steps) reported.
- Report (no gate): critic explained variance; per contact step mean |F|; lateral travel while |F| ≥ 1 N (sliding).
- If a gate fails: no patch, no rule. Stop and ask with the root cause.
Then multi-agent review → CHANGES_after_review.md (incl. deletions) → smoke → launch (Section 5) if the gates pass.

## 11. OVERNIGHT MODE (Qingxin, 2026-12-15 ~01:30 Toronto; her laptop and Claude relay are OFF until morning)
Nobody can answer questions until ~09:00 Toronto. Do NOT use AskUserQuestion and do not wait for answers.
1. Implement Section 10, multi-agent review until clean, smoke (short), then LAUNCH the full training (Section 5 scale)
   tonight on GPU 0 without waiting. Hard rules of Section 0 still apply (GPU 0 only, never touch others' processes,
   memory cap, storage3 only).
2. The 10.5 gates no longer block the launch. Launch unless the code is broken (crash, NaN, an episode never
   terminates, force-stop rate > 10 % in sim online). Record every gate number in the morning report.
3. Any question: pick the option that keeps Section 10 as written (no rules, no patches, no extra inputs), log it in
   notes/DECISIONS_auto.md and the morning report, and continue.
4. If something breaks after launch: fix only real bugs (log them), restart the affected run; never change the design.
5. By 08:30 Toronto write notes/MORNING_REPORT.md (English): what was done, gate numbers, runs launched (PIDs, paths,
   progress, ETA in Toronto time), first learning-curve numbers (success rate on dev, force-stop rate, mean contact |F|,
   sliding), bugs fixed, decisions taken, open questions for Qingxin. Commit everything.

## 12. POLICY GETS THE FORCE READING (Qingxin, 2026-12-15 ~02:00 Toronto) — amends 9.7 and Section 10
Reason (smoke of Section 10): with no rules, no force input, no port info and the hidden compliance (encoder pose keeps
advancing when the plug is blocked) the policy cannot sense contact at all: Cont online success 5 % -> 0 -> 0 while the
force-stop rate fell 95 % -> 25 % -> 3 % (it learned to stay off the board); Cat force-stop 100 % -> 83 %.
Giving force only to the WM or the critic does not help: the policy still cannot tell "pressing" from "free".
- Policy observation per step = [x_g (6), F_obs (1)], GRU 192 unchanged, action output unchanged.
  F_obs = magnitude of the noisy Bota force vector at the last tick of the step (sim and robot: |F_true + n|,
  n ~ N(0, σ_ep² I3) as in the cell; imagination: |F̂·e_ax + n| with F̂ = the WM's predicted noise-free |F| and the same
  noise model, e_ax = insertion axis). Normalise with the WM force scale. Same definition everywhere.
- Force is a sensor input, NOT a rule: no thresholds, no overrides. Section 10 otherwise unchanged (reward −0.02·|F|,
  cell 14.7 N stop, WM outputs dx + |F|, critic unchanged).
- Stop the Section 10 extended smoke (it answered the question). Implement, multi-agent review until clean, smoke
  (≥ 4 rounds Cont and Cat: report online success, force-stop rate, mean contact |F|, sliding, imagined-vs-sim stop
  agreement, critic explained variance per round), then launch the full training per Section 5 if the code is not
  broken (Section 11 items 2–4 still apply; Qingxin is awake again, ask only for design changes).

### 12.1 FULL 6-AXIS WRENCH instead of |F| (Qingxin, 2026-12-15 Toronto) — replaces the F_obs definition of Section 12
Reason: |F| only says "touching or not"; the direction to the hole is in the force direction and mostly in the torque
(pins partly on the face, partly over the hole).
- Policy observation = [x_g (6), W_obs (6)], W = Bota wrench (Fx, Fy, Fz, Mx, My, Mz) in the tool (sensor) frame at the
  last tick of the step. GRU 192 and action output unchanged. Per-channel normalisation (scales from the offline pool).
- Sim / robot: W_obs = W_true + b_ep + n_t. n_t ~ N(0, diag(σ_F²·I3, σ_M²·I3)) per tick (σ_F as the cell, U[0.1,0.4] N);
  b_ep = per-episode constant sensor offset, force U[−0.41, 0.41] N per axis (Ramy's measured offsets). Take σ_M and the
  torque offset range from Ramy's records/cell config; if absent use σ_M = σ_F × 0.02 m and offset 0, and log it.
- WM: force output becomes the noise-free wrench (6) in the same frame, replacing |F|; WM outputs dx (6) + W (6).
  Imagination: W_obs = Ŵ + b_ep + n_t with the same noise model.
- Stops (environment facts of Ramy's cell): force stop as before (any tick |F_ax| or |F_lat| > 14.7 N) PLUS the cell's
  torque stop (1.91 N·m, as in the cell config) in sim and imagination (imagination uses Ŵ). Terminate, failure.
- Reward unchanged: −0.02·|F| with |F| = magnitude of the noise-free force part.
- Still a sensor input only: no thresholds on W anywhere except the cell's own stops.
- Smoke additionally reports per-channel WM wrench RMSE on contact steps and the torque-stop rate.

## 13. WM PREDICTS THE PER-STEP PEAK FORCE (Qingxin, 2026-12-15 ~11:00 Toronto) — amends 12.1 stops
Reason (MORNING_REPORT): 41–78 % of test episodes end in the axial 14.7 N cell stop; imagination almost never predicts
it (one-step stop recall 0–7 %) because the cell checks every 100 Hz tick of the noisy reading while imagination checks
the end-of-step noise-free force. The press-16 pool did not fix it, so the definitions must match.
- WM gets ONE extra output: p_t = max over the 5 ticks of step t of max(|F_ax|, |F_lat|) of the noise-free contact force
  in the sensor frame (the quantity the cell stop tests, before noise). Logged in sim and in the pool; same MSE head
  (Cont) / same regression head as the wrench (Cat).
- Imagination stop: max_k (p̂_t + n_k) > 14.7 N, k = 1..5, n_k drawn from the same per-tick force noise model (σ_ep, plus
  the per-episode offset on that axis). Torque stop unchanged. Nothing else changes: policy input [x_g, W_obs],
  reward −0.02·|F|, the end-of-step wrench output, critic, sizes.
- No margin, no rule, no extra term.
- Rerun the full Section 5 pipeline (7 runs × 18 rounds, dev sweep, selection, final eval) on the normal pool, with a
  fresh pool collected under the new logging. Short review and a 2-round smoke first. Report every round: success,
  force stop (sim vs imagination), one-step stop recall/precision (exact and ±2), mean contact |F|, sliding, critic EV.
  Write notes/REPORT_s13.md when done. Fix problems yourself (Section 11 items 3–4); ask only for design changes.

## 14. FORCE-STOP PENALTY (Qingxin, 2026-12-15 ~12:40 Toronto) — amends the terminal reward of 9.2 / 10.2
Reason (Section 13 runs, rounds 9–12): imagination now matches the sim on stops (Cont 30 % vs 36 %), but the policy still
presses into the stop (Cat: imagined stops 77 %, sim 94–97 %; success 3–7 %; Cont 21–24 %). With the absorbing terminal
r_T/(1−γ), a stop at the face is worth ≈ −1.1·100 = −110, the same as failing slowly (≈ −1.1/(1−γ)), so the stop costs
nothing extra.
- Cell stop (force or torque; sim and imagination) terminal reward:  r_T/(1−γ) − 1/(1−γ)   (= r_T/(1−γ) − 100 at γ = 0.99),
  i.e. the stopped state is worth one more unit per step less than being stuck there. Success terminal and time-limit
  truncation unchanged. Nothing else changes (Sections 12.1, 13, 13.1, pool, sizes, 32 threads).
- STOP the three Section 13 runs now (our own processes only), keep their logs/results as "s13_nopenalty" for comparison.
- Rerun from scratch: cont_mse_s0, cat_ar_mp03_s0, cat_ar_mp15_s0 together, then dev selection and final eval.
  Report per round as before in notes/REPORT_s14.md. Fix problems yourself; ask only for design changes.

### 14.1 DROP THE PEAK OUTPUT (Qingxin, 2026-12-15 ~12:55 Toronto) — supersedes Section 13's extra output
Qingxin: input the force, predict the force; no separate peak. Data (press-16 pool, 31,808 contact rows): peak − end-of-step
force median 0 N, p90 2.0 N; of 400 steps with peak > 14.7 N, 348 also have end-of-step force > 14.7 N. The stop-recall gain
of 13.1 came from the W_obs_t input, not the peak.
- WM: input [x, face_rel, u_now, W_obs_t] (19-D, as 13.1); output dx (6) + next wrench W (6). No peak output.
- Imagined cell stop = the imagined READING crosses the cell limits: W_obs_next = Ŵ + b_ep + n (the same reading the
  policy sees) with |F_ax| or |F_lat| > 14.7 N, or a torque component > 1.91 N·m (as in the cell config).
- Everything else as Section 14 (stop terminal r_T/(1−γ) − 1/(1−γ)), pool unchanged (no re-collection needed).
- Stop the Section 14 rerun that just started, implement, quick offline check (stop recall/precision ±2 steps on the check
  pool, report next to the peak version's 0.79/0.78 Cont, 0.78/0.86 Cat), then rerun the 3 runs from scratch. REPORT_s14.md.

### 14.2 EXTRA RUN: 4x PPO per round (Qingxin, 2026-12-15 ~13:35 Toronto)
Evidence the policy is under-trained per round (Section 14.1 Cont rounds 0–6): PPO KL 0.003–0.006, clip fraction 2–7 %,
policy std rising 0.226 → 0.250, imagined success at round 5 only 9 % (≈ sim 12.5 %).
- Add ONE extra run beside the three running ones (do not touch them): cont_mse_s0 with --ppo-iters 48 (instead of 12),
  everything else identical to Section 14.1 (same pool, seed, design, 18 rounds × 96 episodes). Name x_cont_mse_s0_ppo48.
- Share the 32-thread budget (total stays ≤ 32). Then its own dev selection and final eval like the others.
- Report it next to cont_mse_s0 per round (success, sim/imagined stops, imagined success, PPO KL, policy std) in
  REPORT_s14.md.

## 15. Online WM training follows the newest data + PPO 48 (Qingxin 2026-12-15 16:40)

Evidence: final 14.3 locked test (n = 180): Cont ppo48 57.2 %, Cont 41.7 %, Cat mp03 21.1 %. DIAG_stop_gap.md: on the
policy's own states the WM under-predicts |F| at real stop steps by 1.8 N (0.5 N on the scripted pool), and the
ensemble spread barely rises there, so the "epistemic" (disagreement-prioritised) slice of the WM batch does not pick
these states. The newest round's transitions are ~14k of up to 220k rows in the online bank, i.e. ~0.6 % of a
uniform draw.

Changes (nothing else changes):
1. PPO iterations per round: 12 -> 48 for every run (as x_cont_mse_s0_ppo48).
2. WM batch of size B on online rounds, per member:
   old: 0.40 B offline (quad_balance) + 0.25 B online face_strata + 0.25 B online epistemic + rest online uniform
   new: 0.40 B offline (quad_balance) + 0.25 B online face_strata + 0.25 B NEWEST-ROUND uniform + rest online uniform
   where NEWEST-ROUND = the transitions collected by collect_online_real_round in the current round (the 96 episodes
   just added, before this round's WM update). The epistemic slice is removed (measured not to target the gap).
   Round 0 (offline only) unchanged.
3. Logging per round (before the WM update): on the newest round's rows, contact-step and stop-step |F| residual
   (|F_true| - |F_hat|, member mean) - so we can see whether the gap shrinks round by round.

Runs (seed 0, from scratch, same pipeline as 14.3: dev selection + final eval on test / test_inj / unseen_f /
unseen_g): cont_mse_s0, cat_ar_mp03_s0, cat_ar_mp15_s0. 32-thread cap, GPU 0, memory caps as before. Review the code
change (multi-agent review until clean), smoke, then launch without asking. Report in notes/REPORT_s15.md next to the
14.3 numbers (ppo48 57.2 % is the reference for Cont). If a gate fails: stop and ask, no patches.
