# Review: Section 10 spec conformance (HEAD fe8fb39 + 590dca7, vs 590dca7~1)

Scope: imagination in dreamin/scripts/train_cam_dyna.py and dreamin/blindins/core.py against HANDOFF 10 (and
9.2/9.3/9.7/9.8 for unchanged parts), INTERFACES_step3.md "SECTION 10 CONTRACT", DECISIONS #17-18; sim side
(piper_episode.py, action_limits.py, piper_sim/insertion.py), collector, eval, WM targets; leftover rule code.

Tests: `pytest dreamin/tests` -> 26 passed (51 s, capped scope). pyflakes on the changed modules: clean.

## Verdict: CLEAN (no blocker, no major)

## Checked and conforming
- No rules: `git grep` over *.py / *.sh finds no contact_rules / apply_rules / rule state / R1 / R2 / retreat /
  bota-noise path in imagination. contact_rules.py, force_agreement.py, test_contact_rules.py deleted.
- Executed action (train_cam_dyna.py:422-424): `a_exec = limit_action_t(u_act * act_scale)` -> `apply_cmd_limits`
  -> WM step; identical order to PiperEpisode.step (limit_action_np -> apply_cmd_limits_np -> IK). PPO keeps u_act.
- Reward (train_cam_dyna.py:427-438): `f_mag = clamp(f_wm, 0)` (DECISIONS #17), no noise;
  `r_t = reward(xn_new) - w_f * f_mag` with w_f = 0.02 (core.py:81); |F| is the WM output for the end of the same step
  as xn_new.
- Stop: `fail_t = f_mag > 14.7`; `succ_t = strict & ~fail_t` (both -> failure); force-stop r_T minus the strict +1;
  `r_t * 1/(1-gamma)` on done steps incl. the force term.
- Truncation: `last_val` from the critic at hx[-1] times `alive` (only envs still alive at H=240 bootstrap; V2_STEPS=240).
- GAE (_compute_gae, :314-337): `done[t]` cuts both bootstrap and trace; dead steps carry rew 0 and are masked out of
  adv normalisation, policy and critic losses via `alive`. Unchanged and tested (test_gae_with_done_matches_manual).
- WM target |F|: offline `f=z["f_mag_next"]` for fit/val/free-space extraction (:1255-1272) and Gate-0 (cat_wm.py:1456);
  online worker `out["f"].append(f_mag_next[t0])` with f_mag_next = rec["f_mag_next"] = insertion `f_true_mag`
  = ||cell.last_force|| (noise-free contact vector, last tick). Same rows as dx.
- Sim side: insertion.advance stop = any tick noisy |F_ax| or |F_lat| > 14.7 (unchanged); PiperEpisode success =
  strict TRUE pose and not fail_force; no reward computed on the sim side; records match the contract.
- Collector (DECISIONS #18): no rules; npz has f_mag_next, no rule columns; pipeline pool_done rejects rule-era pools.
- Resume guard: `limit_consts` {TRANS_STEP_MAX_MM, F_STOP_N, w_f} replaces rule_consts; rule-era checkpoints refuse.

## Minor
- M1 cat_wm.py:1534-1541 (Gate-0 closed-loop policy rollout, logged as `gate0_actor` / `gate0_scrub_ghost15`,
  train_cam_dyna.py:1763-1764): the rollout skips `limit_action_t` (policy can command up to |a[:3]| = 1.56 mm/step vs
  0.9 in env and imagination), has no force term in `ret` and no 14.7 N stop. Diagnostic only (not used for selection
  or gating), the missing 0.9 mm limit predates S10; but the key lost its `_norules` suffix, so it now reads as if it
  were the imagination dynamics. Concrete effect: `gate0_actor.ret` is not comparable to `img_mean_ret` (no force cost,
  no terminal scaling, larger steps). Either label it (e.g. in cfg_meta) or route through limit_action_t.

## Info (spec-defined, not a defect)
- Imagination stops on predicted end-of-step noise-free vector |F| > 14.7; sim stops on any-tick noisy per-component
  |F_ax| or |F_lat| > 14.7. They can disagree in both directions (e.g. F_ax = F_lat = 11 N -> |F| = 15.6: imagined stop,
  no sim stop; a mid-step tick peak: sim stop, end-of-step |F| below 14.7). This is exactly HANDOFF 10.1 and is
  measured by force_telemetry `wm_stop` (10.5 gate: imagination within x2 of sim).
- Two copies of the 14.7 constant: piper_sim/insertion.py:39 FORCE_STOP_N and action_limits.F_STOP_N (equal).

## Nits
- N1 dreamin/blindins/piper_episode.py:37 comment "imagination adds the same law" is stale (imagination has no noise
  since S10).
- N2 dreamin/blindins/closed_loop_spiral.py:4 docstring "(the rules act in the environment)" is stale.
- N3 notes/DECISIONS_auto.md rows 1-16 (rule-era, incl. #16 "signed predicted axial force") are not marked superseded
  by Section 10 / #17.
