# Tuning-level decisions taken without asking (HANDOFF Section 8)

Each entry: date (Toronto), decision, numbers that support it, files.
Decisions Qingxin made herself are in STATUS_dreamin_piper.md and HANDOFF 7/7.4/7.7 and are not repeated here.

| # | when | decision | evidence | files |
|---|---|---|---|---|
| 1 | 12-14 | Rule 2 overrides the ACTION (cmd increment) with (-0.9,0,...) literally | spec wording "overrides the action" | contact_rules.py |
| 2 | 12-14 | z_touch also resets on a voluntary back-off to z_touch-1.5 | same depth criterion as the end of a retreat | contact_rules.py |
| 3 | 12-14 | sim F_t = Bota axial reading (noisy) at the last 100 Hz tick of the step | what a 20 Hz loop on the robot reads | piper_episode.py, insertion.py |
| 4 | 12-14 | sim force stop: any 100 Hz tick with |F_ax| or |F_lat| > 14.7 N | Ramy's cell yaml has both axial and lateral 14.7 N hard stops | insertion.py |
| 5 | 12-14 | grasp jitter drawn per episode (v2: per job) | cheap here; same distribution | train_cam_dyna.py, collector |
| 6 | 12-15 | eval hole offset per episode (sample_hole_offset(ep_seed)), as v2 eval | v2 robot.reset(ep_seed) | piper_eval.py |
| 7 | 12-15 | *_inj suites = same episodes as base + area-uniform 0..5 mm lateral offset added to eps (v2 semantics: injection on top of the error); base eps quadrant (i+i//4)%4 to decorrelate | no perception in sim | piper_eval.py |
| 8 | 12-15 | collector mode mix search/hole_entry/free_air/rot = 35/30/20/15 % of trajectories; privileged hole targeting in hole_entry (as v2) | WM has no free-space law, needs free and contact data | piper_collect_offline.py |
| 9 | 12-15 | critic keeps fr = x0 + pin (port length recoverable) | WM input face_rel is kept explicitly by the handoff; fr is the main value feature | train_cam_dyna.py |
