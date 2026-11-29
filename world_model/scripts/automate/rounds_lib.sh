#!/bin/bash
# Round functions shared by the online rounds (sourced): online_automate.sh (learner on rs2) defines the same four
# functions in its own body (its frozen copies predate this file); online_automate_remote.sh (learner on Trillium,
# 2026-11-29) sources this file. The definitions here are verbatim copies of online_automate.sh's; the test
# test_trillium_remote.py checks that they stay identical. Callers provide CL_PY, P, olog, att_extra, act_extra.
success_of() {       # <summary.json> -> the success figure of all selection grasps, or nothing
  "$CL_PY" -I -c "import json,sys
try:
    d = json.load(open(sys.argv[1])); key = sys.argv[2] if len(sys.argv) > 2 else 'strict_success'
    s = d['groups']['all'][key]
    if key == 'strict_success' and d.get('strict_angle') != 'symmetric':
        s = None                     # a summary of the code before a657154 (full-angle strict): never compared
    print('' if s is None else s)
except Exception:
    pass" "$1" "${2:-strict_success}"
}

paired() {   # <job.json> <job.json>: 0 when they agree on seed, starts and the grasp list, and (when both have a
             # summary.json) on the workers' GPU placements (gpu_placements, 2026-11-29); else a message, 1
  "$CL_PY" -I -c 'import json, os, sys
try:
    a, b = (json.load(open(f)) for f in sys.argv[1:3])
except (OSError, ValueError) as exc:
    sys.exit(f"unreadable job.json: {exc}")
key = lambda j: (j.get("seed"), j.get("starts"), [g.get("grasp") for g in j.get("grasps") or []])
if key(a) != key(b):
    sys.exit("the tests are not paired: seed / starts / grasps " + " vs ".join(
        f"{f}: {k[0]} / {k[1]} / {len(k[2])} grasps" for f, k in zip(sys.argv[1:3], (key(a), key(b)))))
sums = [os.path.join(os.path.dirname(f), "summary.json") for f in sys.argv[1:3]]
if all(os.path.exists(s) for s in sums):
    try:
        pa, pb = (set((json.load(open(s)).get("gpu_placements") or {"unrecorded": 0})) for s in sums)
    except (OSError, ValueError) as exc:
        sys.exit(f"unreadable summary.json: {exc}")
    if pa != pb or len(pa) != 1:
        sys.exit(f"the tests are not paired: GPU placements {sorted(pa)} vs {sorted(pb)} (one and the same wanted)")' "$1" "$2"
}

act_done_options() {   # ATT_EXTRA without "--inside-mm <v>" / "--inside-mm=<v>", then ACT_EXTRA (one option per line)
  local a skip=0
  for a in "${att_extra[@]}"; do
    if [ $skip = 1 ]; then skip=0; continue; fi
    case $a in --inside-mm|--planner) skip=1; continue ;; --inside-mm=*|--planner=*) continue ;; esac
    printf '%s\n' "$a"
  done
  for a in "${act_extra[@]}"; do printf '%s\n' "$a"; done
}

stop_on_start_success() {   # <job exit code> <what>: exit 4 = a start_success stop -> <pool>/STOP, the rounds end (exit 1)
  if [ "$1" = 4 ]; then
    echo "$(date '+%F %T') $2: start_success stop (a placed start satisfied AutoMate's rule); the rounds stop" >> "$P/STOP"
    olog "$2: start_success stop (job exit 4); $P/STOP written, the rounds end"
    exit 1
  fi
}
