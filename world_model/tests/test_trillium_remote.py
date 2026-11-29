"""CPU tests of the Trillium learner chain and the rs2 remote rounds (2026-11-29; scripts/automate/trillium_lib.py,
trillium_learner.sh, trillium_submit.sh, online_automate_remote.sh, rounds_lib.sh). Fake ssh / sbatch / squeue /
nvidia-smi through PATH shims and fake trees; no GPU, no network, nothing on Trillium. Runs on rs2 (torch required:
a missing torch fails, it is never skipped). The upload test reads the pool with b313334's own train_wm320
(B313334_WM, default rs2's /mnt/storage3/qingxin/automate/code/automate-autodl_b313334/world_model; required).

  1 schedule: need_R = max(s_R, read_{R-1} + 1000), candidates, learner_state (paths normalised, the newest start /
    resume decides), args gate, chain-spin guard, step-500 validation time, the finished-grasp listing
  2 watchdog_step, hang_policy, chain_decision
  3 trillium_learner.sh / trillium_submit.sh: code frozen and rechecked (read-only hash), TDMPC2 hash, run-dir guard
    (another running job, a fresh alive of another job, squeue failure), successor (squeue-respecting shim; a failing
    squeue never submits), submit guard and --no-requeue, USR1 to the ranks only, watchdog kills torchrun's and the
    ranks' process groups, unreadable power ALERT, tl_finish's STOP rules
  4 online_automate_remote.sh: streaming upload (trajectories, the "OK" check, then results; a broken transfer leaves
    the learner nothing to read; publish with manifest then DONE; manifest sha compared), mirror (stale DONE.json
    removed), datamover unreachable ALERT, online-path mismatch ALERT, the round-model gate on the pulled checkpoint
    (kept tmp, step*.pt candidates), checkpoint archive, QX_WORKER_GPU refusal, the pool lock; rounds_lib.sh and the
    selection / stop block identical to online_automate.sh's

    python tests/test_trillium_remote.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch  # noqa: F401  (required: the gate test loads checkpoints; a missing torch fails here)

HERE = Path(__file__).resolve().parent
WM = HERE.parent
AUTO = WM / "scripts" / "automate"
B313334 = Path(os.environ.get("B313334_WM", "/mnt/storage3/qingxin/automate/code/automate-autodl_b313334/world_model"))
sys.path.insert(0, str(WM / "src"))
spec = importlib.util.spec_from_file_location("trillium_lib", AUTO / "trillium_lib.py")
TL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TL)


def sh(script: str, env_extra=None, timeout=120, path_dir: Path | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "TL_", "TRI", "QX_WORKER"))}
    if path_dir is not None:
        env["PATH"] = f"{path_dir}:{env['PATH']}"
    env.update(env_extra or {})
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=timeout)


def shim(d: Path, name: str, body: str):
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("#!/bin/bash\n" + body)
    (d / name).chmod(0o755)


SQUEUE = """# fake squeue: rows "<id> <STATE> <name>" in $SQ_TABLE; honours -t (comma list) and -n; SQ_FAIL=1 fails
[ -n "${SQ_FAIL:-}" ] && { echo "squeue: error: slurm_load_jobs error" >&2; exit 1; }
st=""; nm=""
while [ $# -gt 0 ]; do case "$1" in -t) st=$2; shift ;; -n) nm=$2; shift ;; esac; shift; done
while read -r id s n; do
  [ -z "$id" ] && continue
  [ -n "$nm" ] && [ "$n" != "$nm" ] && continue
  [ -n "$st" ] && [[ ",$st," != *",$s,"* ]] && continue
  echo "$id"
done < "${SQ_TABLE:-/dev/null}"
"""


# ---------------------------------------------------------------------------------------------------------------- 1
def test_schedule(tmp: Path) -> str:
    assert [TL.round_target(r) for r in (1, 2, 3, 10)] == [5500, 10500, 15500, 50500]
    assert TL.need_step(1, 1, -1) == 5500 and TL.need_step(1, 0, -1) is None
    assert TL.need_step(2, 1, -1) is None, "round 2 needs round 1 read"
    assert TL.need_step(2, 1, 9000) == 10500 and TL.need_step(2, 1, 9800) == 10800, "max(s_R, read + 1000)"
    assert TL.need_step(3, 1, 16000) == 17000 and TL.need_step(3, 1, 12000) == 15500
    assert TL.round_ready(2, 1, 10800, 9800) and not TL.round_ready(2, 1, 10799, 9800)
    assert TL.pick_checkpoints(10800, 10900, [5000, 10000, 15000]) == ["last.pt", "step15000.pt"]
    assert TL.pick_checkpoints(10800, 10700, [5000, 10000]) == [], "the log has not reached need: nothing to pull"
    assert TL.pick_checkpoints(5500, 6000, []) == ["last.pt"]
    pool = "/scratch/qingxin/automate/pools/p1"
    log = "\n".join(json.dumps(r) for r in [
        {"event": "start", "step": 0, "args": {"online": pool + "/"}},           # trailing slash: normalised
        {"event": "data", "step": 0, "online_rounds": []},
        {"step": 5250}, {"step": 5750, "event": "val"},
        {"event": "resume", "step": 9000, "args": {"online": "/scratch/qingxin/automate/pools/../pools/p1"}},
        {"event": "data", "step": 9000, "online_rounds": ["r1"]},
        {"event": "data", "step": 9250, "online_rounds": ["r1"]},
        {"step": 10750}]) + "\nnot json\n"
    assert TL.learner_state(log, pool, "r1") == (1, 10750, 9000), "'..' normalised"
    assert TL.learner_state(log, pool, "r2") == (1, 10750, -1)
    assert TL.learner_state(log, "/scratch/qingxin/automate/pools/other", "r1")[0] == 0, "another pool"
    gap = log + json.dumps({"event": "data", "step": 11000, "online_rounds": []}) + "\n"
    assert TL.learner_state(gap, pool, "r1")[2] == -1, "a data record without r1 ends the run (as rs2)"
    nolater = log + json.dumps({"event": "resume", "step": 11000, "args": {}}) + "\n"
    assert TL.learner_state(nolater, pool, "r1")[0] == 0, "the newest start / resume decides (no sticky ok)"
    kept = log + json.dumps({"step": 11500, "event": "val"}) + "\n"
    assert TL.learner_state(kept, pool, "r1")[0] == 1, "ok stays from the newest start / resume record"
    ref = {"stem": "standard", "steps": 100000, "wm_batch": 16, "accum": 10, "device": "cuda:0", "data": "/a", "online": "/x"}
    tri = {**ref, "wm_batch": 20, "accum": 2, "device": "cuda", "data": "/b", "online": "/y"}
    assert TL.args_diff(tri, ref) == {}
    assert TL.args_diff({**tri, "keep_every": 10000}, {**ref, "keep_every": 5000}) == {"keep_every": (10000, 5000)}
    assert TL.args_diff({**tri, "seed": 1}, ref) == {"seed": (1, "<missing>")}
    lg = "\n".join(json.dumps(r) for r in [{"event": "resume", "args": {"x": 0}}, {"event": "start", "args": ref},
                                            {"event": "start", "args": {"y": 1}}])
    assert TL.start_args(lg) == ref and TL.start_args("") is None, "the FIRST start record"
    J = lambda j, s0, s1, rc=0, k=False: {"job": j, "start_step": s0, "end_step": s1, "rc": rc, "killed": k}  # noqa: E731
    assert TL.chain_after_job([]) == ("continue", "")
    assert TL.chain_after_job([J(1, 0, 900)]) == ("continue", "")
    assert TL.chain_after_job([J(1, 0, 900), J(2, 900, 900)]) == ("continue", ""), "one flat job"
    assert TL.chain_after_job([J(1, 900, 900), J(2, 900, 900)])[0] == "stop", "two flat jobs"
    assert TL.chain_after_job([J(1, 0, 900, rc=1)])[0] == "stop", "non-zero exit"
    assert TL.chain_after_job([J(1, 0, 900, rc=143, k=True)]) == ("continue", ""), "a watchdog kill continues"
    v = "\n".join(json.dumps(r) for r in [{"step": 500, "minutes": 10.0, "it_per_s": 0.8},
                                           {"event": "val", "step": 500, "minutes": 12.5}])
    assert TL.val500_seconds(v) == 150.0 and TL.val500_seconds("") is None
    p = tmp / "lp"
    (p / "r1" / "results" / "00015").mkdir(parents=True)
    (p / "r1" / "results" / "00015" / "g0.json").write_text(json.dumps({"entries": [{"path": "r1/traj/a.npz"}]}))
    (p / "r1" / "results" / "00015" / "g1.json").write_text(json.dumps({"error": "crash", "entries": [{"path": "r1/traj/b.npz"}]}))
    (p / "r1" / "results" / "00015" / "g2.json.tmp1").write_text("{}")
    (p / "r1" / "results" / "00015" / "bad.json").write_text("{not json")
    assert TL.finished_grasps(p, "r1") == [("r1/results/00015/g0.json", ["r1/traj/a.npz"])]
    return "need_R = max(s_R, read + 1000); candidates; learner_state (normalised paths, newest start decides); " \
           "args gate (first start, allowed keys); chain-spin guard; val500; finished grasps as b313334 reads them"


# ---------------------------------------------------------------------------------------------------------------- 2
def test_watchdog_chain(tmp: Path) -> str:
    st, act, _ = TL.watchdog_step({}, 1000.0, 50, 990.0, [100.0] * 4)
    assert act == "ok" and st["grown_at"] == 1000.0 and st["low"] == 0, st
    for k in range(1, 4):
        t = 1000.0 + TL.HANG_IDLE_S + 300 * (k - 1)
        st, act, why = TL.watchdog_step(st, t, 50, 990.0, [150.0, 180.0, 120.0, 100.0])
        assert st["low"] == k and act == ("kill" if k == 3 else "ok"), (k, st, act, why)
    st2, act, _ = TL.watchdog_step({"size": 50, "grown_at": 0.0, "low": 2}, 5000.0, 50, 0.0, [250.0] * 4)
    assert act == "ok" and st2["low"] == 0, "busy GPUs"
    st2, act, _ = TL.watchdog_step({"size": 50, "grown_at": 0.0, "low": 2}, 5000.0, 60, 4990.0, [10.0] * 4)
    assert act == "ok" and st2["grown_at"] == 4990.0 and st2["low"] == 0, "the log grew"
    st2, act, _ = TL.watchdog_step({"size": 50, "grown_at": 0.0, "low": 2}, 5000.0, 50, 0.0, [])
    assert act == "ok" and st2["low"] == 0, "no power reading never counts as low"
    now = 100000.0
    assert not TL.hang_policy([now - 100, now], now) and TL.hang_policy([now - 3600, now - 100, now], now)
    assert not TL.hang_policy([now - TL.HANG_WINDOW_S - 1, now - 100, now], now)
    run = tmp / "run"
    run.mkdir()
    assert TL.chain_decision(run) == ("continue", "")
    (run / "STOP").write_text("x\n2026 hangs\n")
    assert TL.chain_decision(run) == ("stop", "STOP: 2026 hangs")
    (run / "STOP").unlink()
    (run / "DONE.json").write_text("{}")
    assert TL.chain_decision(run)[0] == "stop"
    return "watchdog: kill after 3 low checks; growth / power / no reading reset; 3 hangs in 24 h stop; DONE / STOP"


# ---------------------------------------------------------------------------------------------------------------- 3
def tree_hash(d: Path) -> str:
    lines = []
    for p in sorted(d.rglob("*"), key=lambda q: ("./" + q.relative_to(d).as_posix()).encode()):
        if p.is_file() and p.suffix != ".pyc":
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(d).as_posix()}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def tl(tmp: Path, script: str, env_extra=None, timeout=120) -> subprocess.CompletedProcess:
    env = {"TL_SOURCE_ONLY": "1", "TL_BASE": str(tmp / "base"), "SLURM_JOB_ID": "777", "USER": "qingxin",
           "TL_PY": sys.executable, "SQ_TABLE": str(tmp / "sq"), **(env_extra or {})}
    pre = f"source {AUTO}/trillium_learner.sh r1 p1 {AUTO}; mkdir -p \"$RUN/logs\"; "
    return sh(pre + script, env, timeout, tmp / "bin")


def test_learner_job(tmp: Path) -> str:
    src = tmp / "src_wm"
    (src / "src" / "wm" / "__pycache__").mkdir(parents=True)
    (src / "src" / "wm" / "a.py").write_text("x = 1\n")
    (src / "src" / "wm" / "__pycache__" / "a.cpython-311.pyc").write_text("junk")
    tdm = tmp / "tdmpc2"
    tdm.mkdir()
    (tdm / "t.py").write_text("t\n")
    h, ht = tree_hash(src), tree_hash(tdm)
    shim(tmp / "bin", "squeue", SQUEUE)
    (tmp / "sq").write_text("")
    env = {"TL_CODE_SRC": str(src), "TL_EXPECT_CODE": h, "TL_TDMPC2": str(tdm), "TL_EXPECT_TDMPC2": ht}
    run = tmp / "base" / "runs" / "r1"
    r = tl(tmp, "tl_freeze; echo rc=$?; tl_check_tdmpc2; echo rc2=$?; stat -c %a \"$RUN/code.sha256\"", env)
    assert "rc=0" in r.stdout and "rc2=0" in r.stdout and "444" in r.stdout, r.stdout + r.stderr
    assert not (run / "code" / "src" / "wm" / "__pycache__").exists()
    assert "rc=1" in tl(tmp, "tl_freeze; echo rc=$?", {**env, "TL_EXPECT_CODE": "0" * 64}).stdout, "every job rechecks the expected hash"
    assert "rc2=1" in tl(tmp, "tl_check_tdmpc2; echo rc2=$?", {**env, "TL_EXPECT_TDMPC2": "0" * 64}).stdout
    subprocess.run(["chmod", "-R", "u+w", str(run / "code")])
    (run / "code" / "src" / "wm" / "a.py").write_text("x = 3\n")
    assert "rc=1" in tl(tmp, "tl_freeze; echo rc=$?", env).stdout and "changed since" in (run / "ALERT").read_text()
    # run-dir guard
    (tmp / "sq").write_text("777 RUNNING am_learn_r1\n779 PENDING am_learn_r1\n")
    assert "g=0" in tl(tmp, "tl_guard; echo g=$?", env).stdout, "only this job runs"
    (tmp / "sq").write_text("777 RUNNING am_learn_r1\n775 RUNNING am_learn_r1\n")
    assert "g=1" in tl(tmp, "tl_guard; echo g=$?", env).stdout, "another job runs"
    (tmp / "sq").write_text("777 RUNNING am_learn_r1\n775 RUNNING am_learn_other\n")
    assert "g=0" in tl(tmp, "tl_guard; echo g=$?", env).stdout, "another run's job does not count"
    (run / "alive").write_text("job 770 step 5 time x\n")
    assert "g=1" in tl(tmp, "tl_guard; echo g=$?", env).stdout, "a fresh alive of another job"
    (run / "alive").write_text("job 777 step 5 time x\n")
    assert "g=0" in tl(tmp, "tl_guard; echo g=$?", env).stdout
    old = time.time() - 600
    (run / "alive").write_text("job 770 step 5 time x\n")
    os.utime(run / "alive", (old, old))
    assert "g=0" in tl(tmp, "tl_guard; echo g=$?", env).stdout, "an old alive"
    r = tl(tmp, "tl_guard; echo g=$?", {**env, "SQ_FAIL": "1"})
    assert "g=2" in r.stdout and "squeue failed" in (run / "ALERT").read_text()
    # successor
    shim(tmp / "bin", "fake_sbatch", f"echo \"$@\" >> {tmp}/sbatch_calls; echo 'Submitted batch job 778'\n")
    senv = {**env, "TL_SBATCH": str(tmp / "bin" / "fake_sbatch")}
    (tmp / "sq").write_text("777 RUNNING am_learn_r1\n")
    tl(tmp, "tl_submit_next", senv)
    calls = (tmp / "sbatch_calls").read_text()
    for o in ("--dependency=afterany:777", "--partition=compute_full_node", "--signal=B:USR1@900", "--time=24:00:00",
              "--cpus-per-task=96", "--gpus-per-node=4", "--job-name=am_learn_r1", "--no-requeue", "--export=NONE"):
        assert o in calls, (o, calls)
    assert calls.rstrip().endswith(f"{AUTO}/trillium_learner.sh r1 p1 {AUTO}"), calls
    (tmp / "sq").write_text("777 RUNNING am_learn_r1\n779 PENDING am_learn_r1\n")
    tl(tmp, "tl_submit_next", senv)
    assert (tmp / "sbatch_calls").read_text().count("--dependency") == 1, "a successor is pending"
    (tmp / "sq").write_text("777 RUNNING am_learn_r1\n779 PENDING am_learn_other\n")
    tl(tmp, "tl_submit_next", senv)
    assert (tmp / "sbatch_calls").read_text().count("--dependency") == 2, "another run's pending job does not count"
    n_alert = (run / "ALERT").read_text().count("\n")
    tl(tmp, "tl_submit_next", {**senv, "SQ_FAIL": "1"})
    assert (tmp / "sbatch_calls").read_text().count("--dependency") == 2 and \
        (run / "ALERT").read_text().count("\n") == n_alert + 1, "a failing squeue never submits"
    # trillium_submit.sh's guard (without --dependency)
    se = {"TL_BASE": str(tmp / "base"), "TL_SBATCH": str(tmp / "bin" / "fake_sbatch"), "SQ_TABLE": str(tmp / "sq"),
          "USER": "qingxin"}
    (tmp / "sq").write_text("779 PENDING am_learn_r1\n")
    r = sh(f"bash {AUTO}/trillium_submit.sh r1 p1", se, path_dir=tmp / "bin")
    assert r.returncode == 3 and "already running or pending" in r.stdout, r.stdout
    r = sh(f"bash {AUTO}/trillium_submit.sh r1 p1", {**se, "SQ_FAIL": "1"}, path_dir=tmp / "bin")
    assert r.returncode == 3 and "squeue failed" in r.stdout
    (tmp / "sq").write_text("")
    (run / "alive").write_text("job 770 step 5 time x\n")
    r = sh(f"bash {AUTO}/trillium_submit.sh r1 p1", se, path_dir=tmp / "bin")
    assert r.returncode == 3 and "younger than 3 min" in r.stdout
    os.utime(run / "alive", (old, old))
    r = sh(f"bash {AUTO}/trillium_submit.sh r1 p1", se, path_dir=tmp / "bin")
    assert r.returncode == 0 and "Submitted" in r.stdout, r.stdout + r.stderr
    assert sh(f"bash {AUTO}/trillium_submit.sh 'a b' p1", se).returncode == 2
    # chain check and main order
    (run / "alive").unlink()
    assert tl(tmp, "tl_chain").stdout.strip() == "continue"
    body = (AUTO / "trillium_learner.sh").read_text()
    main = body[body.index("chain=$(tl_chain) ||"):]
    order = [main.index(k) for k in ("exit 0; fi", "tl_guard;", "tl_freeze ||", "tl_check_tdmpc2 ||", "-f \"$TL_NCCL\"",
                                     "tl_submit_next", "LD_PRELOAD=$TL_NCCL NCCL_DEBUG=WARN setsid torchrun")]
    assert order == sorted(order), "every check before the successor; LD_PRELOAD on the torchrun command only"
    assert "export LD_PRELOAD" not in body
    # USR1 to the ranks only
    child = ("import signal, sys, time\n"
             f"signal.signal(signal.SIGUSR1, lambda *a: (open('{tmp}/got_usr1_' + sys.argv[1], 'w').write('1'), sys.exit(0)))\n"
             "time.sleep(30)\n")
    (tmp / "child.py").write_text(child)
    tl(tmp, f"bash -c 'trap \"echo x > {tmp}/parent_usr1\" USR1; {sys.executable} {tmp}/child.py 0 & "
            f"{sys.executable} {tmp}/child.py 1 & wait; wait' & TR=$!; sleep 1.5; tl_forward_usr1; sleep 1; wait", env, timeout=60)
    assert (tmp / "got_usr1_0").exists() and (tmp / "got_usr1_1").exists() and not (tmp / "parent_usr1").exists()
    # watchdog: kills torchrun's group and the ranks' own groups; 3 unreadable power checks -> ALERT
    shim(tmp / "bin", "nvidia-smi", "printf '50\\n60\\n40\\n50\\n'\n")
    (run / "log.jsonl").write_text('{"step": 1}\n')
    now = time.time()
    (run / "hangs.log").write_text(f"{now - 7200:.0f}\n{now - 3600:.0f}\n")
    r = tl(tmp, "setsid bash -c 'setsid sleep 300 & echo $! > " + str(tmp) + "/rank.pid; sleep 300 & wait' & TR=$!; "
                "sleep 0.7; tl_watchdog $TR; sleep 0.5; kill -0 $TR 2>/dev/null && echo tr-alive || echo tr-killed; "
                f"kill -0 $(cat {tmp}/rank.pid) 2>/dev/null && echo rank-alive || echo rank-killed",
           {**env, "TL_WD_PERIOD": "0.2", "TL_HANG_IDLE_S": "0", "TL_KILL_GRACE": "1"}, timeout=120)
    assert "tr-killed" in r.stdout and "rank-killed" in r.stdout, (r.stdout, r.stderr)
    alert = (run / "ALERT").read_text()
    assert "hang:" in alert and "3 hangs within 24 h: STOP written" in alert and (run / "STOP").exists()
    assert (run / "logs" / "killed_777").exists()
    (run / "STOP").unlink()
    shim(tmp / "bin", "nvidia-smi", "exit 9\n")
    tl(tmp, "sleep 3 & TR=$!; tl_watchdog $TR", {**env, "TL_WD_PERIOD": "0.2"}, timeout=60)
    assert "power unreadable at 3 consecutive checks" in (run / "ALERT").read_text()
    # tl_finish: jobs.log and the chain-spin guard
    (run / "logs" / "killed_777").unlink()
    (run / "jobs.log").write_text(json.dumps({"job": "770", "start_step": 500, "end_step": 500, "rc": 0, "killed": False}) + "\n")
    (run / "log.jsonl").write_text('{"step": 500}\n')
    tl(tmp, "tl_finish 0 500", env)
    assert (run / "STOP").exists() and "no step progress" in (run / "STOP").read_text()
    (run / "STOP").unlink()
    (run / "log.jsonl").write_text('{"step": 1500}\n')
    tl(tmp, "tl_finish 1 500", env)
    assert (run / "STOP").exists() and "exit 1" in (run / "STOP").read_text()
    (run / "STOP").unlink()
    (run / "logs" / "killed_777").write_text("1")
    tl(tmp, "tl_finish 143 1500", env)
    assert not (run / "STOP").exists(), "a watchdog kill continues the chain"
    assert json.loads((run / "jobs.log").read_text().splitlines()[-1])["killed"] is True
    return "code frozen + rechecked (read-only hash), TDMPC2 hash; guard (running job, fresh alive, squeue error); " \
           "successor only when none pending, never on squeue error; submit guard, --no-requeue; checks before the " \
           "successor; USR1 to the ranks; watchdog kills both groups, unreadable power ALERT; chain-spin STOP rules"


# ---------------------------------------------------------------------------------------------------------------- 4
SPLIT = "ab" * 32


def b313334_entries():
    """online_entries of b313334's own train_wm320 (pinned; the learner on Trillium runs that code)."""
    f = B313334 / "scripts" / "train" / "train_wm320.py"
    assert f.exists(), f"the b313334 reference {f} is required (B313334_WM)"
    sys.path.insert(0, str(B313334 / "scripts" / "train"))
    sp = importlib.util.spec_from_file_location("train_wm320_b313334", f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m.online_entries


def grasp(lp: Path, r: int, g: str, n: int = 2) -> list[dict]:
    """A finished grasp of round r: its trajectory files and its result JSON (whole), as the collector writes them."""
    ents = []
    for i in range(n):
        p = f"r{r}/traj/00015/{g}/s{i}.npz"
        (lp / p).parent.mkdir(parents=True, exist_ok=True)
        (lp / p).write_bytes(os.urandom(3000))
        ents.append({"path": p, "simulator": "automate", "condition": "train", "split_sha256": SPLIT, "steps": 64,
                     "grasp": g, "outcome": "seated_fk"})
    (lp / f"r{r}" / "results" / "00015").mkdir(parents=True, exist_ok=True)
    (lp / f"r{r}" / "results" / "00015" / f"{g}.json").write_text(json.dumps({"grasp": g, "entries": ents}))
    return ents


def finish_round(lp: Path, r: int, ents: list[dict]):
    (lp / f"r{r}" / "manifest.json").write_text(json.dumps({"entries": ents}))
    (lp / f"r{r}" / "DONE").write_text("done\n")
    (lp / f"r{r}" / "model.pt").write_bytes(b"m" * 100)


def remote(tmp: Path, script: str, env_extra=None, timeout=180) -> subprocess.CompletedProcess:
    """online_automate_remote.sh's functions (TRA_SOURCE_ONLY); the datamover is a local shim (TRI_SSH runs the
    command here; rsync's server side runs locally too); Trillium's scratch / project = <tmp>/tri, <tmp>/proj."""
    shim(tmp / "bin", "fakessh", 'while [ "${1:-}" = -o ] || [ "${1:-}" = -F ]; do shift 2; done; shift; exec bash -c "$*"\n')
    (tmp / "lp" / "logs").mkdir(parents=True, exist_ok=True)
    env = {"TRA_SOURCE_ONLY": "1", "TRI_SSH": str(tmp / "bin" / "fakessh"), "TRI_HOST": "tri-dm",
           "TRI_BASE": str(tmp / "tri"), "TRI_PROJ": str(tmp / "proj"), **(env_extra or {})}
    pre = (f"source {AUTO}/online_automate_remote.sh r1 p1 {tmp}/lp {tmp}/gr 5 3000 11G 400% 5 3; "
           f"LOG={tmp}/lp/logs/online.log; olog() {{ echo \"$*\" >> \"$LOG\"; }}; ")
    return sh(pre + script, env, timeout, tmp / "bin")


def test_upload(tmp: Path) -> str:
    online_entries = b313334_entries()
    lp, rp = tmp / "lp", tmp / "tri" / "pools" / "p1"
    e0 = grasp(lp, 1, "00015_g00")
    # a pass whose trajectory transfer leaves a file missing on Trillium: the "OK" check fails, no result JSON goes up
    real = shutil.which("rsync")
    assert real, "rsync is required"
    shim(tmp / "bin", "rsync", f'if [[ "$*" == *files-from=*upload_r1.traj* ]] && [ -e {tmp}/break_traj ]; then '
                               f'{real} "$@"; rc=$?; rm -f {tmp}/tri/pools/p1/r1/traj/00015/00015_g00/s1.npz; exit $rc; fi\n'
                               f'exec {real} "$@"\n')
    (tmp / "break_traj").touch()
    r = remote(tmp, "upload_pass 1; echo rc=$?")
    assert "rc=1" in r.stdout and not (rp / "r1" / "results").exists(), (r.stdout, r.stderr)
    assert online_entries(rp, SPLIT) == ([], []), "the learner reads nothing: no result JSON without its trajectories"
    (tmp / "break_traj").unlink()
    # trajectories first: after upload_traj alone the learner still reads nothing; after the results it reads the grasp
    assert "rc=0" in remote(tmp, "upload_traj 1; echo rc=$?").stdout
    assert online_entries(rp, SPLIT) == ([], [])
    assert "rc=0" in remote(tmp, "upload_results 1; echo rc=$?").stdout
    got, rounds = online_entries(rp, SPLIT)
    assert rounds == [] and len(got) == 2 and all(e["partial"] for e in got), "streamed: read while collected"
    # a second grasp streams in; a failed (errored) grasp is never uploaded
    e1 = grasp(lp, 1, "00015_g01")
    (lp / "r1" / "results" / "00015" / "00015_g02.json").write_text(json.dumps({"error": "crash", "entries": [{"path": "r1/traj/x.npz"}]}))
    assert "rc=0" in remote(tmp, "upload_pass 1; echo rc=$?").stdout
    assert len(online_entries(rp, SPLIT)[0]) == 4 and not (rp / "r1" / "results" / "00015" / "00015_g02.json").exists()
    # publish: manifest then DONE; the remote manifest sha equals the local one; only the round's data goes up
    finish_round(lp, 1, e0 + e1)
    r = remote(tmp, "publish_round 1; echo rc=$?")
    assert "rc=0" in r.stdout, (r.stdout, r.stderr)
    got, rounds = online_entries(rp, SPLIT)
    assert rounds == ["r1"] and len(got) == 4 and not any(e["partial"] for e in got)
    assert not (rp / "r1" / "model.pt").exists()
    assert "rc=0" in remote(tmp, "publish_round 1; echo rc=$?").stdout, "already published, same manifest"
    (rp / "r1" / "manifest.json").write_text("{}")
    assert "rc=2" in remote(tmp, "publish_round 1; echo rc=$?").stdout and "another round" in (lp / "logs" / "ALERT").read_text()
    # no remote file name a reader could take for a result or trajectory (rsync's temp / partial names)
    assert not [p for p in rp.rglob("*") if p.name.startswith(".") and p.name.endswith(".json")]
    # mirror: DONE.json there -> copied; gone there -> removed here
    run = tmp / "tri" / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "log.jsonl").write_text(json.dumps({"event": "start", "step": 0, "args": {"online": str(rp)}}) + "\n")
    (run / "DONE.json").write_text("{}")
    assert "rc=0" in remote(tmp, "mirror_learner; echo rc=$?").stdout and (lp / "learner" / "r1" / "DONE.json").exists()
    (run / "DONE.json").unlink()
    remote(tmp, "mirror_learner")
    assert not (lp / "learner" / "r1" / "DONE.json").exists(), "a stale DONE.json is removed"
    assert remote(tmp, "online_mismatch").stdout.strip() == ""
    (run / "log.jsonl").write_text(json.dumps({"event": "start", "step": 0, "args": {"online": "/elsewhere"}}) + "\n")
    remote(tmp, "mirror_learner")
    assert remote(tmp, "online_mismatch").stdout.strip() == "/elsewhere"
    # the datamover unreachable: every call fails with 255 -> an ALERT after TRI_FAIL_ALERT failures, no prompt
    shim(tmp / "bin", "deadssh", "echo 'ssh: connect to host tri-dm port 22: Connection timed out' >&2; exit 255\n")
    remote(tmp, "for i in 1 2 3; do rcmd true; done", {"TRI_SSH": str(tmp / "bin" / "deadssh"), "TRI_FAIL_ALERT": "3"})
    al = (lp / "logs" / "ALERT").read_text()
    assert "datamover unreachable: 3 consecutive failures" in al and "Connection timed out" in al, al
    assert "Connection timed out" in (lp / "logs" / "remote.err").read_text()
    remote(tmp, "rcmd true")
    assert (lp / "logs" / "remote.fails").read_text().strip() == "0", "a success resets the count"
    src = (AUTO / "online_automate_remote.sh").read_text()
    assert "-o BatchMode=yes -o ControlMaster=no -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=4" in src
    assert "--timeout=300 --partial-dir=.rsync-partial" in src and 'timeout "$t"' in src
    # kept checkpoints archived to the project side (cp + mv), each once
    (run / "step5000.pt").write_bytes(b"k" * 10)
    remote(tmp, "archive_checkpoints")
    assert (tmp / "proj" / "automate" / "runs" / "r1" / "step5000.pt").read_bytes() == b"k" * 10
    assert not list((tmp / "proj" / "automate" / "runs" / "r1").glob(".*tmp"))
    return "streaming: trajectories, the OK check, then results (a broken transfer leaves nothing to read; b313334's " \
           "online_entries reads finished grasps while collected); publish manifest then DONE, sha compared; mirror " \
           "removes a stale DONE.json; online mismatch; datamover unreachable ALERT; kept checkpoints archived"


def test_gate_and_main(tmp: Path) -> str:
    run = tmp / "tri" / "runs" / "r1"
    run.mkdir(parents=True)
    (tmp / "lp" / "r1").mkdir(parents=True)
    (tmp / "lp" / "r2").mkdir(parents=True)
    rp = str(tmp / "tri" / "pools" / "p1")
    torch.save({"step": 5000}, run / "last.pt")
    r = remote(tmp, f"try_pull 1 5500 last.pt -1; echo rc=$?")
    assert "rc=1" in r.stdout and (tmp / "lp" / "r1" / "model.pt.tmp").exists() and not (tmp / "lp" / "r1" / "model.pt").exists()
    torch.save({"step": 5500}, run / "last.pt")
    r = remote(tmp, "try_pull 1 5500 last.pt -1; echo rc=$?")
    m = json.loads((tmp / "lp" / "r1" / "model.json").read_text())
    assert "rc=0" in r.stdout and m["step"] == 5500 and m["need"] == 5500 and \
        m["sha256"] == hashlib.sha256((tmp / "lp" / "r1" / "model.pt").read_bytes()).hexdigest(), (r.stdout, r.stderr, m)
    # wait_round: round 2 needs max(10500, read_1 + 1000) = 11000; the learner is down (no alive) but a kept
    # checkpoint passes: the round starts anyway (no live learner needed)
    log = [{"event": "start", "step": 0, "args": {"online": rp}}, {"event": "data", "step": 10000, "online_rounds": ["r1"]},
           {"step": 12500}]
    (run / "log.jsonl").write_text("\n".join(json.dumps(x) for x in log) + "\n")
    torch.save({"step": 10500}, run / "last.pt")                       # last.pt below need (as if saved early)
    torch.save({"step": 12000}, run / "step12000.pt")
    r = remote(tmp, "wait_round 2; echo rc=$?", {"POLL_S": "0.2"}, timeout=120)
    m = json.loads((tmp / "lp" / "r2" / "model.json").read_text())
    assert "rc=0" in r.stdout and m["step"] == 12000 and m["need"] == 11000 and m["read_prev"] == 10000 and \
        m["source"].endswith("step12000.pt"), (r.stdout, r.stderr, m)
    # the selection / stop block and rounds_lib.sh are online_automate.sh's, verbatim
    oa, rem, rl = ((AUTO / f).read_text() for f in ("online_automate.sh", "online_automate_remote.sh", "rounds_lib.sh"))
    blk = lambda s: s[s.index("  for m in act_done wm; do"):s.index("rounds end after round $R\"; break; fi") + 40]  # noqa: E731
    assert blk(oa) == blk(rem), "the selection / stop loop drifted from online_automate.sh"
    for name in ("success_of", "paired", "act_done_options", "stop_on_start_success"):
        a = oa[oa.index(f"\n{name}() {{") + 1:oa.index("\n}\n", oa.index(f"\n{name}() {{")) + 3]
        b = rl[rl.index(f"\n{name}() {{") + 1:rl.index("\n}\n", rl.index(f"\n{name}() {{")) + 3]
        assert a == b, name
    # main-path refusals: QX_WORKER_GPU other than 1; a second instance on the same pool (flock)
    gr = tmp / "gr"
    (gr / "inputs").mkdir(parents=True)
    (gr / "plan.json").write_text("{}")
    (gr / "inputs" / "switches.env").write_text("")
    ref = tmp / "ref"
    (ref / "src" / "wm").mkdir(parents=True)
    (tmp / "rs2.log").write_text("{}\n")
    base = {"LEARNER_REF": str(ref), "RS2_LEARNER_LOG": str(tmp / "rs2.log"), "TRI_SSH": "false"}
    args = f"r1 p1 {tmp}/lp2 {gr} 1 3000 11G 400% 5 3"
    r = sh(f"bash {AUTO}/online_automate_remote.sh {args}", {**base, "QX_WORKER_GPU": "0"})
    assert r.returncode == 1 and "GPU 1 only" in r.stdout, r.stdout
    (tmp / "lp2").mkdir()
    r = sh(f"exec 9>>{tmp}/lp2/.lock; flock -n 9; bash {AUTO}/online_automate_remote.sh {args}", base, timeout=60)
    assert r.returncode == 1 and "another online_automate_remote.sh runs" in r.stdout, (r.stdout, r.stderr)
    return "gate on the pulled checkpoint (tmp kept below need; a kept step*.pt passes while the learner is down); " \
           "selection / stop block and rounds_lib.sh = online_automate.sh's; QX_WORKER_GPU and pool-lock refusals"


if __name__ == "__main__":
    tests = [("1 test_schedule", test_schedule), ("2 test_watchdog_chain", test_watchdog_chain),
             ("3 test_learner_job", test_learner_job), ("4 test_upload", test_upload),
             ("5 test_gate_and_main", test_gate_and_main)]
    for name, fn in tests:
        tmp = Path(tempfile.mkdtemp())
        try:
            print(name, "OK:", fn(tmp), flush=True)
        finally:
            subprocess.run(["chmod", "-R", "u+w", str(tmp)])
            shutil.rmtree(tmp, ignore_errors=True)
