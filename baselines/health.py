"""Hourly health summary of the container baseline runs (HANDOFF 35.4). Read-only; run at nice 19 with the wsrl env
python (has wandb's protobuf for wandb_read). One line per run appended to bl_runs/health.log; alerts to
bl_runs/health_alert.log. Usage: python health.py RUNS_ROOT [BL_RUNS_DIR]
Per run: env steps (WSRL: online steps = wandb _step - 250,000 offline; DreamerV3: counted steps, 241 per episode),
steps/s since the previous summary, Q (RLPD training/q = mean over its 50 % offline / 50 % online batch; WSRL
training/critic/predicted_qs; DreamerV3 train/val, its own discount), critic/value loss, temperature, entropy, grad
norm (WSRL's logged value is the actor+temperature update's; RLPD logs none), strict success of the last 50 training
episodes (sim server log of the run's training env), and NaN/inf in ANY numeric value logged since the previous summary.
Alerts: NaN/inf; Q mean > 133 for RLPD / WSRL (the reward's ceiling at gamma 0.99; not applied to DreamerV3, whose
discount differs); steps/s down > 30 % vs the previous summary (not for a run within 10,000 steps of its final step); disk > 85 %.
"""
import glob, json, math, os, shutil, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wandb_read import history  # noqa: E402

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/bl_runs/main31"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/root/autodl-tmp/bl_runs"
LOG, ALERT, STATE = f"{OUT}/health.log", f"{OUT}/health_alert.log", f"{OUT}/.health_state.json"
Q_CEIL = 133.0
WSRL_OFFLINE = 250000
KEYS = {  # name -> (q, critic loss, temperature, entropy, grad norm, extra)
    "rlpd": ("training/q", "training/critic_loss", "training/temperature", "training/entropy", None, None),
    "wsrl": ("training/critic/predicted_qs", "training/critic/critic_loss", "training/actor/temperature",
             "training/actor/entropy", "training/grad_norm", None),
    "bc": (None, None, None, "training/entropy", "training/grad_norm", "training/actor_loss"),
    "dv3": ("train/val", "train/loss/value", None, "train/ent/action", "train/opt/grad_norm", "epstats/log/strict/avg"),
}


def last_values(rows, keys):
    out = {}
    for h in rows:
        for k in keys:
            if k and k in h and h[k] is not None:
                out[k] = h[k]
    return out


def bad(v):
    return isinstance(v, float) and (math.isnan(v) or math.isinf(v))


def train_success(logs, n=50):
    eps = []
    for f in logs:
        try:
            for line in open(f):
                if line.startswith("{") and '"ep_strict"' in line:
                    d = json.loads(line); eps.append((d["time"], bool(d["ep_strict"])))
        except (OSError, ValueError):
            pass
    eps.sort()
    last = [s for _, s in eps[-n:]]
    return (round(sum(last) / len(last), 3), len(last)) if last else (None, 0)


def run_info(d, prev_step):
    name = os.path.basename(d); kind = name.split("_")[0]; seed = name.rsplit("_s", 1)[1]
    keys = [k for k in KEYS[kind] if k]
    vals, step, nan = {}, None, set()
    if kind == "dv3":
        rows = []
        if os.path.exists(f"{d}/metrics.jsonl"):
            with open(f"{d}/metrics.jsonl") as f:
                for line in f:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
        vals = last_values(rows, keys); step = rows[-1]["step"] if rows else None  # counted steps (241 per episode)
        new_rows = [h for h in rows if prev_step is None or h.get("step", 0) > prev_step]
        logs = glob.glob(f"{d}/**/sim_server.log*", recursive=True)
    else:
        pat = {"rlpd": f"{d}/wandb/offline-run-*/run-*.wandb", "wsrl": f"{d}/finetune_wandb/wandb/offline-run-*/run-*.wandb",
               "bc": f"{d}/wandb/wandb/offline-run-*/run-*.wandb"}[kind]
        files = sorted(glob.glob(pat), key=os.path.getmtime)
        rows = []
        for f in files:
            rows.extend(history(f))
        vals = last_values(rows, keys + ["_step"]); step = vals.pop("_step", None)
        if kind == "wsrl" and step is not None:
            step -= WSRL_OFFLINE
        off = WSRL_OFFLINE if kind == "wsrl" else 0
        new_rows = [h for h in rows if prev_step is None or h.get("_step", 0) - off > prev_step]
        logs = glob.glob(f"{d}/sim_server.log.seed{seed}") if kind in ("rlpd", "wsrl") else []  # training env log
    for h in new_rows:
        for k, v in h.items():
            if bad(v):
                nan.add(k)
    succ, n = train_success(logs)
    return kind, step, vals, succ, n, sorted(nan)


def main():
    now = time.time()
    try:
        state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    except ValueError:
        state = {}
    du = shutil.disk_usage("/root/autodl-tmp"); disk = 100.0 * du.used / du.total
    lines, alerts, new_state = [], [], {}
    stamp = time.strftime("%m-%d_%H:%M", time.localtime(now))
    for d in sorted(glob.glob(f"{ROOT}/*_s[0-9]")):
        name = os.path.basename(d)
        if name.split("_")[0] not in KEYS:
            continue
        prev = state.get(name)
        try:
            kind, step, vals, succ, n, nan = run_info(d, (prev or {}).get("step"))
        except Exception as e:  # never let one run stop the summary
            lines.append(f"{stamp} {name} ERROR {type(e).__name__}: {e}"); continue
        sps = None
        if prev and step is not None and prev.get("step") is not None and now > prev["t"]:
            sps = (step - prev["step"]) / (now - prev["t"])
        new_state[name] = {"t": now, "step": step, "sps": sps if sps is not None else (prev or {}).get("sps")}
        q, cl, tp, ent, gn, ex = KEYS[kind]
        f = lambda k: None if not k or k not in vals else (round(vals[k], 4) if isinstance(vals[k], float) else vals[k])
        lines.append(f"{stamp} {name} step={step} sps={None if sps is None else round(sps, 2)} Q={f(q)} critic_loss={f(cl)} "
                     f"temp={f(tp)} entropy={f(ent)} grad_norm={f(gn)} extra={f(ex)} train_strict_last{n}={succ} nan={nan or 'none'}")
        if nan:
            alerts.append(f"{stamp} {name} NaN/inf in {nan}")
        if q and kind in ("rlpd", "wsrl") and isinstance(vals.get(q), float) and vals[q] > Q_CEIL:
            alerts.append(f"{stamp} {name} online Q mean {vals[q]:.1f} > {Q_CEIL}")
        final = {"bc": 1000000, "rlpd": 10 * 414720, "wsrl": 10 * 414720, "dv3": 10 * 416448}[kind]
        if sps is not None and prev and prev.get("sps") and sps < 0.7 * prev["sps"] and not (step is not None and step >= final - 10000):  # last logged step can stop short of the end
            alerts.append(f"{stamp} {name} steps/s {sps:.2f} down > 30 % vs previous {prev['sps']:.2f}")
    lines.append(f"{stamp} disk {disk:.1f}%")
    if disk > 85:
        alerts.append(f"{stamp} disk {disk:.1f}% > 85 %")
    with open(LOG, "a") as fh:
        fh.write("\n".join(lines) + "\n")
    if alerts:
        with open(ALERT, "a") as fh:
            fh.write("\n".join(alerts) + "\n")
    with open(STATE + ".tmp", "w") as fh:
        json.dump(new_state, fh)
    os.replace(STATE + ".tmp", STATE)
    print("\n".join(lines + alerts))


if __name__ == "__main__":
    main()
