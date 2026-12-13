"""Q check by start depth for RLPD / WSRL snapshots (HANDOFF 35.4; adapted from the audit's bl_runs/audit/pass4/p4.py).
Read-only, CPU, run at nice 19. The agent is rebuilt exactly as the evaluator does (baselines/policy_rlpd._Pol /
policy_wsrl._Pol: same configs, full-restore check). States = all pool training transitions t = 0..118 of the
standardised pool (the inputs both methods train on; the last transition of each trajectory is a timeout and is dropped
by RLPD's loader). Per start-depth bin of o23[:, 0, 0] (raw pool, mm): Q(s, pi) and Q(s, a_data) (ensemble mean),
fraction > 133 (the reward's theoretical ceiling), MC return of the data (gamma 0.99, truncated at t = 118, no
bootstrap: the Spearman partly reflects time-to-go), and Spearman(Q(s, pi), MC).
Reason: the pre-HANDOFF-31 RLPD s0 overestimated only on pool trajectories starting >= -33 mm (states unreachable online).
usage: python q_depth_check.py rlpd|wsrl ARGS_JSON [LABEL]   (ARGS_JSON = the descriptor's args for policy_<method>)
"""
import json, os, sys

import numpy as np

BI2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BI2)
RAW = "/root/autodl-tmp/bl_runs/pool/pool_conv_C_s20261210.npz"
STD = "/root/autodl-tmp/bl_runs/pool/pool_conv_C_s20261210_std.npz"
EDGES = [-99, -35, -33, -28, -24, -20, 0]
G, T, CEIL = 0.99, 119, 133.0


def main():
    method, args = sys.argv[1], json.loads(sys.argv[2]); label = sys.argv[3] if len(sys.argv) > 3 else ""
    from scipy.stats import spearmanr
    if method == "rlpd":
        from baselines.policy_rlpd import _Pol
    elif method == "wsrl":
        from baselines.policy_wsrl import _Pol
    else:
        raise SystemExit(method)
    pol = _Pol(args); ag = pol.agent
    import jax
    import jax.numpy as jnp
    raw, z = np.load(RAW), np.load(STD)
    from baselines.obs_norm import check_pool  # the standardised pool must match the constants in use
    check_pool(STD)
    N = z["act"].shape[0]
    assert raw["o23"].shape[0] == N and np.array_equal(raw["traj_id"], z["traj_id"]), "raw / standardised pool rows differ"
    O = z["stack8"][:, :T].reshape(N * T, -1).astype(np.float32)
    A = z["act"][:, :T].reshape(N * T, -1).astype(np.float32)
    if method == "wsrl":
        A = np.clip(A, -0.99999, 0.99999)  # as WSRL's dataset loader
    rew = z["rew"][:, :T].astype(np.float64)
    mc = np.zeros((N, T)); acc = np.zeros(N)
    for t in range(T - 1, -1, -1):
        acc = rew[:, t] + G * acc; mc[:, t] = acc
    MC = mc.reshape(-1)
    x0 = np.repeat(raw["o23"][:, 0, 0], T); strict = np.repeat(z["strict_end"].astype(bool), T)
    if method == "rlpd":
        qf = jax.jit(lambda o, a: ag.critic.apply_fn({"params": ag.critic.params}, o, a, False))
        pif = lambda o: np.asarray(ag.eval_actions(o))
        temp = float(np.asarray(ag.temp.apply_fn({"params": ag.temp.params})))
    else:
        qf = jax.jit(lambda o, a: ag.forward_critic(o, a, None, train=False))
        pif = lambda o: np.asarray(ag.sample_actions(o, argmax=True))
        try:
            temp = float(np.asarray(ag.forward_temperature()))
        except Exception:
            temp = float("nan")

    def batched(f, B=8192):
        return np.concatenate([f(i, min(i + B, len(O))) for i in range(0, len(O), B)], axis=-1)

    qd = batched(lambda i, j: np.asarray(qf(O[i:j], A[i:j]))).mean(0)
    api = np.concatenate([pif(O[i:i + 8192]) for i in range(0, len(O), 8192)])
    qp = batched(lambda i, j: np.asarray(qf(O[i:j], api[i:j]))).mean(0)
    st = lambda x: f"p50 {np.median(x):7.1f} p99 {np.percentile(x, 99):7.1f} >133 {100 * (x > CEIL).mean():5.1f}%"
    print(f"=== {method} {label} temp {temp:.4f} n={len(O)} | ALL Q(s,pi) {st(qp)} | Q(s,a_data) {st(qd)} | "
          f"spearman(Q(s,pi),MC) {spearmanr(qp, MC)[0]:.3f}", flush=True)
    out = (x0 < EDGES[0]) | (x0 >= EDGES[-1])
    if out.any():
        print(f"{label} {out.sum() // T} trajectories start outside [{EDGES[0]}, {EDGES[-1]}) and are not binned")
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        mk = (x0 >= lo) & (x0 < hi)
        if not mk.any():
            print(f"{label} start[{lo:4d},{hi:4d}) traj=   0"); continue
        print(f"{label} start[{lo:4d},{hi:4d}) traj={mk.sum() // T:4d} strict={100 * strict[mk].mean():4.1f}% | Q(s,pi) {st(qp[mk])} | "
              f"Q(s,a_data) {st(qd[mk])} | MC p50 {np.median(MC[mk]):6.1f} max {MC[mk].max():6.1f} | "
              f"spearman {spearmanr(qp[mk], MC[mk])[0]:.3f}", flush=True)


if __name__ == "__main__":
    main()
