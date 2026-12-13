"""How far online observations fall outside the pool's standardisation (HANDOFF 35.5). Read-only, nice 19; peak RAM about one copy of
the buffer's observation array (3.05 GB at 10x for a full stack8 buffer).
The training envs already return standardised o23 (z = (o23 - mu) / sd, HANDOFF 31 P1), so the stored observations
are z-scores. Pool transitions (prefill / offline data) are removed by exact match against the standardised pool rows,
so only online observations are counted. For stack8 buffers the newest frame (last 23 numbers) is used.
usage: python z_check.py dv3 REPLAY_DIR [MAX_ROWS] | python z_check.py npz FILE.npz KEY [MAX_ROWS]
Prints per o23 dimension: fraction |z| > 5, fraction |z| > 10, max |z|; and the same for the pool itself.
"""
import glob, sys

import numpy as np

POOL = "/root/autodl-tmp/bl_runs/pool/pool_conv_C_s20261210_std.npz"
NAMES = [f"f18[{i}]" for i in range(18)] + [f"cov5[{i}]" for i in range(5)]


def table(x, label):
    a = np.abs(x)
    print(f"== {label}: n={len(x)}  all dims: |z|>5 {100 * (a > 5).mean():.3f}%  |z|>10 {100 * (a > 10).mean():.3f}%  max {a.max():.1f}")
    for d in range(x.shape[1]):
        print(f"  {d:2d} {NAMES[d]:9s} |z|>5 {100 * (a[:, d] > 5).mean():7.3f}%  |z|>10 {100 * (a[:, d] > 10).mean():7.3f}%  max {a[:, d].max():8.1f}")


def main():
    z = np.load(POOL)
    pool = z["o23"].reshape(-1, 23).astype(np.float32)
    seen = {r.tobytes() for r in pool}
    mode = sys.argv[1]
    if mode == "dv3":
        files = sorted(glob.glob(f"{sys.argv[2]}/*.npz")); cap = int(sys.argv[3]) if len(sys.argv) > 3 else 400000
        rows = []
        for f in files:
            with np.load(f) as c:
                rows.append(np.asarray(c["state"], np.float32))
        x = np.concatenate(rows)
    else:
        with np.load(sys.argv[2]) as c:
            full = c[sys.argv[3]]
            x = np.array(full[:, -23:], np.float32)  # own copy of the newest frame; free the full buffer at once
            del full
        cap = int(sys.argv[4]) if len(sys.argv) > 4 else 400000
    keep = np.array([r.tobytes() not in seen for r in x])
    print(f"rows {len(x)}, pool rows removed {int((~keep).sum())} (DreamerV3: should equal the prefill, 154,880), "
          f"online rows {int(keep.sum())}")
    x = x[keep]
    if len(x) > cap:
        x = x[np.random.default_rng(0).choice(len(x), cap, replace=False)]
    table(x, "online")
    table(pool, "pool (reference)")


if __name__ == "__main__":
    main()
