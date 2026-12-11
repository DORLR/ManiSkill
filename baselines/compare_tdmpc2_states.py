import io, pickle, sys
import numpy as np
import torch
a, b = sys.argv[1:3]

def flat(x, p=""):
    if isinstance(x, dict):
        it = x.items()
    elif isinstance(x, (list, tuple)) and not isinstance(x, torch.Size):
        it = enumerate(x)
    else:
        return {p: x}
    out = {}
    for k, v in it:
        out.update(flat(v, f"{p}/{k}"))
    return out

def diff(x, y):
    """None if bit-identical, else a description (max abs difference for float arrays)."""
    if isinstance(x, torch.Tensor):
        x, y = x.detach().cpu().numpy(), y.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        if x.shape != y.shape or x.dtype != y.dtype:
            return f"shape/dtype {x.shape} {x.dtype} vs {y.shape} {y.dtype}"
        if np.ascontiguousarray(x).tobytes() == np.ascontiguousarray(y).tobytes():
            return None
        if x.dtype.kind == "f":
            nx, ny = np.isnan(x), np.isnan(y)
            if (nx != ny).any():
                return f"NaN pattern differs ({int((nx != ny).sum())} entries)"
            d = np.abs(x[~nx].astype(np.float64) - y[~ny].astype(np.float64))
            return f"max abs diff {d.max():.3e} ({int((d > 0).sum())}/{d.size} entries)"
        return f"{int((x != y).sum())}/{x.size} entries differ"
    return None if pickle.dumps(x) == pickle.dumps(y) else f"{x!r} vs {y!r}"[:300]

bad = []
za, zb = np.load(f"{a}/arrays.npz"), np.load(f"{b}/arrays.npz")
if sorted(za.files) != sorted(zb.files):
    bad.append(("arrays keys", f"{sorted(za.files)} vs {sorted(zb.files)}"))
for k in sorted(set(za.files) & set(zb.files)):
    d = diff(za[k], zb[k])
    if d:
        bad.append((f"arrays/{k}", d))
ma, mb = (pickle.load(open(f"{d}/meta.pkl", "rb")) for d in (a, b))
for d_ in (ma, mb):
    d_.pop("elapsed_time")  # wall time
    d_["agent"] = torch.load(io.BytesIO(d_["agent"]), map_location="cpu", weights_only=False)
fa, fb = flat(ma), flat(mb)
if sorted(fa) != sorted(fb):
    bad.append(("meta keys", f"{sorted(set(fa) ^ set(fb))}"))
for k in sorted(set(fa) & set(fb)):
    d = diff(fa[k], fb[k])
    if d:
        bad.append((f"meta{k}", d))
for k, d in bad:
    print("DIFF", k, d)
print(f"arrays: {len(za.files)}, meta leaves: {len(fa)}; differing: {len(bad)}")
es = ma.get("env_state")
print("env_state stats A:", es.get("stats") if isinstance(es, dict) else type(es))
sys.exit(1 if bad else 0)
