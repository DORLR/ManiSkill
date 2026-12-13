"""HANDOFF 37.6 read-only diagnostic: why does DreamIn's scripted pool (data_v2/v2_train_states.npz) drift to -z?
Reads the npz only. x = true pose relative to H* (scaled; [axial, y, z, rot*3]), xc = executed command, dx = x(t+1)-x(t)."""
import json, sys, numpy as np
d = np.load(sys.argv[1]); x, xc, dx, tr, t, port = d["x"], d["xc"], d["dx"], d["traj"], d["t"], d["port"]
meta = json.load(open(sys.argv[1].replace(".npz", "_meta.json")))
modes = None
ids = np.unique(tr); first = {i: np.nonzero(tr == i)[0][0] for i in ids}; last = {i: np.nonzero(tr == i)[0][-1] for i in ids}
f0 = np.array([first[i] for i in ids]); f1 = np.array([last[i] for i in ids])
s, e = x[f0], x[f1] + dx[f1]
print(f"trajs {len(ids)}, rows/traj {len(x)//len(ids)}; start mean y,z {s[:,1].mean():.2f},{s[:,2].mean():.2f}; end mean y,z {e[:,1].mean():.2f},{e[:,2].mean():.2f}; end z<0: {(e[:,2]<0).sum()}; rows z<-3: {(x[:,2]<-3).mean():.3f}")
lat_cmd = xc[:, 1:3] - x[:, 1:3]                         # command lead in y,z at each step
print(f"mean per-step lead (cmd - x) y,z: {lat_cmd[:,0].mean():.3f},{lat_cmd[:,1].mean():.3f} | mean per-step realised dy,dz {dx[:,1].mean():.4f},{dx[:,2].mean():.4f}")
ax = x[:, 0]; contact = (xc[:, 0] - x[:, 0]) > 0.55          # axial lead > 0.55 mm = blocked (collector's own contact test)
for nm, m in [("free (axial lead<=0.55)", ~contact), ("blocked (axial lead>0.55)", contact)]:
    print(f"{nm:28s} rows {m.sum():6d} | mean lead y,z {lat_cmd[m,0].mean():+.3f},{lat_cmd[m,1].mean():+.3f} | mean realised dy,dz {dx[m,1].mean():+.4f},{dx[m,2].mean():+.4f}")
for p in np.unique(port):
    m = port[f0] == p
    print(f"port {p}: trajs {m.sum():4d} end mean y,z {e[m,1].mean():+.2f},{e[m,2].mean():+.2f} | rows blocked {contact[port==p].mean():.2f} | dz blocked {dx[(port==p)&contact,2].mean():+.4f} free {dx[(port==p)&~contact,2].mean():+.4f}")
# drift by step: cumulative mean z over t
for tt in [0, 10, 30, 60, 90, len(x)//len(ids) - 1]:
    m = t == tt; print(f"t={tt:3d}: mean z {x[m,2].mean():+.2f}  mean y {x[m,1].mean():+.2f}  frac blocked {contact[m].mean():.2f}")
# command vs realised split: is the drift commanded (cmd lateral moves) or uncommanded (hand moves without cmd lead)?
cmd_step = np.zeros_like(dx[:, 1:3]); same = np.r_[tr[1:] == tr[:-1], False]
cmd_step[:-1] = np.where(same[:-1, None], xc[1:, 1:3] - xc[:-1, 1:3], 0)
print(f"sum over pool: commanded lateral motion z {cmd_step[:,1].sum():+.0f} mm vs realised z {dx[:,2].sum():+.0f} mm")
print("--- refined split (axial lead alone is not contact: at t=0 92 % of rows have lead > 0.55 from the push speed) ---")
lead = xc - x; nl = np.linalg.norm(lead, axis=1)
capmax = {i: nl[tr == i].max() for i in ids}; cm = np.array([capmax[i] for i in tr])
bind = nl > cm - 1e-3                                      # u_cap binding (lead norm at the traj's cap)
stall = (dx[:, 0] < 0.15) & (lead[:, 0] > 0.55)            # commanded forward but did not move = blocked by the board
print(f"traj cap (max lead norm) range {min(capmax.values()):.3f}-{max(capmax.values()):.3f} (meta u_cap {meta['u_cap_range']}); rows at cap {bind.mean():.3f}")
for nm, m in [("stalled & cap binds", stall & bind), ("stalled, cap free", stall & ~bind), ("moving & cap binds", ~stall & bind), ("moving, cap free", ~stall & ~bind)]:
    if m.sum() == 0: continue
    print(f"{nm:22s} rows {m.sum():6d} ({m.mean():.2f}) | lead z {lead[m,2].mean():+.3f} | realised dz {dx[m,2].mean():+.4f} | share of total realised z {dx[m,2].sum()/dx[:,2].sum():.2f}")
# within the capped steps: the lateral part of the command is scaled together with the axial part -> the hand's sag is not corrected
m = stall & bind
print(f"capped+stalled: lead norm {nl[m].mean():.3f}, axial share of lead^2 {np.mean(lead[m,0]**2/nl[m]**2):.2f}, lead z {lead[m,2].mean():+.3f} (the z command above the hand), dz {dx[m,2].mean():+.4f}")
# z drift vs gap: rows with no stall in the whole trajectory (pure free air)
nost = np.array([not stall[tr == i].any() for i in ids])
print(f"trajs never stalled: {nost.sum()} end mean z {e[nost,2].mean():+.2f} vs stalled trajs {e[~nost,2].mean():+.2f}")
