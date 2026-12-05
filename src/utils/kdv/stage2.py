"""Stage II, time-independent TFDM with the repository settings (2stage_stochastic_time_independent.py):
residuals of the first 300 training trajectories, scaled by DIFF_SCALE = 20; train_size = 100000 labels;
short_size = 2048 state-space nearest neighbours; probability-flow ODE with 2000 steps, alpha = 1-t+dt, sigma^2 = t+dt,
likelihood weights exp(-|u0-u|^2/2); FN_Net(d,d,50), Adam lr 0.01, weight decay 1e-6, 2000 epochs, 80/20 split, best
validation. The ODE uses |z - a zs|^2 = |z|^2 - 2a z.zs + a^2|zs|^2 and batched matrix products (same arithmetic).
Usage: python stage2.py B_file tag"""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import sys, time, numpy as np, torch, torch.nn as nn
Bfile, tag = sys.argv[1], sys.argv[2]
LABELS = int(sys.argv[3]) if len(sys.argv) > 3 else 100000; SHORT = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 2000; EPOCHS = 2000; NTRAJ = 300; DIFF_SCALE = 20.0; CH = 200
from Example.KdV.common import *
from Example.KdV.basis import feats
torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0); t0 = time.time()
B = np.load(_resolve(Bfile)); Dtr, _ = get_data()
U, inc = flat(Dtr[:NTRAJ]); C0 = feats(U) @ B; R = (inc - 0.5 * H * (C0 + feats(U + H * C0) @ B)) * DIFF_SCALE; del C0   # u_{n+1} - Heun(u_n), scaled
print(f'[{tag}] residual Cov/h diag mean {R.var(0).mean() / DIFF_SCALE**2 / H:.5f}', flush=True)
sel = np.random.permutation(len(U))[:LABELS]
Ut = torch.tensor(U, dtype=torch.float32); Rt = torch.tensor(R, dtype=torch.float32); u0 = Ut[sel]
idx = torch.empty((LABELS, SHORT), dtype=torch.long)
for s in range(0, LABELS, 1000):
    idx[s:s+1000] = torch.topk(torch.cdist(u0[s:s+1000], Ut), SHORT, largest=False).indices
print(f'[{tag}] neighbours {time.time()-t0:.0f}s', flush=True)
def ode_labels(zt, us, zs, x0):
    tv = torch.linspace(1.0, 0.0, STEPS + 1); logwl = -((x0[:, None, :] - us) ** 2).sum(2) / 2
    zz = (zs ** 2).sum(2)
    for j in range(STEPS):
        t = float(tv[j + 1]); dt = float(tv[j] - tv[j + 1]); al = 1 - t + dt; s2 = t + dt
        dot = torch.bmm(zs, zt[:, :, None])[:, :, 0]
        d2 = (zt ** 2).sum(1, keepdim=True) - 2 * al * dot + al ** 2 * zz
        w = torch.softmax(logwl - d2 / (2 * s2), 1)
        score = -(zt - al * torch.bmm(w[:, None, :], zs)[:, 0, :]) / s2
        f = -1.0 / al; g2 = 1.0 - 2 * f * s2
        zt = zt - (f * zt - 0.5 * g2 * score) * dt
    return zt
import os
ZT = torch.randn(LABELS, d); OUT = torch.full((LABELS, d), float('nan')); start = 0; ckf = model_path(f'labels_ckpt_{tag}.pt')
if os.path.exists(ckf):                                  # resume after an interruption (same seed -> same ZT, sel, idx)
    c = torch.load(ckf); ZT, OUT, start = c['ZT'], c['OUT'], c['done']; print(f'[{tag}] resumed labels at {start}', flush=True)
for s in range(start, LABELS, CH):
    ii = idx[s:s+CH]; OUT[s:s+CH] = ode_labels(ZT[s:s+CH], Ut[ii], Rt[ii], u0[s:s+CH])
    if (s + CH) % 5000 == 0:
        torch.save({'ZT': ZT, 'OUT': OUT, 'done': s + CH}, ckf); print(f'[{tag}] labels {s+CH}/{LABELS}  {time.time()-t0:.0f}s', flush=True)
ok = torch.isfinite(OUT).all(1); ZT, OUT = ZT[ok], OUT[ok]
print(f'[{tag}] labels done {time.time()-t0:.0f}s, finite {int(ok.sum())}/{LABELS}, '
      f'label Cov/h diag mean {float(torch.diag(torch.cov(OUT.T)).mean())/DIFF_SCALE**2/H:.5f}', flush=True)
perm = torch.randperm(len(ZT)); ZT, OUT = ZT[perm], OUT[perm]
zm, zs_, om, os_ = ZT.mean(0), ZT.std(0), OUT.mean(0), OUT.std(0)
Zn, On = (ZT - zm) / zs_, (OUT - om) / os_; ntr = int(0.8 * len(ZT))
class FN_Net(nn.Module):
    def __init__(s, i, o, h):
        super().__init__(); s.a = nn.Linear(i, h); s.b = nn.Linear(h, h); s.c = nn.Linear(h, h); s.o = nn.Linear(h, o)
        for l in (s.a, s.b, s.c, s.o): nn.init.xavier_uniform_(l.weight)
    def forward(s, x): return s.o(torch.tanh(s.c(torch.tanh(s.b(torch.tanh(s.a(x)))))))
net = FN_Net(d, d, 50); opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-6); best = (1e9, None)
for ep in range(EPOCHS):
    opt.zero_grad(); l = ((net(Zn[:ntr]) - On[:ntr]) ** 2).mean(); l.backward(); opt.step()
    with torch.no_grad(): v = float(((net(Zn[ntr:]) - On[ntr:]) ** 2).mean())
    if v < best[0]: best = (v, {k: x.clone() for k, x in net.state_dict().items()})
net.load_state_dict(best[1])
torch.save({'net': net.state_dict(), 'zm': zm, 'zs': zs_, 'om': om, 'os': os_, 'scale': DIFF_SCALE}, model_path(f'stage2_{tag}.pt'))
with torch.no_grad(): g = ((net((torch.randn(20000, d) - zm) / zs_) * os_ + om) / DIFF_SCALE).double().numpy()
np.save(model_path(f'gen_samples_{tag}.npy'), g)
print(f'[{tag}] network trained (validation MSE {best[0]:.3f}); generator Cov/h diag mean {np.diag(np.cov(g, rowvar=False)).mean()/H:.5f}; '
      f'total {time.time()-t0:.0f}s', flush=True)
