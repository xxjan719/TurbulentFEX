"""Drift accuracy and moments (Stage I + Stage II vs feedback + Stage II, against the truth)."""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import json, numpy as np, torch, torch.nn as nn
from Example.KdV.common import *
from Example.KdV.basis import *
torch.set_num_threads(2)
Dtr, Dte = get_data(); Bt = true_B(); nz = Bt != 0
class FN_Net(nn.Module):
    def __init__(s, i, o, h):
        super().__init__(); s.a = nn.Linear(i, h); s.b = nn.Linear(h, h); s.c = nn.Linear(h, h); s.o = nn.Linear(h, o)
    def forward(s, x): return s.o(torch.tanh(s.c(torch.tanh(s.b(torch.tanh(s.a(x)))))))
def generator(tag):
    ck = torch.load(model_path(f'stage2_{tag}.pt')); net = FN_Net(d, d, 50); net.load_state_dict(ck['net'])
    def gen(m, rng):
        z = torch.tensor(rng.standard_normal((m, d)), dtype=torch.float32)
        with torch.no_grad(): return ((net((z - ck['zm']) / ck['zs']) * ck['os'] + ck['om']) / ck['scale']).double().numpy()
    return gen
def heun(f, X, h):                                     # repository rollout: (k1 + k2)/2 with k = h f
    k1 = h * f(X); k2 = h * f(X + k1); return X + (k1 + k2) / 2
def ensemble(drift, noise, X0, seed, step=heun):
    rng = np.random.default_rng(seed); X = np.array(X0, dtype=float); out = np.empty((NSTEP + 1, 4, d)); out[0] = mom(X)
    for n in range(NSTEP):
        X = step(drift, X, H) + noise(len(X), rng)
        out[n + 1] = mom(X) if np.all(np.isfinite(X)) else np.nan
    return out
def mom(X):
    m = X.mean(0); c = X - m; v = (c ** 2).mean(0); return np.stack([m, v, (c ** 3).mean(0) / v ** 1.5, (c ** 4).mean(0) / v ** 2])
X0 = np.array(Dte[:, :, 0], dtype=float)
truth = np.stack([mom(np.array(Dte[:, :, n], dtype=float)) for n in range(NSTEP + 1)])
floor = ensemble(MODEL.drift, lambda m, rng: SIG * np.sqrt(H) * rng.standard_normal((m, d)), X0, 9, step=rk4)   # second truth ensemble (data simulator)   # second truth ensemble
Xs = np.transpose(np.array(Dte[:200, :, ::20], dtype=float), (0, 2, 1)).reshape(-1, d); Ct = MODEL.drift(Xs)
res = {}
for label, Bf, tag in [('Stage I + Stage II', model_path('B_stage1.npy'), 'stage1'), ('feedback + Stage II', model_path('B_feedback.npy'), 'feedback')]:
    B = np.load(Bf); sel = B != 0
    de = np.linalg.norm(feats(Xs) @ B - Ct) / np.linalg.norm(Ct)
    M = ensemble(drift_fn(B), generator(tag), X0, 5)
    err = np.nanmean(np.abs(M - truth), axis=(0, 2))
    res[label] = dict(deriv_rel=float(de), terms=int(sel.sum()), true_found=int((sel & nz).sum()), spurious=int((sel & ~nz).sum()),
                      coef_rmse=float(np.sqrt(np.mean((B - Bt)[nz] ** 2))), moment_err=err.tolist())
    np.save(model_path(f'moments_{tag}.npy'), M)
res['MC floor'] = dict(moment_err=np.nanmean(np.abs(floor - truth), axis=(0, 2)).tolist())
np.save(model_path('moments_truth.npy'), truth); np.save(model_path('moments_floor.npy'), floor)
json.dump(res, open('evaluation.json', 'w'), indent=1)
names = ['mean', 'variance', 'skewness', 'kurtosis']
for k, v in res.items():
    extra = '' if 'deriv_rel' not in v else f"derivative rel. err {100*v['deriv_rel']:.3f}% | terms {v['terms']} ({v['true_found']}/{int(nz.sum())} true, {v['spurious']} spurious) | coef RMSE {v['coef_rmse']:.2e} | "
    print(f'{k:22s} {extra}moment errors: ' + ', '.join(f'{n} {e:.4f}' for n, e in zip(names, v['moment_err'])))
