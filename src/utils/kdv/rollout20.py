"""Prediction to T = 20 (2000 steps; training data cover T = 10) from the 1000 test initial states.
Truth: the data simulator (RK4 + noise, seed 2), extended to 2000 steps (its first 1000 steps equal data_test.npy).
Models: feedback expression of each pipeline + its Stage II generator (trained on the feedback residuals),
Heun rollout, per-step calibration of the generator samples to the std/mean of the model's own one-step residuals
on the 300 training trajectories (repository moment matching, data target instead of the true SS).
Saves states a1, a2, a3, a5, a11, a16 for every trajectory and (mean, var, skew, kurt) of all 32 states per step."""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import os, sys, numpy as np, torch, torch.nn as nn, warnings; warnings.filterwarnings('ignore')
from Example.KdV.common import *
from Example.KdV.basis import feats, drift_fn
NS = 2000; KEEP = np.array([0, 2, 4, 8, 20, 30]); torch.set_num_threads(2)
def mom(X):
    m = X.mean(0); c = X - m; v = (c ** 2).mean(0); return np.stack([m, v, (c ** 3).mean(0) / v ** 1.5, (c ** 4).mean(0) / v ** 2])
def run_truth():
    rng = np.random.default_rng(2); X = rng.standard_normal((NTEST, d)) * np.sqrt(1.0 / d)
    T = np.empty((NTEST, len(KEEP), NS + 1), np.float32); M = np.empty((NS + 1, 4, d)); T[:, :, 0] = X[:, KEEP]; M[0] = mom(X)
    for n in range(NS):
        X = rk4(MODEL.drift, X, H) + SIG * np.sqrt(H) * rng.standard_normal(X.shape); T[:, :, n + 1] = X[:, KEEP]; M[n + 1] = mom(X)
    return T, M
class FN_Net(nn.Module):
    def __init__(s, i, o, h):
        super().__init__(); s.a = nn.Linear(i, h); s.b = nn.Linear(h, h); s.c = nn.Linear(h, h); s.o = nn.Linear(h, o)
    def forward(s, x): return s.o(torch.tanh(s.c(torch.tanh(s.b(torch.tanh(s.a(x)))))))
class VAEdec(nn.Module):
    def __init__(s, d, latent, hid=50):
        super().__init__(); s.dec = nn.Sequential(nn.Linear(latent, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, d))
def generator(kind, tag):
    if kind == 'tfdm':
        ck = torch.load(model_path(f'stage2_{tag}.pt')); net = FN_Net(d, d, 50); net.load_state_dict(ck['net'])
        f = lambda z: (net((z - ck['zm']) / ck['zs']) * ck['os'] + ck['om']) / ck['scale']; dz = d
    elif kind == 'sran':
        ck = torch.load(model_path(f'sran_{tag}.pt')); net = FN_Net(d, d, 50); net.load_state_dict(ck['net'])
        f = lambda z: net((z - ck['zm']) / ck['zs']) * ck['rs'] + ck['rm']; dz = d
    else:
        ck = torch.load(model_path(f'vae_{tag}.pt')); m = VAEdec(d, ck['latent']); m.load_state_dict({k: v for k, v in ck['vae'].items() if k.startswith('dec.')})
        f = lambda z: (m.dec(z) * ck['rs'] + ck['rm']) / ck['scale']; dz = ck['latent']
    def gen(n, rng):
        with torch.no_grad(): return f(torch.tensor(rng.standard_normal((n, dz)), dtype=torch.float32)).double().numpy()
    return gen
def run_model(B, gen, seed=5):
    Dtr, Dte = get_data(); fd = drift_fn(B); s1 = np.zeros(d); s2 = np.zeros(d); n = 0
    for a in range(0, 300, 25):                                   # residual moments in chunks (memory)
        U, inc = flat(Dtr[a:a+25]); C = fd(U); R = inc - 0.5 * H * (C + fd(U + H * C))
        s1 += R.sum(0); s2 += (R ** 2).sum(0); n += len(R)
    mu = s1 / n; sd = np.sqrt(s2 / n - mu ** 2)
    rng = np.random.default_rng(seed); X = np.array(Dte[:, :, 0], dtype=float)
    T = np.empty((len(X), len(KEEP), NS + 1), np.float32); M = np.empty((NS + 1, 4, d)); T[:, :, 0] = X[:, KEEP]; M[0] = mom(X)
    for n in range(NS):
        g = gen(len(X), rng); s = g.std(0); g = (g - g.mean(0)) * np.where(s > 1e-12, sd / s, 1.0) + mu
        k1 = H * fd(X); k2 = H * fd(X + k1); X = X + 0.5 * (k1 + k2) + g
        T[:, :, n + 1] = X[:, KEEP]; M[n + 1] = mom(X)
    return T, M
if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'floor':                                            # second truth ensemble: same initial states, new noise
        Dte = get_data()[1]; rng = np.random.default_rng(9); X = np.array(Dte[:, :, 0], dtype=float); M = np.empty((NS + 1, 4, d)); M[0] = mom(X)
        for n in range(NS): X = rk4(MODEL.drift, X, H) + SIG * np.sqrt(H) * rng.standard_normal(X.shape); M[n + 1] = mom(X)
        np.save(model_path('mom20_floor.npy'), M)
    elif what == 'truth':
        for name, (T, M) in [('truth20', run_truth())]:
            np.save(model_path(f'traj_{name}.npy'), T); np.save(model_path(f'mom_{name}.npy'), M)
        Dte = get_data()[1]; print('prefix check (max |diff| vs data_test, first 1000 steps):', float(np.abs(T[:, :, :1001] - np.asarray(Dte[:, KEEP, :])).max()))
    else:                                                          # e.g. tfdm B_feedback_cal.npy feedback_cal
        kind, Bf, tag = sys.argv[1], sys.argv[2], sys.argv[3]
        suf = sys.argv[4] if len(sys.argv) > 4 else ''
        T, M = run_model(np.load(_resolve(Bf)), generator(kind, tag)); np.save(model_path(f'traj20_{kind}{suf}.npy'), T); np.save(model_path(f'mom20_{kind}{suf}.npy'), M)
    print('done', what)
