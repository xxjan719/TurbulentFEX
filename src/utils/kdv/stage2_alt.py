"""Stage II alternatives from the paper (Sec. 6.1) / repository (2stage_stochastic_time_independent.py):
  SRAN: z ~ N(0, I_d) and residuals r (first 300 trajectories, 100000 rows) are each sorted by norm and paired;
        FN_Net(d,d,50) on normalised pairs, loss = MSE + lambda * MSE(gram, target), lambda = 0.1,
        gram = r_hat^T r_hat / n in normalised units (target: the residuals' own correlation matrix, ~I).  Adam lr 1e-2, weight decay 1e-6, 2000 iterations, 80/20 split, best validation.
  VAE:  ResidualVAE (encoder/decoder 2 x 50 tanh), latent dimension 3 per state (3d), residuals x DIFF_SCALE = 20,
        loss = alpha_mean * recon + alpha_var * MSE(gram, target) + beta_KL * KL with alpha_mean = 0.1,
        alpha_var = 1.0, beta_KL = 1e-3 (paper values); generation = decode(z), z ~ N(0, I).
Gram target: the repository uses the identity; here it is the residuals' own second moment / h (data, no sigma),
in the units each model is trained in.  Residuals: u_{n+1} - Heun(u_n) with the given expression.
Usage: python stage2_alt.py sran|vae B_file tag"""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import sys, time, numpy as np, torch, torch.nn as nn
kind, Bfile, tag = sys.argv[1], sys.argv[2], sys.argv[3]
from Example.KdV.common import *
from Example.KdV.basis import feats
torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0); t0 = time.time()
B = np.load(_resolve(Bfile)); Dtr, _ = get_data()
U, inc = flat(Dtr[:300]); C0 = feats(U) @ B; R = inc - 0.5 * H * (C0 + feats(U + H * C0) @ B); del U, inc, C0
sel = np.random.permutation(len(R))[:100000]; R = R[sel].astype(np.float32)
print(f'[{kind}/{tag}] residual Cov/h diag mean {R.var(0).mean() / H:.5f}', flush=True)
class FN_Net(nn.Module):
    def __init__(s, i, o, h):
        super().__init__(); s.a = nn.Linear(i, h); s.b = nn.Linear(h, h); s.c = nn.Linear(h, h); s.o = nn.Linear(h, o)
        for l in (s.a, s.b, s.c, s.o): nn.init.xavier_uniform_(l.weight)
    def forward(s, x): return s.o(torch.tanh(s.c(torch.tanh(s.b(torch.tanh(s.a(x)))))))
class ResidualVAE(nn.Module):
    def __init__(s, d, latent, hid=50):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(d, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
        s.mu = nn.Linear(hid, latent); s.lv = nn.Linear(hid, latent)
        s.dec = nn.Sequential(nn.Linear(latent, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, d))
    def forward(s, r):
        h = s.enc(r); mu, lv = s.mu(h), s.lv(h); z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv); return s.dec(z), mu, lv
mse = nn.MSELoss(); EPOCHS = 2000; best = (1e9, None)
if kind == 'sran':
    Z = np.random.randn(len(R), d).astype(np.float32)
    Z = Z[np.argsort(np.linalg.norm(Z, axis=1))]; Rs = R[np.argsort(np.linalg.norm(R, axis=1))]
    perm = np.random.permutation(len(R)); Z, Rs = torch.tensor(Z[perm]), torch.tensor(Rs[perm])
    zm, zs, rm, rs = Z.mean(0), Z.std(0), Rs.mean(0), Rs.std(0); Zn, Rn = (Z - zm) / zs, (Rs - rm) / rs
    target = (Rn.T @ Rn) / len(Rn); ntr = int(0.8 * len(Z))            # normalised units, as the repo's I target
    net = FN_Net(d, d, 50); opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-6)
    def loss(a, b):
        p = net(Zn[a:b]); g = p.T @ p / len(p)
        return mse(p, Rn[a:b]) + 0.1 * mse(g, target)
    for ep in range(EPOCHS):
        opt.zero_grad(); l = loss(0, ntr); l.backward(); opt.step()
        with torch.no_grad(): v = float(loss(ntr, len(Z)))
        if v < best[0]: best = (v, {k: x.clone() for k, x in net.state_dict().items()})
    net.load_state_dict(best[1])
    with torch.no_grad(): g = (net((torch.randn(20000, d) - zm) / zs) * rs + rm).double().numpy()
    torch.save({'net': net.state_dict(), 'zm': zm, 'zs': zs, 'rm': rm, 'rs': rs}, model_path(f'sran_{tag}.pt'))
else:
    SC = 20.0; Rt = torch.tensor(R) * SC; perm = torch.randperm(len(Rt)); Rt = Rt[perm]
    rm, rs = Rt.mean(0), Rt.std(0); Rn = (Rt - rm) / rs; ntr = int(0.8 * len(Rt))
    target = (Rt.T @ Rt) / (len(Rt) * H); LAT = 3 * d
    vae = ResidualVAE(d, LAT); opt = torch.optim.Adam(vae.parameters(), lr=0.01, weight_decay=1e-6)
    def loss(x, train=True):
        rh, mu, lv = vae(x); kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
        ph = rh * rs + rm; g = ph.T @ ph / (len(ph) * H)
        return 0.1 * mse(rh, x) + 1.0 * mse(g, target) + 1e-3 * kl
    for ep in range(EPOCHS):
        opt.zero_grad(); l = loss(Rn[:ntr]); l.backward(); opt.step()
        with torch.no_grad(): v = float(loss(Rn[ntr:]))
        if v < best[0]: best = (v, {k: x.clone() for k, x in vae.state_dict().items()})
    vae.load_state_dict(best[1])
    with torch.no_grad(): g = ((vae.dec(torch.randn(20000, LAT)) * rs + rm) / SC).double().numpy()
    torch.save({'vae': vae.state_dict(), 'rm': rm, 'rs': rs, 'scale': SC, 'latent': LAT}, model_path(f'vae_{tag}.pt'))
np.save(model_path(f'gen_samples_{kind}_{tag}.npy'), g)
C = np.cov(g, rowvar=False); dg = np.diag(C); off = C / np.sqrt(np.outer(dg, dg)); np.fill_diagonal(off, 0)
print(f'[{kind}/{tag}] trained (best validation {best[0]:.4f}); generator Cov/h diag mean {dg.mean()/H:.5f}, '
      f'max |corr| {np.abs(off).max():.3f}; {time.time()-t0:.0f}s', flush=True)
