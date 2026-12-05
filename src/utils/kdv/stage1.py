"""Stage I: FEX search with the repository's Controller/Sampler over a VECTOR tree
N(u) = W_out U1( B( U2(W1 u + b1), U3(W2 u + b2) ) ),  drift = A u + c + N(u),  operators from utils/constant.py.
Repository settings: controller lr 0.1, top fraction 0.25 (percentile fixed to the 75th), score 1/(1+sqrt(loss)),
integration-based loss u_{n+1} vs u_n + h C(u_n), Adam 20 epochs (lr 8e-3) + LBFGS 10 x 20 per tree, pool of 100."""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import sys, json, time, math, argparse, numpy as np, torch, torch.nn as nn
from Example.KdV.common import *
from utils.controller import Controller
from utils.Sampler import Sampler
ap = argparse.ArgumentParser()
ap.add_argument('--trees', type=int, default=200); ap.add_argument('--iters', type=int, default=20)
ap.add_argument('--sub', type=int, default=0, help='training samples per tree (0 = all)'); ap.add_argument('--width', type=int, default=64)
ap.add_argument('--refine_top', type=int, default=10); ap.add_argument('--adam', type=int, default=20); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default=None)
a = ap.parse_args(); a.out = a.out or model_path('stage1_pool.json'); sys.argv = sys.argv[:1]
torch.set_default_dtype(torch.float64); torch.set_num_threads(2); torch.manual_seed(a.seed); np.random.seed(a.seed)
UN = [lambda z: torch.zeros_like(z), lambda z: torch.ones_like(z), lambda z: z, lambda z: z**2, lambda z: z**3, lambda z: z**4,
      lambda z: torch.exp(torch.clamp(z, max=10)), torch.sin, torch.cos]
UNAME = ['0', '1', 'id', 'x^2', 'x^3', 'x^4', 'exp', 'sin', 'cos']; BI = [lambda x, y: x + y, lambda x, y: x - y, lambda x, y: x * y]; BNAME = ['+', '-', '*']
class VectorTree(nn.Module):
    def __init__(self, seq, d, r):
        super().__init__(); self.seq = [int(s) for s in seq]
        self.W1 = nn.Parameter(torch.randn(r, d) / math.sqrt(d)); self.b1 = nn.Parameter(torch.zeros(r))
        self.W2 = nn.Parameter(torch.randn(r, d) / math.sqrt(d)); self.b2 = nn.Parameter(torch.zeros(r))
        self.Wo = nn.Parameter(torch.randn(d, r) / math.sqrt(r)); self.A = nn.Parameter(torch.zeros(d, d)); self.c = nn.Parameter(torch.zeros(d))
    def forward(self, u):
        u1, b, u2, u3 = self.seq
        z = BI[b](UN[u2](u @ self.W1.T + self.b1), UN[u3](u @ self.W2.T + self.b2))
        return u @ self.A.T + self.c + UN[u1](z) @ self.Wo.T
def name(seq): return f'{UNAME[seq[0]]}( {UNAME[seq[2]]}(W1u) {BNAME[seq[1]]} {UNAME[seq[3]]}(W2u) )'
Dtr, _ = get_data(); U, Y = flat(Dtr); U = torch.tensor(U); Y = torch.tensor(Y)
mse = nn.MSELoss()
def loss_of(m, Ub, Yb): return mse(H * m(Ub), Yb)                # integration-based: u_{n+1} - u_n vs h C(u_n)
def train(m, Ub, Yb, adam=20, lbfgs_rounds=10, max_iter=20):
    sc = float(Yb.var())                                             # loss / Var(increment): same minimiser; L-BFGS tolerances (1e-7, 1e-9) are otherwise hit at once (loss ~ 1e-6)
    opt = torch.optim.Adam(m.parameters(), lr=8e-3)
    for _ in range(adam): opt.zero_grad(); l = loss_of(m, Ub, Yb) / sc; l.backward(); opt.step()
    lb = torch.optim.LBFGS(m.parameters(), lr=0.1, max_iter=max_iter, max_eval=25, tolerance_grad=1e-7, tolerance_change=1e-9, history_size=50)
    def cl():
        lb.zero_grad(); l = loss_of(m, Ub, Yb) / sc; l.backward(); return l
    for _ in range(lbfgs_rounds):
        try:
            l = lb.step(cl)
            if not torch.isfinite(l): break
        except Exception: break
    with torch.no_grad(): return float(loss_of(m, Ub, Yb))
PMF = (9, 3, 9, 9)
ctrl = Controller(pmf_sizes=PMF); copt = torch.optim.Adam(ctrl.parameters(), 0.1); smp = Sampler()
pool = []; t0 = time.time(); log = []
for it in range(a.iters):
    copt.zero_grad(); pmfs = ctrl(torch.zeros(20)); scores = torch.zeros(a.trees); seqs = torch.zeros(a.trees, 4, dtype=torch.int)
    for k in range(a.trees):
        seqs[k] = smp(pmfs, output=torch.zeros(4, dtype=torch.int)); s = seqs[k].tolist()
        if s[0] in (0, 1) or (s[2] in (0, 1) and s[3] in (0, 1)): continue          # trivial (constant) nonlinear part
        idx = torch.randint(len(U), (a.sub,)) if a.sub else slice(None)
        m = VectorTree(s, d, a.width); l = train(m, U[idx], Y[idx], adam=a.adam)
        if not math.isfinite(l): continue
        scores[k] = 1 / (1 + math.sqrt(l))
        pool.append((float(scores[k]), l, s)); pool = sorted(pool, key=lambda c: -c[0])
        uniq = []; [uniq.append(c) for c in pool if c[2] not in [u[2] for u in uniq]]; pool = uniq[:100]
    sd = scores.numpy(); q = np.percentile(sd, q=100 * (1 - 0.25), method='linear'); ind = torch.from_numpy((sd >= q).astype(int))
    lp = [torch.log(p) for p in pmfs]; slp = torch.stack([sum(lp[i][int(o)] for i, o in enumerate(sq)) for sq in seqs])
    (-(1 / 0.25) * torch.mean((torch.from_numpy(sd) - q) * ind * slp)).backward(); copt.step()
    msg = f'iter {it+1}/{a.iters}  {time.time()-t0:.0f}s  best {name(pool[0][2])}  loss {pool[0][1]:.4e}'; print(msg, flush=True); log.append(msg)
json.dump({'pool': pool, 'log': log, 'args': vars(a)}, open(a.out, 'w'), indent=1)
