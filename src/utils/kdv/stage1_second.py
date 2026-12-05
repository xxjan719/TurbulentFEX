"""Stage I second training (repository 1stage_deterministic.py): the selected tree, fresh initialisation, Adam lr 8e-3 with
cosine decay (adjust_learning_rate) for TRAIN_EPOCHS_SECOND = 50000 epochs, float32, integration-based MSE with the Heun one-step map (same map as the rollout).
Deviation: each epoch uses a random batch of 100000 (state, increment) pairs from all 1000 training trajectories
(full batch = 1e6 pairs x 32 states would take ~14 h here). Then the tree is expanded into monomials (exact for a
polynomial tree) and coefficients are rounded to 4 decimals. Usage: python stage1_second.py POOL_INDEX"""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import sys, json, math, time, os, numpy as np, torch
pidx = int(sys.argv[1]); sys.argv = sys.argv[:1]
from Example.KdV.common import *
from Example.KdV.basis import *
src = open('stage1.py').read().split('PMF = (9, 3, 9, 9)')[0].replace("ap.parse_args()", "ap.parse_args([])")
src = src.replace("Dtr, _ = get_data(); U, Y = flat(Dtr); U = torch.tensor(U); Y = torch.tensor(Y)", "")
ns = {}; exec(compile(src, 'stage1_defs', 'exec'), ns); VectorTree, name = ns['VectorTree'], ns['name']
torch.set_default_dtype(torch.float32); torch.set_num_threads(2); torch.manual_seed(1234)
EPOCHS, LR, BATCH = 50000, 8e-3, 100000
seq = json.load(open(model_path('stage1_pool.json')))['pool'][pidx][2]; print('selected tree:', name(seq), flush=True)
Dtr, Dte = get_data(); U, Y = flat(Dtr); U = torch.tensor(U, dtype=torch.float32); Y = torch.tensor(Y, dtype=torch.float32)
Uv, Yv = flat(Dte[:100]); Uv = torch.tensor(Uv, dtype=torch.float32); Yv = torch.tensor(Yv, dtype=torch.float32)
def heun_inc(m, u):                    # Heun one-step increment, the same map as the rollout
    k1 = m(u); return 0.5 * H * (k1 + m(u + H * k1))
m = VectorTree(seq, d, 64).float(); opt = torch.optim.Adam(m.parameters(), lr=LR); ep0 = 0; hist = []
ck = model_path(f'second_ckpt_heun_{pidx}.pt')
if os.path.exists(ck):
    c = torch.load(ck); m.load_state_dict(c['m']); opt.load_state_dict(c['opt']); ep0 = c['ep']; hist = c['hist']; print('resumed at', ep0)
g = torch.Generator().manual_seed(ep0); t0 = time.time()
for ep in range(ep0, EPOCHS):
    for pg in opt.param_groups: pg['lr'] = LR * 0.5 * (math.cos(math.pi * ep / EPOCHS) + 1)
    b = torch.randint(len(U), (BATCH,), generator=g)
    Ub = U[b]; opt.zero_grad(); l = ((heun_inc(m, Ub) - Y[b]) ** 2).mean(); l.backward(); opt.step()
    if (ep + 1) % 1000 == 0:
        with torch.no_grad(): v = float(((heun_inc(m, Uv) - Yv) ** 2).mean())
        hist.append((ep + 1, float(l), v)); print(f'epoch {ep+1}  train {float(l):.6e}  validation {v:.6e}  ({time.time()-t0:.0f}s)', flush=True)
        torch.save({'m': m.state_dict(), 'opt': opt.state_dict(), 'ep': ep + 1, 'hist': hist}, ck)
torch.save(m.state_dict(), model_path(f'tree_final_{pidx}.pt'))
m = m.double()
Z = np.random.default_rng(0).standard_normal((12000, d)) * float(U.std())
with torch.no_grad(): Nz = m(torch.tensor(Z)).numpy()
F = feats(Z); coef = np.linalg.lstsq(F, Nz, rcond=None)[0]; rem = np.linalg.norm(F @ coef - Nz) / np.linalg.norm(Nz)
B1 = np.round(coef, 4); np.save(model_path('B_stage1.npy'), B1)
open(expr_path('expression_stage1.txt'), 'w').write(expression_text(B1, f'Stage I expression (tree {name(seq)}, second training 50000 epochs, expanded, 4 decimals)'))
Bt = true_B(); nz = Bt != 0; sel = B1 != 0
print(f'expansion remainder {rem:.2e}; Stage I expression: {sel.sum()} terms ({(sel & nz).sum()}/{nz.sum()} true, {(sel & ~nz).sum()} spurious), '
      f'coef RMSE on true terms {np.sqrt(np.mean((B1-Bt)[nz]**2)):.2e}', flush=True)
json.dump({'tree': name(seq), 'seq': seq, 'history': hist, 'remainder': rem}, open(model_path('stage1_second.json'), 'w'), indent=1)
