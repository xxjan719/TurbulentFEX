"""WSINDy on KdV-32 with the repository's implementation (utils/wsindy.py) and the settings of the triad
comparison (comparison_wsindy.py defaults): monomials up to degree 2 (same 561 columns as basis.feats),
uniform test functions L = 30, overlap 0.7, sequential threshold ld = 1e-3, GLS floor 1e-12, raw data.
  mode 'mean': fit to the ensemble-mean trajectory of the 1000 training trajectories (the triad protocol).
  mode 'traj': stack the weak-form equations of NTRAJ individual trajectories (same test functions, GLS
               whitening and sparsifyDynamics), which is the usual way to use many trajectories.
Usage: python wsindy_kdv.py mean|traj [NTRAJ]"""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import sys, time, numpy as np
from scipy.linalg import lstsq
ARGS = sys.argv[1:]
from Example.KdV.common import *
from utils.wsindy import WSINDy
from Example.KdV.basis import feats, NB
mode = ARGS[0]; NTRAJ = int(ARGS[1]) if len(ARGS) > 1 else 200
t0 = time.time(); Dtr, _ = get_data(); t = np.arange(NSTEP + 1) * H
ws = WSINDy(polys=np.arange(0, 3), ld=1e-3, gamma=0.0, scaled_theta=0, useGLS=1e-12)
V, Vp, grid = ws.Uniform_grid(t, 30, 0.7, [0, np.inf, 0])
RT = np.linalg.cholesky(Vp @ Vp.T + 1e-12 * np.eye(V.shape[0]))
print(f'{V.shape[0]} test functions per trajectory', flush=True)
def weak_rows(X):                                   # X: (T+1, d) -> G (K, NB), b (K, d), as in getWSindyUniform
    return lstsq(RT, V @ feats(X))[0], lstsq(RT, Vp @ X)[0]
if mode == 'mean':
    G, b = weak_rows(np.asarray(Dtr, dtype=np.float64).mean(0).T)
else:
    Gs, bs = [], []
    for j in range(NTRAJ):
        g, bb = weak_rows(np.asarray(Dtr[j], dtype=np.float64).T); Gs.append(g); bs.append(bb)
    G, b = np.vstack(Gs), np.vstack(bs)
W = np.zeros((NB, d))
for i in range(d):
    ws.ld = 1e-3; W[:, i] = ws.sparsifyDynamics(G, b[:, i], 1).ravel()
np.save(model_path(f'B_wsindy_{mode}.npy'), W)
print(f'WSINDy ({mode}): {int((W != 0).sum())} nonzero coefficients, {time.time()-t0:.0f}s', flush=True)
