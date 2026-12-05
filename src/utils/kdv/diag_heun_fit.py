"""Diagnostic: fit the full monomial basis with a Heun-consistent one-step loss
   u_{n+1} - u_n = (h/2)[C(u_n) + C(u_n + h C(u_n))] + noise,
by Picard iteration on the target: Y_k = du/h - (1/2)[C_k(u + h C_k(u)) - C_k(u)], then OLS on F(u).
Then roll out with Heun + true noise and compare energy with the truth."""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np, time, warnings; warnings.filterwarnings('ignore')
from Example.KdV.common import *; from Example.KdV.basis import *
Dtr, Dte = get_data(); Bt = true_B(); nz = Bt != 0; t0 = time.time()
XtX, XtY0, _, _ = normal_eq(Dtr)
B = np.linalg.solve(XtX, XtY0)                                         # Euler fit (k = 0)
def corr(B):
    S = np.zeros_like(XtY0); f = drift_fn(B)
    for s in range(0, NSTEP, 100):
        Ds = np.asarray(Dtr[:, :, s:s+100], dtype=np.float64); U = np.transpose(Ds, (0, 2, 1)).reshape(-1, d)
        C = f(U); S += feats(U).T @ (0.5 * (f(U + H * C) - C))
    return S
for k in range(6):
    dl = np.array([B[1 + i, i] for i in range(d)])
    print(f'iter {k}: coef RMSE true {np.sqrt(np.mean((B-Bt)[nz]**2)):.4f}, max |spurious| {np.abs(B[~nz]).max():.3f}, '
          f'L_ii range [{dl.min():.3f}, {dl.max():.3f}]  ({time.time()-t0:.0f}s)', flush=True)
    B = np.linalg.solve(XtX, XtY0 - corr(B))
np.save(model_path('B_diag_heunfit.npy'), B)
heun = lambda f, X, h: X + 0.5 * h * (f(X) + f(X + h * f(X)))
X = np.array(Dte[:, :, 0], dtype=float); rng = np.random.default_rng(5); f = drift_fn(B); E = [ (X**2).sum(1).mean() ]
for n in range(NSTEP):
    X = heun(f, X, H) + SIG * np.sqrt(H) * rng.standard_normal(X.shape); E.append((X**2).sum(1).mean())
Et = (np.asarray(Dte, dtype=float) ** 2).sum(1).mean(0)
print('energy t=0,2,5,10  model:', [round(E[i], 3) for i in (0, 200, 500, 1000)], ' truth:', [round(Et[i], 3) for i in (0, 200, 500, 1000)])
