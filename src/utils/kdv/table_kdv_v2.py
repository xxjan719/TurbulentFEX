"""KdV-32 block (b) of tab:triad_ldb, summary measures.
  terms      number of nonzero coefficients (true expression: 760)
  prec/rec   support precision |S_hat & S|/|S_hat| and recall |S_hat & S|/|S| over all 561 x 32 coefficients
  coef       relative error on the true support  ||theta_hat_S - theta_S|| / ||theta_S||
  drift      relative drift error on test states ||C_hat(u) - C(u)|| / ||C(u)||
  energy     spurious energy source |E[u . C_hat(u)]| on test states divided by the stochastic energy input
             tr(sigma sigma^T) = 32 sigma^2 (the true drift gives 0)
  eps_E, eps_sym as in part (a)."""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np
from Example.KdV.common import *
from Example.KdV.basis import true_B, feats, P2
_, Dte = get_data()
U = np.transpose(np.asarray(Dte[:200, :, ::10], dtype=np.float64), (0, 2, 1)).reshape(-1, d); F = feats(U)
Bt = true_B(); S = Bt != 0; Ct = F @ Bt
def struct(C):
    M = C[1:1 + d].T; Q = C[1 + d:]; Sm = 0.5 * (M + M.T); off = Sm - np.diag(np.diag(Sm)); cub = {}
    for i in range(d):
        for c, (j, k) in enumerate(P2):
            if Q[c, i] != 0: key = tuple(sorted((i, j, k))); cub[key] = cub.get(key, 0.0) + Q[c, i]
    return max((abs(v) for v in cub.values()), default=0.0), np.abs(off).max()
def fmt(x): return f'{x:.3f}' if abs(x) < 100 else f'{x:.1f}'
rows = []
for name, f in [('Feedback', model_path('B_feedback_cal.npy')), ('FEX', model_path('B_stage1.npy')), ('WSINDy', model_path('B_wsindy_mean.npy'))]:
    C = np.load(f); Sh = C != 0; tp = (Sh & S).sum()
    prec, rec = tp / Sh.sum(), tp / S.sum()
    coef = np.linalg.norm((C - Bt)[S]) / np.linalg.norm(Bt[S])
    Ch = F @ C; drift = np.linalg.norm(Ch - Ct) / np.linalg.norm(Ct)
    energy = abs(np.mean((U * Ch).sum(1))) / (d * SIG ** 2)
    eE, es = struct(C)
    print(f'{name:9s} terms {int(Sh.sum()):6d}  prec {prec:.3f}  rec {rec:.3f}  coef {coef:.4f}  drift {drift:.4f}  '
          f'energy {energy:.4f}  epsE {eE:.3f}  epsSym {es:.4f}')
    rows.append(f'{name} & \\multicolumn{{2}}{{c}}{{{int(Sh.sum())}}} & \\multicolumn{{2}}{{c}}{{{prec:.3f}}} & '
                f'\\multicolumn{{2}}{{c}}{{{rec:.3f}}} & \\multicolumn{{2}}{{c}}{{{fmt(coef)}}} & '
                f'\\multicolumn{{2}}{{c}}{{{fmt(drift)}}} & \\multicolumn{{2}}{{c}}{{{fmt(energy)}}} & '
                f'{fmt(eE)} & {fmt(es)} \\\\')
print('true drift energy source check:', abs(np.mean((U * Ct).sum(1))) / (d * SIG ** 2))
open(table_path('table_kdv_rows_v2.tex'), 'w').write('\n'.join(rows) + '\n')
