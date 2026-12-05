"""Feedback: noise covariance from the Stage II generator, t-test pruning, joint noise-weighted refit with the
energy-conservation and skew-symmetry constraints derived from the identified terms."""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import json, sys, time, numpy as np
from scipy.stats import norm
from Example.KdV.common import *
from Example.KdV.basis import *
t0 = time.time(); ALPHA = 0.01
B1 = np.load(model_path('B_stage1.npy')); Dtr, _ = get_data()
GEN, OUT = sys.argv[1], sys.argv[2]
G0 = np.cov(np.load(_resolve(GEN)), rowvar=False); Dc = np.sqrt(np.diag(G0))
_U, _inc = flat(Dtr[:300]); _f = drift_fn(B1); _C = _f(_U); _sd = (_inc - 0.5 * H * (_C + _f(_U + H * _C))).std(0); del _U, _inc, _C
Sig = (G0 / np.outer(Dc, Dc)) * np.outer(_sd, _sd) / H      # calibrated: generator correlations, data residual std                  # Sigma_hat = Cov(generated residuals) / h
W = np.linalg.inv(Sig)
print(f'Sigma_hat: diagonal mean {np.diag(Sig).mean():.4f} (true {SIG**2:.4f}), range {np.diag(Sig).min():.4f}-{np.diag(Sig).max():.4f}, '
      f'max |off-diagonal| {np.abs(Sig - np.diag(np.diag(Sig))).max():.4f}')
XtX, XtY, yy, n = normal_eq(Dtr)
def fit(XtY):
    S = [list(np.where(B1[:, i] != 0)[0]) for i in range(d)]
    # 1) t-test pruning per component with the noise level W_ii (the off-diagonal weights only enter the joint refit)
    for i in range(d):
        while True:
            A = XtX[np.ix_(S[i], S[i])]; Ai = np.linalg.inv(A); b = Ai @ XtY[S[i], i]
            se = np.sqrt(np.diag(Ai) * Sig[i, i] / H); t = np.abs(b) / se          # Cov(beta) = Sigma_ii/h (X^T X)^{-1}
            thr = norm.ppf(1 - ALPHA / (2 * len(S[i]))); bad = np.where(t < thr)[0]
            if not len(bad): break
            drop = set(bad[np.argsort(t[bad])[:max(1, len(bad) // 4)]]); S[i] = [s for q, s in enumerate(S[i]) if q not in drop]
    print(f'pruning: {sum(len(s) for s in S)} terms kept of {int((B1 != 0).sum())}  ({time.time()-t0:.0f}s)')
    # 2) constraints from the identified terms
    offs = np.cumsum([0] + [len(s) for s in S]); nv = offs[-1]; rows = []; groups = {}
    for i in range(d):
        for q, col in enumerate(S[i]):
            if col >= 1 + d:
                j, k = P2[col - 1 - d]; groups.setdefault(tuple(sorted((i, j, k))), []).append(offs[i] + q)
    for idx in groups.values():
        if len(idx) >= 2: r = np.zeros(nv); r[idx] = 1; rows.append(r)
    for i in range(d):
        for j in range(i + 1, d):
            qi = [q for q, c in enumerate(S[i]) if c == 1 + j]; qj = [q for q, c in enumerate(S[j]) if c == 1 + i]
            if qi and qj: r = np.zeros(nv); r[offs[i] + qi[0]] = 1; r[offs[j] + qj[0]] = 1; rows.append(r)
    A = np.array(rows)
    # 3) joint weighted refit (full W), KKT
    G = np.block([[W[i, j] * XtX[np.ix_(S[i], S[j])] for j in range(d)] for i in range(d)]) / n
    g = np.concatenate([sum(W[i, j] * XtY[S[i], j] for j in range(d)) for i in range(d)]) / n
    Gi = np.linalg.inv(G); beta = Gi @ g
    K = Gi @ A.T @ np.linalg.inv(A @ Gi @ A.T); beta = beta - K @ (A @ beta)
    Bfb = np.zeros((NB, d))
    for i in range(d): Bfb[S[i], i] = beta[offs[i]:offs[i+1]]
    return Bfb, A, beta
def heun_corr(B):
    """F(u)^T (1/2)[C(u + h C(u)) - C(u)]: the part of the Heun increment that is not h C(u)."""
    out = np.zeros_like(XtY0); f = drift_fn(B)
    for s in range(0, NSTEP, 100):
        Ds = np.asarray(Dtr[:, :, s:s+100], dtype=np.float64); U = np.transpose(Ds, (0, 2, 1)).reshape(-1, d)
        C = f(U); out += feats(U).T @ (0.5 * (f(U + H * C) - C))
    return out
XtY0 = XtY; Bfb = B1
for it in range(3):                                   # Picard iteration: Heun-consistent targets, then prune + refit
    Bold = Bfb; Bfb, A, beta = fit(XtY0 - heun_corr(Bfb))
    print(f'  iteration {it+1}: change {np.abs(Bfb - Bold).max():.2e}', flush=True)
np.save(model_path(f'B_feedback_{OUT}.npy'), Bfb)
open(expr_path(f'expression_feedback_{OUT}.txt'), 'w').write(expression_text(np.round(Bfb, 4), 'Expression after the feedback (coefficients rounded to 4 decimals for display)'))
Bt = true_B(); nz = Bt != 0; sel = Bfb != 0
print(f'{A.shape[0]} constraints, defect {np.abs(A @ beta).max():.1e}; feedback expression: {sel.sum()} terms '
      f'({(sel & nz).sum()}/{nz.sum()} true, {(sel & ~nz).sum()} spurious), coef RMSE {np.sqrt(np.mean((Bfb-Bt)[nz]**2)):.2e}  ({time.time()-t0:.0f}s)')
json.dump({'Sigma_diag': np.diag(Sig).tolist(), 'constraints': int(A.shape[0]), 'terms': int(sel.sum())}, open(table_path(f'feedback_info_{OUT}.json'), 'w'))
