"""Monomial basis [1, u_j, u_j u_k (j<=k)] used to write expressions, plus the true KdV coefficients."""
import numpy as np
from .common import *
def pairs(d): return [(j, k) for j in range(d) for k in range(j, d)]
P2 = pairs(d); NB = 1 + d + len(P2); JJ = np.array([p[0] for p in P2]); KK = np.array([p[1] for p in P2])
def feats(X): return np.hstack([np.ones((len(X), 1)), X, X[:, JJ] * X[:, KK]])
VAR = [f'{c}{k}' for k in range(1, L + 1) for c in 'ab']
NAMES = ['1'] + VAR + [f'{VAR[j]}*{VAR[k]}' if j != k else f'{VAR[j]}^2' for j, k in P2]
def true_B():
    E = np.eye(d); B = np.zeros((NB, d)); B[1:1+d] = (MODEL.drift(1e-3 * E) - MODEL.drift(-1e-3 * E)) / 2e-3
    Q = lambda X: MODEL.drift(X) - X @ B[1:1+d]
    for c, (j, k) in enumerate(P2): B[1+d+c] = Q(E[j]) if j == k else Q(E[j] + E[k]) - Q(E[j]) - Q(E[k])
    B[np.abs(B) < 1e-9] = 0; return B
def drift_fn(B): return lambda X: feats(X) @ B
def normal_eq(D, chunk=100):
    """sufficient statistics in derivative units: XtX, XtY (Y = increment / h), yy, n"""
    XtX = XtY = 0; yy = 0; n = 0
    for s in range(0, D.shape[2] - 1, chunk):
        e = min(s + chunk, D.shape[2] - 1)
        Ds = np.asarray(D[:, :, s:e+1], dtype=np.float64)
        U = np.transpose(Ds[:, :, :-1], (0, 2, 1)).reshape(-1, d); Y = np.transpose((Ds[:, :, 1:] - Ds[:, :, :-1]) / H, (0, 2, 1)).reshape(-1, d)
        F = feats(U); XtX = XtX + F.T @ F; XtY = XtY + F.T @ Y; yy = yy + Y.T @ Y; n += len(U)
    return XtX, XtY, yy, n
def expression_text(B, title):
    lines = [title, '']
    for i in range(d):
        t = [(B[q, i], NAMES[q]) for q in range(NB) if B[q, i] != 0]
        lines.append(f'd{VAR[i]}/dt = ' + ' '.join(f'{"+" if c >= 0 else "-"} {abs(c):.4g}*{n}' for c, n in t).lstrip('+ ') + f'   [{len(t)} terms]')
    return '\n'.join(lines) + '\n'
