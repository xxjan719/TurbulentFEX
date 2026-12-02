"""
Feedback step of the two-stage feedback framework (Section 3.3).

    Stage I (FEX) -> Stage II (generator) -> FEEDBACK -> Stage II retrained on the refined residual

The feedback takes the expressions identified by FEX (final_expressions.txt), the noise covariance learned in
Stage II, and the training data, and returns refined expressions:

  1. expand each expression into a sum of terms  C_i(u,t) = sum_k beta_ik phi_ik(u,t);
     every factor sin/cos(a t + b) is replaced by the pair sin(w t), cos(w t), so the phase is linear;
     optionally the frequency w is fine-tuned with the structure fixed;
  2. estimate the noise covariance Sigma_hat from Stage II samples  (eq. sigmahat: cov(samples) / h);
  3. refit all coefficients JOINTLY with weight Sigma_hat^{-1} subject to the structural constraints
     A beta = b  (energy conservation  u . B(u,u) = 0  and skew-symmetry of L), closed form via KKT;
  4. remove statistically insignificant terms with the t-test  t_k = |beta_k| / sqrt(H_kk / (h n)),
     backward elimination, Bonferroni-corrected level alpha;
  5. return the refined expressions and the refined residuals R_n = u_{n+1} - u_n - h C(u_n, t_n)
     on which Stage II is retrained.

All sums are accumulated over time chunks (sufficient statistics), so 10^7 samples fit in memory.
Only numpy, scipy and sympy are required.
"""
import numpy as np
import sympy as sp
from scipy.stats import norm
from scipy.linalg import null_space

X1, X2, X3, T = sp.symbols('x1 x2 x3 t')
XS = (X1, X2, X3)


# ----------------------------------------------------------------------------------------------
# 1. expressions
# ----------------------------------------------------------------------------------------------
def read_expressions(path):
    """Read 'dimension_i: expr' lines (format written by 1stage_deterministic.py)."""
    exprs = {}
    with open(path) as f:
        for line in f:
            if line.startswith('dimension_'):
                key, rhs = line.strip().split(':', 1)
                index = int(key.split('_')[1])
                if index in exprs:
                    raise ValueError(f'Duplicate dimension_{index} in {path}')
                exprs[index] = sp.sympify(rhs, locals={'t': T})
    if set(exprs) != {1, 2, 3}:
        raise ValueError(f'Expected dimension_1, dimension_2, dimension_3 in {path}')
    if any(e.free_symbols - {X1, X2, X3, T} for e in exprs.values()):
        raise ValueError(f'Expressions in {path} contain unsupported variables')
    return [exprs[i] for i in (1, 2, 3)]


def write_expressions(exprs, path, header='Final Expressions After Feedback:', digits=6):
    with open(path, 'w') as f:
        f.write(header + '\n' + '=' * 50 + '\n')
        for i, e in enumerate(exprs, 1):
            f.write(f'dimension_{i}: {sp.sstr(sp.N(e, digits))}\n')


def _time_trig(expr):
    return [f for f in expr.atoms(sp.sin, sp.cos) if f.has(T)]


def expand_terms(expr):
    """Split an expression into (basis function, initial coefficient, frequency or None).
    Each factor sin/cos(a t + b) becomes the two basis functions rest*sin(w t), rest*cos(w t) with w = a."""
    out = {}
    for term in sp.Add.make_args(sp.expand(expr)):
        c, rest = term.as_coeff_Mul()
        trig = _time_trig(rest)
        if not trig:
            out.setdefault(sp.sstr(rest), [rest, 0.0, None])[1] += float(c)
            continue
        if len(trig) != 1:
            raise ValueError('Feedback supports one time-trigonometric factor per term')
        f = trig[0]
        arg = sp.expand(f.args[0])
        a = float(arg.coeff(T, 1)); b = float(arg.subs(T, 0))
        if sp.simplify(arg - arg.coeff(T, 1) * T - arg.subs(T, 0)) != 0:
            raise ValueError('Time-trigonometric arguments must be affine in t')
        other = sp.simplify(rest / f)
        w = sp.Symbol('w')
        # c*other*sin(a t + b) = c*cos(b)*other*sin(a t) + c*sin(b)*other*cos(a t)   (cos analogous)
        if f.func == sp.sin:
            cs, cc = float(c) * np.cos(b), float(c) * np.sin(b)
        else:
            cs, cc = -float(c) * np.sin(b), float(c) * np.cos(b)
        cs *= np.sign(a)  # sin(-w*t) = -sin(w*t)
        for g, ci in ((sp.sin(w * T), cs), (sp.cos(w * T), cc)):
            phi = other * g
            key = sp.sstr(phi)
            if key in out and not np.isclose(out[key][2], abs(a)):
                raise ValueError('Multiple time frequencies in one component are not supported')
            out.setdefault(key, [phi, 0.0, abs(a)])[1] += ci
    return [(phi, c, w) for phi, c, w in out.values()]


class Basis:
    """Basis functions of one component, with a common frequency w for all time-periodic factors."""
    def __init__(self, terms):
        self.phis = [p for p, _, _ in terms]
        self.init = np.array([c for _, c, _ in terms])
        ws = [w for _, _, w in terms if w is not None]
        if ws and not np.allclose(ws, ws[0]):
            raise ValueError('Multiple time frequencies in one component are not supported')
        self.w = float(np.median(ws)) if ws else None
        self._compile()

    def _compile(self):
        w = sp.Symbol('w')
        wval = self.w if self.w is not None else 0.0
        self.exprs = [p.subs(w, wval) for p in self.phis]
        self.funcs = [sp.lambdify((X1, X2, X3, T), e, 'numpy') for e in self.exprs]

    def set_w(self, w):
        self.w = float(w); self._compile()

    def drop(self, k):
        del self.phis[k]; self.init = np.delete(self.init, k); self._compile()

    def columns(self, x, t):
        n = x.shape[0]
        return np.column_stack([np.broadcast_to(np.asarray(f(x[:, 0], x[:, 1], x[:, 2], t), float), (n,))
                                for f in self.funcs]) if self.funcs else np.zeros((n, 0))

    def __len__(self):
        return len(self.phis)


# ----------------------------------------------------------------------------------------------
# data handling: dataset (M, d, N+1) -> chunks of (u_n, t_n, (u_{n+1}-u_n)/h)
# ----------------------------------------------------------------------------------------------
def _chunks(dataset, h, chunk=100, max_traj=None, t0=0.0):
    D = dataset if max_traj is None else dataset[:max_traj]
    valid = np.isfinite(D).all(axis=(1, 2))
    if not valid.all():
        D = D[valid]
    M, d, N1 = D.shape
    for s in range(0, N1 - 1, chunk):
        e = min(s + chunk, N1 - 1)
        U = D[:, :, s:e]                                  # (M, d, c)
        dU = (D[:, :, s + 1:e + 1] - U) / h
        x = np.transpose(U, (0, 2, 1)).reshape(-1, d)
        y = np.transpose(dU, (0, 2, 1)).reshape(-1, d)
        tt = np.broadcast_to(t0 + h * np.arange(s, e)[None, :], (M, e - s)).reshape(-1)
        yield x, tt, y


def sufficient_statistics(dataset, bases, h, **kw):
    """S[i][j] = C_i^T C_j,  s[i][j] = C_i^T y_j,  yy[i][j] = y_i^T y_j,  n = number of samples."""
    d = len(bases)
    S = [[0 for _ in range(d)] for _ in range(d)]
    s = [[0 for _ in range(d)] for _ in range(d)]
    yy = np.zeros((d, d)); n = 0
    for x, t, y in _chunks(dataset, h, **kw):
        C = [b.columns(x, t) for b in bases]
        for i in range(d):
            for j in range(d):
                S[i][j] = S[i][j] + C[i].T @ C[j]
                s[i][j] = s[i][j] + C[i].T @ y[:, j]
        yy += y.T @ y; n += len(t)
    if n == 0:
        raise ValueError('No valid trajectory increments for feedback')
    return dict(S=S, s=s, yy=yy, n=n)


# ----------------------------------------------------------------------------------------------
# 2. noise covariance from Stage II
# ----------------------------------------------------------------------------------------------
def noise_covariance(samples, h):
    """Sigma_hat = Cov(generated residual samples) / h.  samples: (K, d) residuals R = u_{n+1}-u_n-h C."""
    r = np.asarray(samples, float)
    return np.cov(r, rowvar=False) / h


def residuals(dataset, exprs, h, t0=0.0):
    """R_n = u_{n+1} - u_n - h C(u_n, t_n), shape (M, d, N) as in generate_euler_residue."""
    f = [sp.lambdify((X1, X2, X3, T), e, 'numpy') for e in exprs]
    valid = np.isfinite(dataset).all(axis=(1, 2))
    D = dataset if valid.all() else dataset[valid]
    M, d, N1 = D.shape
    R = np.empty((M, d, N1 - 1))
    for n in range(N1 - 1):
        u = D[:, :, n]; t = t0 + n * h
        C = np.column_stack([np.broadcast_to(np.asarray(fi(u[:, 0], u[:, 1], u[:, 2], t), float), (M,)) for fi in f])
        R[:, :, n] = D[:, :, n + 1] - u - h * C
    return R


def weight_from_covariance(Sigma, delta=0.0):
    """W = (Sigma + delta * tr(Sigma)/d * I)^{-1}; use delta > 0 only if Sigma is (nearly) singular."""
    d = Sigma.shape[0]
    Sd = Sigma + delta * np.trace(Sigma) / d * np.eye(d)
    if np.linalg.cond(Sd) > 1e10:
        raise ValueError('noise covariance is (nearly) singular: pass delta > 0')
    return np.linalg.inv(Sd)


# ----------------------------------------------------------------------------------------------
# 3. structural constraints  A beta = b
# ----------------------------------------------------------------------------------------------
def _poly_degree(e):
    if e.has(T) or any(isinstance(a, (sp.sin, sp.cos, sp.exp)) for a in e.atoms(sp.Function)):
        return None
    try:
        return sp.Poly(e, *XS).total_degree() if e.free_symbols else 0
    except sp.PolynomialError:
        return None


def constraints(bases, energy=True, skew=True, single='skip'):
    """Rows of A (b = 0) from the identified terms.
    energy: u . B(u,u) = 0  ->  for every cubic monomial m, sum of coefficients of the quadratic terms phi of
            component i with x_i * phi = m vanishes.
    skew:   L_ij + L_ji = 0 for i != j  (coefficient of x_j in component i and of x_i in component j).
    single: 'skip' ignores relations involving only one coefficient (they would force it to zero);
            'zero' keeps them.  The t-test handles such terms otherwise."""
    offs = np.cumsum([0] + [len(b) for b in bases])
    rows = []
    if energy:
        groups = {}
        for i, b in enumerate(bases):
            for k, e in enumerate(b.exprs):
                if _poly_degree(e) == 2 and sp.Poly(e, *XS).is_monomial:
                    m = sp.Poly(sp.expand(XS[i] * e), *XS).monoms()[0]
                    groups.setdefault(m, []).append((offs[i] + k, float(sp.Poly(e, *XS).coeffs()[0])))
        for m, idx in groups.items():
            if len(idx) >= 2 or single == 'zero':
                r = np.zeros(offs[-1])
                for col, scale in idx: r[col] = scale
                rows.append(r)
    if skew:
        d = len(bases)
        for i in range(d):
            for j in range(i + 1, d):
                ki = [k for k, e in enumerate(bases[i].exprs) if e == XS[j]]
                kj = [k for k, e in enumerate(bases[j].exprs) if e == XS[i]]
                if (ki and kj) or (single == 'zero' and (ki or kj)):
                    r = np.zeros(offs[-1])
                    for k in ki: r[offs[i] + k] = 1.0
                    for k in kj: r[offs[j] + k] = 1.0
                    rows.append(r)
    A = np.array(rows) if rows else np.zeros((0, offs[-1]))
    if len(A):                                             # drop dependent rows
        _, sv, Vt = np.linalg.svd(A, full_matrices=False)
        A = Vt[sv > 1e-10 * sv[0]] if sv.size else A
    return A, np.zeros(A.shape[0])


# ----------------------------------------------------------------------------------------------
# 4. joint weighted constrained least squares + t-test
# ----------------------------------------------------------------------------------------------
def _assemble(stats, W):
    S, s, yy, n = stats['S'], stats['s'], stats['yy'], stats['n']
    d = len(S)
    G = np.block([[W[i, j] * S[i][j] for j in range(d)] for i in range(d)]) / n
    g = np.concatenate([sum(W[i, j] * s[i][j] for j in range(d)) for i in range(d)]) / n
    return G, g, float(np.sum(W * yy)) / n


def refit(stats, W, A, b):
    """Closed form of the KKT system; returns beta, the matrix H of the covariance, and the weighted residual."""
    G, g, yWy = _assemble(stats, W)
    # Solve in the constraint null space, including rank-deficient feature sets.
    # This avoids inverting A G^+ A^T, which can itself be singular.
    if A.shape[0]:
        particular = np.linalg.lstsq(A, b, rcond=None)[0]
        Z = null_space(A)
        H = Z @ np.linalg.pinv(Z.T @ G @ Z) @ Z.T
        beta = particular + H @ (g - G @ particular)
    else:
        H = np.linalg.pinv(G)
        beta = H @ g
    loss = yWy - 2 * beta @ g + beta @ G @ beta
    return beta, H, loss


def _select(stats, keep):
    """restrict the sufficient statistics to the kept columns of each component."""
    S = [[stats['S'][i][j][np.ix_(keep[i], keep[j])] for j in range(len(keep))] for i in range(len(keep))]
    s = [[stats['s'][i][j][keep[i]] for j in range(len(keep))] for i in range(len(keep))]
    return dict(S=S, s=s, yy=stats['yy'], n=stats['n'])


def fine_tune_frequency(dataset, basis, comp, h, rel=0.2, steps=401, max_traj=200):
    """Re-estimate the common frequency of the time-periodic terms of one component, structure fixed
    (component-wise least squares on a subsample)."""
    if basis.w is None:
        return None
    w0 = basis.w; best = None
    x_all, t_all, y_all = [], [], []
    for x, t, y in _chunks(dataset, h, max_traj=max_traj):
        x_all.append(x); t_all.append(t); y_all.append(y[:, comp])
    x, t, y = np.concatenate(x_all), np.concatenate(t_all), np.concatenate(y_all)
    for w in np.linspace((1 - rel) * w0, (1 + rel) * w0, steps):
        basis.set_w(w); X = basis.columns(x, t)
        c, *_ = np.linalg.lstsq(X, y, rcond=None); sse = float(np.sum((y - X @ c) ** 2))
        if best is None or sse < best[0]: best = (sse, w)
    basis.set_w(best[1])
    return best[1]


def feedback_refit(dataset, exprs, h, Sigma_hat, delta=0.0, energy=True, skew=True, single='skip',
                   prune=True, alpha=0.01, tune_frequency=True, verbose=True, **chunk_kw):
    """Full feedback step. Returns (refined sympy expressions, report dict)."""
    bases = [Basis(expand_terms(e)) for e in exprs]
    d = len(bases)
    if tune_frequency:
        for i, bs in enumerate(bases):
            w = fine_tune_frequency(dataset, bs, i, h)
            if verbose and w is not None: print(f'[feedback] component {i+1}: frequency fine-tuned to w = {w:.4f}')
    W = weight_from_covariance(Sigma_hat, delta)
    stats_full = sufficient_statistics(dataset, bases, h, **chunk_kw)
    n = stats_full['n']
    keep = [list(range(len(bs))) for bs in bases]
    removed = []
    while True:
        cur = [_sub_basis(bases[i], keep[i]) for i in range(d)]
        A, b = constraints(cur, energy, skew, single)
        beta, H, loss = refit(_select(stats_full, keep), W, A, b)
        se = np.sqrt(np.maximum(np.diag(H), 0) / (h * n))
        tstat = np.abs(beta) / np.where(se > 0, se, np.inf)
        p = len(beta)
        if not prune or p <= 1:
            break
        thr = norm.ppf(1 - alpha / (2 * p))
        j = int(np.argmin(tstat))
        if tstat[j] >= thr:
            break
        offs = np.cumsum([0] + [len(k) for k in keep])
        i = int(np.searchsorted(offs, j, side='right') - 1); k = j - offs[i]
        removed.append((i + 1, sp.sstr(cur[i].exprs[k]), float(beta[j]), float(tstat[j])))
        keep[i].pop(k)
    offs = np.cumsum([0] + [len(k) for k in keep])
    cur = [_sub_basis(bases[i], keep[i]) for i in range(d)]
    new_exprs = [sum((sp.Float(beta[offs[i] + k]) * cur[i].exprs[k] for k in range(len(cur[i]))), sp.Integer(0))
                 for i in range(d)]
    report = dict(n=n, constraints=A.shape[0], removed=removed,
                  terms=[[(sp.sstr(cur[i].exprs[k]), float(beta[offs[i] + k]), float(tstat[offs[i] + k]))
                          for k in range(len(cur[i]))] for i in range(d)],
                  defect=float(np.abs(A @ beta - b).max()) if A.shape[0] else 0.0)
    if verbose:
        print(f'[feedback] n = {n} samples, {A.shape[0]} constraint(s), {len(removed)} term(s) removed')
        for r in removed: print(f'           removed from component {r[0]}: {r[1]}  (coef {r[2]:+.4g}, t = {r[3]:.2f})')
        for i, e in enumerate(new_exprs, 1): print(f'[feedback] dimension_{i}: {sp.sstr(sp.N(e, 5))}')
    return new_exprs, report


def _sub_basis(basis, idx):
    b = Basis.__new__(Basis)
    b.phis = [basis.phis[k] for k in idx]; b.init = basis.init[idx]; b.w = basis.w
    b.exprs = [basis.exprs[k] for k in idx]; b.funcs = [basis.funcs[k] for k in idx]
    return b
