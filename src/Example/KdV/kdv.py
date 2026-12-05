"""Galerkin-truncated KdV in real Fourier variables.
u(x,t) = sum_{k=1}^{L} a_k cos(kx) + b_k sin(kx),  state X = (a_1, b_1, ..., a_L, b_L) in R^{2L}
u_t = -(beta/2) d/dx P_L(u^2) - D u_xxx      (energy E = sum a_k^2 + b_k^2 is conserved; P_L = projection on |k| <= L)
Optional additive noise: dX = C(X) dt + sigma dW (Euler-Maruyama, step h)."""
import numpy as np

class TruncatedKdV:
    def __init__(self, L, beta=1.0, D=0.002):
        self.L, self.beta, self.D = L, beta, D
        self.ng = max(64, 4 * L)                               # grid >= 3L+1: exact Galerkin projection of u^2
        self.x = 2 * np.pi * np.arange(self.ng) / self.ng
        k = np.arange(1, L + 1)
        self.cos = np.cos(np.outer(k, self.x)); self.sin = np.sin(np.outer(k, self.x)); self.k = k

    def to_grid(self, X):                                     # X (..., 2L) -> u (..., ng)
        a, b = X[..., 0::2], X[..., 1::2]
        return a @ self.cos + b @ self.sin

    def drift(self, X):
        u2 = self.to_grid(X) ** 2
        # Fourier coefficients of u^2 for k = 1..L:  c_k = (2/ng) sum u2 cos(kx),  s_k = (2/ng) sum u2 sin(kx)
        c = 2 / self.ng * u2 @ self.cos.T; s = 2 / self.ng * u2 @ self.sin.T
        a, b = X[..., 0::2], X[..., 1::2]; k = self.k
        # d/dx: cos kx -> -k sin kx ; sin kx -> k cos kx
        da = -(self.beta / 2) * (k * s) + self.D * k ** 3 * b
        db = -(self.beta / 2) * (-k * c) - self.D * k ** 3 * a
        out = np.empty_like(X); out[..., 0::2] = da; out[..., 1::2] = db
        return out

    def simulate(self, M, N, h, sigma=0.0, energy=1.0, seed=0):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((M, 2 * self.L)) * np.sqrt(energy / (2 * self.L))   # equipartition Gibbs sample
        D = np.empty((M, 2 * self.L, N + 1)); D[:, :, 0] = X
        for n in range(N):
            X = X + h * self.drift(X) + sigma * np.sqrt(h) * rng.standard_normal(X.shape)
            D[:, :, n + 1] = X
        return D

if __name__ == '__main__':
    m = TruncatedKdV(16)
    X = np.random.default_rng(1).standard_normal((5, 32)) * 0.18
    print('energy production u . C(u) =', np.abs(np.sum(X * m.drift(X), 1)).max(), '(should be ~0)')
    # quadratic + linear structure: check C(sX) for linear/quadratic parts
    C1, C2 = m.drift(X), m.drift(2 * X)
    lin = 2 * (C2 - 4 * C1) / (2 - 4) / 2
    print('max |drift| ~', np.abs(C1).max())
