"""KdV-32 fourth and fifth moments for Discussion 5.

One rollout per model records the first two order-4 tuples and the first two order-5 tuples
on the low modes (a1, a2, a3) and the high modes (a14, a15, a16). Stage II uses the Stage I
drift with each generator. Feedback uses that generator's refit drift. OLS is the Heun
Gaussian fit, without the feedback refit.
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np

from Example.KdV.common import H, SIG, d, flat, get_data, rk4, table_path, MODEL
from Example.KdV.basis import drift_fn
import rollout20 as R

GROUPS = ((0, 2, 4), (26, 28, 30))
TUPLES = (
    (0, 1, 2, 0),
    (0, 1, 1, 1),
    (0, 1, 2, 0, 1),
    (0, 1, 1, 1, 2),
)
MODELS = (
    ("tfdm_pre", "B_stage1.npy", "tfdm", "stage1"),
    ("sran_pre", "B_stage1.npy", "sran", "stage1"),
    ("vae_pre", "B_stage1.npy", "vae", "stage1"),
    ("tfdm", "B_feedback_cal.npy", "tfdm", "feedback_cal"),
    ("sran", "B_feedback_sran.npy", "sran", "feedback"),
    ("vae", "B_feedback_vae.npy", "vae", "feedback"),
)


def moments(X):
    use = X[np.isfinite(X).all(1)]
    centered = use - use.mean(0)
    out = np.empty((len(GROUPS), len(TUPLES)))
    for gi, group in enumerate(GROUPS):
        for ti, tup in enumerate(TUPLES):
            idx = [group[i] for i in tup]
            out[gi, ti] = np.prod(centered[:, idx], axis=1).mean() if len(use) else np.nan
    return out


def run_truth(x0, steps, seed):
    rng = np.random.default_rng(seed)
    x = x0.copy()
    series = [moments(x)]
    for _ in range(steps):
        x = rk4(MODEL.drift, x, H) + SIG * np.sqrt(H) * rng.standard_normal(x.shape)
        series.append(moments(x))
    return np.asarray(series)


def residual_moments(drift, train):
    total = np.zeros(d)
    squares = np.zeros(d)
    count = 0
    for start in range(0, 300, 25):
        state, increment = flat(train[start:start + 25])
        current = drift(state)
        residual = increment - 0.5 * H * (current + drift(state + H * current))
        total += residual.sum(0)
        squares += (residual ** 2).sum(0)
        count += len(residual)
    mean = total / count
    std = np.sqrt(squares / count - mean ** 2)
    return mean, std


def run_model(expression, kind, tag, x0, steps, train):
    drift = drift_fn(np.load(R.model_path(expression)))
    generator = R.generator(kind, tag)
    mean, std = residual_moments(drift, train)
    rng = np.random.default_rng(5)
    x = x0.copy()
    series = [moments(x)]
    bad = np.zeros(len(x), dtype=bool)
    for _ in range(steps):
        noise = generator(len(x), rng)
        scale = noise.std(0)
        noise = (noise - noise.mean(0)) * np.where(scale > 1e-12, std / scale, 1.0) + mean
        k1 = H * drift(x)
        k2 = H * drift(x + k1)
        x = x + 0.5 * (k1 + k2) + noise
        bad |= ~np.isfinite(x).all(1)
        x[bad] = np.nan
        series.append(moments(x))
    return np.asarray(series), int(bad.sum())


def run_ols(x0, steps, train):
    drift = drift_fn(np.load(R.model_path("B_diag_heunfit.npy")))
    total = np.zeros(d)
    gram = np.zeros((d, d))
    count = 0
    for start in range(0, 300, 25):
        state, increment = flat(train[start:start + 25])
        current = drift(state)
        residual = increment - 0.5 * H * (current + drift(state + H * current))
        total += residual.sum(0)
        gram += residual.T @ residual
        count += len(residual)
    mean = total / count
    covariance = gram / count - np.outer(mean, mean)
    covariance = 0.5 * (covariance + covariance.T)
    values, vectors = np.linalg.eigh(covariance)
    root = (vectors * np.sqrt(np.maximum(values, 0.0))) @ vectors.T
    std = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    rng = np.random.default_rng(5)
    x = x0.copy()
    series = [moments(x)]
    for _ in range(steps):
        noise = mean + rng.standard_normal(x.shape) @ root.T
        scale = noise.std(0)
        noise = (noise - noise.mean(0)) * np.where(scale > 1e-12, std / scale, 1.0) + mean
        k1 = H * drift(x)
        k2 = H * drift(x + k1)
        x = x + 0.5 * (k1 + k2) + noise
        series.append(moments(x))
    return np.asarray(series)


THIRD = ((0, 1, 2), (0, 1, 1), (0, 2, 2))


def low_stats(X):
    """Mean, covariance, and three third central moments of each mode group."""
    use = X[np.isfinite(X).all(1)]
    mean = np.empty((len(GROUPS), 3))
    cov = np.empty((len(GROUPS), 3, 3))
    third = np.empty((len(GROUPS), len(THIRD)))
    for gi, group in enumerate(GROUPS):
        values = use[:, list(group)]
        center = values - values.mean(0)
        mean[gi] = values.mean(0)
        cov[gi] = np.cov(values, rowvar=False)
        for ti, (i, j, k) in enumerate(THIRD):
            third[gi, ti] = np.mean(center[:, i] * center[:, j] * center[:, k])
    return mean, cov, third


def _accumulate(step_fn, steps):
    mean, cov, third = [], [], []
    state = step_fn(None)
    for item in (state,):
        m, c, q = item
        mean.append(m); cov.append(c); third.append(q)
    for _ in range(steps):
        m, c, q = step_fn(True)
        mean.append(m); cov.append(c); third.append(q)
    return np.asarray(mean), np.asarray(cov), np.asarray(third)


def run_truth_low(x0, steps, seed):
    rng = np.random.default_rng(seed)
    x = x0.copy()

    def step(advance):
        nonlocal x
        if advance:
            x = rk4(MODEL.drift, x, H) + SIG * np.sqrt(H) * rng.standard_normal(x.shape)
        return low_stats(x)

    return _accumulate(step, steps)


def run_model_low(expression, kind, tag, x0, steps, train):
    drift = drift_fn(np.load(R.model_path(expression)))
    generator = R.generator(kind, tag)
    mean, std = residual_moments(drift, train)
    rng = np.random.default_rng(5)
    x = x0.copy()
    bad = np.zeros(len(x), dtype=bool)

    def step(advance):
        nonlocal x
        if advance:
            noise = generator(len(x), rng)
            scale = noise.std(0)
            noise = (noise - noise.mean(0)) * np.where(scale > 1e-12, std / scale, 1.0) + mean
            k1 = H * drift(x)
            k2 = H * drift(x + k1)
            x = x + 0.5 * (k1 + k2) + noise
            bad[:] |= ~np.isfinite(x).all(1)
            x[bad] = np.nan
        return low_stats(x)

    series = _accumulate(step, steps)
    return series, int(bad.sum())


def run_ols_low(x0, steps, train):
    drift = drift_fn(np.load(R.model_path("B_diag_heunfit.npy")))
    total = np.zeros(d)
    gram = np.zeros((d, d))
    count = 0
    for start in range(0, 300, 25):
        state, increment = flat(train[start:start + 25])
        current = drift(state)
        residual = increment - 0.5 * H * (current + drift(state + H * current))
        total += residual.sum(0)
        gram += residual.T @ residual
        count += len(residual)
    mu = total / count
    covariance = 0.5 * ((gram / count - np.outer(mu, mu)) + (gram / count - np.outer(mu, mu)).T)
    values, vectors = np.linalg.eigh(covariance)
    root = (vectors * np.sqrt(np.maximum(values, 0.0))) @ vectors.T
    std = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    rng = np.random.default_rng(5)
    x = x0.copy()

    def step(advance):
        nonlocal x
        if advance:
            noise = mu + rng.standard_normal(x.shape) @ root.T
            scale = noise.std(0)
            noise = (noise - noise.mean(0)) * np.where(scale > 1e-12, std / scale, 1.0) + mu
            k1 = H * drift(x)
            k2 = H * drift(x + k1)
            x = x + 0.5 * (k1 + k2) + noise
        return low_stats(x)

    return _accumulate(step, steps)


def main_low():
    steps = int(round(20.0 / H))
    train, test = get_data()
    x0 = np.array(test[:, :, 0], dtype=float)
    out = {"t": np.arange(steps + 1) * H}
    out["truth_mean"], out["truth_cov"], out["truth_m3"] = run_truth_low(x0, steps, 2)
    print("truth done", flush=True)
    for name, expression, kind, tag in MODELS:
        (mean, cov, third), diverged = run_model_low(expression, kind, tag, x0, steps, train)
        out[f"{name}_mean"], out[f"{name}_cov"], out[f"{name}_m3"] = mean, cov, third
        print(f"{name} done (diverged {diverged})", flush=True)
    ols_steps = int(round(10.0 / H))
    out["ols_t"] = np.arange(ols_steps + 1) * H
    out["ols_mean"], out["ols_cov"], out["ols_m3"] = run_ols_low(x0, ols_steps, train)
    print("ols done", flush=True)
    path = table_path("moments_mean_cov.npz")
    np.savez(path, **out, groups=np.array(GROUPS))
    print(f"saved {path}", flush=True)


def main():
    steps = int(round(20.0 / H))
    train, test = get_data()
    x0 = np.array(test[:, :, 0], dtype=float)
    out = {"t": np.arange(steps + 1) * H, "truth": run_truth(x0, steps, 2)}
    print("truth done", flush=True)
    for name, expression, kind, tag in MODELS:
        out[name], diverged = run_model(expression, kind, tag, x0, steps, train)
        print(f"{name} done (diverged {diverged})", flush=True)
    out["ols"] = run_ols(x0, int(round(10.0 / H)), train)
    print("ols done", flush=True)
    path = table_path("moments_orders45.npz")
    np.savez(path, **out, groups=np.array(GROUPS))
    print(f"saved {path}", flush=True)


if __name__ == "__main__":
    if "--low" in sys.argv:
        main_low()
    else:
        main()
