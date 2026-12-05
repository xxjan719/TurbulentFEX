"""OLS + Gaussian fifth moments without importing PyTorch.

The discussion figure evaluates these curves from a process that already loaded
PyTorch. A second OpenMP runtime then faults inside a threaded GEMM, so this
module stays importable from a fresh interpreter that only loads NumPy.
"""
import argparse
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

# First two repository tuples of each order. Stacked as (4th, 4th, 5th, 5th).
MOMENTS = (
    (0, 1, 2, 0),
    (0, 1, 1, 1),
    (0, 1, 2, 0, 1),
    (0, 1, 1, 1, 2),
)


def diffusion_scale(regime):
    """Constant diffusion matrix. Every discussion regime has zero tmS."""
    if regime == "equipart":
        return np.diag(2.5 * np.sqrt(2.0 * np.array([0.2, 0.1, 0.1])))
    if regime == "random_cascade_deterministic":
        return np.diag([1.0, 0.1, 0.1])
    if regime in (
        "cascade",
        "dual_cascade",
        "periodic_cascade",
        "perturbed_cascade",
        "random_cascade",
    ):
        return np.diag([np.sqrt(10.0), 0.1, 0.1])
    raise ValueError(f"Unknown regime: {regime}")


def quadratic_dictionary(x):
    a, b, c = np.asarray(x).T
    return np.column_stack((np.ones(len(x)), a, b, c, a * a, a * b, a * c, b * b, b * c, c * c))


def selected_moments(x):
    mean = x.mean(axis=0)
    out = np.empty(len(MOMENTS), dtype=np.float64)
    for i, idx in enumerate(MOMENTS):
        centered = np.ones(x.shape[0], dtype=np.float64)
        for d in idx:
            centered *= x[:, d] - mean[d]
        out[i] = centered.mean()
    return out


def square_root_covariances(covariance):
    values, vectors = np.linalg.eigh(covariance)
    if np.min(values) < -1e-10:
        raise ValueError("Fitted Gaussian covariance is not positive semidefinite")
    scale = np.sqrt(np.maximum(values, 0.0))
    return (vectors * scale[:, None, :]) @ vectors.transpose(0, 2, 1)


def rollout(fitted, ss, trajectories, end_time, seed, noise_level):
    dt = 0.01
    steps = min(int(round(end_time / dt)), len(fitted["means"]))
    rng = np.random.RandomState(seed)
    initial = rng.normal(
        loc=np.array([-1.0, 0.5, -0.5]),
        scale=np.sqrt(np.array([0.52, 0.2, 0.12])),
        size=(trajectories, 3),
    )
    roots = {"": square_root_covariances(fitted["covariances"])}
    states = {"": initial.copy()}
    series = {prefix: np.empty((len(MOMENTS), steps + 1), dtype=np.float32) for prefix in states}
    for prefix, state in states.items():
        series[prefix][:, 0] = selected_moments(state)
    ss32 = np.asarray(ss, dtype=np.float32)
    for n in range(steps):
        z = rng.randn(trajectories, 3).astype(np.float64)
        simple = np.sqrt(dt) * noise_level * (z.astype(np.float32) @ ss32)
        simple_std = simple.std(axis=0)
        simple_mean = simple.mean(axis=0)
        for prefix, state in states.items():
            noise = fitted[prefix + "means"][n] + z @ roots[prefix][n].T
            std = noise.std(axis=0)
            noise = (noise - noise.mean(axis=0)) * np.where(std > 1e-12, simple_std / std, 1.0) + simple_mean
            coef = fitted[prefix + "coefficients"]
            k1 = quadratic_dictionary(state) @ coef
            k2 = quadratic_dictionary(state + dt * k1) @ coef
            states[prefix] = state + dt * (k1 + k2) / 2.0 + noise
        for prefix, state in list(states.items()):
            series[prefix][:, n + 1] = selected_moments(state)
        if (n + 1) % 100 == 0:
            print(f"[OLS fifth] t={(n + 1) * dt:g}/{steps * dt:g}", flush=True)
    time = np.arange(steps + 1) * dt
    return time, series[""]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--regime", required=True)
    parser.add_argument("--trajectories", type=int, required=True)
    parser.add_argument("--end-time", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--noise-level", type=float, required=True)
    args = parser.parse_args()
    with np.load(args.fit, allow_pickle=False) as bundle:
        fitted = {key: bundle[key] for key in bundle.files}
    time, origin = rollout(
        fitted, diffusion_scale(args.regime), args.trajectories,
        args.end_time, args.seed, args.noise_level,
    )
    np.savez_compressed(args.out, time=time, origin=origin)
    print(f"[OLS fifth] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
