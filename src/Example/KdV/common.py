"""KdV-32 shared paths/helpers (paper data setting).

1000 training trajectories, h = 0.01, T = 10 (N = 1001 time points),
simulated like MC_triad_direct: RK4 drift step + additive noise sigma * sqrt(h) * xi.

Artifacts live under Results/ (gitignored):
  Results/data/     regenerated train/test trajectories
  Results/models/   B_*.npy, *.pt, stage1 pool / tree checkpoints
  Results/expressions|figures|tables|logs/
"""
import sys, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parents[1]                       # .../TurbulentFEX/src
RESULTS = ROOT / 'Results'
DATA_DIR = RESULTS / 'data'
MODELS = RESULTS / 'models'
EXPR = RESULTS / 'expressions'
FIGS = RESULTS / 'figures'
TABLES = RESULTS / 'tables'
LOGS = RESULTS / 'logs'
for _p in (DATA_DIR, MODELS, EXPR, FIGS, TABLES, LOGS):
    _p.mkdir(parents=True, exist_ok=True)

# Prefer repo utils (controller / Sampler / wsindy / FN_Net helpers)
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from .kdv import TruncatedKdV

L, d, H, SIG, NSTEP = 16, 32, 1e-2, 0.05, 1000
NTRAIN, NTEST = 1000, 1000
MODEL = TruncatedKdV(L)


def model_path(name):
    return str(MODELS / name)


def _resolve(name):
    """Resolve a CLI artifact path: bare names go to Results/models."""
    if os.path.isabs(name) or os.sep in name or (os.altsep and os.altsep in name):
        return name
    return model_path(name)


def data_path(name):
    return str(DATA_DIR / name)


def expr_path(name):
    return str(EXPR / name)


def fig_path(name):
    return str(FIGS / name)


def table_path(name):
    return str(TABLES / name)


def log_path(name):
    return str(LOGS / name)


def rk4(f, X, h):
    k1 = f(X); k2 = f(X + 0.5 * h * k1); k3 = f(X + 0.5 * h * k2); k4 = f(X + h * k3)
    return X + h * (k1 / 6 + k2 / 3 + k3 / 3 + k4 / 6)


def simulate(M, seed, drift=None, noise=None):
    rng = np.random.default_rng(seed); drift = drift or MODEL.drift
    X = rng.standard_normal((M, d)) * np.sqrt(1.0 / d)                 # equipartition, energy 1
    D = np.empty((M, d, NSTEP + 1), dtype=np.float32); D[:, :, 0] = X
    for n in range(NSTEP):
        X = rk4(drift, X, H) + SIG * np.sqrt(H) * rng.standard_normal(X.shape)
        D[:, :, n + 1] = X
    return D


def get_data():
    tr, te = data_path('data_train.npy'), data_path('data_test.npy')
    if not os.path.exists(tr):
        np.save(tr, simulate(NTRAIN, 1)); np.save(te, simulate(NTEST, 2))
    return np.load(tr, mmap_mode='r'), np.load(te, mmap_mode='r')


def flat(D):
    D = np.asarray(D, dtype=np.float64)
    U = np.transpose(D[:, :, :-1], (0, 2, 1)).reshape(-1, D.shape[1])
    Y = np.transpose((D[:, :, 1:] - D[:, :, :-1]), (0, 2, 1)).reshape(-1, D.shape[1])
    return U, Y
