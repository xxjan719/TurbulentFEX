"""KdV-32 column for tab:approximation-error (relative errors on the training states).
Training states: all 1000 training trajectories, every 10th time step, outer 0.5% by radius dropped.
  drift error      ||C_hat(u) - C(u)|| / ||C(u)||  over the training states
  diffusion error  ||Sigma_hat - sigma sigma^T||_F / ||sigma sigma^T||_F, Sigma_hat = covariance per unit time of the
                   noise model: residual covariance for OLS + Gaussian; 20,000 generator samples (no rescaling; divided by the stored diff_scale only) for TFDM/SRAN/VAE
                   ('raw'), and the same with each component's std set to the data residual std ('calibrated',
                   the per-step moment matching used in the rollouts).
Off: Stage I (or OLS) drift + noise model trained on its residuals. On: feedback drift + noise model retrained on
the feedback residuals (each pipeline uses its own feedback)."""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np, json, warnings; warnings.filterwarnings('ignore')
from Example.KdV.common import *
from Example.KdV.basis import feats, drift_fn
import rollout20 as R
Dtr, _ = get_data(); St = SIG ** 2 * np.eye(d)
U = np.transpose(np.asarray(Dtr[:, :, ::10], dtype=np.float64), (0, 2, 1)).reshape(-1, d)
rad = np.linalg.norm(U, axis=1); U = U[rad <= np.quantile(rad, 0.995)]      # drop the outer 0.5% by radius (triad protocol)
Ct = MODEL.drift(U); print('drift-error states:', len(U))
def drift_err(B): return np.linalg.norm(drift_fn(B)(U) - Ct) / np.linalg.norm(Ct)
def resid_cov(B):
    S = np.zeros((d, d)); m = np.zeros(d); n = 0; f = drift_fn(B)
    for a in range(0, NTRAIN, 50):
        X, inc = flat(Dtr[a:a+50]); C = f(X); r = inc - 0.5 * H * (C + f(X + H * C))
        S += r.T @ r; m += r.sum(0); n += len(r)
    m /= n; return (S / n - np.outer(m, m)) / H
def rel(S): return np.linalg.norm(S - St) / np.linalg.norm(St)
rng = np.random.default_rng(0); out = {}
B_ols, B_ols_fb = np.load(model_path('B_diag_heunfit.npy')), np.load(model_path('B_feedback_ols.npy'))
out['OLS + Gaussian'] = {'Off': (drift_err(B_ols), rel(resid_cov(B_ols)), None),
                         'On': (drift_err(B_ols_fb), rel(resid_cov(B_ols_fb)), None)}
spec = {'FEX-TFDM': ('tfdm', (model_path('B_stage1.npy'), 'stage1'), (model_path('B_feedback_cal.npy'), 'feedback_cal')),
        'FEX-SRAN': ('sran', (model_path('B_stage1.npy'), 'stage1'), (model_path('B_feedback_sran.npy'), 'feedback')),
        'FEX-VAE':  ('vae',  (model_path('B_stage1.npy'), 'stage1'), (model_path('B_feedback_vae.npy'), 'feedback'))}
for name, (kind, off, on) in spec.items():
    out[name] = {}
    for lab, (Bf, tag) in (('Off', off), ('On', on)):
        B = np.load(Bf); g = R.generator(kind, tag)(20000, rng); G = np.cov(g, rowvar=False) / H
        Sres = resid_cov(B); sd = np.sqrt(np.diag(Sres)); D = np.sqrt(np.diag(G))
        Gcal = (G / np.outer(D, D)) * np.outer(sd, sd)
        out[name][lab] = (drift_err(B), rel(G), rel(Gcal))
for name, v in out.items():
    for lab, (de, di, dc) in v.items():
        print(f'{name:15s} {lab:3s} drift {de:.3e}  diffusion raw {di:.3e}' + (f'  calibrated {dc:.3e}' if dc is not None else ''))
json.dump(out, open(table_path('approx_error_kdv.json'), 'w'), indent=1)

