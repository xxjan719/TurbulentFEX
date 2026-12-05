"""Predict mixed central moments of any order for KdV-32, from t = 0 to T, for the truth and the learned models.

    python predict_moments.py --T 20 --models tfdm sran vae --order 5
    python predict_moments.py --T 20 --models tfdm --tuples "0,0,0,0,0;0,0,1,1,2" --groups "0,2,4"

Truth: data simulator (RK4 drift step + sigma sqrt(h) xi, seed 2), same 1000 initial states as data_test.npy
(its first 1000 steps reproduce data_test.npy exactly). Models: feedback expression of each pipeline + its Stage II
generator retrained on the feedback residuals, Heun rollout (repository rollout), seed 5. By default the generator
samples are calibrated at every step to the std/mean of the model's own one-step residuals on the 300 training
trajectories (the per-component moment matching used in the paper's moment figures); --no_calibration turns it off.

Moments: for a group of states (u_1,u_2,u_3) = (x_{g1}, x_{g2}, x_{g3}) and an index tuple (i_1,...,i_n),
<M^(n)>_{i_1...i_n}(t) = E[ prod_k (u_{i_k}(t) - E u_{i_k}(t)) ] over the 1000-member ensemble.
Default groups: low modes (a1,a2,a3) = state indices (0,2,4) and high modes (a5,a11,a16) = (8,20,30).
Default tuples for order 5 are the repository's MOMENT_5_INDICES. --normalize divides each moment by the product of
the standard deviations (dimensionless). Output: moments_order{n}.npz and, with --plot, a paper-style figure.
Note: the KdV ensemble is close to symmetric, so odd-order moments are small and dominated by sampling noise;
compare them with the Monte Carlo floor (second truth ensemble, --floor)."""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import argparse, json, numpy as np, warnings; warnings.filterwarnings('ignore')
from Example.KdV.common import *
from Example.KdV.basis import drift_fn
import rollout20 as R
DEFAULT = {4: ((0, 1, 2, 0), (0, 1, 1, 1), (0, 2, 2, 2), (1, 1, 2, 2)),
           5: ((0, 1, 2, 0, 1), (0, 1, 1, 1, 2), (0, 2, 2, 2, 0), (1, 1, 2, 2, 1)),
           6: ((0, 0, 0, 0, 0, 0), (1, 1, 1, 1, 1, 1), (2, 2, 2, 2, 2, 2), (0, 0, 1, 1, 2, 2))}
MODELS = {'tfdm': (model_path('B_feedback_cal.npy'), 'feedback_cal'), 'sran': (model_path('B_feedback_sran.npy'), 'feedback'),
          'vae': (model_path('B_feedback_vae.npy'), 'feedback'),
          'tfdm_pre': (model_path('B_stage1.npy'), 'stage1'), 'sran_pre': (model_path('B_stage1.npy'), 'stage1'), 'vae_pre': (model_path('B_stage1.npy'), 'stage1')}
ap = argparse.ArgumentParser()
ap.add_argument('--T', type=float, default=20.0); ap.add_argument('--order', type=int, default=5)
ap.add_argument('--models', nargs='+', default=['tfdm', 'sran', 'vae'], choices=list(MODELS))
ap.add_argument('--tuples', type=str, default=None, help='e.g. "0,1,2,0,1;0,1,1,1,2" (indices into each group)')
ap.add_argument('--groups', type=str, default='0,2,4;8,20,30', help='state indices of each group, ";"-separated')
ap.add_argument('--normalize', action='store_true'); ap.add_argument('--no_calibration', action='store_true')
ap.add_argument('--floor', action='store_true', help='also run a second truth ensemble (Monte Carlo floor)')
ap.add_argument('--plot', action='store_true'); ap.add_argument('--out', type=str, default=None)
a = ap.parse_args()
NS = int(round(a.T / H)); groups = [tuple(int(x) for x in g.split(',')) for g in a.groups.split(';')]
tuples = [tuple(int(x) for x in t.split(',')) for t in a.tuples.split(';')] if a.tuples else list(DEFAULT[a.order])
order = len(tuples[0])
def moments(X):                                    # X: (M, d) -> (n_groups, n_tuples)
    C = X - X.mean(0); s = C.std(0); out = np.empty((len(groups), len(tuples)))
    for gi, g in enumerate(groups):
        for ti, tup in enumerate(tuples):
            idx = [g[i] for i in tup]; out[gi, ti] = np.prod(C[:, idx], axis=1).mean()
            if a.normalize: out[gi, ti] /= np.prod(s[idx])
    return out
_, Dte = get_data(); X0 = np.array(Dte[:, :, 0], dtype=float)
def run_truth(seed):
    rng = np.random.default_rng(seed); X = X0.copy(); M = [moments(X)]
    for n in range(NS):
        X = rk4(MODEL.drift, X, H) + SIG * np.sqrt(H) * rng.standard_normal(X.shape); M.append(moments(X))
    return np.array(M)
def run_model(Bf, kind, tag, seed=5):
    B = np.load(Bf); f = drift_fn(B); gen = R.generator(kind, tag); Dtr, _ = get_data()
    s1 = np.zeros(d); s2 = np.zeros(d); n = 0
    for k in range(0, 300, 25):
        U, inc = flat(Dtr[k:k+25]); C = f(U); r = inc - 0.5 * H * (C + f(U + H * C)); s1 += r.sum(0); s2 += (r ** 2).sum(0); n += len(r)
    mu = s1 / n; sd = np.sqrt(s2 / n - mu ** 2)
    rng = np.random.default_rng(seed); X = X0.copy(); M = [moments(X)]; bad = np.zeros(len(X), bool)
    for _ in range(NS):
        g = gen(len(X), rng)
        if not a.no_calibration:
            s = g.std(0); g = (g - g.mean(0)) * np.where(s > 1e-12, sd / s, 1.0) + mu
        k1 = H * f(X); k2 = H * f(X + k1); X = X + 0.5 * (k1 + k2) + g
        bad |= ~np.isfinite(X).all(1); X[bad] = np.nan
        M.append(moments(X[~bad]))
    return np.array(M), int(bad.sum())
res = {'t': np.arange(NS + 1) * H, 'truth': run_truth(2)}; print('truth done', flush=True)
if a.floor: res['floor'] = run_truth(9); print('floor done', flush=True)
info = {}
for m in a.models:
    Bf, tag = MODELS[m]; kind = m.replace('_pre', '')
    res[m], nb = run_model(Bf, kind, tag); info[m] = {'expression': Bf, 'generator': f'{kind}/{tag}', 'diverged': nb}
    print(f'{m} done (diverged trajectories: {nb})', flush=True)
stem = f'moments_order{order}{"_norm" if a.normalize else ""}'
out = a.out or table_path(stem + '.npz')
np.savez(out, **res, groups=np.array(groups), tuples=np.array(tuples))
json.dump({'T': a.T, 'order': order, 'groups': groups, 'tuples': tuples, 'normalize': a.normalize,
           'calibration': not a.no_calibration, 'models': info}, open(out.replace('.npz', '.json'), 'w'), indent=1)
for m in [k for k in res if k not in ('t', 'truth')]:
    e = np.nanmean(np.abs(res[m] - res['truth']), axis=0)
    print(f'{m:9s} mean |error| per group x tuple:\n{np.array2string(e, precision=5)}')
if a.plot:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    STY = {'truth': ('Ground Truth', 'black', 2.0), 'floor': ('MC floor', '#8a8a8a', 1.2), 'tfdm': ('FEX-TFDM', '#ff7f0e', 1.6),
           'sran': ('FEX-SRAN', '#e377c2', 1.6), 'vae': ('FEX-VAE', '#2ca02c', 1.6), 'tfdm_pre': ('FEX-TFDM (no feedback)', '#1f77b4', 1.4),
           'sran_pre': ('FEX-SRAN (no feedback)', '#9467bd', 1.4), 'vae_pre': ('FEX-VAE (no feedback)', '#8c564b', 1.4)}
    keys = [k for k in res if k != 't']; fs = 28; t = res['t']
    fig, ax = plt.subplots(len(groups), len(tuples), figsize=(5.5 * len(tuples), 4.25 * len(groups)), sharex=True, squeeze=False)
    names = {0: 'a_1', 2: 'a_2', 4: 'a_3', 8: 'a_5', 20: 'a_{11}', 26: 'a_{14}', 28: 'a_{15}', 30: 'a_{16}'}
    for gi, g in enumerate(groups):
        for ti, tup in enumerate(tuples):
            x = ax[gi, ti]
            for k in keys: x.plot(t, res[k][:, gi, ti], color=STY[k][1], lw=STY[k][2], ls='--' if k == 'floor' else '-')
            x.axvline(10, color='gray', ls='--', lw=1.0)
            if gi == 0: x.set_title(rf'$\langle M^{{({order})}}\rangle_{{{"".join(str(i + 1) for i in tup)}}}$', fontsize=fs)
            if ti == 0: x.set_ylabel('$(' + ','.join(names.get(i, f'x_{{{i}}}') for i in g) + ')$', fontsize=fs - 4, labelpad=14)
            if gi == len(groups) - 1: x.set_xlabel('Time', fontsize=fs)
            x.tick_params(labelsize=fs - 6); x.grid(True, alpha=0.25, lw=0.6); x.yaxis.get_offset_text().set_fontsize(fs - 8)
    fig.legend(handles=[Line2D([0], [0], color=STY[k][1], lw=2.5, ls='--' if k == 'floor' else '-', label=STY[k][0]) for k in keys],
               loc='upper center', ncol=len(keys), fontsize=fs, frameon=False, bbox_to_anchor=(0.5, 1.04))
    plt.tight_layout(rect=[0.03, 0.02, 1, 0.92]); plt.savefig(fig_path(stem + '.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(fig_path(stem + '.png'), dpi=110, bbox_inches='tight')
