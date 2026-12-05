"""Discussion 2: relative approximation error and the propagated moment error."""
from __future__ import annotations

import numpy as np
import sympy as sp
import torch
from pathlib import Path

from Example.MC_triad.MC_triad import nonlinear_triad_drift, params_init
from utils.ODEParser import FN_Net
from utils.helper import Buu, ResidualVAE, build_tmM_eval

REGIMES = (
    ('Equipartition', 'equipart'),
    ('Forward cascade', 'cascade'),
    ('Dual cascade', 'dual_cascade'),
    ('Periodic cascade', 'periodic_cascade'),
    ('Random cascade', 'random_cascade_deterministic'),
    ('Perturbed cascade', 'perturbed_cascade'),
)
METHODS = ('TFDM', 'SRAN', 'VAE')
MOMENT_INDEX = ((0, 1, 2), (0, 1, 1), (0, 2, 2), (1, 1, 2))
DISCUSSION_TEXT = """Discussion 2 reports the relative approximation error on the training states. Each cell is the drift error, then the diffusion error, in scientific notation with three digits after the decimal. The drift error is the relative L2 mismatch of the vector field. The diffusion error is the relative Frobenius mismatch of the increment covariance. Feedback off is the original Stage II, and feedback on is the refit Stage II. The moment tables are the training MSE on 0–10 s, not the forecast error after 10 s.

On equipartition, forward cascade, and dual cascade, both OLS and FEX already approximate the drift to about 0.001–0.01. The original neural diffusion does not: its relative covariance error is 0.81–1.00. The feedback refit leaves the drift at the same accuracy and brings the diffusion error down to about 0.01–0.02. OLS already has a diffusion error near 1e-3, so its feedback step does not change the diffusion error. Periodic cascade and random cascade keep a larger drift error, about 0.03 for FEX and 0.23–0.32 for OLS, from the unresolved time-dependent forcing. Their neural diffusion error still drops from about 1 to about 0.01 after feedback."""


def _expressions(path: Path):
    found = {}
    for line in path.read_text().splitlines():
        if line.startswith('dimension_'):
            name, expr = line.split(':', 1)
            found[name.strip()] = expr.strip()
    if len(found) != 3:
        raise ValueError(f'{path} does not contain three drift components')
    symbols = sp.symbols('x1 x2 x3 t')
    funcs = []
    for dim in range(1, 4):
        funcs.append(sp.lambdify(symbols, sp.sympify(found[f'dimension_{dim}']), 'numpy'))
    return funcs


def _evaluate_drift(funcs, states, times):
    x1, x2, x3 = states[:, 0], states[:, 1], states[:, 2]
    columns = []
    for func in funcs:
        value = np.asarray(func(x1, x2, x3, times), dtype=np.float64)
        columns.append(np.broadcast_to(value, x1.shape).reshape(-1))
    return np.column_stack(columns)


def _true_drift(params, states, tm):
    linear = states @ np.asarray(params['L'], dtype=np.float64).T
    damping = states @ np.asarray(params['G'], dtype=np.float64)
    if params.get('perturb_epsilon'):
        coupling = nonlinear_triad_drift(params, states)
    else:
        coupling = Buu(np.asarray(params['B'], dtype=np.float64), states, states)
    return linear - damping + coupling + tm


def _case_noise(base, regime, noise_level):
    if regime == 'perturbed_cascade':
        return base / regime / 'epsilon_0.2' / 'seed_1234' / f'noise_{noise_level}'
    return base / regime / f'noise_{noise_level}'


def _feedback_noise(case, regime, method, noise_level):
    if regime == 'perturbed_cascade':
        return case.parent.parent / 'feedback_round_1' / 'seed_1234' / case.name
    return case / 'feedback' / method / f'noise_{noise_level}'


def _relative(residual, truth):
    scale = np.sqrt(np.mean(np.sum(truth * truth, axis=1)))
    if scale == 0:
        raise ValueError('Approximation error is undefined for a zero target')
    return float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))) / scale)


def _training_cloud(dataset, params, regime, n_paths=2000, stride=10, seed=1234):
    rng = np.random.default_rng(seed)
    n_time = dataset.shape[2] - 1
    paths = rng.choice(dataset.shape[0], size=min(n_paths, dataset.shape[0]), replace=False)
    times_idx = np.arange(0, n_time, stride)
    states = dataset[paths][:, :, times_idx].transpose(0, 2, 1).reshape(-1, 3)
    tm = build_tmM_eval(n_time, params, regime)[times_idx]
    tm = np.broadcast_to(tm, (len(paths), len(times_idx), 3)).reshape(-1, 3)
    clock = np.broadcast_to((times_idx * params['Dt']).astype(np.float64), (len(paths), len(times_idx))).reshape(-1)
    states = states.astype(np.float64)
    tm = tm.astype(np.float64)
    finite = np.isfinite(states).all(axis=1) & np.isfinite(tm).all(axis=1) & np.isfinite(clock)
    states, tm, clock = states[finite], tm[finite], clock[finite]
    radius = np.quantile(np.linalg.norm(states, axis=1), 0.995)
    keep = np.linalg.norm(states, axis=1) <= radius
    return states[keep], tm[keep], clock[keep]


def _sigma_error(estimated, truth):
    scale = np.linalg.norm(truth, ord='fro')
    if scale == 0:
        raise ValueError('Diffusion approximation error is undefined for zero diffusion')
    return float(np.linalg.norm(estimated - truth, ord='fro') / scale)


def _network_covariance(kind, weights, stats, n_samples, dt, device):
    torch.manual_seed(1234)
    weights = Path(weights)
    stats = torch.load(stats, map_location=device)
    with torch.no_grad():
        if kind == 'TFDM':
            net = FN_Net(3, 3, 50).to(device)
            net.load_state_dict(torch.load(weights, map_location=device))
            net.eval()
            white = torch.randn(n_samples, 3, device=device)
            coded = (white - stats['ZT_mean'].to(device)) / stats['ZT_std'].to(device)
            pred = net(coded) * stats['ODE_std'].to(device) + stats['ODE_mean'].to(device)
            scale = stats.get('diff_scale', 1.0)
        elif kind == 'SRAN':
            net = FN_Net(3, 3, 50).to(device)
            net.load_state_dict(torch.load(weights, map_location=device))
            net.eval()
            white = torch.randn(n_samples, 3, device=device)
            coded = (white - stats['U_mean'].to(device)) / stats['U_std'].to(device)
            pred = net(coded) * stats['RES_std'].to(device) + stats['RES_mean'].to(device)
            scale = stats.get('diff_scale', 1.0)
        else:
            latent = int(stats.get('latent_dim', 8))
            net = ResidualVAE(3, 3, latent_dim=latent, hid_dim=50).to(device)
            net.load_state_dict(torch.load(weights, map_location=device))
            net.eval()
            if int(stats.get('vae_format', 1)) >= 2:
                pred = net.decode(torch.randn(n_samples, latent, device=device))
            else:
                white = torch.randn(n_samples, 3, device=device)
                coded = (white - stats['ZT_mean'].to(device)) / stats['ZT_std'].to(device)
                pred, _, _ = net(coded)
            pred = pred * stats['RES_std'].to(device) + stats['RES_mean'].to(device)
            scale = stats.get('diff_scale', 1.0)
        if torch.is_tensor(scale):
            scale = scale.item()
        increment = (pred / float(scale)).cpu().numpy()
    centered = increment - increment.mean(axis=0)
    return (centered.T @ centered / len(increment)) / dt


def _mse(pred, truth):
    delta = np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    return float(np.mean(delta * delta))


def _moment_train_mse(pack, pred_key, train):
    """Training-interval MSE, t = 0–10 s. The forecast interval is not included."""
    return dict(
        mean=_mse(np.linalg.norm(pack[f'mean_pred_{pred_key}'][:, train], axis=0),
                  np.linalg.norm(pack['mean_gt'][:, train], axis=0)),
        covariance=_mse(np.stack([pack[f'cov_pred_{pred_key}'][i, i, train] for i in range(3)]),
                        np.stack([pack['cov_gt'][i, i, train] for i in range(3)])),
        third=_mse(np.stack([pack[f'moment3_pred_{pred_key}'][i, j, k, train] for i, j, k in MOMENT_INDEX]),
                   np.stack([pack['moment3_gt'][i, j, k, train] for i, j, k in MOMENT_INDEX])),
    )


def _gaussian_train_mse(group, truth_pack):
    n = len(group['Time_ind'])
    train = slice(0, n)
    return dict(
        mean=_mse(np.linalg.norm(group['mean'], axis=0),
                  np.linalg.norm(truth_pack['mean_gt'][:, train], axis=0)),
        covariance=_mse(np.stack([group['cov'][i, i] for i in range(3)]),
                        np.stack([truth_pack['cov_gt'][i, i, train] for i in range(3)])),
        third=_mse(np.stack([group['moment3'][i, j, k] for i, j, k in MOMENT_INDEX]),
                   np.stack([truth_pack['moment3_gt'][i, j, k, train] for i, j, k in MOMENT_INDEX])),
    )


def compute_ablation_table(base_path, noise_level=1.0, seed=1234, device='cpu'):
    """Return approximation errors and propagated moment errors for the eight systems."""
    base = Path(base_path)
    dt = 0.01
    device = torch.device(device)
    rows = []
    for label, regime in REGIMES:
        case = _case_noise(base, regime, noise_level)
        checkpoint_samples = 20000 if regime == 'perturbed_cascade' else 10000
        params = params_init(regime)
        truth_rate = (noise_level ** 2) * (params['SS'] @ params['SS'].T)
        with np.load(case / f'simulation_results_noise_{noise_level}.npz') as bundle:
            dataset = bundle['dataset']
        states, tm, clock = _training_cloud(dataset, params, regime, seed=seed)
        truth = _true_drift(params, states, tm)
        del dataset

        def drift_error(path):
            learned = _evaluate_drift(_expressions(path), states, clock)
            truth_here = truth
            valid = np.isfinite(learned).all(axis=1) & np.isfinite(truth_here).all(axis=1)
            return _relative(learned[valid] - truth_here[valid], truth_here[valid])

        origin_expr = case / 'deter1000' / 'final_expressions.txt'
        shared_drift = drift_error(origin_expr)
        ols_dir = case / 'feedback' / 'OLS'
        ols_drift = drift_error(ols_dir / 'linear_regression_expressions.txt')
        ols_feedback_drift = drift_error(ols_dir / 'linear_regression_feedback_expressions.txt')
        with np.load(ols_dir / 'regression_gaussians.npz') as bundle:
            ols_cov = bundle['covariances'] / dt
            ols_feedback_cov = bundle['feedback_covariances'] / dt
        ols_sigma = _sigma_error(ols_cov.mean(axis=0), truth_rate)
        ols_feedback_sigma = _sigma_error(ols_feedback_cov.mean(axis=0), truth_rate)

        cache = case / 'feedback' / 'figure_cache'
        tag = f'50000_t20_calibrated_seed{seed}.npz'
        with np.load(cache / f'origin_{tag}') as bundle:
            origin = {key: bundle[key] for key in bundle.files}
        with np.load(cache / f'feedback_{tag}') as bundle:
            feedback = {key: bundle[key] for key in bundle.files}
        with np.load(cache / f'gaussian_{tag}') as bundle:
            gaussian = {}
            for key in bundle.files:
                group, field = key.split('__', 1)
                gaussian.setdefault(group, {})[field] = bundle[key]
        end = int(round(10.0 / dt))
        train = slice(0, end + 1)

        def neural_row(method, feedback_flag):
            root = _feedback_noise(case, regime, method, noise_level) if feedback_flag else case
            kind = {'TFDM': ('Neural_Network.pth', 'data_inference.pt'),
                    'SRAN': ('Residual_Network.pth', 'data_inference_residual.pt'),
                    'VAE': ('ResidualVAE.pth', 'data_inference_vae.pt')}[method]
            weights = root / f'second_stage_{checkpoint_samples}_constant' / kind[0]
            stats = root / f'second_stage_{checkpoint_samples}_independent' / kind[1]
            expr = (root / 'deter1000' / 'final_expressions.txt') if feedback_flag else origin_expr
            pack = feedback if feedback_flag else origin
            return dict(regime=label, model=f'FEX-{method}', feedback='on' if feedback_flag else 'off',
                        drift=drift_error(expr),
                        diffusion=_sigma_error(_network_covariance(method, weights, stats, 20000, dt, device), truth_rate),
                        train_mse=_moment_train_mse(pack, method.lower(), train))

        gaussian_rows = (
            dict(regime=label, model='OLS + Gaussian', feedback='off', drift=ols_drift,
                 diffusion=ols_sigma, train_mse=_gaussian_train_mse(gaussian['ols_calibrated'], origin)),
            dict(regime=label, model='OLS + Gaussian', feedback='on', drift=ols_feedback_drift,
                 diffusion=ols_feedback_sigma, train_mse=_gaussian_train_mse(gaussian['feedback_calibrated'], origin)),
        )
        neural_rows = [neural_row(method, flag) for method in METHODS for flag in (False, True)]
        # The original Stage II uses one shared drift. Keep that value explicit for every off row.
        for row in neural_rows:
            if row['feedback'] == 'off':
                row['drift'] = shared_drift
        rows.extend([*gaussian_rows, *neural_rows])
    return rows


def _mean(values):
    values = [value for value in values if np.isfinite(value)]
    return float(np.mean(values)) if values else float('nan')


def format_ablation_tables(rows):
    """Plain-text table of relative drift and diffusion approximation error."""
    order = (('OLS + Gaussian', 'off'), ('OLS + Gaussian', 'on'),
             ('FEX-TFDM', 'off'), ('FEX-TFDM', 'on'),
             ('FEX-SRAN', 'off'), ('FEX-SRAN', 'on'),
             ('FEX-VAE', 'off'), ('FEX-VAE', 'on'))
    regimes = [label for label, _ in REGIMES]
    by_key = {(row['regime'], row['model'], row['feedback']): row for row in rows}

    def pair(drift, diffusion):
        return f'{drift:.3e}, {diffusion:.3e}'

    def line(cells):
        return ' | '.join(f'{cell:>24}' for cell in cells)

    sections = [DISCUSSION_TEXT, '']
    sections.append('Relative approximation error (drift, diffusion) on the training states.')
    sections.append(line(['Model', 'Feedback', *regimes, f'Mean of {len(regimes)}']))
    for model, feedback in order:
        drift, diffusion = [], []
        for regime in regimes:
            row = by_key[(regime, model, feedback)]
            drift.append(row['drift'])
            diffusion.append(row['diffusion'])
        sections.append(line([model, feedback,
                              *[pair(d, s) for d, s in zip(drift, diffusion)],
                              pair(_mean(drift), _mean(diffusion))]))
    for metric, title in (
            ('mean', 'Train MSE of ||<u>||_2 on 0–10 s.'),
            ('covariance', 'Train MSE of the covariance diagonals on 0–10 s.'),
            ('third', 'Train MSE of M123, M122, M133, M223 on 0–10 s.')):
        sections.append('')
        sections.append(title)
        sections.append(line(['Model', 'Feedback', *regimes, f'Mean of {len(regimes)}']))
        for model, feedback in order:
            values = [by_key[(regime, model, feedback)]['train_mse'][metric] for regime in regimes]
            sections.append(line([model, feedback, *[f'{value:.3e}' for value in values], f'{_mean(values):.3e}']))
    return '\n'.join(sections)


def write_ablation_table(base_path, noise_level=1.0, seed=1234, device='cpu'):
    rows = compute_ablation_table(base_path, noise_level, seed, device)
    text = format_ablation_tables(rows)
    path = Path(base_path) / 'discussion2_ablation_table.txt'
    path.write_text(text + '\n')
    print(text, flush=True)
    print(f'[SAVED] {path}', flush=True)
    return path
