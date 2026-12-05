import config
import argparse
import numpy as np
import os
import re
import shutil
import subprocess
import sys
import torch
from pathlib import Path
import hashlib
from config import DIR_EXAMPLE, create_main_parser
from utils.plot import (
    plot_cross_term_vs_noise,
    plot_cross_term_vs_noise_before_after,
    plot_cross_term_vs_sample,
    plot_mean_covariance_grid_ind_dep,
    plot_log10_error_mean_covariance_grid_ind_dep,
    plot_third_order_moments_2x2,
    plot_third_order_moments_ind_dep_2x2,
    plot_state_projections_3x3,
    plot_state_projections_cases_3x9,
    plot_state_projections_cases_4x9_scatter_and_gt_density,
    plot_discussion_first_moments_5x6,
    plot_discussion_energy_modes_5x6,
    plot_triad_3d_time_grid_matplotlib_cloud_3x3_times,
    run_discussion_choice5_offdiagonal_cov_grid,
    run_discussion_cov_moments_grid,
    plot_discussion_cov_moments_grid,
    run_discussion_choice5_high_order_moments_grid,
    run_discussion5_fifth_moment_figure,
    run_discussion_low_order_figures,
)
from utils.helper import (
    get_coefficients,
    get_coefficients_from_finak_sample_file,
    discussion_choice5_rollout,
)

# Hardcode DIR_TRIAD for this test
DIR_TRIAD = "Example/MC_triad"

parser = create_main_parser()
args = parser.parse_args()


def discussion4_feedback(args, baseline_root, device):
    """One method-specific feedback correction, then the existing Stage-II trainer.

    Without ``DISCUSSION_FEEDBACK_ROOT``, each rerun is saved inside that case:
    ``<case>/noise_<level>/feedback/<method>/``.
    """
    root = (Path(args.DISCUSSION_FEEDBACK_ROOT).expanduser().resolve()
            if args.DISCUSSION_FEEDBACK_ROOT else None)
    source = Path(__file__).resolve().parent
    regimes = ('equipart', 'cascade', 'dual_cascade', 'periodic_cascade',
               'random_cascade_deterministic')
    regimes = args.DISCUSSION_REGIMES or regimes
    methods = {'SRAN': ('3', 'Residual_Network.pth', 'data_inference_residual.pt'),
               'VAE': ('2', 'ResidualVAE.pth', 'data_inference_vae.pt'),
               'TFDM': ('1', 'Neural_Network.pth', 'data_inference.pt')}
    methods = {key: value for key, value in methods.items() if key in args.DISCUSSION_FEEDBACK_METHODS}
    noise = f'noise_{args.NOISE_LEVEL}'
    count = args.DISCUSSION_CHECKPOINT_SAMPLES
    jobs = []
    # Check every input before starting any expensive work.
    for regime in regimes:
        baseline = Path(baseline_root)/regime
        data = baseline/noise/f'simulation_results_{noise}.npz'
        expression = baseline/noise/'deter1000/final_expressions.txt'
        if regime == 'periodic_cascade' and args.DISCUSSION_PERIODIC_EXPRESSION:
            expression = Path(args.DISCUSSION_PERIODIC_EXPRESSION).expanduser().resolve()
        for method, (choice, model_file, stats_file) in methods.items():
            model_dir = baseline/noise/f'second_stage_{count}_constant'
            for path in (expression, data, model_dir/model_file,
                         baseline/noise/f'second_stage_{count}_independent'/stats_file):
                if not path.is_file():
                    raise FileNotFoundError(f'{regime}/{method}: required baseline input missing: {path}')
            target = (root/regime/method) if root else (baseline/noise/'feedback'/method)
            if target == baseline or target == baseline/noise or baseline == target:
                raise ValueError('Feedback output must be separate from the original Stage-II checkpoints')
            jobs.append((regime, method, choice, baseline, data, expression,
                         model_dir, model_file, stats_file, target))

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def run(command):
        import shlex
        print('[RUN] ' + shlex.join(command), flush=True)
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as process:
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)
            except BaseException:
                process.terminate()
                process.wait()
                raise

    pending = []
    for regime, method, choice, baseline, data, expression, model_dir, model_file, stats_file, target in jobs:
        corrected = target/noise/'deter1000/final_expressions.txt'
        outputs = [target/noise/f'second_stage_{count}_constant'/model_file,
                   target/noise/f'second_stage_{count}_independent'/stats_file]
        checkpoint = target/'stage2_complete.pt'
        progress_file = target/noise/f'second_stage_{count}_independent'/'ode_progress.txt'
        if checkpoint.is_file() and corrected.is_file() and all(p.is_file() for p in outputs):
            pass  # Completed case: reuse below without rewriting the feedback directory.
        elif progress_file.is_file() and not all(p.is_file() for p in outputs):
            print(f'[INFO] {regime}/{method} is already training; not starting a second solver.', flush=True)
            pending.append(f'{regime}/{method}')
            continue
        elif args.DISCUSSION_FEEDBACK != 'plot':
            run([sys.executable, '-u', str(source/'feedback.py'), '--case', regime,
                 '--case-dir', str(baseline), '--noise-level', str(args.NOISE_LEVEL),
                 '--model', method, '--model-dir', str(model_dir),
                 '--dataset', str(data), '--expression-file', str(expression),
                 '--seed', str(args.SEED), '--diff-scale', str(args.DIFF_SCALE),
                 '--sample-count', '100000', '--h', '0.01',
                 '--out', str(target), '--prepare-stage2', '--resume'])
        if args.DISCUSSION_FEEDBACK == 'prepare':
            continue
        corrected = target/noise/'deter1000/final_expressions.txt'
        outputs = [target/noise/f'second_stage_{count}_constant'/model_file,
                   target/noise/f'second_stage_{count}_independent'/stats_file]
        checkpoint = target/'stage2_complete.pt'
        if not corrected.is_file():
            raise FileNotFoundError(f'Run feedback preparation first: {corrected}')
        stat = data.stat()
        signature = dict(case=regime, method=method, seed=args.SEED, noise=args.NOISE_LEVEL,
                         diff_scale=args.DIFF_SCALE, checkpoint_samples=count,
                         expression_sha256=digest(corrected),
                         dataset=dict(path=str(data.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns),
                         source={name: digest(source/name) for name in
                                 ('2stage_stochastic_time_independent.py', 'utils/helper.py', 'utils/ODEParser.py',
                                  'utils/FEX.py', 'utils/FEX_with_force.py')})
        saved = config.load_record_checkpoint(checkpoint)
        identity = ('case', 'method', 'seed', 'noise', 'diff_scale', 'checkpoint_samples', 'expression_sha256', 'dataset')
        saved_signature = (saved or {}).get('signature', {})
        outputs_match = (saved is not None and all(p.is_file() for p in outputs)
                         and saved.get('outputs') == {p.name: digest(p) for p in outputs}
                         and all(saved_signature.get(key) == signature[key] for key in identity))
        progress_file = target/noise/f'second_stage_{count}_independent'/'ode_progress.txt'
        if outputs_match:
            if saved.get('signature') != signature:
                saved['signature'] = signature
                config.save_record_checkpoint(checkpoint, saved)
                config.write_record(target/'stage2_complete.txt', saved)
            print(f'[INFO] Reusing verified completed training: {regime}/{method}', flush=True)
            continue
        if progress_file.is_file() and not all(p.is_file() for p in outputs):
            print(f'[INFO] {regime}/{method} is already training ({progress_file.parent.name}); not starting a second solver.', flush=True)
            pending.append(f'{regime}/{method}')
            continue
        if not corrected.is_file():
            raise FileNotFoundError(f'Run feedback preparation first: {corrected}')
        if args.DISCUSSION_FEEDBACK == 'plot':
            raise RuntimeError(f'{regime}/{method}: fresh training not complete or inputs changed; run train first')
        if saved is not None:
            raise RuntimeError(f'{regime}/{method}: completed run changed; remove {checkpoint} before retraining')
        run([sys.executable, '-u', str(source/'2stage_stochastic_time_independent.py'),
             '--params_name', regime, '--CASE_DIR', str(target), '--DEVICE', str(device),
             '--NOISE_LEVEL', str(args.NOISE_LEVEL), '--SEED', str(args.SEED),
             '--DIFF_SCALE', str(args.DIFF_SCALE), '--RESIDUAL_SAMPLES', str(count),
             '--STAGE2_CHOICE', choice])
        if not all(p.is_file() for p in outputs):
            raise RuntimeError(f'{regime}/{method}: trainer did not produce model and normalization files')
        record = dict(signature=signature, outputs={p.name: digest(p) for p in outputs})
        config.save_record_checkpoint(checkpoint, record)
        config.write_record(target/'stage2_complete.txt', record)
    return pending


def run_case_feed_figures(args, baseline_root, device, regime, case_label):
    """Save the one-row feedback comparison and the origin/feedback figure in the case folder."""
    import copy
    from utils.helper import fit_quadratic_gaussian_baseline, quadratic_gaussian_rollouts
    from utils.feedback_refit import write_expressions
    from utils.plot import plot_one_row_feed_step_comparison
    from Example.MC_triad.MC_triad import params_init  # Load before evaluation seeds are reset.
    del params_init
    noise = f'noise_{args.NOISE_LEVEL}'
    case = Path(baseline_root)/regime
    dataset = case/noise/f'simulation_results_{noise}.npz'
    out = case/noise
    ols_dir = out/'feedback'/'OLS'
    ols_dir.mkdir(parents=True, exist_ok=True)
    cache = out/'feedback'/'figure_cache'
    cache.mkdir(parents=True, exist_ok=True)
    methods = list(dict.fromkeys(args.DISCUSSION_FEEDBACK_METHODS))
    mode = args.DISCUSSION_NOISE_MODE
    fit_path = ols_dir/'regression_gaussians.npz'
    if fit_path.is_file():
        with np.load(fit_path, allow_pickle=False) as bundle:
            fitted = {key: bundle[key] for key in bundle.files}
    else:
        with np.load(dataset, allow_pickle=False) as bundle:
            data = bundle['dataset']
        fitted = fit_quadratic_gaussian_baseline(data)
        del data
        write_expressions(fitted['expressions'], ols_dir/'linear_regression_expressions.txt',
                          header='Full quadratic ordinary least squares (no physical constraints):', digits=16)
        write_expressions(fitted['feedback_expressions'], ols_dir/'linear_regression_feedback_expressions.txt', digits=16)
        config.write_record(ols_dir/'regression_fit_record.txt', fitted['report'])
        np.savez_compressed(fit_path, **{key: value for key, value in fitted.items() if isinstance(value, np.ndarray)})
    tag = f'{args.DISCUSSION_TRAJECTORIES}_t{args.DISCUSSION_END_TIME:g}_{mode}_seed{args.SEED}'

    def cached_rollout(label, feedback_flag):
        path = cache/f'{label}_{tag}.npz'
        if path.is_file():
            with np.load(path, allow_pickle=False) as bundle:
                print(f'[INFO] Reusing {regime} {label} rollout: {path}', flush=True)
                return {key: bundle[key] for key in bundle.files}
        selected = copy.deepcopy(args)
        selected.params_name = regime
        selected.DISCUSSION_FEEDBACK = 'plot' if feedback_flag else None
        selected.DISCUSSION_QUIET = not feedback_flag
        selected.DISCUSSION_FEEDBACK_ROOT = None
        selected.DISCUSSION_NOISE_MODE = mode
        selected.DISCUSSION_RESULTS_ROOT = str(Path(baseline_root))
        selected.LOG_SAVE_PATH = str(case)
        np.random.seed(args.SEED)
        torch.manual_seed(args.SEED)
        print(f'[INFO] {regime} {label} rollout, {mode}, {args.DISCUSSION_TRAJECTORIES} paths', flush=True)
        pack = discussion_choice5_rollout(selected, device, plot_composite=False)
        arrays = {key: value for key, value in pack.items() if isinstance(value, np.ndarray)}
        if not all(np.isfinite(value).all() for value in arrays.values()):
            raise FloatingPointError(f'{regime}/{label}: nonfinite moments')
        np.savez_compressed(path, **arrays)
        return pack

    feedback = cached_rollout('feedback', True)
    origin = cached_rollout('origin', False)
    gaussian_path = cache/f'gaussian_{tag}.npz'
    if gaussian_path.is_file():
        gaussian = {}
        with np.load(gaussian_path, allow_pickle=False) as bundle:
            for key in bundle.files:
                group, field = key.split('__', 1)
                gaussian.setdefault(group, {})[field] = bundle[key]
    else:
        selected = copy.deepcopy(args)
        selected.params_name = regime
        selected.DISCUSSION_NOISE_MODE = mode
        gaussian = quadratic_gaussian_rollouts(selected, fitted)
        np.savez_compressed(gaussian_path, **{f'{group}__{field}': value
                            for group, pack in gaussian.items() for field, value in pack.items()
                            if isinstance(value, np.ndarray)})
    one_row_origin = out/'one_row_origin_stage2.pdf'
    plot_one_row_feed_step_comparison(origin, gaussian, methods, mode, one_row_origin, case_label, stage='origin')
    one_row = out/'one_row_feed_step_comparison.pdf'
    plot_one_row_feed_step_comparison(feedback, gaussian, methods, mode, one_row, case_label, stage='feedback')
    for stale in (out/'origin_feedback_comparison.pdf', out/'origin_feedback_comparison.png'):
        if stale.is_file():
            stale.unlink()
    print(f'[SUCCESS] {case_label} figures saved in {out}', flush=True)


def run_equipart_reviewer_comparison(args, baseline_root, device):
    """Regression/Gaussian controls alongside original and feedback neural models."""
    import copy
    from utils.helper import fit_quadratic_gaussian_baseline, quadratic_gaussian_rollouts
    from utils.feedback_refit import write_expressions
    from utils.plot import plot_equipart_reviewer_comparison, plot_equipart_feedback_only
    # Load the truth module before resetting evaluation random seeds.
    from Example.MC_triad.MC_triad import params_init
    if args.params_name != 'equipart' or (args.DISCUSSION_REGIMES and args.DISCUSSION_REGIMES != ['equipart']):
        raise ValueError('The reviewer baseline currently supports equipartition only')
    if not np.isfinite(args.DISCUSSION_END_TIME) or args.DISCUSSION_END_TIME <= 0 or not np.isclose(args.DISCUSSION_END_TIME/.01, round(args.DISCUSSION_END_TIME/.01)):
        raise ValueError('Reviewer comparison must end at a positive time on the dt=0.01 grid')
    root = Path(args.DISCUSSION_FEEDBACK_ROOT)
    baseline = Path(baseline_root)/'equipart'
    noise = f'noise_{args.NOISE_LEVEL}'
    dataset = baseline/noise/f'simulation_results_{noise}.npz'
    out = root/'equipart'/(f'reviewer_{args.DISCUSSION_TRAJECTORIES}_t{args.DISCUSSION_END_TIME:g}_seed{args.SEED}_' +
                           '_'.join(dict.fromkeys(args.DISCUSSION_FEEDBACK_METHODS)))
    if args.DISCUSSION_FEEDBACK_ONLY:
        out = out.with_name(out.name + '_feedback_only')
    out.mkdir(parents=True, exist_ok=True)
    methods = list(dict.fromkeys(args.DISCUSSION_FEEDBACK_METHODS))
    model_names = {'SRAN': ('Residual_Network.pth', 'data_inference_residual.pt'),
                   'VAE': ('ResidualVAE.pth', 'data_inference_vae.pt'),
                   'TFDM': ('Neural_Network.pth', 'data_inference.pt')}
    files = [Path(__file__), Path(__file__).parent/'utils/helper.py',
             Path(__file__).parent/'utils/plot.py', Path(__file__).parent/'utils/feedback_refit.py',
             Path(__file__).parent/'Example/MC_triad/MC_triad.py']
    for method in methods:
        for case in (baseline, root/'equipart'/method):
            files += [case/noise/'deter1000/final_expressions.txt',
                      case/noise/'second_stage_10000_constant'/model_names[method][0],
                      case/noise/'second_stage_10000_independent'/model_names[method][1]]
    stat = dataset.stat()
    signature = dict(paths=args.DISCUSSION_TRAJECTORIES, end_time=args.DISCUSSION_END_TIME,
                     seed=args.SEED, noise=args.NOISE_LEVEL, methods=methods, dt=.01,
                     dataset=dict(path=str(dataset), size=stat.st_size, mtime_ns=stat.st_mtime_ns),
                     files={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    saved = config.load_record_checkpoint(out/'inputs.pt')
    if saved is not None and saved != signature:
        raise ValueError(f'Reviewer inputs changed; use a fresh feedback root or archive {out}')
    config.save_record_checkpoint(out/'inputs.pt', signature)
    config.write_record(out/'experiment_record.txt', signature)

    fit_path = out/'regression_gaussians.npz'
    if fit_path.is_file():
        with np.load(fit_path, allow_pickle=False) as bundle:
            fitted = {k: bundle[k] for k in bundle.files}
    else:
        with np.load(dataset, allow_pickle=False) as bundle:
            data = bundle['dataset']
        fitted = fit_quadratic_gaussian_baseline(data)
        del data
        config.write_record(out/'regression_fit_record.txt', fitted['report'])
        write_expressions(fitted['expressions'], out/'linear_regression_expressions.txt',
                          header='Full quadratic ordinary least squares (no physical constraints):', digits=16)
        write_expressions(fitted['feedback_expressions'], out/'linear_regression_feedback_expressions.txt', digits=16)
        (out/'feedback_finished_finite_expression.txt').write_text(
            (out/'linear_regression_expressions.txt').read_text()+'\n'+
            (out/'linear_regression_feedback_expressions.txt').read_text())
        for prefix in ('', 'feedback_'):
            coef = fitted[prefix+'coefficients']
            A = coef[1:4].T
            B = np.zeros((3, 3, 3))
            for j, (a, b) in enumerate(((0,0), (0,1), (0,2), (1,1), (1,2), (2,2)), start=4):
                B[:, a, b] = coef[j] if a == b else coef[j]/2
                B[:, b, a] = B[:, a, b]
            config.write_record(out/f'{prefix}L_D_B_f.txt', dict(
                convention='drift = (L-D)u + B(u,u) + f; L skew, D symmetric (not restricted to diagonal in plain OLS)',
                L=((A-A.T)/2).tolist(), D=(-(A+A.T)/2).tolist(), B=B.tolist(), f=coef[0].tolist()))
            with (out/f'{prefix}gaussian_parameters.txt').open('w') as stream:
                stream.write('Residual INCREMENT Gaussian MLE: t, mean[3], covariance[3x3 row-major].\n')
                for n, (mean, covariance) in enumerate(zip(fitted[prefix+'means'], fitted[prefix+'covariances'])):
                    stream.write(f'{n*.01:.2f} '+' '.join(f'{v:.12g}' for v in np.r_[mean, covariance.ravel()])+'\n')
        np.savez_compressed(fit_path, **{k: v for k, v in fitted.items() if isinstance(v, np.ndarray)})

    gaussian_path = out/'gaussian_rollouts.npz'
    if gaussian_path.is_file():
        gaussian = {}
        with np.load(gaussian_path, allow_pickle=False) as bundle:
            for key in bundle.files:
                group, field = key.split('__', 1)
                gaussian.setdefault(group, {})[field] = bundle[key]
    else:
        gaussian = quadratic_gaussian_rollouts(args, fitted)
        np.savez_compressed(gaussian_path, **{f'{group}__{field}': value
                            for group, pack in gaussian.items() for field, value in pack.items()})
    # Read-only links let the shared rollout load the original checkpoint with
    # the same two/three-method RNG initialization as the corrected checkpoint.
    original_root = out/'original_models'
    for method in ('TFDM', 'SRAN', 'VAE'):
        link = original_root/'equipart'/method
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(baseline.resolve(), target_is_directory=True)
    errors = {}
    for mode in dict.fromkeys(args.DISCUSSION_REVIEWER_NOISE_MODES):
        packs = {}
        roles = (('feedback', root),) if args.DISCUSSION_FEEDBACK_ONLY else (('original', original_root), ('feedback', root))
        for label, expression_root in roles:
            cache = out/f'{label}_{mode}_moments.npz'
            if cache.is_file():
                with np.load(cache, allow_pickle=False) as bundle:
                    pack = {key: bundle[key] for key in bundle.files}
            else:
                selected = copy.deepcopy(args)
                selected.DISCUSSION_FEEDBACK_ROOT = str(expression_root)
                selected.DISCUSSION_NOISE_MODE = mode
                selected.LOG_SAVE_PATH = str(out)
                np.random.seed(args.SEED)
                torch.manual_seed(args.SEED)
                print(f'[Reviewer comparison] {label}, {mode}, {args.DISCUSSION_TRAJECTORIES} paths', flush=True)
                pack = discussion_choice5_rollout(selected, device, plot_composite=False)
                arrays = {k: v for k, v in pack.items() if isinstance(v, np.ndarray)}
                if not all(np.isfinite(v).all() for v in arrays.values()):
                    raise FloatingPointError(f'Nonfinite {label}/{mode} moments')
                np.savez_compressed(cache, **arrays)
            overlap = len(gaussian['gt']['Time_ind'])
            for field in ('mean', 'cov'):
                np.testing.assert_allclose(pack[field+'_gt'][..., :overlap], gaussian['gt'][field], rtol=1e-6, atol=1e-7)
            for index in ((0,1,2), (0,1,1), (0,2,2), (1,1,2)):
                np.testing.assert_allclose(pack['moment3_gt'][index][:overlap], gaussian['gt']['moment3'][index], rtol=1e-6, atol=1e-7)
            packs[label] = pack
        if args.DISCUSSION_FEEDBACK_ONLY:
            errors[mode] = plot_equipart_feedback_only(packs['feedback'], gaussian, methods, mode,
                            out/f'equipart_feedback_only_{mode}_{args.DISCUSSION_TRAJECTORIES}_t{args.DISCUSSION_END_TIME:g}.pdf')
        else:
            errors[mode] = plot_equipart_reviewer_comparison(packs, gaussian, methods, mode,
                            out/f'equipart_reviewer_{mode}_{args.DISCUSSION_TRAJECTORIES}_t{args.DISCUSSION_END_TIME:g}.pdf')
    config.write_record(out/'comparison_errors.txt', dict(
        metric='RMSE on the shared Gaussian-supported interval, plus a separate FEX-only later interval; covariance over its 3 diagonals; third moments over M123, M122, M133, M223',
        note='Independent evaluation paths; identical paired GT verified. Raw uses fitted/generated noise without truth calibration. Calibrated rescales every model, including both Gaussian controls, to truth mean/std.',
        errors=errors))
    print(f'[SUCCESS] Equipartition reviewer comparison saved: {out}', flush=True)


# Set device to cpu to avoid torch issues
print(f"Using device: {args.DEVICE}")

if torch.cuda.is_available() and args.DEVICE.startswith('cuda'):
    DEVICE = torch.device(args.DEVICE)
    print(f"Using {args.DEVICE}")
    base_path = os.path.join(DIR_EXAMPLE,args.Model,'Results','Results1','Results')
else:
    DEVICE = torch.device('cpu')
    print("CUDA is not available, using CPU instead")
    base_path = os.path.join(DIR_EXAMPLE,args.Model,'Results')

# Some parts of this script historically used a lower-case `device` variable.
# Keep it as an alias for compatibility.
device = DEVICE
if args.DISCUSSION_RESULTS_ROOT:
    base_path = str(Path(args.DISCUSSION_RESULTS_ROOT).expanduser().resolve())
if args.DISCUSSION_FEEDBACK and args.DISCUSSION_CHOICE not in (None, '3', '5', '6', '7', '8', '9', '10', '12'):
    parser.error('--DISCUSSION_FEEDBACK applies to Discussion 4, Discussion 5, and supplementary choices 6–10 and 12')
if args.LOG_SAVE_PATH is None:
    args.LOG_SAVE_PATH = f'{base_path}/{args.params_name}'

print("DIR_TRIAD being used:", DIR_TRIAD)
print("args.DEVICE:", args.DEVICE)
print("args.Model:", args.Model)


# Ask user whether to train everything in second stage or skip to calculate the measurements
print("\n"+ "="*60)
print("DISCUSSION")
print("="*60)
print("1. Discussion 2: ablation table (drift/diffusion approximation error and propagated moment error)")
print("2. Discussion 3: different noise levels test")
print(
    "3. Discussion 4: ‖⟨u⟩‖₂ + covariance diagonals + third moments "
    "(5×8 grid: equipart / Forward cascade / dual_cascade / periodic / random cascade)"
)
print(
    "5. Discussion 5: fifth-moment recovery, four columns "
    "(Stage II, then feedback) for two fifth moments; "
    "triad regimes, perturbed cascade, and KdV-32 low and high modes"
)
print("="*60)
print("SUPPLEMENTARY MATERIAL")
print("="*60)
print("4. Off-diagonal covariances (3×3), time independent vs dependent")
print("6. Diffusion (random cascade): ‖⟨u⟩‖₂ + covariance + third moments")
print("7. State projections 4×15 at t=20")
print("8. State projections 3×6 contours: periodic and random cascade")
print("9. First moments 5×6")
print("10. Energy modes 5×6")
print("11. Sample-size test")
print(
    "12. Former Discussion 5: high-order moments (4th–7th), origin Stage II and feedback Stage II, "
    "two 5×8 PDFs (orders 4–5 and 6–7)"
)

def use_feedback_stage2(selected):
    """Point a discussion rollout at the saved feedback Stage-II models."""
    selected.DISCUSSION_FEEDBACK = 'plot'
    if not getattr(selected, 'DISCUSSION_CHECKPOINT_SAMPLES', None):
        selected.DISCUSSION_CHECKPOINT_SAMPLES = 10000


# Discussion 3 only. Other menu choices do not call these helpers.
_DISCUSSION3_CASES = ('equipart', 'cascade', 'dual_cascade')
_DISCUSSION3_NOISE_LEVELS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
_DISCUSSION3_LABELS = ['Equipartition', 'Forward Cascade', 'Dual Cascade']
_DISCUSSION3_TRUTHS = [(1.0, -0.6, -0.4), (2.0, -1.0, -1.0), (2.0, -1.0, -1.0)]
_DISCUSSION3_H = 0.01
_DISCUSSION3_STEPS = 1000
_DISCUSSION3_TRAJECTORIES = 300
_DISCUSSION3_SAMPLES = 10000
_DISCUSSION3_SEED = 1234
_discussion3 = {'results': None, 'work': None, 'device': 'cpu'}


def _discussion3_law(case):
    if case == 'equipart':
        damping = np.diag([0.2, 0.1, 0.1])
        return dict(
            L=np.array([[0, 1, -2], [-1, 0, -3], [2, 3, 0]], float),
            B=np.array([1.0, -0.6, -0.4]),
            SS=2.5 * np.sqrt(2.0 * damping),
            force=np.zeros(3),
            linear=(np.array([[0, 1, -2], [-1, 0, -3], [2, 3, 0]], float).T - damping),
        )
    damping = np.diag([1.0, 2.0, 2.0])
    diffusion = np.diag([np.sqrt(10.0), 0.1, 0.1])
    if case == 'cascade':
        linear_operator = np.zeros((3, 3))
        force = np.zeros(3)
    elif case == 'dual_cascade':
        linear_operator = np.array([[0, 0.03, 0.06], [-0.03, 0, -0.09], [-0.06, 0.09, 0]], float)
        force = np.array([0.0, -1.0, 1.0])
    else:
        raise KeyError(case)
    return dict(
        L=linear_operator, B=np.array([2.0, -1.0, -1.0]), SS=diffusion, force=force,
        linear=linear_operator.T - damping,
    )


def _discussion3_use(results, device):
    root = Path(results).expanduser().resolve()
    work = root / 'discussion3_stage2'
    work.mkdir(parents=True, exist_ok=True)
    _discussion3['results'] = root
    _discussion3['work'] = work
    _discussion3['device'] = device


def _discussion3_expression_text(lines):
    body = ''.join(f'dimension_{i}: {expr}\n' for i, expr in enumerate(lines, 1))
    return 'Final Expressions After Training:\n' + '=' * 50 + '\n' + body


def _discussion3_expression_file(case):
    """Cascade/dual often keep FINAL_EXPR.txt; equipart keeps FINAL_EXPR_1000.txt."""
    case_dir = _discussion3['results'] / case
    for name in ('FINAL_EXPR_1000.txt', 'FINAL_EXPR.txt'):
        path = case_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f'{case}: need FINAL_EXPR_1000.txt or FINAL_EXPR.txt under {case_dir}')


def _discussion3_parse_expressions(path):
    text = Path(path).read_text()
    found = {}
    # Cascade starts with "Noise 0.0 ODE" at column 0; later blocks use "NOISE 0.2".
    # Split on Noise/NOISE at the start of a line, including the first line.
    for part in re.split(r'(?m)^(?:NOISE|Noise)\s+', text)[1:]:
        header = re.match(r'([0-9.]+)', part)
        if header is None:
            raise ValueError(f'{path}: bad noise header block: {part[:80]!r}')
        level = float(header.group(1))
        exprs = []
        for dim in (1, 2, 3):
            match = re.search(rf'dimension_{dim}:\s*(.+)', part)
            if match is None:
                raise ValueError(f'{path}: missing dimension_{dim} at noise {level}')
            exprs.append(match.group(1).strip())
        found[level] = exprs
    missing = [level for level in _DISCUSSION3_NOISE_LEVELS
               if not any(np.isclose(level, key) for key in found)]
    if missing:
        raise ValueError(f'{path}: missing noise levels {missing}')
    return found


def _discussion3_expression_at(expressions, noise):
    for level, lines in expressions.items():
        if np.isclose(level, noise):
            return lines
    raise KeyError(noise)


def _discussion3_cross_coefficients(expressions):
    import sympy as sp
    from utils.feedback_refit import XS
    wanted = (XS[1] * XS[2], XS[0] * XS[2], XS[0] * XS[1])
    values = []
    for expr, monomial in zip(expressions, wanted):
        coefficient = sp.sympify(expr).expand().coeff(monomial)
        if coefficient.free_symbols:
            raise ValueError(f'Cross term is not a constant coefficient: {expr}')
        values.append(float(coefficient))
    return values


def _discussion3_simulate(case, noise):
    law = _discussion3_law(case)
    rng = np.random.default_rng(_DISCUSSION3_SEED)
    pool = max(_DISCUSSION3_TRAJECTORIES + 80, int(_DISCUSSION3_TRAJECTORIES * 1.5))
    state = rng.normal(np.array([-1.0, 0.5, -0.5]), np.sqrt(np.array([0.52, 0.2, 0.12])), size=(pool, 3))
    path = np.empty((pool, 3, _DISCUSSION3_STEPS + 1))
    path[:, :, 0] = state
    valid = np.ones(pool, dtype=bool)
    step = np.sqrt(_DISCUSSION3_H)
    with np.errstate(over='ignore', invalid='ignore'):
        for index in range(_DISCUSSION3_STEPS):
            coupling = np.empty_like(state)
            coupling[:, 0] = law['B'][0] * state[:, 1] * state[:, 2]
            coupling[:, 1] = law['B'][1] * state[:, 2] * state[:, 0]
            coupling[:, 2] = law['B'][2] * state[:, 0] * state[:, 1]
            drift = state @ law['linear'] + coupling + law['force']
            shock = rng.normal(size=(pool, 3))
            state = state + _DISCUSSION3_H * drift + step * noise * (shock @ law['SS'])
            bad = ~np.isfinite(state).all(axis=1)
            valid[bad] = False
            state = np.where(np.isfinite(state), state, 0.0)
            path[:, :, index + 1] = state
    kept = path[valid]
    if len(kept) < _DISCUSSION3_TRAJECTORIES:
        raise FloatingPointError(f'{case} noise {noise}: only {len(kept)} finite trajectories')
    return kept[:_DISCUSSION3_TRAJECTORIES]


def _discussion3_prepare(case, noise, expressions):
    noise_dir = _discussion3['work'] / case / f'noise_{noise}'
    deter = noise_dir / 'deter1000'
    deter.mkdir(parents=True, exist_ok=True)
    text = _discussion3_expression_text(expressions)
    for path in (deter / 'final_expressions.txt', noise_dir / 'final_expressions_before_feedback.txt'):
        if not path.is_file() or path.read_text() != text:
            path.write_text(text)
    dataset = noise_dir / f'simulation_results_noise_{noise}.npz'
    if not dataset.is_file():
        print(f'[prepare] {case} noise {noise:g}: simulate {_DISCUSSION3_TRAJECTORIES} trajectories', flush=True)
        np.savez(dataset, dataset=_discussion3_simulate(case, noise))
    return noise_dir


def _discussion3_run(command, log_path):
    env = os.environ.copy()
    env.update(MPLBACKEND='Agg', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print('[RUN] ' + ' '.join(command), flush=True)
    source = Path(__file__).resolve().parent
    with log_path.open('a') as log:
        log.write('\n[RUN] ' + ' '.join(command) + '\n')
        log.flush()
        with subprocess.Popen(command, cwd=source, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end='', flush=True)
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)
            except BaseException:
                process.terminate()
                process.wait()
                raise


def _discussion3_model_ready(noise_dir):
    model = noise_dir / 'second_stage_10000_constant' / 'Neural_Network.pth'
    stats = noise_dir / 'second_stage_10000_independent' / 'data_inference.pt'
    return model.is_file() and stats.is_file()


def _discussion3_drop_caches(noise_dir):
    independent = noise_dir / 'second_stage_10000_independent'
    for name in ('u_short.npy', 'residuals_short.npy', 'short_indices.npy', 'ODE_partial.npy'):
        path = independent / name
        if path.is_file():
            path.unlink()


def _discussion3_publish(case, noise, noise_dir, finished):
    destination = _discussion3['results'] / case / f'noise_{noise}'
    destination.mkdir(parents=True, exist_ok=True)
    before = 'stage2-tfdm-refit\n' + (noise_dir / 'final_expressions_before_feedback.txt').read_text()
    after = 'stage2-tfdm-refit\n' + finished.read_text()
    (destination / 'final_expressions_before_feedback.txt').write_text(before)
    (destination / 'final_expressions_after_feedback.txt').write_text(after)


def _discussion3_expressions_ready(case, noise):
    folder = _discussion3['results'] / case / f'noise_{noise}'
    before = folder / 'final_expressions_before_feedback.txt'
    after = folder / 'final_expressions_after_feedback.txt'
    if not before.is_file() or not after.is_file():
        return False
    return before.read_text().startswith('stage2-tfdm-refit\n') and after.read_text().startswith('stage2-tfdm-refit\n')


def _discussion3_cleanup(case, noise, noise_dir):
    """Drop generated trajectories, networks, and caches after the expressions are saved."""
    destination = _discussion3['results'] / case / f'noise_{noise}'
    for name in ('feedback_finished_finite_expression.txt', 'discussion3_stage2_feedback_report.txt',
                 'stage2_tfdm_refit.txt', 'final_expressions_after_feedback_closed_form.txt'):
        extra = destination / name
        if extra.is_file():
            extra.unlink()
    if noise_dir.is_dir():
        shutil.rmtree(noise_dir)
        print(f'[cleanup] removed generated data {noise_dir}', flush=True)


def _discussion3_train_and_refit(case, noise, expressions):
    noise_dir = _discussion3_prepare(case, noise, expressions)
    log_path = noise_dir / 'log_stage2_then_refit.txt'
    source = Path(__file__).resolve().parent
    if not _discussion3_model_ready(noise_dir):
        command = [sys.executable, '-u', str(source / '2stage_stochastic_time_independent.py'),
                   '--params_name', case, '--NOISE_LEVEL', str(noise), '--DEVICE', _discussion3['device'],
                   '--STAGE2_CHOICE', '1', '--SEED', str(_DISCUSSION3_SEED),
                   '--RESIDUAL_SAMPLES', str(_DISCUSSION3_SAMPLES),
                   '--CASE_DIR', str(_discussion3['work'] / case)]
        try:
            _discussion3_run(command, log_path)
        except subprocess.CalledProcessError:
            # Stage-II stores a raw-training signature in CASE_DIR. After code
            # updates that signature may differ; reset this one noise folder and retry.
            text = log_path.read_text() if log_path.is_file() else ''
            stale = 'Raw-training implementation changed; use a fresh CASE_DIR.'
            if stale not in text:
                raise
            print(f'[discussion 3] stale CASE_DIR detected for {case} noise {noise:g}; resetting and retrying', flush=True)
            if noise_dir.is_dir():
                shutil.rmtree(noise_dir)
            noise_dir = _discussion3_prepare(case, noise, expressions)
            log_path = noise_dir / 'log_stage2_then_refit.txt'
            _discussion3_run(command, log_path)
    if not _discussion3_model_ready(noise_dir):
        raise RuntimeError(f'{case} noise {noise}: TFDM training did not save the network')
    _discussion3_drop_caches(noise_dir)
    feedback_out = noise_dir / 'feedback_tfdm'
    finished = feedback_out / 'final_expressions_feedback.txt'
    if not finished.is_file():
        command = [sys.executable, '-u', str(source / 'feedback.py'),
                   '--case', case, '--case-dir', str(_discussion3['work'] / case),
                   '--noise-level', str(noise), '--model', 'TFDM', '--seed', str(_DISCUSSION3_SEED),
                   '--sample-count', '100000', '--h', '0.01', '--out', str(feedback_out)]
        if noise == 0.0:
            command += ['--delta', '1e-4']
        _discussion3_run(command, log_path)
    if not finished.is_file():
        raise RuntimeError(f'{case} noise {noise}: feedback refit did not write expressions')
    _discussion3_publish(case, noise, noise_dir, finished)
    _discussion3_cleanup(case, noise, noise_dir)
    print(f'[done] {case} noise {noise:g}', flush=True)


def _discussion3_saved():
    saved = {case: {} for case in _DISCUSSION3_CASES}
    for case in _DISCUSSION3_CASES:
        for noise in _DISCUSSION3_NOISE_LEVELS:
            folder = _discussion3['results'] / case / f'noise_{noise}'
            before = folder / 'final_expressions_before_feedback.txt'
            after = folder / 'final_expressions_after_feedback.txt'
            if not _discussion3_expressions_ready(case, noise):
                return None
            saved[case][noise] = (
                [line.split(':', 1)[1].strip() for line in before.read_text().splitlines() if line.startswith('dimension_')],
                [line.split(':', 1)[1].strip() for line in after.read_text().splitlines() if line.startswith('dimension_')],
            )
    return saved


def _discussion3_plot_when_complete(saved):
    if not saved:
        return
    before_rows, after_rows = [], []
    stored = {'noise_levels': np.asarray(_DISCUSSION3_NOISE_LEVELS, float)}
    results = _discussion3['results']
    for case in _DISCUSSION3_CASES:
        before = np.asarray([_discussion3_cross_coefficients(saved[case][noise][0]) for noise in _DISCUSSION3_NOISE_LEVELS])
        after = np.asarray([_discussion3_cross_coefficients(saved[case][noise][1]) for noise in _DISCUSSION3_NOISE_LEVELS])
        stored[f'before_{case}_x2x3'] = before[:, 0]
        stored[f'before_{case}_x1x3'] = before[:, 1]
        stored[f'before_{case}_x1x2'] = before[:, 2]
        stored[f'after_{case}_x2x3'] = after[:, 0]
        stored[f'after_{case}_x1x3'] = after[:, 1]
        stored[f'after_{case}_x1x2'] = after[:, 2]
        before_rows.append({'dim_1': {'x2x3': before[:, 0].tolist()},
                            'dim_2': {'x1x3': before[:, 1].tolist()},
                            'dim_3': {'x1x2': before[:, 2].tolist()}})
        after_rows.append({'dim_1': {'x2x3': after[:, 0].tolist()},
                           'dim_2': {'x1x3': after[:, 1].tolist()},
                           'dim_3': {'x1x2': after[:, 2].tolist()}})
    np.savez(results / 'discussion3_noise_feedback_coefficients.npz', **stored)
    for suffix in ('.pdf', '.png'):
        plot_cross_term_vs_noise_before_after(
            before_rows, after_rows, _DISCUSSION3_NOISE_LEVELS,
            str(results / f'discussion_choice3_noise_before_after{suffix}'),
            panel_labels=_DISCUSSION3_LABELS, ground_truths_list=_DISCUSSION3_TRUTHS)
    (results / 'discussion3_stage2_refit_complete.txt').write_text(
        'Each noise level trained TFDM on its own trajectories, then refitted coefficients\n'
        'with the covariance sampled from that network. Figure: discussion_choice3_noise_before_after.pdf\n')
    print('[SUCCESS] discussion 3 figure updated from trained Stage-II refits', flush=True)


def _discussion3_reuse_noise_one(case):
    """Noise 1.0 already has a trained TFDM model and its feedback expressions."""
    noise_dir = _discussion3['results'] / case / 'noise_1.0'
    before_path = noise_dir / 'deter1000' / 'final_expressions.txt'
    after_path = noise_dir / 'feedback' / 'TFDM' / 'noise_1.0' / 'deter1000' / 'final_expressions.txt'
    model = noise_dir / 'second_stage_10000_constant' / 'Neural_Network.pth'
    if not before_path.is_file() or not after_path.is_file() or not model.is_file():
        raise FileNotFoundError(f'{case} noise 1.0 is missing the saved TFDM refit')
    analytical = noise_dir / 'final_expressions_after_feedback.txt'
    closed_form = noise_dir / 'final_expressions_after_feedback_closed_form.txt'
    marker = noise_dir / 'stage2_tfdm_refit.txt'
    if analytical.is_file() and not closed_form.is_file() and not marker.is_file():
        analytical.replace(closed_form)
    before = 'stage2-tfdm-refit\n' + before_path.read_text()
    after = 'stage2-tfdm-refit\n' + after_path.read_text()
    (noise_dir / 'final_expressions_before_feedback.txt').write_text(before)
    (noise_dir / 'final_expressions_after_feedback.txt').write_text(after)
    print(f'[skip] {case} noise 1: using the existing TFDM refit', flush=True)


def _discussion3_train_one(case, noise):
    if np.isclose(noise, 1.0):
        _discussion3_reuse_noise_one(case)
        return
    expressions = _discussion3_parse_expressions(_discussion3_expression_file(case))
    if _discussion3_expressions_ready(case, noise):
        print(f'[skip] {case} noise {noise:g} already refitted from TFDM', flush=True)
        return
    _discussion3_train_and_refit(case, noise, _discussion3_expression_at(expressions, noise))


def _discussion3_refit_where_stage2_exists():
    waiting = []
    for case in _DISCUSSION3_CASES:
        expressions = None
        for noise in _DISCUSSION3_NOISE_LEVELS:
            if np.isclose(noise, 1.0):
                try:
                    _discussion3_reuse_noise_one(case)
                except FileNotFoundError:
                    waiting.append(f'{case} 1')
                continue
            noise_dir = _discussion3['work'] / case / f'noise_{noise}'
            if _discussion3_expressions_ready(case, noise):
                continue
            if not _discussion3_model_ready(noise_dir):
                waiting.append(f'{case} {noise:g}')
                continue
            if expressions is None:
                expressions = _discussion3_parse_expressions(_discussion3_expression_file(case))
            print(f'[discussion 3] {case} noise {noise:g}: Stage II is trained, least-squares refit', flush=True)
            _discussion3_train_and_refit(case, noise, _discussion3_expression_at(expressions, noise))
    if waiting:
        print('[discussion 3] Least squares waits for Stage II: ' + ', '.join(waiting), flush=True)


def discussion3_finish(results, device, mode='refit', case=None, noise=None):
    """Print of the original Discussion 3 is already done. Least squares follows Stage II."""
    _discussion3_use(results, device)
    if mode == 'train':
        if case not in _DISCUSSION3_CASES or noise is None:
            raise ValueError('Discussion 3 training needs one equipart, cascade, or dual_cascade noise level')
        _discussion3_train_one(case, float(noise))
        for name in _DISCUSSION3_CASES:
            try:
                _discussion3_reuse_noise_one(name)
            except FileNotFoundError as exc:
                print(f'[discussion 3] {exc}', flush=True)
    else:
        _discussion3_refit_where_stage2_exists()
    _discussion3_plot_when_complete(_discussion3_saved())


while True:
    # choice = '1'  # uncomment for debugging
    choice = args.DISCUSSION_CHOICE or input("\nChoose option (1–11): ").strip()
    if choice in ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"]:
        break
    print("Please enter a number from 1 to 11.")

if args.DISCUSSION_FEEDBACK and choice not in ('3', '5', '6', '7', '8', '9', '10', '12'):
    parser.error('--DISCUSSION_FEEDBACK applies to Discussion 4, Discussion 5, and supplementary choices 6–10 and 12')

if choice == '1':
    from utils.ablation_table import write_ablation_table
    print("=" * 60)
    print("[INFO] Discussion 2: ablation of drift/diffusion approximation error and propagated moment error.")
    print("=" * 60)
    write_ablation_table(base_path, noise_level=args.NOISE_LEVEL, seed=args.SEED, device=str(DEVICE))

elif choice == '2':
    print("=" * 60)
    print("[INFO] Discussion 3: different noise levels.")
    print("=" * 60)
    # Get coefficients for all three regimes (equipart, cascade, dual_cascade)
    coefficients_equipart = get_coefficients(
        load_dir="Example/MC_triad", model_name="equipart", DEVICE=DEVICE, results_dir=base_path
    )
    coefficients_cascade = get_coefficients(
        load_dir="Example/MC_triad", model_name="cascade", DEVICE=DEVICE, results_dir=base_path
    )
    coefficients_dual_cascade = get_coefficients(
        load_dir="Example/MC_triad", model_name="dual_cascade", DEVICE=DEVICE, results_dir=base_path
    )

    print("\n=== Coefficient Values by Noise Level (equipart) ===")
    for dim_key, dim_data in coefficients_equipart.items():
        print(f"\n{dim_key}:")
        for term_key, coeff_list in dim_data.items():
            print(f"  {term_key}: {coeff_list}")

    # Create save directory if it doesn't exist
    os.makedirs(args.LOG_SAVE_PATH, exist_ok=True)

    # Common noise levels used across plots
    noise_levels = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]

    # Plot cross-term coefficient errors: left=equipart, center=cascade, right=dual_cascade
    plot_cross_term_vs_noise(
        [coefficients_equipart, coefficients_cascade, coefficients_dual_cascade],
        noise_levels=noise_levels,
        save_dir=args.LOG_SAVE_PATH,
        panel_labels=['Equipartition', 'Forward Cascade', 'Dual Cascade'],
    )
    # The lines above are the original Discussion 3. Least squares is a later
    # step and runs only for a noise level whose Stage-II network already exists.
    discussion3_finish(
        base_path, str(DEVICE), mode=args.DISCUSSION3_AFTER_STAGE2,
        case=args.params_name, noise=args.NOISE_LEVEL,
    )

    # Optional: plot the original energy-conservation diagnostic
    # plot_energy_conservation(coefficients_equipart, noise_levels=noise_levels, save_dir=args.LOG_SAVE_PATH)

elif choice == '11':
    print("=" * 60)
    print("[INFO] Supplementary: sample-size test.")
    print("=" * 60)
    # Nonlinear terms graph from FINAK_EXPR_SAMPLE.txt (same plot style, x-axis = sample size)
    # Paths: Results/equipart, Results/cascade, Results/dual_cascade
    results_dir = os.path.join(DIR_EXAMPLE, args.Model, 'Results')
    finak_paths = [
        os.path.join(results_dir, 'equipart', 'FINAK_EXPR_SAMPLE.txt'),
        os.path.join(results_dir, 'cascade', 'FINAK_EXPR_SAMPLE.txt'),
        os.path.join(results_dir, 'dual_cascade', 'FINAK_EXPR_SAMPLE.txt'),
    ]
    coeff_equipart_sample, sample_sizes_equipart = get_coefficients_from_finak_sample_file(finak_paths[0])
    coeff_cascade_sample, sample_sizes_cascade = get_coefficients_from_finak_sample_file(finak_paths[1])
    coeff_dual_sample, sample_sizes_dual = get_coefficients_from_finak_sample_file(finak_paths[2])
    sample_sizes = (
        sample_sizes_equipart
        or sample_sizes_cascade
        or sample_sizes_dual
        or [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
    )

    plot_cross_term_vs_sample(
        [coeff_equipart_sample, coeff_cascade_sample, coeff_dual_sample],
        sample_sizes=sample_sizes,
        save_dir=results_dir,
        filename='cross_terms_vs_sample.pdf',
        panel_labels=['Equipartition', 'Forward Cascade', 'Dual Cascade'],
    )

    # Copy the same nonlinear terms graph into each regime folder
    pdf_src = os.path.join(results_dir, 'cross_terms_vs_sample.pdf')
    for subdir in ('equipart', 'cascade', 'dual_cascade'):
        save_subdir = os.path.join(results_dir, subdir)
        os.makedirs(save_subdir, exist_ok=True)
        if os.path.exists(pdf_src):
            shutil.copy(pdf_src, os.path.join(save_subdir, 'cross_terms_vs_sample.pdf'))
            print(f"Copied nonlinear terms graph to {save_subdir}")

elif choice == '3':
    print("=" * 60)
    print(
        "[INFO] Discussion 4: 5×8 grid — ‖⟨u⟩‖₂, cov(u_i,u_i), selected ⟨M⟩; "
        "equipart, forward/dual cascade, periodic, random cascade."
    )
    print("=" * 60)
    # Use the 10000-sample checkpoints on disk, but run many more Monte Carlo
    # paths for the discussion figures.
    args.DISCUSSION_CHECKPOINT_SAMPLES = 10000
    args.DISCUSSION_TRAJECTORIES = args.DISCUSSION_TRAJECTORIES or int(args.RESIDUAL_SAMPLES) * 50
    if args.DISCUSSION_TRAJECTORIES < 2:
        raise ValueError('At least two Monte Carlo trajectories are required')
    args.DISCUSSION_STORE_TRAJECTORIES = False
    discussion4_rows = dict(equipart='Equipartition', cascade='Forward cascade',
                           dual_cascade='Dual cascade', periodic_cascade='Periodic cascade',
                           random_cascade_deterministic='Random cascade')
    selected_regimes = args.DISCUSSION_REGIMES or tuple(discussion4_rows)
    filename = 'discussion_choice4_cov_moments_grid.pdf'
    if args.DISCUSSION_END_TIME != 20 or args.DISCUSSION_NOISE_MODE != 'calibrated':
        filename = filename.removesuffix('.pdf') + f'_t{args.DISCUSSION_END_TIME:g}_{args.DISCUSSION_NOISE_MODE}.pdf'
    figure_dir = Path(base_path)
    phase = args.DISCUSSION_FEEDBACK or 'run'
    args.DISCUSSION_FEEDBACK = phase
    config.record_console(figure_dir/'discussion4_log.txt')
    print('[INFO] Final Discussion 4 is the feedback comparison.')
    print('[INFO] Feedback expressions and Stage-II reruns are saved in each '
          f'case under noise_{args.NOISE_LEVEL}/feedback/<method>.')
    print(f'[INFO] Rollout noise mode: {args.DISCUSSION_NOISE_MODE}.')
    pending = discussion4_feedback(args, base_path, device)
    if phase in ('prepare', 'train'):
        raise SystemExit(0)
    if pending:
        print('[INFO] Feedback figure waits for: ' + ', '.join(pending), flush=True)
        raise SystemExit(0)
    for regime in selected_regimes:
        run_case_feed_figures(args, base_path, device, regime, discussion4_rows[regime])
    from utils.helper import gaussian_baseline_for_case
    origin_packs = []
    for regime in selected_regimes:
        cache = (Path(base_path)/regime/f'noise_{args.NOISE_LEVEL}'/'feedback'/'figure_cache'/
                 f'origin_{args.DISCUSSION_TRAJECTORIES}_t{args.DISCUSSION_END_TIME:g}_{args.DISCUSSION_NOISE_MODE}_seed{args.SEED}.npz')
        with np.load(cache, allow_pickle=False) as data:
            pack = {key: data[key] for key in data.files}
        pack['feedback'] = False
        pack['feedback_methods'] = np.asarray(['TFDM', 'SRAN', 'VAE'])
        ols_gauss, _feedback_gauss = gaussian_baseline_for_case(args, f'{base_path}/{regime}')
        pack['gaussian_ols'] = ols_gauss
        origin_packs.append(pack)
    plot_discussion_cov_moments_grid(
        origin_packs,
        save_path=str(figure_dir/'discussion_choice4_origin_stage2_cov_moments_grid.pdf'),
        row_labels=[discussion4_rows[name] for name in selected_regimes],
        fs=28,
        log_label='discussion choice 4 origin Stage II grid (5×8)',
    )
    args.DISCUSSION_FEEDBACK = 'plot'
    print(
        f"[INFO] Discussion 4 Monte Carlo trajectories per regime: "
        f"{args.DISCUSSION_TRAJECTORIES}"
    )
    try:
        run_discussion_cov_moments_grid(
            args,
            base_path=base_path,
            dir_example=DIR_EXAMPLE,
            model_name=args.Model,
            rollout_worker=lambda plot_composite=False: discussion_choice5_rollout(
                args, device, plot_composite=plot_composite
            ),
            regimes=selected_regimes,
            row_labels=[discussion4_rows[name] for name in selected_regimes],
            save_filename=filename,
            fs=28,
            log_label="discussion choice 4 grid (5×8)",
            save_dir=str(figure_dir),
        )
    finally:
        for _name in ("DISCUSSION_CHECKPOINT_SAMPLES",
                      "DISCUSSION_TRAJECTORIES",
                      "DISCUSSION_STORE_TRAJECTORIES"):
            if hasattr(args, _name):
                delattr(args, _name)

elif choice == '4':
    print("=" * 60)
    print("[INFO] Supplementary: 3×3 off-diagonal cov (time indep vs dep).")
    print("=" * 60)
    run_discussion_choice5_offdiagonal_cov_grid(
        args,
        base_path=base_path,
        dir_example=DIR_EXAMPLE,
        model_name=args.Model,
        rollout_worker=lambda plot_composite=False: discussion_choice5_rollout(
            args, device, plot_composite=plot_composite
        ),
        fs=20,
    )

elif choice == "5":
    print("=" * 60)
    print(
        "[INFO] Discussion 5: fourth- and fifth-moment recovery. Columns 1–4 are Stage II and columns 5–8 "
        "are the feedback step, for two fourth moments and two fifth moments. OLS + Gaussian is the Stage II "
        "baseline. Rows add perturbed cascade and KdV-32 low and high modes, including SRAN, VAE, and OLS."
    )
    print("=" * 60)
    args.DISCUSSION_TRAJECTORIES = 50000
    args.DISCUSSION_STORE_TRAJECTORIES = False
    args.DISCUSSION_END_TIME = getattr(args, "DISCUSSION_END_TIME", 20.0) or 20.0
    args.DISCUSSION_NOISE_MODE = getattr(args, "DISCUSSION_NOISE_MODE", "calibrated")
    kdv_npz = os.path.join(DIR_EXAMPLE, "KdV", "Results", "tables", "moments_orders45.npz")
    save_pdf = os.path.join(base_path, "discussion5_moment_recovery.pdf")
    run_discussion5_fifth_moment_figure(args, device, base_path, kdv_npz, save_pdf)
    low_kdv = os.path.join(DIR_EXAMPLE, "KdV", "Results", "tables", "moments_mean_cov.npz")
    run_discussion_low_order_figures(args, device, base_path, low_kdv)

elif choice == "12":
    print("=" * 60)
    print(
        "[INFO] Supplementary: former Discussion 5, high-order moments (4th–7th), origin Stage II "
        "(FEX-TFDM, OLS + Gaussian) and feedback Stage II (Feedback-FEX-TFDM, OLS + Gaussian + feedback)."
    )
    print("=" * 60)
    args.DISCUSSION_CHECKPOINT_SAMPLES = 10000
    args.DISCUSSION_TRAJECTORIES = args.DISCUSSION_TRAJECTORIES or int(getattr(args, "RESIDUAL_SAMPLES", 10000)) * 50
    args.DISCUSSION_STORE_TRAJECTORIES = False
    args.DISCUSSION_PRECOMPUTE_HIGH_ORDER_MOMENTS = True
    print(
        f"[INFO] High-order discussion: MC trajectories per regime = "
        f"{args.DISCUSSION_TRAJECTORIES} (checkpoints from second_stage_10000_*)."
    )
    try:
        for stage in ("origin", "feedback"):
            if stage == "feedback":
                use_feedback_stage2(args)
            else:
                args.DISCUSSION_FEEDBACK = None
            print(f"[INFO] High-order stage: {stage}", flush=True)
            run_discussion_choice5_high_order_moments_grid(
                args,
                base_path=base_path,
                dir_example=DIR_EXAMPLE,
                model_name=args.Model,
                rollout_worker=lambda plot_composite=False: discussion_choice5_rollout(
                    args, device, plot_composite=plot_composite
                ),
                regimes=(
                    "equipart",
                    "cascade",
                    "dual_cascade",
                    "periodic_cascade",
                    "random_cascade_deterministic",
                ),
                row_labels=(
                    "Equipartition",
                    "Forward cascade",
                    "Dual cascade",
                    "Periodic cascade",
                    "Random cascade",
                ),
                fs=38,
                fs_xaxis=28,
                fs_yaxis=28,
            )
    finally:
        for _name in (
            "DISCUSSION_CHECKPOINT_SAMPLES",
            "DISCUSSION_TRAJECTORIES",
            "DISCUSSION_STORE_TRAJECTORIES",
            "DISCUSSION_PRECOMPUTE_HIGH_ORDER_MOMENTS",
        ):
            if hasattr(args, _name):
                delattr(args, _name)

elif choice == "6":
    use_feedback_stage2(args)
    # Same figure builder as option 3: plot_discussion_cov_moments_grid (row labels, ticks, margins).
    print("=" * 60)
    print(
        "[INFO] Supplementary: diffusion (random cascade), feedback Stage II, 1×8 ‖⟨u⟩‖₂ + cov + ⟨M⟩."
    )
    print("=" * 60)
    args.DISCUSSION_STORE_TRAJECTORIES = False
    args.DISCUSSION_TRAJECTORIES = args.DISCUSSION_TRAJECTORIES or int(args.RESIDUAL_SAMPLES) * 50
    run_discussion_cov_moments_grid(
        args,
        base_path=base_path,
        dir_example=DIR_EXAMPLE,
        model_name=args.Model,
        rollout_worker=lambda plot_composite=False: discussion_choice5_rollout(
            args, device, plot_composite=plot_composite
        ),
        regimes=("random_cascade_deterministic",),
        row_labels=("Random cascade",),
        save_filename="discussion_diffusion_random_cascade_deterministic_cov_moments_grid.pdf",
        fs=28,
        log_label="discussion diffusion 1×8 grid",
    )

elif choice == "7":
    use_feedback_stage2(args)
    print("=" * 60)
    print(
        "[INFO] Supplementary: state projections 4×15 at t=20, feedback Stage II."
    )
    print("=" * 60)
    args.DISCUSSION_TRAJECTORIES = args.DISCUSSION_TRAJECTORIES or int(args.RESIDUAL_SAMPLES)
    out_pdf = os.path.join(
        base_path,
        "discussion_state_projections_4x15_t20_scatter_methods_gt_density.pdf",
    )
    case_specs = [
        ("Equipartition", "equipart"),
        ("Forward Cascade", "cascade"),
        ("Dual Cascade", "dual_cascade"),
        ("Periodic cascade", "periodic_cascade"),
        ("Random cascade", "random_cascade_deterministic"),
    ]
    case_data = {}
    for display_name, params_name in case_specs:
        args_case = argparse.Namespace(**vars(args))
        args_case.params_name = params_name
        rollout = discussion_choice5_rollout(args_case, device, plot_composite=False)
        case_data[display_name] = {
            "gt": rollout["u_all_gt"],
            "tfdm": rollout["u_pred_tfdm"],
            "sran": rollout["u_pred_sran"],
            "vae": rollout["u_pred_vae"],
        }

    _nplot = int(getattr(args, "RESIDUAL_SAMPLES", 10000))
    _max_pts = max(_nplot, 12000)
    saved = plot_state_projections_cases_4x9_scatter_and_gt_density(
        case_data=case_data,
        dt=rollout["dt"],
        time=20.0,
        save_path=out_pdf,
        fs=40,
        max_points=_max_pts,
        point_size=3.0,
        alpha=0.55,
        case_title_x_shift=0.04,
        case_title_x_shift_forward_dual_extra=0.03,
        cell_side_inches=5.0,
        wspace=0.56,
        hspace=0.50,
        row_label_pad=0.0008,
        xaxis_numticks=3,
        periodic_cascade_case_name="Periodic cascade",
        periodic_cascade_yticks=(-5.0, 0.0, 5.0),
        random_cascade_case_name="Random cascade",
        random_cascade_yticks=(-0.3, 0.0, 0.3),
        feedback_models=True,
    )
    print(f"[SAVED] {saved}")

elif choice == "8":
    use_feedback_stage2(args)
    print("=" * 60)
    print(
        "[INFO] Supplementary: state projections 3×6 contours, periodic and random cascade."
    )
    print("=" * 60)
    args.DISCUSSION_TRAJECTORIES = args.DISCUSSION_TRAJECTORIES or int(args.RESIDUAL_SAMPLES)

    out_contour = os.path.join(
        base_path,
        "discussion_state_projections_3x6_periodic_random_det_cases_t5_t10_t20.pdf",
    )

    case_specs = [
        ("Periodic cascade", "periodic_cascade"),
        ("Random cascade", "random_cascade_deterministic"),
    ]
    case_data = {}
    for display_name, params_name in case_specs:
        args_case = argparse.Namespace(**vars(args))
        args_case.params_name = params_name
        rollout = discussion_choice5_rollout(args_case, device, plot_composite=False)
        case_data[display_name] = {
            "gt": rollout["u_all_gt"],
            "tfdm": rollout["u_pred_tfdm"],
            "sran": rollout["u_pred_sran"],
            "vae": rollout["u_pred_vae"],
        }

    saved = plot_state_projections_cases_3x9(
        case_data={k: v["gt"] for k, v in case_data.items()},
        dt=rollout["dt"],
        times=(5, 10, 20),
        save_path=out_contour,
        fs=56,
    )
    print(f"[SAVED] {saved}")

elif choice == "9":
    use_feedback_stage2(args)
    print("=" * 60)
    print(
        "[INFO] Supplementary: first moments 5×6, feedback Stage II."
    )
    print("=" * 60)
    args.DISCUSSION_STORE_TRAJECTORIES = False
    args.DISCUSSION_TRAJECTORIES = args.DISCUSSION_TRAJECTORIES or int(args.RESIDUAL_SAMPLES) * 50
    out_pdf = os.path.join(
        base_path, "discussion_first_moments_5x3_five_regimes.pdf"
    )
    regime_specs = [
        ("Equipartition", "equipart"),
        ("Forward cascade", "cascade"),
        ("Dual cascade", "dual_cascade"),
        ("Periodic cascade", "periodic_cascade"),
        ("Random cascade", "random_cascade_deterministic"),
    ]
    regime_series = []
    for row_label, params_name in regime_specs:
        args_case = argparse.Namespace(**vars(args))
        args_case.params_name = params_name
        rollout = discussion_choice5_rollout(args_case, device, plot_composite=False)
        regime_series.append({"row_label": row_label, "rollout": rollout})

    saved = plot_discussion_first_moments_5x6(
        regime_series=regime_series,
        save_path=out_pdf,
        fs=28,
    )
    print(f"[SAVED] {saved}")

elif choice == "10":
    use_feedback_stage2(args)
    print("=" * 60)
    print(
        "[INFO] Supplementary: energy modes 5×6, feedback Stage II."
    )
    print("=" * 60)
    args.DISCUSSION_STORE_TRAJECTORIES = False
    args.DISCUSSION_TRAJECTORIES = args.DISCUSSION_TRAJECTORIES or int(args.RESIDUAL_SAMPLES) * 50
    out_pdf = os.path.join(
        base_path, "discussion_energy_modes_5x6_five_regimes.pdf"
    )
    regime_specs = [
        ("Equipartition", "equipart"),
        ("Forward cascade", "cascade"),
        ("Dual cascade", "dual_cascade"),
        ("Periodic cascade", "periodic_cascade"),
        ("Random cascade", "random_cascade_deterministic"),
    ]
    regime_series = []
    for row_label, params_name in regime_specs:
        args_case = argparse.Namespace(**vars(args))
        args_case.params_name = params_name
        rollout = discussion_choice5_rollout(args_case, device, plot_composite=False)
        regime_series.append({"row_label": row_label, "rollout": rollout})

    saved = plot_discussion_energy_modes_5x6(
        regime_series=regime_series,
        save_path=out_pdf,
        fs=28,
    )
    print(f"[SAVED] {saved}")
