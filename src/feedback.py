"""Interactive feedback for the current finite expressions and Stage-II model.

Run from any working directory: python /path/to/TurbulentFEX/src/feedback.py
Outputs are isolated under deter1000/feedback/<timestamp>/ or --out; training
assets are never overwritten. See README.md for the Slurm feedback/rerun workflow.
"""
import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import sys
import zipfile

# Avoid utils/__init__.py, which eagerly imports training, FAISS, and plotting.
UTILS = Path(__file__).resolve().parent / 'utils'
sys.path.insert(0, str(UTILS))
import numpy as np
from feedback_refit import read_expressions, write_expressions, residuals, noise_covariance, feedback_refit
from feedback_models import discover_models, sample_model
from config import (record_console, write_record, save_record_checkpoint,
                    load_record_checkpoint, check_perturbed_dataset)

CASES = {
    'kdv': 'KdV-32',
    'equipart': 'Equipartition',
    'cascade': 'Forward cascade',
    'perturbed_cascade': 'Perturbed forward cascade',
    'dual_cascade': 'Dual cascade',
    'periodic_cascade': 'Periodic cascade',
    'random_cascade_deterministic': 'Random cascade (deterministic forcing)',
}
NOISE_CASES = {'equipart', 'cascade', 'dual_cascade', 'perturbed_cascade'}
DEFAULT_RESULTS = Path(__file__).resolve().parent / 'Example' / 'MC_triad' / 'Results'


def heading(title):
    print('\n' + '=' * 60)
    print(title)
    print('=' * 60)


def choose(title, labels):
    heading(title)
    for i, label in enumerate(labels, 1):
        print(f'{i}. {label}')
    print('0. Exit')
    while True:
        choice = input(f'\nChoose option (0–{len(labels)}): ').strip()
        if choice == '0':
            raise SystemExit(0)
        if choice.isdigit() and 1 <= int(choice) <= len(labels):
            return int(choice) - 1
        print(f'Please enter a number from 0 to {len(labels)}.')


def noise_folders(case_dir):
    folders = []
    for path in case_dir.glob('noise_*'):
        try:
            value = float(path.name.removeprefix('noise_'))
        except ValueError:
            continue
        if path.is_dir() and np.isfinite(value) and value >= 0:
            folders.append((value, path))
    return sorted(folders, key=lambda pair: pair[0])


def resolve_inputs(noise_dir):
    # These are the expressions used by FEX_model_learned and its forced variant.
    expr = noise_dir / 'deter1000' / 'final_expressions.txt'
    if not expr.is_file():
        raise FileNotFoundError(f'Current finite expressions not found: {expr}. Run Stage I for this noise level first.')
    filename = f'simulation_results_{noise_dir.name}.npz'
    data = expr.parent / filename
    if not data.is_file():
        data = noise_dir / filename
    if not data.is_file():
        raise FileNotFoundError(f'Training data not found in {expr.parent} or {noise_dir}: {filename}')
    return expr, data


def load_dataset(path, max_traj=None):
    # Read only the requested trajectory prefix from the NPZ stream. The actual
    # deter1000 files can exceed a gigabyte even for small smoke-test runs.
    with zipfile.ZipFile(path) as archive, archive.open('dataset.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f'Unsupported dataset NPY version: {version}')
        if len(shape) != 3 or shape[1] != 3 or shape[2] < 2 or dtype.kind not in 'fi':
            raise ValueError(f'Expected numeric dataset (M, 3, N+1), got {shape}, {dtype}')
        count = min(shape[0], max_traj) if max_traj else shape[0]
        if fortran:
            with np.load(path, allow_pickle=False) as bundle:
                data = bundle['dataset'][:count]
        else:
            target = (count, shape[1], shape[2])
            size = int(np.prod(target)) * dtype.itemsize
            data = np.frombuffer(stream.read(size), dtype=dtype).reshape(target)
    valid = np.isfinite(data).all(axis=(1, 2))
    if not valid.all():
        print(f'[feedback] Dropping {int((~valid).sum())} non-finite trajectories')
        data = data[valid]
    if len(data) == 0:
        raise ValueError('No finite trajectories available')
    return data


def load_samples(path):
    data = np.load(path, allow_pickle=False)
    if data.ndim == 3 and data.shape[1] == 3:
        data = data.transpose(0, 2, 1).reshape(-1, 3)
    if data.ndim != 2 or data.shape[1] != 3 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError('--samples must contain finite raw increments, shape (K,3) or (M,3,N)')
    return data


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def input_signature(args, expr_path, data_path, asset):
    files = [expr_path]
    if args.samples:
        files.append(args.samples)
    else:
        files.extend(sorted(asset.directory.glob('*.pth')))
        if asset.stats:
            files.append(asset.stats)
        else:
            files.extend(sorted(asset.directory.glob('norm_params_*.npy')))
    if args.training_indices:
        files.append(args.training_indices)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in ('resume', 'dry_run')}
    stat = data_path.stat()
    return dict(settings=settings,
        inputs={str(p.resolve()): file_hash(p) for p in files},
        dataset=dict(path=str(data_path.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns),
        source={p.name: file_hash(p) for p in
                (Path(__file__), UTILS/'feedback_refit.py', UTILS/'feedback_models.py')})


def run_feedback(args, noise_dir, expr_path, data_path, asset=None, signature=None):
    exprs = read_expressions(expr_path)
    data = load_dataset(data_path, args.max_traj)
    if args.training_indices:
        indices = np.load(args.training_indices, allow_pickle=False)
        if (indices.ndim != 1 or indices.dtype.kind not in 'iu' or len(indices) < 2
                or len(np.unique(indices)) != len(indices)
                or indices.min() < 0 or indices.max() >= len(data)):
            raise ValueError('Training indices must select distinct finite Stage-I trajectories')
        data = data[indices]
    print(f'[feedback] Current expressions: {expr_path}')
    print(f'[feedback] Data: {data_path}, shape {data.shape}')
    if args.samples:
        samples = load_samples(args.samples)
        source = {'type': 'raw_samples', 'path': str(args.samples.resolve())}
    else:
        print(f'[feedback] Sampling {asset.label} from {asset.directory}')
        samples = sample_model(asset, args.sample_count, args.seed, args.diff_scale, data.shape[2] - 1)
        source = {'type': asset.kind, 'directory': str(asset.directory),
                  'normalization': str(asset.stats) if asset.stats else None}
    sigma = noise_covariance(samples, args.h)
    print('[feedback] Learned covariance diagonal:', np.diag(sigma))
    refined, report = feedback_refit(
        data, exprs, args.h, sigma, delta=args.delta,
        energy=not args.no_energy, skew=not args.no_skew, single='zero',
        prune=not args.no_prune, alpha=args.alpha, tune_frequency=not args.no_tune,
        chunk=args.chunk,
    )
    refined_residuals = residuals(data, refined, args.h)
    if not np.isfinite(refined_residuals).all():
        raise ValueError('Refined residuals are not finite; no output saved')
    out = args.out or expr_path.parent / 'feedback' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    # Save both the exact input and full-precision result for reproducible reruns.
    (out / 'final_expressions_before_feedback.txt').write_bytes(expr_path.read_bytes())
    write_expressions(refined, out / 'final_expressions_feedback.txt', digits=16)
    np.save(out / 'residuals_feedback.npy', refined_residuals)
    np.save(out / 'generated_residuals.npy', samples)
    before = expr_path.read_text()
    after = (out/'final_expressions_feedback.txt').read_text()
    combined = ('FINITE EXPRESSIONS BEFORE FEEDBACK\n' + '='*60 + '\n' + before +
                '\nFINITE EXPRESSIONS AFTER FEEDBACK\n' + '='*60 + '\n' + after)
    (out/'feedback_finished_finite_expression.txt').write_text(combined)
    report.update({
        'case': args.case, 'noise_level': float(noise_dir.name[6:]),
        'expressions': str(expr_path), 'dataset': str(data_path), 'dataset_shape': list(data.shape),
        'covariance_source': source, 'Sigma_hat': sigma.tolist(), 'sample_count': len(samples),
        'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                     if k not in ('out',)},
    })
    if args.prepare_stage2:
        target = out/noise_dir.name
        (target/'deter1000').mkdir(parents=True)
        for path in (target/'final_expressions.txt', target/'deter1000/final_expressions.txt'):
            path.write_text(after)
        (target/'feedback_finished_finite_expression.txt').write_text(combined)
        (target/data_path.name).symlink_to(data_path.resolve())
        if args.training_indices:
            (out/'training_indices.npy').write_bytes(args.training_indices.read_bytes())
        save_record_checkpoint(out/'data_checkpoint.pt', dict(
            case=args.case, epsilon=args.epsilon, seed=args.seed,
            source_dataset=str(data_path.resolve()), source_case=str(noise_dir.parent.resolve())))
        print(f'[feedback] Fresh Stage-II case prepared at: {out}')
    write_record(out/'feedback_report.txt', report)
    save_record_checkpoint(out/'feedback_checkpoint.pt', dict(
        input_signature=signature, corrected_expression_sha256=file_hash(out/'final_expressions_feedback.txt')))
    print(f'[SUCCESS] All three feedback expressions, residuals, and report saved to: {out}')
    return out


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results-root', type=Path, default=DEFAULT_RESULTS)
    ap.add_argument('--case', '--params_name', choices=CASES)
    ap.add_argument('--case-dir', type=Path, help='Explicit Stage-I/II case directory, including seed for perturbed cascade')
    ap.add_argument('--epsilon', type=float, default=0.2)
    ap.add_argument('--noise-level', '--NOISE_LEVEL', type=float)
    ap.add_argument('--model', choices=('TFDM', 'SRAN', 'VAE', 'time-dependent single', 'time-dependent multi'))
    ap.add_argument('--model-dir', type=Path, help='Disambiguate multiple saved training sizes')
    ap.add_argument('--samples', type=Path, help='Raw Stage-II residual increments; never truth-rescaled predictions')
    ap.add_argument('--sample-count', type=int, default=100000)
    ap.add_argument('--diff-scale', type=float, default=20.0, help='Fallback scaling for older checkpoints')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--h', type=float, default=0.01)
    ap.add_argument('--max-traj', type=int, help='Use only the first M trajectories (default: all)')
    ap.add_argument('--training-indices', type=Path, help='Stage-I training_indices.npy, indexed after removing non-finite trajectories')
    ap.add_argument('--chunk', type=int, default=20, help='Time steps per refit statistics chunk')
    ap.add_argument('--delta', type=float, default=0.0, help='Relative covariance regularization for singular noise')
    ap.add_argument('--alpha', type=float, default=0.01)
    for flag in ('energy', 'skew', 'prune', 'tune'):
        ap.add_argument('--no-' + flag, action='store_true')
    ap.add_argument('--out', type=Path, help='New output directory (must not already exist)')
    ap.add_argument('--prepare-stage2', action='store_true', help='Create a separate case folder for Stage-II retraining')
    ap.add_argument('--expression-file', type=Path, help='Explicit recovered expressions (e.g. saved periodic pool selection)')
    ap.add_argument('--dataset', type=Path, help='Explicit training dataset used by the baseline Stage-II run')
    ap.add_argument('--resume', action='store_true', help='Reuse completed feedback only when all recorded inputs/settings match')
    ap.add_argument('--dry-run', action='store_true', help='Resolve inputs without loading data or running feedback')
    ap.add_argument('--kdv-step', default='feedback', help='KdV step when --case kdv (default: feedback)')
    ap.add_argument('--kdv-args', default='', help='Extra args for KdV step (shell-split), e.g. "gen_samples_stage1.npy cal"')
    return ap


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    if args.case == 'kdv':
        import shlex
        from utils.kdv.run import main as kdv_main
        raise SystemExit(kdv_main([args.kdv_step, '--', *shlex.split(args.kdv_args)]))
    if (not np.isfinite([args.h, args.diff_scale, args.delta, args.alpha]).all()
            or args.h <= 0 or args.diff_scale <= 0 or args.delta < 0 or not 0 < args.alpha < 1
            or args.sample_count < 2 or args.chunk < 1 or (args.max_traj is not None and args.max_traj < 1)):
        ap.error('Require h/diff-scale/chunk/max-traj > 0, sample-count >= 2, delta >= 0, 0 < alpha < 1')
    if args.training_indices and args.max_traj:
        ap.error('--training-indices and --max-traj cannot be combined')
    if args.prepare_stage2 and (args.case is None or args.out is None):
        ap.error('--prepare-stage2 requires --case and a separate --out directory')
    if args.prepare_stage2 and args.case == 'perturbed_cascade' and args.out.name != f'seed_{args.seed}':
        ap.error(f'--out must end in seed_{args.seed} for Stage-II compatibility')
    if not np.isfinite(args.epsilon) or args.epsilon < 0:
        ap.error('epsilon must be finite and nonnegative')
    interactive = args.case is None
    if interactive:
        choose('SECOND STAGE: FEEDBACK OPTIONS', ['Redo all feedback expressions (current FEX + trained model)'])
        keys = list(CASES)
        args.case = keys[choose('CASCADE CASE', list(CASES.values()))]
    case_dir = args.case_dir or args.results_root.resolve()/args.case
    if args.case == 'perturbed_cascade':
        if args.case_dir is None:
            case_dir = case_dir/f'epsilon_{args.epsilon:g}'/f'seed_{args.seed}'
        if case_dir.name != f'seed_{args.seed}':
            ap.error(f'Perturbed --case-dir must end in seed_{args.seed}')
        # The existing constraints apply to quadratic monomials. Preserve the
        # recovered nonquadratic basis and refit coefficients without them.
        args.no_energy = args.no_skew = args.no_prune = args.no_tune = True
    folders = noise_folders(case_dir.resolve())
    if not folders:
        raise FileNotFoundError(f'No noise folders under {case_dir}')
    if args.noise_level is None:
        if args.case in NOISE_CASES and interactive:
            labels = [f'noise level {value:g}' for value, _ in folders]
            noise_dir = folders[choose(f'NOISE LEVEL: {CASES[args.case]}', labels)][1]
        else:
            # Forced cases use the existing default noise_1.0, without another prompt.
            noise_dir = next((path for value, path in folders if value == 1.0), None)
            if noise_dir is None:
                raise ValueError('Default noise_1.0 is absent; specify --noise-level explicitly')
    else:
        noise_dir = next((path for value, path in folders if value == args.noise_level), None)
        if noise_dir is None:
            raise FileNotFoundError(f'No saved noise level {args.noise_level} for {args.case}')
    args.noise_level = float(noise_dir.name[6:])
    if not args.dry_run:
        record_console(noise_dir/f'log_feedback_{args.model or "selected"}_{args.noise_level}.txt')
    print(f'[feedback] Selected {args.case}, {noise_dir.name}')
    expr, data = resolve_inputs(noise_dir)
    expr = args.expression_file.resolve() if args.expression_file else expr
    data = args.dataset.resolve() if args.dataset else data
    if not expr.is_file() or not data.is_file():
        raise FileNotFoundError(f'Missing feedback input: expressions={expr}, dataset={data}')
    if args.case == 'perturbed_cascade':
        check_perturbed_dataset(data, args.epsilon)
        provenance = load_record_checkpoint(noise_dir/'stage2_input_checkpoint.pt',
                                            noise_dir/'stage2_input_manifest.json')
        if provenance is not None and provenance['expression_sha256'] != file_hash(expr):
            raise ValueError('Stage-II models were trained with different FEX expressions; retrain Stage II first')
        print('[feedback] Fixed recovered basis: quadratic constraints, pruning, and time-frequency tuning disabled.')
    asset = None
    if not args.samples:
        assets = discover_models(noise_dir)
        if args.model:
            assets = [a for a in assets if a.kind == args.model]
        if args.model_dir:
            assets = [a for a in assets if a.directory.resolve() == args.model_dir.resolve()]
        if not assets:
            raise FileNotFoundError(f'No matching trained Stage-II model and normalization files in {noise_dir}. '
                                    'Train Stage II for this selection or provide --samples with raw generated residuals.')
        if len(assets) > 1:
            if not interactive:
                raise ValueError('Multiple models found; specify --model and, if needed, --model-dir')
            asset = assets[choose('TRAINED STOCHASTIC MODEL', [f'{a.label} ({a.directory.parent.name})' for a in assets])]
        else:
            asset = assets[0]
    elif not args.samples.is_file():
        raise FileNotFoundError(f'Raw sample file not found: {args.samples}')
    if args.dry_run:
        print(f'Expressions: {expr}\nData: {data}\nModel: {asset or args.samples}')
        return 0
    signature = input_signature(args, expr, data, asset)
    if args.out and args.out.exists():
        saved = load_record_checkpoint(args.out/'feedback_checkpoint.pt')
        if not args.resume or saved is None or saved['input_signature'] != signature:
            raise FileExistsError(f'Output exists with incomplete/different feedback inputs: {args.out}; choose a new --out')
        corrected = args.out/'final_expressions_feedback.txt'
        if not corrected.is_file() or file_hash(corrected) != saved['corrected_expression_sha256']:
            raise ValueError('Completed feedback expression was changed or removed')
        if args.prepare_stage2:
            canonical = args.out/noise_dir.name/'deter1000/final_expressions.txt'
            if (not canonical.is_file() or file_hash(canonical) != file_hash(corrected)
                    or not (args.out/noise_dir.name/data.name).is_file()):
                raise ValueError('Prepared Stage-II feedback inputs are incomplete or changed')
        print(f'[feedback] Reusing completed feedback with matching inputs: {args.out}')
        return 0
    run_feedback(args, noise_dir, expr, data, asset, signature)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, RuntimeError, np.linalg.LinAlgError) as exc:
        print(f'[ERROR] {exc}', file=sys.stderr)
        raise SystemExit(1)
    except (KeyboardInterrupt, EOFError):
        print('\nFeedback cancelled.')
        raise SystemExit(130)
