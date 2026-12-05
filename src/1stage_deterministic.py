import os
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'

import sys
# Add the project root directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import *
from Example.MC_triad.MC_triad import params_init, MC_triad_direct, MC_triad_initial_value
from config import (DIR_TRIAD, create_main_parser, case_directory, record_console,
                    format_record, write_record, save_record_checkpoint, load_record_checkpoint)
import torch
import torch.nn as nn
import math
import numpy as np
import random
import logging
import sympy as sp
from pathlib import Path
import hashlib
import signal
import subprocess
import time

class Stage1Runtime:
    """Progress and checkpoint state for the native Stage-I training loops."""

    def __init__(self, out):
        self.START = time.monotonic()
        self.OUT = Path(out)
        self.OUT.mkdir(parents=True, exist_ok=True)

    def status(self, **values):
        values.update(pid=os.getpid(), updated_unix=time.time(), elapsed_seconds=time.monotonic() - self.START)
        write_record(self.OUT/'progress.txt', values)

    def save_atomic(self, obj, path):
        path = Path(path)
        tmp = path.with_suffix('.tmp')
        torch.save(obj, tmp)
        tmp.replace(path)

    def candidate_dict(self, candidate):
        return dict(score=float(candidate.score), loss=float(candidate.loss), action=candidate.action, expression=candidate.get_expression(), state_dict=candidate.model.state_dict())

    def restore_candidates(self, records, FEX, Candidate, device):
        result = []
        for record in records:
            model = FEX(torch.tensor(record['action'], dtype=torch.int, device=device), dim=3).to(device)
            model.load_state_dict(record['state_dict'])
            result.append(Candidate(torch.tensor(record['score'], device=device), model, record['loss'], record['action'], record['expression']))
        return result

    def resume_search(self, pool, best, controller, optimizer, FEX, Candidate):
        path = self.OUT / 'search_checkpoint.pt'
        if not path.exists():
            return 0
        saved = torch.load(path, map_location='cpu', weights_only=False)
        device = next(controller.parameters()).device
        pool.candidates = self.restore_candidates(saved['pool'], FEX, Candidate, device)
        pool.top_score_threshold = saved['threshold']
        best.extend(self.restore_candidates(saved['best'], FEX, Candidate, device))
        controller.load_state_dict(saved['controller'])
        optimizer.load_state_dict(saved['optimizer'])
        np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda' and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        return saved['completed_explorations']

    def save_search(self, pool, best, controller, optimizer, completed):
        self.save_atomic(dict(pool=[self.candidate_dict(c) for c in pool], best=[self.candidate_dict(c) for c in best], threshold=float(pool.top_score_threshold), controller=controller.state_dict(), optimizer=optimizer.state_dict(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, completed_explorations=completed), self.OUT / 'search_checkpoint.pt')
        self.status(stage='search', completed_explorations=completed, best_training_loss=min((float(c.loss) for c in pool)))

    def save_selected(self, candidate):
        self.save_atomic(self.candidate_dict(candidate), self.OUT / 'selected_candidate.pt')
        write_record(self.OUT/'selected_candidate.txt', dict(
            action=candidate.action, loss=float(candidate.loss), expression=candidate.get_expression()))
        self.status(stage='search_complete', best_training_loss=float(candidate.loss))

    def resume_integrated(self, models, optimizer, loss_history, coefficient_history):
        path = self.OUT / 'integrated_checkpoint.pt'
        if not path.exists():
            return 0
        saved = torch.load(path, map_location='cpu', weights_only=False)
        for (key, model) in models.items():
            model.load_state_dict(saved['models'][key]['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        loss_history.extend(saved['loss_history'])
        coefficient_history.clear()
        coefficient_history.update(saved['coefficient_history'])
        return saved['completed_epochs']

    def save_integrated(self, models, optimizer, completed, loss_history, coefficient_history, loss):
        self.save_atomic(dict(models={key: dict(action=model.op_seq.tolist(), state_dict=model.state_dict()) for (key, model) in models.items()}, optimizer=optimizer.state_dict(), completed_epochs=completed, loss_history=loss_history, coefficient_history=coefficient_history), self.OUT / 'integrated_checkpoint.pt')
        self.status(stage='integrated_training', completed_epochs=completed, loss=float(loss))


REPO = Path(__file__).resolve().parents[1]
EPSILON = .2


class StopRequested(Exception):
    """Leave subprocess.wait before waiting again during signal cleanup."""


def setup_imports():
    sys.path.insert(0, str(REPO/'src'))
    import torch
    from Example.MC_triad import MC_triad as triad
    from utils.FEX import FEX
    return triad, FEX


def perturbation(u):
    out = np.zeros_like(u)
    r = u[..., 0]**2/(1+u[..., 0]**2)
    out[..., 1] = r*u[..., 0]*u[..., 2]
    out[..., 2] = -r*u[..., 0]*u[..., 1]
    return out


def truth(u, epsilon=None):
    epsilon = EPSILON if epsilon is None else epsilon
    a, b, c = u.T
    out = np.column_stack((-a+2*b*c, -2*b-a*c, -2*c-a*b))
    return out+epsilon*perturbation(u)


def dataset_path(folder):
    """Same relative dataset path used by cascade, equipart, and the other regimes."""
    return folder/'noise_1.0'/'simulation_results_noise_1.0.npz'


def generate(root, seed, smoke=False, trajectories=10000):
    triad, _ = setup_imports()
    folder = root/f'seed_{seed}'
    target = dataset_path(folder)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with np.load(target) as bundle:
            if 'perturb_epsilon' not in bundle or float(bundle['perturb_epsilon']) != EPSILON:
                raise ValueError(f'Cached dataset does not match epsilon={EPSILON}: {target}')
            expected_shape = (100, 3, 21) if smoke else (trajectories, 3, 1001)
            if bundle['dataset'].shape != expected_shape:
                raise ValueError(f'Cached dataset shape differs from {expected_shape}; use a fresh --CASE_DIR: {target}')
        return
    np.random.seed(seed)
    params = triad.params_init('perturbed_cascade', sample=100 if smoke else trajectories,
                              perturb_epsilon=EPSILON)
    if smoke:
        params.update(T=.2, Nt=20, tmM=np.zeros((20, 3)), tmS=np.zeros(20))
    m0, var0 = triad.MC_triad_initial_value()
    output = triad.MC_triad_direct(params, m0, var0, method='Euler', noise_level=1.)
    names = ('dataset','mean_MC','cov_MC','moment3_MC','moment3_MC_norm','Energy_MC','Energy_dyn')
    temporary = folder/'simulation_results_noise_1.0.tmp.npz'
    np.savez(temporary, perturb_epsilon=EPSILON, **dict(zip(names, output)))
    temporary.replace(target)
    valid = np.isfinite(output[0]).all(axis=(1, 2))
    data_record = dict(case='perturbed_cascade', epsilon=EPSILON,
        seed=seed, shape=output[0].shape, finite_trajectories=int(valid.sum()),
        invalid_trajectories=int((~valid).sum()), dt=.01, horizon=params['T'],
        generator='Native MC_triad_direct Euler, params_name=perturbed_cascade',
        initial_mean=m0.tolist(), initial_variance=var0.tolist(), diffusion=params['SS'].tolist())
    save_record_checkpoint(folder/'data_checkpoint.pt', data_record)
    write_record(folder/'noise_1.0/data_record.txt', data_record)
    print(format_record(data_record), flush=True)


def quadratic_features(x):
    a,b,c = x.T
    return np.column_stack((np.ones(len(x)),a,b,c,a*a,b*b,c*c,a*b,a*c,b*c))


def evaluate(root, seed):
    triad, FEX = setup_imports()
    import torch
    import sympy as sp
    folder = root/f'seed_{seed}'
    if (folder/'noise_1.0/evaluation.txt').exists():
        print((folder/'noise_1.0/evaluation.txt').read_text(), flush=True)
        return
    saved = torch.load(folder/'integrated/integrated_checkpoint.pt', map_location='cpu', weights_only=False)
    models = []
    for i in range(1,4):
        record = saved['models'][str(i)]
        model = FEX(torch.tensor(record['action'], dtype=torch.int), dim=3)
        model.load_state_dict(record['state_dict'])
        model.eval()
        models.append(model)
    @torch.no_grad()
    def learned(x):
        state = torch.as_tensor(x, dtype=torch.float32)
        return torch.cat([model(state) for model in models], dim=1).numpy().astype(float)
    with np.load(dataset_path(folder)) as bundle:
        data = bundle['dataset']
    data = data[np.isfinite(data).all(axis=(1,2))]
    training = np.load(folder/'training_indices.npy')
    test = np.load(folder/'test_indices.npy')
    G = np.zeros((10,10)); g = np.zeros((10,3))
    for start in range(0,len(training),100):
        d = data[training[start:start+100]]
        x = d[:,:,:-1].transpose(0,2,1).reshape(-1,3)
        y = ((d[:,:,1:]-d[:,:,:-1])/.01).transpose(0,2,1).reshape(-1,3)
        X = quadratic_features(x)
        G += X.T@X; g += X.T@y
    quadratic = np.linalg.lstsq(G,g,rcond=None)[0]
    np.save(folder/'quadratic_baseline_coefficients.npy', quadratic)
    errors = {name:np.zeros(3) for name in ['fex','refitted_quadratic','unperturbed']}
    denominator = np.zeros(3); perturb_size = np.zeros(3); count = 0
    failures = {name:0 for name in errors}
    for start in range(0,len(test),20):
        x = data[test[start:start+20],:,:-1].transpose(0,2,1).reshape(-1,3)
        target = truth(x)
        predictions = dict(fex=learned(x), refitted_quadratic=quadratic_features(x)@quadratic,
                           unperturbed=truth(x,0))
        denominator += np.sum(target**2,axis=0)
        perturb_size += np.sum((target-predictions['unperturbed'])**2,axis=0)
        for name, pred in predictions.items():
            failures[name] += int(np.count_nonzero(~np.isfinite(pred).all(1)))
            errors[name] += np.sum((pred-target)**2,axis=0)
        count += len(x)
    report = dict(seed=seed, epsilon=EPSILON, test_trajectories=len(test), test_states=count,
        epochs_completed=saved['completed_epochs'], models={},
        interpretation='Held-out analytic drift is used only for evaluation, never FEX training or selection.')
    for name, err in errors.items():
        report['models'][name] = dict(rmse_per_equation=np.sqrt(err/count).tolist(),
            relative_l2_per_equation=np.sqrt(err/denominator).tolist(),
            relative_l2=float(np.sqrt(err.sum()/denominator.sum())),
            error_over_perturbation=float(np.sqrt(err.sum()/perturb_size.sum())),
            nonfinite_test_states=failures[name])
    # Save exact, unrounded expression from the actual original FEX parameter tree.
    xs=sp.symbols('x1 x2 x3')
    unary=[lambda x:sp.Integer(0),lambda x:sp.Integer(1),lambda x:x,
           lambda x:x**2,lambda x:x**3,lambda x:x**4,sp.exp,sp.sin,sp.cos]
    def scalar(value): return sp.Float(float(value.detach()),17)
    expressions=[]
    for model in models:
        linear=sum(scalar(model.linear_a[j])*xs[j]+scalar(model.linear_b[j]) for j in range(3))
        nonlinear=sp.Integer(1)
        for j in range(3):
            a,b=model.nonlinear_a[j],model.nonlinear_b[j]
            ops=model.op_seq[j*4:j*4+4].tolist()
            left=scalar(a[0])*unary[ops[0]](xs[j])+scalar(b[0])
            right=scalar(a[1])*unary[ops[2]](xs[j])+scalar(b[1])
            inner=(left+right,left-right,left*right)[ops[1]]
            nonlinear*=scalar(a[2])*unary[ops[3]](inner)+scalar(b[2])
        expressions.append(linear+nonlinear)
    # Verify serialized expression agrees with the trained FEX class, not a surrogate.
    probe=data[test[:min(10,len(test))],:,0]
    symbolic=np.column_stack([np.asarray(sp.lambdify(xs,expr,'numpy')(*probe.T))+np.zeros(len(probe)) for expr in expressions])
    np.testing.assert_allclose(symbolic,learned(probe),rtol=1e-4,atol=1e-4)
    expression_body = '\n'.join(f'dimension_{i+1}: {sp.sstr(expr)}' for i, expr in enumerate(expressions))+'\n'
    (folder/'final_expressions_full_precision.txt').write_text('Full-precision original FEX trees:\n'+expression_body)
    # Stage II reads this path for every regime, including perturbed_cascade.
    shared = 'Final Expressions After Training:\n'+'='*50+'\n'+expression_body
    noise_dir = folder/'noise_1.0'
    deter_dir = noise_dir/'deter1000'
    deter_dir.mkdir(parents=True, exist_ok=True)
    (noise_dir/'final_expressions.txt').write_text(shared)
    (deter_dir/'final_expressions.txt').write_text(shared)
    write_record(folder/'noise_1.0/evaluation.txt', report)
    print(format_record(report), flush=True)


def check_stage1_manifest(settings):
    """All dimensions must use the same source, data settings and seed."""
    case = (Path(settings.CASE_DIR).expanduser().resolve() if settings.CASE_DIR else
            case_directory(REPO/'src/Example/MC_triad', settings.params_name,
                           settings.DEVICE, settings.PERTURB_EPSILON, settings.SEED))
    if case.name != f'seed_{settings.SEED}':
        raise ValueError(f'CASE_DIR must end in seed_{settings.SEED}: {case}')
    sources = ['src/1stage_deterministic.py', 'src/config.py', 'src/utils/FEX.py',
        'src/utils/controller.py', 'src/utils/Sampler.py', 'src/utils/Pool.py',
        'src/utils/Train_Integrator.py', 'src/utils/constant.py', 'src/utils/helper.py',
        'src/Example/MC_triad/MC_triad.py']
    resolved = vars(settings).copy()
    for key in ('STAGE1_ACTION', 'TRAIN_WORKING_DIM', 'TRAIN_THREE_DIMENSION_INTEGRATED', 'CASE_DIR'):
        resolved.pop(key, None)
    manifest = dict(seed=settings.SEED, epsilon=settings.PERTURB_EPSILON,
        smoke=settings.STAGE1_SMOKE, settings=resolved,
        source_sha256={name: hashlib.sha256((REPO/name).read_bytes()).hexdigest() for name in sources})
    target = case/'experiment_checkpoint.pt'
    previous = load_record_checkpoint(target, case/'experiment_manifest.json')
    if previous is not None:
        if previous != manifest:
            raise ValueError(f'Existing experiment source/settings differ; choose a fresh --CASE_DIR: {case}')
        return
    case.mkdir(parents=True, exist_ok=True)
    save_record_checkpoint(target, manifest)
    write_record(case/'noise_1.0/experiment_record.txt', manifest)


def run_stage1_batch(settings):
    """Called by 1stage_deterministic.py; workers call that same file directly."""
    global EPSILON
    from types import SimpleNamespace
    args = SimpleNamespace(command=settings.STAGE1_ACTION, seed=settings.SEED,
        smoke=settings.STAGE1_SMOKE, epsilon=settings.PERTURB_EPSILON,
        device=settings.DEVICE, threads=settings.STAGE1_THREADS)
    if not np.isfinite(args.epsilon) or args.epsilon < 0 or args.threads < 1:
        raise ValueError('epsilon must be finite and nonnegative; threads must be positive')
    EPSILON = args.epsilon
    case = (Path(settings.CASE_DIR).expanduser().resolve() if settings.CASE_DIR else
            case_directory(REPO/'src/Example/MC_triad', 'perturbed_cascade', args.device, EPSILON, args.seed))
    if case.name != f'seed_{args.seed}':
        raise ValueError(f'CASE_DIR must end in seed_{args.seed}: {case}')
    root = case.parent
    if args.command=='self-test':
        rng=np.random.default_rng(10);u=rng.normal(size=(1000,3))
        assert np.max(np.abs(np.sum(u*perturbation(u),axis=1)))<1e-12
        from numpy.testing import assert_allclose
        triad,_=setup_imports();p=triad.params_init('cascade')
        assert_allclose(truth(u,0),-u@p['G']+triad.Buu(p['B'],u,u),rtol=1e-14,atol=1e-14)
        assert np.max(np.linalg.norm(EPSILON*perturbation(u),axis=1)-EPSILON*np.linalg.norm(triad.Buu(p['B'],u,u),axis=1))<=1e-12
        pp=triad.params_init('perturbed_cascade',perturb_epsilon=EPSILON)
        assert_allclose(truth(u),-u@pp['G']+triad.nonlinear_triad_drift(pp,u),rtol=1e-14,atol=1e-14)
        print('Passed energy preservation, original cascade equivalence, perturbation bound.')
        return
    root.mkdir(parents=True,exist_ok=True)
    status_path=root/f'status_seed_{args.seed}.txt'
    if args.command in ['generate','evaluate']:
        if args.seed is None: raise ValueError('--seed is required')
        if args.command=='generate': generate(root,args.seed,args.smoke,settings.SIM_TRAJECTORIES)
        else: evaluate(root,args.seed)
        return
    seeds=[args.seed]
    env=os.environ.copy()
    env.update(MPLCONFIGDIR=str(root/'mpl_cache'),XDG_CACHE_HOME=str(root/'cache'),
               OPENBLAS_NUM_THREADS=str(args.threads),OMP_NUM_THREADS=str(args.threads),PYTHONUNBUFFERED='1')
    # Keep every shared CLI setting; only select the action/dimension per child.
    base_command = [sys.executable, str(REPO/'src/1stage_deterministic.py'), *sys.argv[1:]]
    commands = []
    for seed in seeds:
        def command(action, dim=1):
            return base_command + ['--STAGE1_ACTION', action, '--SEED', str(seed),
                '--DEVICE', args.device, '--CASE_DIR', str(root/f'seed_{seed}'),
                '--TRAIN_WORKING_DIM', str(dim)]
        commands.append((seed, 'generate', command('generate')))
        for dim in range(1, 4):
            commands.append((seed, f'search_dim{dim}', command('search', dim)))
        commands.append((seed, 'integrate', command('integrate')))
        commands.append((seed, 'evaluate', command('evaluate')))
    for index,(seed,stage,cmd) in enumerate(commands):
        folder=root/f'seed_{seed}';folder.mkdir(exist_ok=True)
        log=folder/f'{stage}.txt'
        write_record(status_path,dict(status='running',seed=seed,stage=stage,
            supervisor_pid=os.getpid(),command=cmd,log=str(log),task_index=index,total_tasks=len(commands),updated_unix=time.time()))
        print(f'Running seed={seed}, stage={stage}; log={log}',flush=True)
        process = None
        def stop(signum, frame):
            raise StopRequested(signum)
        signal.signal(signal.SIGTERM,stop)
        signal.signal(signal.SIGINT,stop)
        signal.signal(signal.SIGUSR1,stop)
        try:
            with log.open('a') as stream:
                process=subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, bufsize=1, env=env)
                for line in process.stdout:
                    stream.write(line)
                    stream.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()
                process.wait()
        except StopRequested as requested:
            signum=requested.args[0]
            # Cleanup happens outside the signal handler: subprocess.wait uses
            # a non-reentrant lock and cannot be nested safely in that handler.
            for handled in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):
                signal.signal(handled,signal.SIG_IGN)
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            write_record(status_path,dict(status='interrupted',seed=seed,stage=stage,
                signal=signum,log=str(log),updated_unix=time.time()))
            raise SystemExit(128+signum)
        if process.returncode:
            write_record(status_path,dict(status='failed',seed=seed,stage=stage,
                returncode=process.returncode,log=str(log),updated_unix=time.time()))
            raise RuntimeError(f'Failed {stage} seed {seed}: {log}')
    write_record(status_path,dict(status='complete',seeds=seeds,updated_unix=time.time()))
    print('All requested seeds completed.',flush=True)



parser = create_main_parser()
args = parser.parse_args()

from utils.kdv.dispatch import _dispatch_kdv_if_requested
_dispatch_kdv_if_requested(args, default_step='stage1')

transcript_path = None
if args.params_name == 'perturbed_cascade':
    log_device = args.DEVICE if torch.cuda.is_available() and args.DEVICE != 'cpu' else 'cpu'
    if log_device == 'auto':
        log_device = 'cuda:0'
    log_case = (Path(args.LOG_SAVE_PATH or args.CASE_DIR).expanduser().resolve()
                if args.LOG_SAVE_PATH or args.CASE_DIR else
                case_directory(DIR_TRIAD, args.params_name, log_device, args.PERTURB_EPSILON, args.SEED))
    log_action = args.STAGE1_ACTION or ('integrate' if args.TRAIN_THREE_DIMENSION_INTEGRATED else 'search')
    if log_action == 'search':
        log_label = 'dimension_' + (args.TRAIN_DIMS.replace(',', '_') if args.TRAIN_DIMS else str(args.TRAIN_WORKING_DIM))
    else:
        log_label = {'generate': 'prepare', 'integrate': 'integrated', 'all': 'pipeline'}.get(log_action, log_action)
    transcript_path = record_console(log_case/f'noise_{args.NOISE_LEVEL}'/f'log_{log_label}_{args.NOISE_LEVEL}.txt')

# Optional batch orchestration uses this same entry point and training loops.
if args.STAGE1_ACTION is not None:
    if args.params_name != 'perturbed_cascade':
        parser.error('--STAGE1_ACTION currently supports perturbed_cascade only; existing interactive cases are unchanged.')
    if args.NOISE_LEVEL != 1.0 or args.STAGE1_THREADS < 1:
        parser.error('The batch experiment requires NOISE_LEVEL=1.0 and positive STAGE1_THREADS.')
    if args.DEVICE == 'auto':
        args.DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if args.DEVICE.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable; check the GPU allocation and PyTorch environment.')
    if args.STAGE1_ACTION != 'self-test':
        check_stage1_manifest(args)
    torch.set_num_threads(args.STAGE1_THREADS)
    torch.set_num_interop_threads(1)
    if args.STAGE1_ACTION in ('all', 'generate', 'evaluate', 'self-test'):
        run_stage1_batch(args)
        raise SystemExit(0)
    args.TRAIN_THREE_DIMENSION_INTEGRATED = args.STAGE1_ACTION == 'integrate'
    if args.STAGE1_SMOKE:
        args.SIM_TRAJECTORIES = 100
        args.TRAINING_DETER_SAMPLES = 64
        args.EXPLORATION_ITERS = 1
        args.NUM_TREES = 20
        args.TRAIN_EPOCHS_FIRST = 2
        args.TRAIN_EPOCHS_SECOND = 5

# Check if CUDA is available and set device accordingly
if torch.cuda.is_available() and args.DEVICE.startswith('cuda'):
    DEVICE = torch.device(args.DEVICE)
    print(f"Using {args.DEVICE}")
else:
    DEVICE = torch.device('cpu')
    print("CUDA is not available, using CPU instead")

# Same Results tree as the other regimes. Perturbed cascade adds epsilon/seed.
case_dir = case_directory(DIR_TRIAD, args.params_name, DEVICE, args.PERTURB_EPSILON, args.SEED)
if args.CASE_DIR is not None:
    if args.params_name != 'perturbed_cascade':
        parser.error('--CASE_DIR currently supports perturbed_cascade only.')
    case_dir = Path(args.CASE_DIR).expanduser().resolve()
if args.DATA_SAVE_PATH is None:
    args.DATA_SAVE_PATH = os.path.join(case_dir, f'noise_{args.NOISE_LEVEL}', f'simulation_results_noise_{args.NOISE_LEVEL}.npz')
if args.LOG_SAVE_PATH is None:
    args.LOG_SAVE_PATH = str(case_dir)
if args.FIGURE_SAVE_PATH is None:
    args.FIGURE_SAVE_PATH = str(case_dir)

# Create necessary directories
os.makedirs(os.path.dirname(args.DATA_SAVE_PATH), exist_ok=True)
os.makedirs(args.LOG_SAVE_PATH, exist_ok=True)
os.makedirs(args.FIGURE_SAVE_PATH, exist_ok=True)

hooks = None
if args.STAGE1_ACTION in ('search', 'integrate'):
    from utils.Pool import Candidate
    hookdir = Path(args.LOG_SAVE_PATH) / (
        f'dimension_{args.TRAIN_WORKING_DIM}' if args.STAGE1_ACTION == 'search' else 'integrated')
    hooks = Stage1Runtime(hookdir)
    record_name = (f'record_dimension_{args.TRAIN_WORKING_DIM}_{args.NOISE_LEVEL}.txt'
                   if args.STAGE1_ACTION == 'search' else f'record_integrated_{args.NOISE_LEVEL}.txt')
    write_record(Path(args.LOG_SAVE_PATH)/f'noise_{args.NOISE_LEVEL}'/record_name, vars(args))
    hooks.status(stage='initializing', seed=args.SEED, dimension=args.TRAIN_WORKING_DIM)



SEED = args.SEED

NUM_TREES = args.NUM_TREES

CONTROLLER_LR = args.CONTROLLER_LR
CONTROLLER_INPUT_SIZE = args.CONTROLLER_INPUT_SIZE
CONTROLLER_TOP_SAMPLES_FRACTION = args.CONTROLLER_TOP_SAMPLES_FRACTION
CONTROLLER_QUANTILE_METHOD = args.CONTROLLER_QUANTILE_METHOD
EXPLORATION_ITERS = args.EXPLORATION_ITERS

FEX_LR = args.FEX_LR
TRAIN_EPOCHS_FIRST = args.TRAIN_EPOCHS_FIRST
TRAIN_EPOCHS_SECOND = args.TRAIN_EPOCHS_SECOND

INTEGRATOR_METHOD = args.INTEGRATOR_METHOD

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

m0, var0 = MC_triad_initial_value()
params = params_init(args.params_name, sample=args.SIM_TRAJECTORIES,
                     perturb_epsilon=args.PERTURB_EPSILON)
data_file = args.DATA_SAVE_PATH

if os.path.exists(data_file):
    print("\n"+"="*60)
    print(f'[INFO] Data has already generated, just using for the first stage training:FEX'.center(60, '='))
    data = np.load(data_file)
    if args.params_name == 'perturbed_cascade':
        if 'perturb_epsilon' not in data or float(data['perturb_epsilon']) != args.PERTURB_EPSILON:
            raise ValueError('Dataset perturbation metadata is missing or differs from PERTURB_EPSILON; use a matching dataset path.')
    dataset_full = data['dataset']  # Full dataset (N, 3, T+1)
    mean_MC = data['mean_MC']
    cov_MC = data['cov_MC']
    moment3_MC = data['moment3_MC']
    moment3_MC_norm = data['moment3_MC_norm']
    Energy_MC = data['Energy_MC']
    Energy_dyn = data['Energy_dyn']
    
    
else:
    print("\n"+"="*60)
    print(
        f'[INFO] There is no dataset in this environment, it generates automatically '
        f'({args.SIM_TRAJECTORIES} trajectories)'.center(60, '-')
    )
    dataset_full, mean_MC, cov_MC, moment3_MC, moment3_MC_norm,Energy_MC, Energy_dyn = MC_triad_direct(params, m0, var0,
    method = 'Euler',noise_level = args.NOISE_LEVEL)
    
    # Save the full dataset
    np.savez(
    args.DATA_SAVE_PATH,
    dataset=dataset_full,
    mean_MC=mean_MC,
    cov_MC=cov_MC,
    moment3_MC=moment3_MC,
    moment3_MC_norm=moment3_MC_norm,
    Energy_MC=Energy_MC,
        Energy_dyn=Energy_dyn,
        perturb_epsilon=params.get('perturb_epsilon', 0.0)
    )
    

    

# Select trajectories for training (filter out invalid trajectories first)
print(f"[INFO] The case now is {args.params_name}")
print("\n")
print(f'[INFO] Full dataset shape: {dataset_full.shape}')

# Filter out trajectories that contain non-finite values (NaN/Inf) to avoid NaN loss during training
finite_mask = np.isfinite(dataset_full).all(axis=(1, 2))
valid_dataset = dataset_full[finite_mask]
num_invalid = dataset_full.shape[0] - valid_dataset.shape[0]

if num_invalid > 0:
    print(f"[WARNING] Detected {num_invalid} trajectories with NaN/Inf values. They will be excluded from training.")

if valid_dataset.shape[0] < args.TRAINING_DETER_SAMPLES:
    print(f"[WARNING] Requested TRAINING_DETER_SAMPLES={args.TRAINING_DETER_SAMPLES} "
          f"but only {valid_dataset.shape[0]} valid trajectories are available. "
          f"Using all valid trajectories instead.")
    effective_train_samples = valid_dataset.shape[0]
else:
    effective_train_samples = args.TRAINING_DETER_SAMPLES

print(f'[INFO] Selecting {effective_train_samples} trajectories for training...')
np.random.seed(SEED)  # Use same seed for reproducibility
selected_indices = np.random.choice(valid_dataset.shape[0], size=effective_train_samples, replace=False)
dataset = valid_dataset[selected_indices]
if hooks is not None:
    # Parallel searches write only inside their own dimension directories.
    # The single integrated fit records the shared split used by evaluation.
    split_dir = hooks.OUT if args.STAGE1_ACTION == 'search' else Path(args.LOG_SAVE_PATH)
    np.save(split_dir/'training_indices.npy', selected_indices)
    remaining = np.setdiff1d(np.arange(len(valid_dataset)), selected_indices)
    np.save(split_dir/'validation_indices.npy', remaining[:len(remaining)//2])
    np.save(split_dir/'test_indices.npy', remaining[len(remaining)//2:])
print(f'[INFO] Selected dataset shape: {dataset.shape}')
print(f'[INFO] Right now it is ok for data. We use it for the first stage training: FEX'.center(60,'='))


dataset_tensor = torch.from_numpy(dataset).float().to(DEVICE)
dimension = dataset_tensor.shape[1]  # Assuming the second dimension is the number of features
sampler = Sampler()
mse = nn.MSELoss()
l1 = nn.L1Loss()
integratorParams = Body4TrainIntegrationParams(dt=params['Dt'],)
integrator = Body4TrainIntegrator(integratorParams,method=INTEGRATOR_METHOD)
pool = Pool()

if args.params_name in ['periodic_cascade', 'random_cascade_deterministic']:
    PMF_SIZES = tuple([len(unary_ops), len(binary_ops), len(unary_ops), len(binary_ops)] * dimension)+(len(unary_ops),)
else:
    PMF_SIZES = tuple([len(unary_ops), len(binary_ops), len(unary_ops), len(binary_ops)] * dimension)
NUM_NODES = len(PMF_SIZES)


controller = Controller(pmf_sizes=PMF_SIZES).to(DEVICE)
controller_optim = torch.optim.Adam(controller.parameters(), CONTROLLER_LR)
        
print(dataset.shape)
print(f'the dimension is {dimension}')
print(f'the PMF_SIZES is {PMF_SIZES}')
print(f'the NUM_NODES is {NUM_NODES}')
print("="*60)

local_perturbed = args.params_name == 'perturbed_cascade' and args.STAGE1_ACTION is None
run_search = not args.TRAIN_THREE_DIMENSION_INTEGRATED
if local_perturbed and run_search:
    # One dimension per process, matching the HPCC array. --TRAIN_DIMS can list several.
    dim_spec = args.TRAIN_DIMS or str(args.TRAIN_WORKING_DIM)
    search_dimensions = [int(piece.strip()) for piece in dim_spec.split(',') if piece.strip()]
    if any(dim not in (1, 2, 3) for dim in search_dimensions):
        raise ValueError(f'TRAIN_DIMS must be a subset of 1,2,3: {dim_spec}')
    run_integrated = False
    print(f'[INFO] Perturbed cascade search for dimensions {search_dimensions}. Integrated fitting is a separate run.')
else:
    search_dimensions = [args.TRAIN_WORKING_DIM]
    run_integrated = bool(args.TRAIN_THREE_DIMENSION_INTEGRATED) or local_perturbed

if run_search:
    for search_dim in search_dimensions:
        args.TRAIN_WORKING_DIM = search_dim
        controller = Controller(pmf_sizes=PMF_SIZES).to(DEVICE)
        controller_optim = torch.optim.Adam(controller.parameters(), CONTROLLER_LR)
        pool = Pool()
        print("\n"+"="*60)
        print('[INFO] Start to train the FEX')
        print("[INFO] The idea is first train the FEX for each dimension, and then train the integrated FEX model")
        print("And in this example, we always can get  ground truth operator sequence for each dimension")
        #for dim in range(1, dimension+1):
        print("\n"+"="*60)
        print(f"The dimension is {args.TRAIN_WORKING_DIM}")
        model_save_path = os.path.join(args.LOG_SAVE_PATH, f"noise_{args.NOISE_LEVEL}",f"best_candidates_pool_summary_{args.TRAIN_WORKING_DIM}.txt")
        log_file = os.path.join(args.LOG_SAVE_PATH, f"noise_{args.NOISE_LEVEL}",f'log_dimension_{args.TRAIN_WORKING_DIM}_{args.NOISE_LEVEL}.txt')
        # Always create the log file directory
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    
        if (os.path.exists(model_save_path) and os.path.exists(log_file)
                and (hooks is None or (hooks.OUT/'selected_candidate.pt').exists())):
            print(f'[INFO] Model for dimension {args.TRAIN_WORKING_DIM} has already generated, just using for the second stage training:FEX'.center(60, '='))
            print("\n Loading the initial training model and log file")
            print('[INFO] Print the initial training model expression')          
            get_score_expression_from_file(model_save_path)
            if args.params_name == 'perturbed_cascade':
                saved_seq = os.path.join(os.path.dirname(model_save_path), f'selected_sequence_{args.TRAIN_WORKING_DIM}.npy')
                if not os.path.exists(saved_seq):
                    import re
                    best_loss, best_seq = None, None
                    with open(model_save_path) as summary_file:
                        for line in summary_file:
                            match = re.search(r'Loss=([^,]+), Seq=\[([^\]]+)\]', line)
                            if match is None:
                                continue
                            loss_value = float(match.group(1))
                            sequence = [int(piece.strip()) for piece in match.group(2).split(',')]
                            if best_loss is None or loss_value < best_loss:
                                best_loss, best_seq = loss_value, sequence
                    if best_seq is None:
                        raise RuntimeError(f'No candidate sequence in {model_save_path}')
                    np.save(saved_seq, np.asarray(best_seq, dtype=np.int64))
        else:
            print(f'[INFO]No MODEL FOR DIMENSION {args.TRAIN_WORKING_DIM} SAVED IN THIS PATH, it will be generated automatically')        
            print(f'[DEBUG] About to set up logging to: {log_file}')
        
            # Remove any existing handlers
            for handler in logging.root.handlers[:]:
                logging.root.removeHandler(handler)
        
            try:
                # Set up logging to both file and console
                logging.basicConfig(
                             level=logging.INFO,
                             format='%(asctime)s - %(levelname)s - %(message)s',
                             handlers=([logging.StreamHandler(sys.stdout)] if transcript_path else
                                       [logging.FileHandler(log_file, encoding='utf-8'),
                                        logging.StreamHandler(sys.stdout)]))
                print(f'[DEBUG] Logging setup completed successfully')
            except Exception as e:
                print(f'[ERROR] Failed to set up logging: {e}')
                raise
    
            # Initialize best candidates pool
            print("\n")
            print('[INFO] Initialize the best candidates pool')
            best_candidates_pool = []
            best_loss = float('inf')
            MAX_BEST_CANDIDATES = 20

            # dimension 1 need 10 EXPLORATION_ITERS
            first_exploration = hooks.resume_search(pool, best_candidates_pool, controller, controller_optim, FEX, Candidate) if hooks is not None else 0
            for explore_idx in range(first_exploration, EXPLORATION_ITERS):
                print(f'\n[INFO] Exploration {explore_idx + 1}/{EXPLORATION_ITERS}')
                logprint(f'\n[INFO] Exploration {explore_idx + 1}/{EXPLORATION_ITERS}')
                
                controller_optim.zero_grad()
                pmfs = controller(torch.zeros(CONTROLLER_INPUT_SIZE, device=DEVICE))
                scores = torch.zeros(NUM_TREES, device=DEVICE)
                
                    # Generate and train operator sequences
                op_seqs = torch.zeros(NUM_TREES, NUM_NODES, dtype=torch.int, device=DEVICE)
                trained_count = 0
                
                for tree_idx in range(NUM_TREES):
                    if hooks is not None:
                        hooks.status(stage='search', exploration=explore_idx+1, tree=tree_idx+1,
                                     total_trees=NUM_TREES, total_explorations=EXPLORATION_ITERS)
                    op_seqs[tree_idx, :] = sampler(pmfs, output=torch.zeros(NUM_NODES, dtype=torch.int, device=DEVICE))
                    print(f"Generated operator sequence {tree_idx}: {op_seqs[tree_idx, :].tolist()}")
                    if args.params_name in ['periodic_cascade', 'random_cascade_deterministic']:
                        model = FEX_with_force(op_seqs[tree_idx,:], dim=3).to(DEVICE)
                    else:
                        model = FEX(op_seqs[tree_idx,:], dim=3).to(DEVICE)
                    model.apply(weights_init)
                    
                    expression = model.expression_visualize()
                    parts = expression.split(') + (')
                    nonlinear_expr = parts[1].strip()

                    
                    # Skip trivial expressions
                    if ("x1" not in nonlinear_expr and "x2" not in nonlinear_expr and "x3" not in nonlinear_expr) or \
                        ("x1" in nonlinear_expr and "x2" not in nonlinear_expr and "x3" not in nonlinear_expr and "**" not in nonlinear_expr and "sin" not in nonlinear_expr and "cos" not in nonlinear_expr and "exp" not in nonlinear_expr) or \
                        ("x1" not in nonlinear_expr and "x2" in nonlinear_expr and "x3" not in nonlinear_expr and "**" not in nonlinear_expr and "sin" not in nonlinear_expr and "cos" not in nonlinear_expr and "exp" not in nonlinear_expr) or \
                        ("x1" not in nonlinear_expr and "x2" not in nonlinear_expr and "x3" in nonlinear_expr and "**" not in nonlinear_expr and "sin" not in nonlinear_expr and "cos" not in nonlinear_expr and "exp" not in nonlinear_expr) or \
                        ("x1" in nonlinear_expr and "x2" in nonlinear_expr and "x3" in nonlinear_expr and "**" not in nonlinear_expr and "sin" not in nonlinear_expr and "cos" not in nonlinear_expr and "exp" not in nonlinear_expr):
                        print(f"[INFO] Skipping model with trivial nonlinear expression: {expression}")
                        logprint(f"[INFO] Skipping model with trivial nonlinear expression: {expression}")
                        continue
                
                    # Check for time variable in force term for cases using FEX_with_force
                    if args.params_name in ['periodic_cascade', 'random_cascade_deterministic']:
                        force_expr = parts[-1].strip()
                        if "t" not in force_expr:
                            print(f"[INFO] Skipping model with trivial time variable: {expression}")
                            logprint(f"[INFO] Skipping model with trivial time variable: {expression}")
                            continue
                    trained_count += 1
                    
                    # Train the model
                    model_optim = torch.optim.Adam(model.parameters(), lr=FEX_LR)

                    for train_idx in range(TRAIN_EPOCHS_FIRST):
                        model_optim.zero_grad()
                        integration_args = Body4TrainIntegrationArgs(
                            y0=dataset_tensor.to(DEVICE), 
                            integration_func=model, 
                            index=args.TRAIN_WORKING_DIM, 
                            params_name=args.params_name,
                        )
                    
                        du_pred, du_target = integrator.integrate(integration_args)
                        loss = mse(du_pred, du_target)
                        loss.backward()
                        model_optim.step()
                    
                    # LBFGS fine-tuning
                    lbfgs_optim = torch.optim.LBFGS(model.parameters(), lr=0.1, max_iter=20, max_eval=25,
                                                       tolerance_grad=1e-7, tolerance_change=1e-9, history_size=50)
                    
                    def lbfgs_closure():
                        lbfgs_optim.zero_grad()
                        integration_args = Body4TrainIntegrationArgs(
                            y0=dataset_tensor.to(DEVICE), 
                            integration_func=model, 
                            index=args.TRAIN_WORKING_DIM, 
                            params_name=args.params_name,
                        )
                    
                        du_pred, du_target = integrator.integrate(integration_args)
                        loss = mse(du_pred, du_target)               
                    
                        if torch.isnan(loss):
                            return torch.tensor(1e6, requires_grad=True)
                        loss.backward()
                        return loss
                    
                    # Run LBFGS
                    for _ in range(10):
                        try:
                            loss = lbfgs_optim.step(lbfgs_closure)
                            if torch.isnan(loss):
                                break
                        except Exception:
                            break
                    
                    # Ensure loss is a tensor for consistent handling
                    if not isinstance(loss, torch.Tensor):
                        loss = torch.tensor(loss, device=DEVICE)
                    
                    # Apply noise level penalty if needed
                    if args.NOISE_LEVEL == 0:
                        loss = 1e6 * loss
                    elif args.NOISE_LEVEL == 0.2:
                        loss = 2e3 * loss
                    elif args.NOISE_LEVEL == 0.4:
                        loss = 1e3 * loss
                    elif args.NOISE_LEVEL == 1:
                        if args.params_name == 'periodic_cascade':
                            if args.TRAIN_WORKING_DIM == 1:
                                loss = (loss)
                            elif args.TRAIN_WORKING_DIM == 2:
                                loss = 20*(loss)
                            elif args.TRAIN_WORKING_DIM == 3:
                                loss = 20*(loss)
                        elif args.params_name == 'random_cascade_deterministic':
                            loss = 100*(loss)
                        else:
                            loss = 80*loss
                    # Calculate score and add to pool
                    if not math.isnan(loss.item()):
                        scores[tree_idx] = 1 / (1 + torch.sqrt(loss))
                    else:
                        scores[tree_idx] = 0.
                    
                    # Assert that the model's op_seq matches the op_seq being saved
                    assert (model.op_seq == op_seqs[tree_idx,:]).all(), "Mismatch between model and op_seq!"
                    pool.add(scores[tree_idx], model, loss.item(), op_seqs[tree_idx,:].tolist())
                    
                    # Print current model info
                    print("\n"+"="*60)
                    print(f"[INFO] Model {tree_idx + 1}")
                    print(f"Expression: {model.expression_visualize()}")
                    print(f"Expression simplified: {model.expression_visualize_simplified()}")
                    print(f"Loss: {loss.item():.6f}")
                    print(f"Score: {scores[tree_idx]:.6f}")
                    print(f"Operator sequence: {op_seqs[tree_idx,:].tolist()}")
                    print("="*60)
                    
                   
                    
                    logprint("\n"+"="*60)
                    logprint(f"[INFO] Model {tree_idx + 1}")
                    logprint(f"Expression: {model.expression_visualize()}")
                    logprint(f"Expression simplified: {model.expression_visualize_simplified()}")
                    logprint(f"Loss: {loss.item():.6f}")
                    logprint(f"Score: {scores[tree_idx]:.6f}")
                    logprint(f"Operator sequence: {op_seqs[tree_idx,:].tolist()}")
                    logprint("="*60)
                # Controller update
                scores_detached = scores.cpu().detach().numpy()
                scores_upper_quantile = np.percentile(scores_detached, q=(1 - CONTROLLER_TOP_SAMPLES_FRACTION), method=CONTROLLER_QUANTILE_METHOD)
                indicator_upper_quantile = (scores_detached >= scores_upper_quantile).astype(int)
                
                sum_log_probs = torch.zeros(NUM_TREES, device=DEVICE)
                log_pmfs = [torch.log(pmf) for pmf in pmfs]
                for tree_idx, ops in enumerate(op_seqs):
                    for pmf_idx, op in enumerate(ops):
                        log_prob = log_pmfs[pmf_idx][op]
                        sum_log_probs[tree_idx] += log_prob
                
                scores_detached = torch.from_numpy(scores_detached).to(DEVICE)
                indicator_upper_quantile = torch.from_numpy(indicator_upper_quantile).to(DEVICE)
                
                controller_loss = -(1 / CONTROLLER_TOP_SAMPLES_FRACTION) * torch.mean((scores_detached - scores_upper_quantile) * indicator_upper_quantile * sum_log_probs)
                controller_loss.backward()
                controller_optim.step()
                
                # Log exploration results
                logprint(f"Trained {trained_count}/{NUM_TREES} sequences")
                print(f"Trained {trained_count}/{NUM_TREES} sequences")
                if len(pool) == 0:
                    logprint("Best loss in pool: none (every tree was skipped or non-finite)")
                    print("Best loss in pool: none (every tree was skipped or non-finite)")
                else:
                    logprint(f"Best loss in pool: {min([c.error for c in pool]):.6f}")
                    print(f"Best loss in pool: {min([c.error for c in pool]):.6f}")
                
                # Update best candidates pool
                if args.params_name == 'perturbed_cascade':
                    # The rational perturbation is not in the quadratic whitelist used by the other regimes.
                    chosen = {}
                    for candidate_ in pool:
                        if not np.isfinite(candidate_.error):
                            continue
                        key = tuple(int(v) for v in candidate_.action)
                        previous = chosen.get(key)
                        if previous is None or candidate_.error < previous.error:
                            chosen[key] = candidate_
                    best_candidates_pool = sorted(chosen.values(), key=lambda c: c.error)[:MAX_BEST_CANDIDATES]
                for candidate_ in ([] if args.params_name == 'perturbed_cascade' else pool):
                    current_loss = candidate_.error
                    current_expr = candidate_.get_expression()  # Use the stored expression
                    current_score = candidate_.score  # assuming .score exists
                            
                    # Check if expression follows the allowed terms for this dimension
                    if args.params_name in ['periodic_cascade', 'random_cascade_deterministic']:
                        # For periodic_cascade and random_cascade_deterministic, use a modified check that allows sin, cos, exp
                        check_result = check_allowed_terms_periodic_cascade(current_expr, args.TRAIN_WORKING_DIM)
                    else:
                        check_result = check_allowed_terms(current_expr, args.TRAIN_WORKING_DIM)
                    if not check_result['valid']:
                        continue
                    elif args.params_name in ['periodic_cascade', 'random_cascade_deterministic']:
                        # For periodic_cascade and random_cascade_deterministic, check for time-dependent forcing term
                        if 't' not in current_expr:
                            continue
                        # Also check for the required interaction terms
                        if args.TRAIN_WORKING_DIM == 1 and not ('x2*x3' in check_result['terms_present'] or 'x2x3' in check_result['terms_present']):
                            continue
                        elif args.TRAIN_WORKING_DIM == 2 and not ('x1*x3' in check_result['terms_present'] or 'x1x3' in check_result['terms_present']):
                            continue
                        elif args.TRAIN_WORKING_DIM == 3 and not ('x1*x2' in check_result['terms_present'] or 'x1x2' in check_result['terms_present']):
                            continue
                        else:
                            best_candidates_pool.append(candidate_)
                    else:
                        # Regular logic for other cases
                        if args.TRAIN_WORKING_DIM == 1 and not ('x2*x3' in check_result['terms_present'] or 'x2x3' in check_result['terms_present']):
                            continue
                        elif args.TRAIN_WORKING_DIM == 2 and not ('x1*x3' in check_result['terms_present'] or 'x1x3' in check_result['terms_present']):
                            continue
                        elif args.TRAIN_WORKING_DIM == 3 and not ('x1*x2' in check_result['terms_present'] or 'x1x2' in check_result['terms_present']):
                            continue
                        else:
                            best_candidates_pool.append(candidate_)
                # Print current pool status
                print("\n"+"="*60)
                print(f"\n[INFO] Current Pool Status ({len(pool)} candidates):")
                print("Pool Selection:")
                pool_list = sorted(list(pool), key=lambda c: c.score, reverse=True)
                # Print top 50
                for idx, candidate_ in enumerate(pool_list[:50]):
                    print(f"  {idx + 1}. Score: {candidate_.score:.6f}, Loss: {candidate_.error:.6f}, Seq: {candidate_.action}, Expression={candidate_.get_expression()}")
                
                print("\n")
                print("Best Candidate Pool Selection:")
                for idx,  candidate_ in enumerate(best_candidates_pool):
                    # Assert that each candidate's model op_seq matches its action
                    assert (candidate_.model.op_seq == torch.tensor(candidate_.action, device=candidate_.model.op_seq.device)).all(), f"Mismatch between candidate {idx+1} model and action!"
                    print(f"  {idx + 1}. Loss: {candidate_.error:.6f}, Seq: {candidate_.action}, Expression={candidate_.get_expression()}")
                print("=" * 60)
            
                if hooks is not None:
                    hooks.save_search(pool, best_candidates_pool, controller, controller_optim, explore_idx+1)

            # Select best candidate
            logprint(f"\nBest candidates found: {len(best_candidates_pool)}")
            print(f"\nBest candidates found: {len(best_candidates_pool)}")
            for idx, candidate_ in enumerate(best_candidates_pool):
                logprint(f"Candidate {idx + 1}: Loss={candidate_.error:.6f}, Seq={candidate_.action}")
                print(f"Candidate {idx + 1}: Loss={candidate_.error:.6f}, Seq={candidate_.action}")
            
            # Create save directory if it doesn't exist
            save_dir = os.path.join(args.LOG_SAVE_PATH, f"noise_{args.NOISE_LEVEL}")
            os.makedirs(save_dir, exist_ok=True)
            summary_path = os.path.join(save_dir, f"best_candidates_pool_summary_{args.TRAIN_WORKING_DIM}.txt")
            # Write summary
            with open(summary_path, "w") as f:
                for idx, candidate_ in enumerate(best_candidates_pool):
                    f.write(f"Candidate {idx + 1}: Score={candidate_.score:.6f}, Loss={candidate_.error:.6f}, Seq={candidate_.action}, Expr={candidate_.get_expression()}\n")

            print(f"[INFO] best_candidates_pool_summary saved to {summary_path}")
            logprint(f"[INFO] best_candidates_pool_summary saved to {summary_path}")
            if not best_candidates_pool:
                raise RuntimeError(
                    f'No finite FEX candidate for dimension {args.TRAIN_WORKING_DIM}. '
                    'Increase NUM_TREES or EXPLORATION_ITERS and run this dimension again.'
                )
            # Use best candidate by default (or add user selection if needed)
            best_candidate = min(best_candidates_pool, key=lambda c: c.error)
            np.save(
                os.path.join(save_dir, f'selected_sequence_{args.TRAIN_WORKING_DIM}.npy'),
                np.asarray(best_candidate.action, dtype=np.int64),
            )
            if hooks is not None:
                hooks.save_selected(best_candidate)
            optimal_idx = best_candidate.action
            # Assert that the best candidate's model op_seq matches its action
            assert (best_candidate.model.op_seq == torch.tensor(best_candidate.action, device=best_candidate.model.op_seq.device)).all(), "Mismatch between best_candidate model and action!"
            logprint(f"Selected: Loss={best_candidate.error:.6f}, Expression={best_candidate.get_expression()}")
            print(f"Selected: Loss={best_candidate.error:.6f}, Expression={best_candidate.get_expression()}")

            
            logprint(f"[INFO] Now we need to train the integrated FEX model")
            print(f"[INFO] Now we need to train the integrated FEX model")
if run_integrated:
    print("\n"+"="*60)
    print("[INFO] Loading FEX models from previous stage...")
    # Ask user whether to train everything in second stage or skip to calculate the measurements
    print("\n"+"="*60)
    print("Find the candidate operator sequence from training")
    
    # print(f"[INFO] get the picture of how the single dimension FEX model works")
    # coefficients = get_coefficients(load_dir= DIR_TRIAD, DEVICE=args.DEVICE)
    # plot_NOISE_LEVEL_EFFECT(coefficients,save_dir=args.LOG_SAVE_PATH)
    # print(f"the coefficients are {coefficients}")
    op_seqs_all = {}
    models = {}
    symbols = [sp.symbols(f'x{i+1}') for i in range(dimension)]
    print(f'[INFO] the noise level is {args.NOISE_LEVEL}')
    
    # Let user select operator sequences for each dimension
    print("\n" + "="*60)
    print("Selecting operator sequences for each dimension...")
    print("="*60)
    
    for dim in range(1, dimension+1):
        print(f'\nSelecting for dimension {dim}...')
        file_path = os.path.join(args.LOG_SAVE_PATH, f"noise_{args.NOISE_LEVEL}", f'best_candidates_pool_summary_{dim}.txt')
        saved_seq = os.path.join(args.LOG_SAVE_PATH, f"noise_{args.NOISE_LEVEL}", f'selected_sequence_{dim}.npy')
        if args.params_name == 'perturbed_cascade' and os.path.exists(saved_seq):
            selected_sequence = np.load(saved_seq).astype(int).tolist()
            print(f"[INFO] Dimension {dim} uses the minimum-loss sequence {selected_sequence}")
        elif hooks is not None:
            selected_path = Path(args.LOG_SAVE_PATH)/f'dimension_{dim}'/'selected_candidate.pt'
            selected_sequence = torch.load(selected_path, map_location='cpu', weights_only=False)['action']
        else:
            selected_sequence = select_operator_sequence(file_path, dim)
        if selected_sequence is None:
            print(f"[ERROR] Failed to get sequence for dimension {dim}")
            sys.exit(1)
            
        op_seqs = torch.tensor(selected_sequence, device=DEVICE)
        op_seqs_all[dim] = op_seqs
        print(f"[INFO] {dim} dimension data found. Now let us train integrated FEX model")
        print("\n")
        if args.params_name in ['periodic_cascade', 'random_cascade_deterministic']:
            model = FEX_with_force(op_seqs, dim=dimension).to(DEVICE)
        else:
            model = FEX(op_seqs, dim=dimension).to(DEVICE)
        model.apply(weights_init)
        models[str(dim)] = model
        
        # Show initial expression before training
        print(f"Initial expression for Dimension {dim}:")
        print(f"  Full expression: {model.expression_visualize()}")
        print(f"  Simplified expression: {model.expression_visualize_simplified()}")
        print("-" * 60)
        

    print("="*60)
    # # Replace the hardcoded symbols with a dimension-variable approach
              
    #if dim == 1: # torch.tensor([1, 0, 0, 1, 2, 0, 0, 2, 0, 0, 2, 2], device=DEVICE)
    #elif dim == 2: # torch.tensor([2, 1, 2, 2, 0, 0, 1, 2, 0, 0, 2, 2], device=DEVICE)
    #elif dim == 3:#torch.tensor([0, 0, 2, 2, 2, 0, 2, 2, 5, 0, 7, 1], device=DEVICE)
    # print(f"the coefficents_history is {coefficents_history}")
    loss_history = []
    # # Create optimizer for all parameters
    all_params = []
    for model in models.values():
        all_params.extend(model.parameters())
    model_optim = torch.optim.Adam(all_params, lr=FEX_LR)
    
    # # Training loop
    first_epoch = hooks.resume_integrated(models, model_optim, loss_history, coefficents_history) if hooks is not None else 0
    for train_idx in range(first_epoch, TRAIN_EPOCHS_SECOND):
        adjust_learning_rate(model_optim, train_idx, FEX_LR, TRAIN_EPOCHS_SECOND)
        model_optim.zero_grad()
        total_pred_loss = 0

        # Prediction and extra loss
        for dim in range(1, dimension+1):
            model = models[str(dim)]
          
            integration_args = Body4TrainIntegrationArgs(y0=dataset_tensor, integration_func=model, index=dim, params_name=args.params_name)
            current_state = dataset_tensor[:, :, :-1]
            u_current = current_state[:, 0, :]
            u_pred, u_target = integrator.integrate(integration_args)

            du_pred = torch.gradient(u_pred, dim=0)[0]
            loss = mse(u_pred, u_target)
            total_pred_loss += loss
        
        # Call backward only once after all dimensions are processed
        total_pred_loss.backward(retain_graph=True)
        model_optim.step()
        
        with torch.no_grad():
            if train_idx % 50 == 0:
                loss_history.append(total_pred_loss.item())
                for dim in range(1, dimension+1):
                    model = models[str(dim)]
                    expr = model.expression_visualize_simplified()
                    coeffs = extract_coefficients_from_expr(expr, dim)
                    for term, value in coeffs.items():
                        if value is None or term not in coefficents_history[dim]:
                            continue
                        coefficents_history[dim][term].append(value)
                #print(f"the coefficents_history is {coefficents_history}")
            if train_idx % 100 == 0:
                print("\n"+"="*60)
                print(f"Training index: {train_idx}")
                print(f"Loss: {total_pred_loss.item():.6f}")
                # Print expressions for each dimension
                expressions = {}
                for dim in range(1, dimension+1):
                    expressions[f'Dimension {dim}'] = models[str(dim)].expression_visualize_simplified()
                print(f"Expression: {expressions}")
                print("="*60)

        if hooks is not None and ((train_idx+1) % 100 == 0 or train_idx == TRAIN_EPOCHS_SECOND-1):
            hooks.save_integrated(models, model_optim, train_idx+1, loss_history, coefficents_history, total_pred_loss.detach())

        if train_idx == TRAIN_EPOCHS_SECOND-1:
            final_expressions = {}
            for dim in range(1, dimension+1):
                final_expr = models[str(dim)].expression_visualize_simplified()
                final_expressions[f'dimension_{dim}'] = final_expr
            loss_history_dict = {1: loss_history, 2: loss_history, 3: loss_history}
            save_dir = os.path.join(args.LOG_SAVE_PATH, f"noise_{args.NOISE_LEVEL}")
            if args.params_name == 'perturbed_cascade':
                # The legacy coefficient plot assumes known quadratic terms.
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.semilogy(np.arange(len(loss_history))*50, loss_history)
                ax.set(xlabel='Integrated fitting epoch', ylabel='Training increment MSE',
                       title='Perturbed cascade: FEX training')
                ax.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(os.path.join(save_dir, 'training_loss.png'), dpi=160)
                plt.close(fig)
            else:
                plot_training_progress_grid(loss_history_dict, coefficents_history, final_expr, args.NOISE_LEVEL,save_dir=save_dir)
            
            # Save final expressions to text file.
            # Time-independent Stage II reads noise_*/deter1000/final_expressions.txt
            # for every regime, including perturbed_cascade.
            expression_text = "Final Expressions After Training:\n" + ("=" * 50) + "\n"
            for dim, expr in final_expressions.items():
                expression_text += f"{dim}: {expr}\n"
            expression_text += "\nTraining completed successfully!\n"
            expression_paths = [os.path.join(save_dir, "final_expressions.txt")]
            if args.params_name == 'perturbed_cascade':
                expression_paths.append(os.path.join(save_dir, "deter1000", "final_expressions.txt"))
            for final_expr_save_path in expression_paths:
                os.makedirs(os.path.dirname(final_expr_save_path), exist_ok=True)
                with open(final_expr_save_path, "w") as f:
                    f.write(expression_text)
                print(f"[INFO] Final expressions saved to: {final_expr_save_path}")
            print("[SUCCESS] First stage training completed successfully! you may need to do the second stage training")
            


    



    
    
    
    


    
    
    


    





# # # Formula_1 = [-1.6100, 0.9751, -0.2461, 0.8654] # −0.2461x1+0.9751x2−1.6100x3+0.8654x2x3−0.0229
# # # Formula_2 = [-0.9674, -2.0017, -0.15087, -0.3720]
# # # Formula_3 = [1.5229, 1.2813, 0.1577, 1.05]




# # # [2, 1, 2, 2, 0, 0, 1, 2, 0, 0, 2, 2] dimension 2  11 epochs
# # #  [0, 0, 2, 2, 2, 2, 2, 2, 5, 0, 7, 0] dimension 3 14 epochs
# # # Selected candidate 4:
# # # Operator sequence: [8, 2, 2, 2, 5, 2, 1, 0, 2, 2, 7, 2]






# # # save_path = os.path.join(args.figure_save_path, 'three_comparing.pdf')
# # # os.makedirs(os.path.dirname(save_path), exist_ok=True)
# # # plot_stats(np.arange(params['Nt']+1), mean_MC_all, cov_MC_all, moment3_MC_all, Energy_MC_all, Energy_dyn,save_path)
# # # plot_third_order_moments(np.arange(params['Nt']+1), moment3_MC_all,save_path)
# # # plot_deviation_subplots(np.arange(params['Nt']+1), cov_MC_all, moment3_MC_norm_all,save_path)

if hooks is not None:
    if args.STAGE1_ACTION == 'search':
        selected = torch.load(hooks.OUT/'selected_candidate.pt', map_location='cpu', weights_only=False)
        hooks.status(stage='search_complete', best_training_loss=selected['loss'])
    else:
        hooks.status(stage='integrated_complete', completed_epochs=TRAIN_EPOCHS_SECOND)
