import numpy as np
import os
import sys
from pathlib import Path
from functools import partial
# Add the src directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.append("../src/Example/MC_triad")
import torch
import torch.nn as nn
from utils import *
from utils.helper import (
    ResidualVAE,
    flatten_trajectory_samples,
    pair_gaussian_residuals,
    build_tmM_eval,
    compute_selected_nth_order_moments,
    MOMENT_4_INDICES,
    MOMENT_5_INDICES,
    MOMENT_6_INDICES,
    MOMENT_7_INDICES,
)
from utils.FEX_with_force import FEX_with_force_model_learned
from utils.plot import (
    plot_mean_comparison_tfdm_vae_nn,
    plot_covariance_comparison_tfdm_vae_nn,
    plot_energy_comparison_tfdm_vae_nn,
    plot_third_order_moments_tfdm_vae_nn,
    plot_high_order_moments_tfdm_vae_nn,
    plot_probability_distributions_tfdm_vae_nn,
)

from Example.MC_triad.MC_triad import params_init, MC_triad_initial_value, nonlinear_triad_drift
from config import resolve_perturbed_stage2, check_stage2_inputs
import config

# Import specific functions from ODE Parser
args = config.parse_args()
from utils.kdv.dispatch import _dispatch_kdv_if_requested
_dispatch_kdv_if_requested(args, default_step='stage2')
if args.params_name == 'perturbed_cascade' or args.CASE_DIR:
    log_device = args.DEVICE if torch.cuda.is_available() and args.DEVICE != 'cpu' else 'cpu'
    if log_device == 'auto':
        log_device = 'cuda:0'
    log_case = (Path(args.CASE_DIR).expanduser().resolve() if args.CASE_DIR else
                config.case_directory(config.DIR_TRIAD, args.params_name, log_device,
                                      args.PERTURB_EPSILON, args.SEED))
    log_choice = args.STAGE2_CHOICE or 'menu'
    config.record_console(log_case/f'noise_{args.NOISE_LEVEL}'/f'log_stage2_{log_choice}_{args.NOISE_LEVEL}.txt')
torch.manual_seed(args.SEED)
np.random.seed(args.SEED)
print("\n"+ "="*60)
print("\n[INFO] Setting up the device andpath...")


# Set device
#===========================Path part==============================================
if torch.cuda.is_available() and args.DEVICE.startswith('cuda'):
    device = torch.device(args.DEVICE)
    print(f"Using {args.DEVICE}")
    model_PATH = Path(os.path.join(config.DIR_TRIAD, 'Results', 'Results1', 'Results', args.params_name))
    save_dir = os.path.join(config.DIR_TRIAD,'Results', 'Results1', 'Results',args.params_name,f'noise_{args.NOISE_LEVEL}',f'second_stage_{args.RESIDUAL_SAMPLES}_constant')
    print('[INFO] Right now we use hipergator workspace path.')
else:
    device = torch.device('cpu')
    print("CUDA is not available, using CPU instead")
    model_PATH =Path(os.path.join(config.DIR_TRIAD, 'Results', args.params_name))
    # Default save directory (will be updated based on method choice)
    save_dir = os.path.join( model_PATH, f'noise_{args.NOISE_LEVEL}',f'second_stage_{args.RESIDUAL_SAMPLES}_constant')
    print('[INFO] Right now we use our own workspace path.') 
dataset_path = model_PATH / f'noise_{args.NOISE_LEVEL}' / f'simulation_results_noise_{args.NOISE_LEVEL}.npz'
if args.params_name == 'perturbed_cascade':
    stage2_paths = resolve_perturbed_stage2(
        config.DIR_TRIAD, args.PERTURB_EPSILON, args.SEED,
        args.NOISE_LEVEL, args.CASE_DIR, device,
    )
    check_stage2_inputs(stage2_paths, args.PERTURB_EPSILON, args.SEED, args.NOISE_LEVEL)
    model_PATH = stage2_paths.case_dir
    dataset_path = stage2_paths.dataset
    save_dir = str(stage2_paths.noise_dir / f'second_stage_{args.RESIDUAL_SAMPLES}_constant')
    # Same relative expression file as equipart/cascade: noise_*/deter1000/final_expressions.txt
    FEX_model_learned = partial(
        FEX_model_learned,
        expression_file=stage2_paths.expressions,
        perturb_epsilon=args.PERTURB_EPSILON,
        seed=args.SEED,
    )
    print(f'[INFO] Perturbed cascade: epsilon={args.PERTURB_EPSILON}, seed={args.SEED}')
    print(f'[INFO] Stage-I expressions: {stage2_paths.expressions}')
    print(f'[INFO] Stage-I data: {dataset_path}')
elif args.CASE_DIR is not None:
    from types import SimpleNamespace
    model_PATH = Path(args.CASE_DIR).expanduser().resolve()
    noise_dir = model_PATH / f'noise_{args.NOISE_LEVEL}'
    expression_file = noise_dir / 'deter1000/final_expressions.txt'
    dataset_path = noise_dir / f'simulation_results_noise_{args.NOISE_LEVEL}.npz'
    if not expression_file.is_file() or not dataset_path.is_file():
        raise FileNotFoundError(f'Prepared Stage-II inputs missing under {noise_dir}')
    check_stage2_inputs(SimpleNamespace(dataset=dataset_path, expressions=expression_file,
                                       noise_dir=noise_dir),
                        args.PERTURB_EPSILON, args.SEED, args.NOISE_LEVEL,
                        case=args.params_name)
    save_dir = str(noise_dir / f'second_stage_{args.RESIDUAL_SAMPLES}_constant')
    FEX_model_learned = partial(FEX_model_learned, expression_file=expression_file)
    FEX_with_force_model_learned = partial(FEX_with_force_model_learned, expression_file=expression_file)
    print(f'[INFO] Feedback expressions: {expression_file}')
    print(f'[INFO] Stage-I data: {dataset_path}')
os.makedirs(save_dir, exist_ok=True)
print("="*60)


#=================================================================================
# Ask user whether to train everything in second stage or skip to calculate the measurements
print("\n"+ "="*60)
print("SECOND STAGE: STOCHASTIC OPTIONS")
print("="*60)
print("1. Train TFDM (ODE targets, then stochastic-map network)")
print("2. Train ResidualVAE (encoder q(z|R), sample z, decoder; rollout: z~N(0,I) -> R_hat)")
print("3. Train SRAN / Residual NN (Gaussian z(3) -> residual), with empirical-moment regularization")
print("4. Skip Training and generate the prediction results")
print("="*60)

while True:
# choice = '1' #
    choice = args.STAGE2_CHOICE or input("\nChoose option (1, 2, 3, or 4 ):").strip()
    if choice in ['1', '2', '3', '4']:
        break
    else:
        print("Please enter '1', '2', '3', or '4'.")

if choice in ('1', '2', '3'):
    import hashlib
    training_record_path = Path(model_PATH)/f'noise_{args.NOISE_LEVEL}'/'raw_training_checkpoint.pt'
    training_signature = dict(version=2, seed=args.SEED, diff_scale=args.DIFF_SCALE,
        changes='component/time layout; full ODE coverage; coordinate-rank residual pairing; empirical physical moments; VAE prior-generation moments',
        source={name: hashlib.sha256(Path(__file__).parent.joinpath(name).read_bytes()).hexdigest()
                for name in ('2stage_stochastic_time_independent.py', 'utils/helper.py', 'utils/ODEParser.py')})
    previous_training = config.load_record_checkpoint(training_record_path)
    if previous_training is not None and previous_training != training_signature:
        raise RuntimeError('Raw-training implementation changed; use a fresh CASE_DIR.')
    if previous_training is None:
        cached = any(Path(save_dir).glob('*.pth')) or any(training_record_path.parent.glob('second_stage_*_independent/*.npy'))
        if cached:
            raise RuntimeError('Existing Stage-II files predate corrected raw training; use a fresh CASE_DIR to preserve legacy results.')
        config.save_record_checkpoint(training_record_path, training_signature)
        config.write_record(training_record_path.with_name('raw_training_record.txt'), training_signature)

if choice == '1':
    print("\n[INFO] Training everything in second stage...")
    # Keep the same samples, neighbors and solver steps on a memory-limited Mac.
    # CPU working batches limit memory; every selected ODE target is computed.
    low_memory_ode = bool(args.CASE_DIR and (device.type == 'cpu' or os.environ.get('DISCUSSION3_LOW_MEMORY') == '1'))
    
    # Add noise level selection
    print("\n" + "="*60)
    print(f"NOISE LEVEL SELECTION for {args.NOISE_LEVEL}")
    print("="*60)
    # Set up common directory for shared files
    independent_save_dir = os.path.join(model_PATH, f'noise_{args.NOISE_LEVEL}', f'second_stage_{args.RESIDUAL_SAMPLES}_independent')
    os.makedirs(independent_save_dir, exist_ok=True)
    print(f'[INFO] Using independent save directory for independent files: {independent_save_dir}')
   
    if not os.path.exists(dataset_path):
        raise RuntimeError('[ERROR] data has not been generated, you should run the first_stage_deterministic.py first')
    else:
        print('[SUCCESS] data has already been generated in this folder. Now you can train the following.')
        pass
    data = np.load(dataset_path)
    dt = 0.01

    # If a full independent-stage cache exists, skip residue / FAISS / neighbor gather / ODE_solver_chunk.
    _choice1_cache_files = (
        'residual_cov_truth.npy',
        'select_row_indices.npy',
        'short_indices.npy',
        'u_short.npy',
        'residuals_short.npy',
        'ZT_Solution.npy',
        'ODE_Solution.npy',
    )
    _choice1_cache_paths = [os.path.join(independent_save_dir, f) for f in _choice1_cache_files]
    choice1_cache_ready = all(os.path.isfile(p) for p in _choice1_cache_paths)

    if choice1_cache_ready:
        print(
            '[INFO] Found complete independent-stage cache; skipping residue generation, '
            'FAISS indexing, neighbor batches, and ODE_solver_chunk.'
        )
        print('[INFO] Files:', ', '.join(_choice1_cache_files))
        ODE_Solution = np.load(os.path.join(independent_save_dir, 'ODE_Solution.npy'))
        ZT_Solution = np.load(os.path.join(independent_save_dir, 'ZT_Solution.npy'))
    else:
        def learned_model_wrapper(x):
            return FEX_model_learned(
                x,
                model_name=args.Model,
                params_name=args.params_name,
                noise_level=args.NOISE_LEVEL,
                device=device,
            )

        def learned_model_with_force_wrapper(x):
            return FEX_with_force_model_learned(
                x,
                model_name=args.Model,
                params_name=args.params_name,
                noise_level=args.NOISE_LEVEL,
                device=device,
            )

        if args.params_name in ['equipart', 'cascade', 'dual_cascade', 'random_cascade', 'perturbed_cascade']:
            residuals, u_current, residual_cov_truth = generate_euler_residue(learned_model_wrapper, data, dt)
        elif args.params_name in ['periodic_cascade', 'random_cascade_deterministic']:
            residuals, u_current, residual_cov_truth = generate_euler_residue(learned_model_with_force_wrapper, data, dt)
        else:
            raise ValueError(f"Unsupported params_name for residue generation: {args.params_name}")
        print(f'[INFO] the residual shape is {residuals.shape},the state of dyamics is {u_current.shape}')
        np.save(os.path.join(independent_save_dir,'residual_cov_truth.npy'), residual_cov_truth)
        print(f'[INFO] the residual shape is {residuals.shape},the state of dyamics is {u_current.shape}')

        # Use original data structure to preserve proper indexing
        residuals_current_train = residuals[:300,:,:].copy()  # Shape: (MC_samples, 3, 1000)
        u_current_train = u_current[:300,:,:].copy()  # Shape: (MC_samples, 3, 1000)
        del residuals, u_current

        # Flatten while preserving trajectory structure
        residuals_train_flat = flatten_trajectory_samples(residuals_current_train)  # Shape: (MC_samples*1000, 3)
        # Scale residuals with scaler (per-dimension) like 2stage_stochastic_time_dependent.py / generate_second_step
        scaler = np.ones(3) * args.DIFF_SCALE
        residuals_train_flat = residuals_train_flat * scaler
        u_current_train_flat = flatten_trajectory_samples(u_current_train)  # Shape: (MC_samples*1000, 3)

        print(f'[INFO] the residual shape is {residuals_train_flat.shape},the state of dyamics is {u_current_train_flat.shape}')
        train_size = 100000
        short_size = 2048
        it_size_utrain = 2000

        it_n_index = train_size // it_size_utrain
        print(f'[INFO] the train size is {train_size}; the short size is {short_size}; the it_size_utrain is {it_size_utrain}; the it_n_index is {it_n_index}')
        select_row_indices = np.random.permutation(residuals_train_flat.shape[0])[:train_size]
        u_train = u_current_train_flat[select_row_indices]
        residuals_train = residuals_train_flat[select_row_indices]
        print(f'[INFO] u_train shape is {u_train.shape}')
        # Use u_train as the reference set to ensure proper indexing
        if not os.path.exists(os.path.join(independent_save_dir,'indices_uint32.npy')):
            search_options = (dict(sample_batch_size=len(u_current_train_flat),
                                   compute_mode='donot_use_mm_for_euclid_dist')
                              if low_memory_ode else {})
            indices = process_chunk_faiss_cpu(it_n_index, it_size_utrain, short_size, u_current_train_flat, u_train, train_size,3,
                                              **search_options)
            print(f'[INFO] neighbor index shape {indices.shape} dtype {indices.dtype}')
            #indices = indices.astype(np.uint32)
            #np.save(os.path.join(independent_save_dir, "indices_uint32.npy"), indices)
            #print("[INFO] indices saved:", indices.shape, indices.dtype)
        #else:
        #    indices = np.load(os.path.join(independent_save_dir, "indices_uint32.npy"))
        n_train, k = indices.shape
        u_dim = u_current_train_flat.shape[1]

        def release_memmap_pages(array):
            """Drop cached pages so an 8 GB job can write the neighbor tables."""
            if not isinstance(array, np.memmap):
                return
            array.flush()
            mapped = getattr(array, '_mmap', None)
            if mapped is None:
                return
            # Some Python mmap objects on HPC builds do not expose fileno().
            fileno = getattr(mapped, 'fileno', None)
            if callable(fileno):
                try:
                    os.posix_fadvise(fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except (AttributeError, OSError, ValueError):
                    pass

        # These two tables are about 5 GB each. On the cluster filesystem a memory
        # map that exceeds the job limit dies with SIGBUS, so keep them on node-local scratch.
        memmap_dir = independent_save_dir
        if low_memory_ode:
            memmap_dir = os.environ.get('SLURM_TMPDIR') or os.environ.get('TMPDIR') or independent_save_dir
            os.makedirs(memmap_dir, exist_ok=True)
            print(f'[INFO] Neighbor tables on scratch: {memmap_dir}')

        if residuals_train_flat.ndim == 1:
            z_short = np.empty((n_train, k), dtype=residuals_train_flat.dtype)
        else:
            z_dim = residuals_train_flat.shape[1]
            shape = (n_train, k, z_dim)
            z_short = (np.lib.format.open_memmap(os.path.join(memmap_dir, 'residuals_short.npy'),
                       mode='w+', dtype=residuals_train_flat.dtype, shape=shape)
                       if low_memory_ode else np.empty(shape, dtype=residuals_train_flat.dtype))

        shape = (n_train, k, u_dim)
        u_short = (np.lib.format.open_memmap(os.path.join(memmap_dir, 'u_short.npy'),
                   mode='w+', dtype=u_current_train_flat.dtype, shape=shape)
                   if low_memory_ode else np.empty(shape, dtype=u_current_train_flat.dtype))

        batch_rows = 10   # try 50 / 100 / 200

        for start in range(0, n_train, batch_rows):
            end = min(start + batch_rows, n_train)
            idx_batch = indices[start:end]

            u_short_batch = u_current_train_flat[idx_batch]
            z_short_batch = residuals_train_flat[idx_batch]

            u_short[start:end] = u_short_batch
            z_short[start:end] = z_short_batch

            if low_memory_ode and (end % 2000 == 0 or end == n_train):
                release_memmap_pages(u_short)
                release_memmap_pages(z_short)
                print(f'[INFO] saved neighbor rows {end}/{n_train}', flush=True)

            del u_short_batch, z_short_batch

        print(f'[INFO] u_short shape is {u_short.shape}, z_short shape is {z_short.shape}')
        #===================================================================================
        if not os.path.exists(os.path.join(independent_save_dir,'ODE_Solution.npy')) and not os.path.exists(os.path.join(independent_save_dir,'ZT_Solution.npy')):
            ZT_Solution = np.random.randn(train_size,3)
            ODE_Solution = np.zeros((train_size,3))
            processed_rows = train_size
            it_size = min(train_size, 5000 if low_memory_ode else 60000)
            it_n = (processed_rows + it_size - 1) // it_size
            print(f'[INFO] TFDM ODE coverage: {processed_rows}/{train_size}; all selected targets computed.')
            ODEsolver_time_steps = 2000
            completed_rows = 0
            if low_memory_ode:
                import hashlib
                progress_dir = Path(independent_save_dir)
                progress_path = progress_dir / 'ode_progress.pt'
                partial_path = progress_dir / 'ODE_partial.npy'
                data_stat = Path(dataset_path).stat()
                ode_signature = dict(
                    training_version=2, seed=args.SEED, case=args.params_name, diff_scale=args.DIFF_SCALE,
                    dataset=(str(Path(dataset_path).resolve()), data_stat.st_size, data_stat.st_mtime_ns),
                    expression=hashlib.sha256((Path(model_PATH)/f'noise_{args.NOISE_LEVEL}'/'deter1000/final_expressions.txt').read_bytes()).hexdigest(),
                    initial_targets=hashlib.sha256(ZT_Solution.tobytes()).hexdigest(),
                    selected_rows=hashlib.sha256(select_row_indices.tobytes()).hexdigest(),
                    solver=hashlib.sha256(Path(__file__).with_name('utils').joinpath('ODEParser.py').read_bytes()).hexdigest(),
                    train_size=train_size, neighbors=short_size, steps=ODEsolver_time_steps,
                    processed_rows=processed_rows, batch_rows=it_size,
                )
                progress = config.load_record_checkpoint(progress_path)
                if progress is not None:
                    if progress.get('signature') != ode_signature:
                        raise RuntimeError('TFDM partial ODE inputs changed; archive the partial checkpoint before rerunning.')
                    if not partial_path.is_file() or hashlib.sha256(partial_path.read_bytes()).hexdigest() != progress['sha256']:
                        raise RuntimeError('TFDM partial ODE checkpoint is missing or damaged.')
                    completed_rows = progress['completed_rows']
                    if not 0 <= completed_rows <= processed_rows or (completed_rows != processed_rows and completed_rows % it_size):
                        raise RuntimeError('Invalid TFDM completed-row checkpoint.')
                    ODE_Solution = np.load(partial_path, allow_pickle=False)
                    if ODE_Solution.shape != ZT_Solution.shape or not np.isfinite(ODE_Solution).all() or np.any(ODE_Solution[completed_rows:]):
                        raise RuntimeError('Invalid TFDM partial target array.')
                    print(f'[INFO] Resuming TFDM ODE targets at row {completed_rows}/{processed_rows}.')
            torch.cuda.empty_cache()
            for jj in range(it_n):
                start_indx = jj*it_size
                end_idx = min((jj+1)*it_size,processed_rows)
                if end_idx <= completed_rows:
                    continue
                print(f'[INFO] the start index is {start_indx}, the end index is {end_idx}')
                it_ZT =torch.tensor(ZT_Solution[start_indx:end_idx,:],dtype=torch.float32,device=device)
                it_u0 = torch.tensor(u_train[start_indx:end_idx,:],dtype=torch.float32,device=device)

                u_mini_batch = torch.tensor(np.array(u_short[start_indx:end_idx], copy=True)).to(device)
                z_mini_batch = torch.tensor(np.array(z_short[start_indx:end_idx], copy=True)).to(device)
                if low_memory_ode:
                    release_memmap_pages(u_short)
                    release_memmap_pages(z_short)
                ODE_Solution[start_indx:end_idx,:] = ODE_solver_chunk(it_ZT,u_mini_batch,z_mini_batch,it_u0,ODEsolver_time_steps).to('cpu').detach().numpy()
                del u_mini_batch, z_mini_batch
                if low_memory_ode:
                    temporary = partial_path.with_suffix('.tmp.npy')
                    np.save(temporary, ODE_Solution)
                    os.replace(temporary, partial_path)
                    progress = dict(signature=ode_signature, completed_rows=end_idx,
                                    sha256=hashlib.sha256(partial_path.read_bytes()).hexdigest())
                    config.save_record_checkpoint(progress_path, progress)
                    config.write_record(progress_dir/'ode_progress.txt', progress)
                    print(f'[INFO] Saved TFDM ODE progress: {end_idx}/{processed_rows} rows.', flush=True)
                if jj % 5==0:
                    print(f'[INFO] the {jj}th iteration is done')

            print(f'[INFO] the ODE solution shape is: {ODE_Solution.shape}')
            np.save(os.path.join(independent_save_dir, "ODE_Solution.npy"), ODE_Solution)
            np.save(os.path.join(independent_save_dir, "ZT_Solution.npy"), ZT_Solution)
            if low_memory_ode:
                u_short.flush()
                z_short.flush()
            else:
                np.save(os.path.join(independent_save_dir, "u_short.npy"), u_short)
                np.save(os.path.join(independent_save_dir, "residuals_short.npy"), z_short)
            np.save(os.path.join(independent_save_dir, "select_row_indices.npy"), select_row_indices)
            np.save(os.path.join(independent_save_dir, "short_indices.npy"), indices)
        else:
            print('[INFO] the ODE solution has already been generated, skip the generation process.')
            ODE_Solution = np.load(os.path.join(independent_save_dir, "ODE_Solution.npy"))
            ZT_Solution = np.load(os.path.join(independent_save_dir, "ZT_Solution.npy"))
    
    is_finite_ODE_Solution = np.isfinite(ODE_Solution) &~np.isnan(ODE_Solution)
    print(f'[INFO] the number of finite ODE solution is {np.sum(is_finite_ODE_Solution)}')
    ZT_filtered = ZT_Solution[is_finite_ODE_Solution.all(axis=1)]
    ODE_filtered = ODE_Solution[is_finite_ODE_Solution.all(axis=1)]
    print(f'[INFO] the shape of filtered ZT solution is {ZT_filtered.shape}, the shape of filtered ODE solution is {ODE_filtered.shape}')
    print("\n")
    indices_filtered = np.random.permutation(ZT_filtered.shape[0])
    ZT_shuffled = ZT_filtered[indices_filtered]
    ODE_shuffled = ODE_filtered[indices_filtered]
    print(f'[INFO] the shape of shuffled ZT solution is {ZT_shuffled.shape}, the shape of shuffled ODE solution is {ODE_shuffled.shape}')
    NTrain = int(ZT_filtered.shape[0]*0.8)
    NTest = int(ZT_filtered.shape[0]*0.2)
    if not os.path.exists(os.path.join(independent_save_dir,'data_inference.pt')):
        
        ZT_mean = np.mean(ZT_shuffled,axis=0,keepdims=True)
        ZT_std = np.std(ZT_shuffled,axis=0,keepdims=True)
        ODE_mean = np.mean(ODE_shuffled,axis=0,keepdims=True)
        ODE_std = np.std(ODE_shuffled,axis=0,keepdims=True)

        ZT_normalized = (ZT_shuffled - ZT_mean) / ZT_std
        ODE_normalized = (ODE_shuffled - ODE_mean) / ODE_std
        # convert data to a tensor
        ZT_normalized = torch.tensor(ZT_normalized,dtype=torch.float32,device=device)
        ODE_normalized = torch.tensor(ODE_normalized,dtype=torch.float32,device=device)
        ZT_mean = torch.tensor(ZT_mean,dtype=torch.float32,device=device)
        ZT_std = torch.tensor(ZT_std,dtype=torch.float32,device=device)
        ODE_mean = torch.tensor(ODE_mean,dtype=torch.float32,device=device)
        ODE_std = torch.tensor(ODE_std,dtype=torch.float32,device=device)
        dataname = os.path.join(independent_save_dir,'data_inference.pt')
        torch.save({'ZT_mean':ZT_mean,
                 'ZT_std':ZT_std,
                 'ODE_mean':ODE_mean,
                 'ODE_std':ODE_std,
                 'diff_scale':args.DIFF_SCALE,
        },dataname)
    else:
        print('[INFO] the data_inference has already been generated, skip the generation process.')
        dataname = os.path.join(independent_save_dir,'data_inference.pt')
        data_inference = torch.load(dataname)
        ZT_mean = data_inference['ZT_mean']
        ZT_std = data_inference['ZT_std']
        ODE_mean = data_inference['ODE_mean']
        ODE_std = data_inference['ODE_std']
        diff_scale = data_inference['diff_scale']
        ZT_shuffled = torch.tensor(ZT_shuffled,dtype=torch.float32,device=device)
        ODE_shuffled = torch.tensor(ODE_shuffled,dtype=torch.float32,device=device)
        ZT_normalized = (ZT_shuffled - ZT_mean) / ZT_std
        ODE_normalized = (ODE_shuffled - ODE_mean) / ODE_std
        
       
    ZT_train_normal = ZT_normalized[:NTrain,:]
    ODE_train_normal = ODE_normalized[:NTrain,:]
    ZT_test_normal = ZT_normalized[NTrain:,:]
    ODE_test_normal = ODE_normalized[NTrain:,:]

    if not os.path.exists(os.path.join(save_dir,'Neural_Network.pth')):
        learning_rate = 0.01
        Neural_Network = FN_Net(3,3,50).to(device)
        Neural_Network.zero_grad()
        optimizer = torch.optim.Adam(Neural_Network.parameters(), lr=learning_rate, weight_decay=1e-6)
        criterion = torch.nn.MSELoss()
        best_valid_err = 5.0
        n_iter = 2000
        for j in range(n_iter):
            optimizer.zero_grad()
            pred = Neural_Network(ZT_train_normal)
            loss = criterion(pred,ODE_train_normal)
            loss.backward()
            optimizer.step()
            pred1 = Neural_Network(ZT_test_normal)
            valid_loss = criterion(pred1,ODE_test_normal)
            if valid_loss < best_valid_err:
                Neural_Network.update_best()
                best_valid_err = valid_loss
            if j%100 == 0:
                print(f'epoch is {j+1}; loss is {loss}; valid loss is {valid_loss}')
        
        Neural_Network.final_update()
        Neural_Network_path = os.path.join(save_dir,'Neural_Network.pth')
        torch.save(Neural_Network.state_dict(),Neural_Network_path)
    else:
        print('[INFO] the Neural_Network has already been trained, skip the training process.')
        Neural_Network_path = os.path.join(save_dir,'Neural_Network.pth')
        Neural_Network = FN_Net(3,3,50).to(device)
        Neural_Network.load_state_dict(torch.load(Neural_Network_path))
        print("[SUCCESS] the Neural_Network has been loaded successfully")
        
    print("[SUCCESS] the Neural_Network has been trained successfully")
    print("[SUCESS] you may run choice 4 to generate the prediction results.")
elif choice == '2':
    print("\n[INFO] Training ResidualVAE (encoder q(z|R), reparam sample, decoder p(R|z))...")
    independent_save_dir = os.path.join(model_PATH, f'noise_{args.NOISE_LEVEL}', f'second_stage_{args.RESIDUAL_SAMPLES}_independent')
    os.makedirs(independent_save_dir, exist_ok=True)
    print(f'[INFO] Using independent save directory for VAE: {independent_save_dir}')

    data_path = dataset_path
    if not os.path.exists(data_path):
        raise RuntimeError('[ERROR] data has not been generated, you should run the first_stage_deterministic.py first')
    data = np.load(data_path)
    dt = 0.01

    def learned_model_wrapper(x):
        return FEX_model_learned(
            x,
            model_name=args.Model,
            params_name=args.params_name,
            noise_level=args.NOISE_LEVEL,
            device=device,
        )

    def learned_model_with_force_wrapper(x):
        return FEX_with_force_model_learned(
            x,
            model_name=args.Model,
            params_name=args.params_name,
            noise_level=args.NOISE_LEVEL,
            device=device,
        )

    if args.params_name in ['equipart', 'cascade', 'dual_cascade', 'random_cascade', 'perturbed_cascade']:
        residuals, u_current, residual_cov_truth = generate_euler_residue(learned_model_wrapper, data, dt)
    elif args.params_name in ['periodic_cascade', 'random_cascade_deterministic']:
        residuals, u_current, residual_cov_truth = generate_euler_residue(learned_model_with_force_wrapper, data, dt)
    else:
        raise ValueError(f"Unsupported params_name for residue generation: {args.params_name}")

    # Use first 300 trajectories for building a residual dataset.
    residuals_current_train = residuals[:300, :, :]  # (MC_samples, 3, time_steps)
    residuals_train_flat = flatten_trajectory_samples(residuals_current_train)  # (MC_samples*time_steps, 3)
    scaler = np.ones(3) * args.DIFF_SCALE
    residuals_train_flat = residuals_train_flat * scaler

    train_size = 100000
    select_row_indices = np.random.permutation(residuals_train_flat.shape[0])[:train_size]
    residuals_train = residuals_train_flat[select_row_indices]  # (train_size, 3)

    perm = np.random.permutation(train_size)
    RES_shuffled = residuals_train[perm]

    NTrain = int(train_size * 0.8)
    RES_train = RES_shuffled[:NTrain, :]
    RES_test = RES_shuffled[NTrain:, :]
    NTest = len(RES_test)

    RES_mean = np.mean(RES_shuffled, axis=0, keepdims=True)
    RES_std = np.std(RES_shuffled, axis=0, keepdims=True)
    RES_std = np.maximum(RES_std, 1e-12)

    RES_train_normal = torch.tensor((RES_train - RES_mean) / RES_std, dtype=torch.float32, device=device)
    RES_test_normal = torch.tensor((RES_test - RES_mean) / RES_std, dtype=torch.float32, device=device)
    RES_mean_t = torch.tensor(RES_mean, dtype=torch.float32, device=device)
    RES_std_t = torch.tensor(RES_std, dtype=torch.float32, device=device)

    vae_path = os.path.join(save_dir, 'ResidualVAE.pth')
    latent_dim = 8
    hid_dim = 50
    beta_kl = 1e-3
    alpha_mean = 1.0  # reconstruction (normalized R)
    alpha_var = 0.1  # Prior-generation mean/second moments matched to observed residuals.
    n_iter = 2000

    vae = ResidualVAE(3, 3, latent_dim=latent_dim, hid_dim=hid_dim).to(device)
    optimizer = torch.optim.Adam(vae.parameters(), lr=0.01, weight_decay=1e-6)
    mse = nn.MSELoss()
    physical_scale = float(args.DIFF_SCALE)
    target_phys = (RES_train_normal * RES_std_t + RES_mean_t) / physical_scale
    target_mean = target_phys.mean(0, keepdim=True)
    target_gram = (target_phys.T @ target_phys) / (NTrain * dt)
    target_val_phys = (RES_test_normal * RES_std_t + RES_mean_t) / physical_scale
    target_val_mean = target_val_phys.mean(0, keepdim=True)
    target_val_gram = (target_val_phys.T @ target_val_phys) / (NTest * dt)
    physical_std = RES_std_t / physical_scale
    prior_val_generator = torch.Generator(device=device).manual_seed(args.SEED + 1)
    prior_val_z = torch.randn(NTest, latent_dim, generator=prior_val_generator, device=device)

    best_valid_err = float('inf')
    best_state = None

    for j in range(n_iter):
        vae.train()
        optimizer.zero_grad()

        r_hat, mu, logvar = vae(RES_train_normal)
        recon_loss = mse(r_hat, RES_train_normal)
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        prior_r_hat = vae.decode(torch.randn(NTrain, latent_dim, device=device))
        pred_phys = (prior_r_hat * RES_std_t + RES_mean_t) / physical_scale
        gram = (pred_phys.T @ pred_phys) / (pred_phys.shape[0] * dt)
        gram_loss = mse(gram, target_gram) + mse(pred_phys.mean(0, keepdim=True) / physical_std,
                                               target_mean / physical_std)

        loss = alpha_mean * recon_loss + alpha_var * gram_loss + beta_kl * kl_loss
        loss.backward()
        optimizer.step()

        vae.eval()
        with torch.no_grad():
            r_hat_val, mu_val, logvar_val = vae(RES_test_normal)
            recon_val = mse(r_hat_val, RES_test_normal)
            kl_val = -0.5 * torch.mean(1 + logvar_val - mu_val.pow(2) - logvar_val.exp())
            prior_r_hat_val = vae.decode(prior_val_z)
            pred_phys_val = (prior_r_hat_val * RES_std_t + RES_mean_t) / physical_scale
            gram_val = (pred_phys_val.T @ pred_phys_val) / (pred_phys_val.shape[0] * dt)
            gram_val_loss = mse(gram_val, target_val_gram) + mse(pred_phys_val.mean(0, keepdim=True) / physical_std,
                                                               target_val_mean / physical_std)
            valid_loss = alpha_mean * recon_val + alpha_var * gram_val_loss + beta_kl * kl_val

        if valid_loss.item() < best_valid_err:
            best_valid_err = valid_loss.item()
            best_state = {k: v.detach().cpu().clone() for k, v in vae.state_dict().items()}

        if j % 100 == 0:
            print(
                f'[VAE] epoch {j+1}; recon={recon_loss.item():.6f}; gram={gram_loss.item():.6f}; '
                f'kl={kl_loss.item():.6f}; valid={valid_loss.item():.6f}'
            )

    if best_state is not None:
        vae.load_state_dict(best_state)

    os.makedirs(save_dir, exist_ok=True)
    torch.save(vae.state_dict(), vae_path)
    print(f'[VAE] Saved to: {vae_path}')

    # Rollout: z ~ N(0,I), decode, denormalize with RES_* (see choice 4).
    vae_stats_path = os.path.join(independent_save_dir, 'data_inference_vae.pt')
    torch.save(
        {
            'RES_mean': torch.tensor(RES_mean, dtype=torch.float32),
            'RES_std': torch.tensor(RES_std, dtype=torch.float32),
            'diff_scale': args.DIFF_SCALE,
            'latent_dim': latent_dim,
            'vae_format': 2,
        },
        vae_stats_path,
    )
    print(f'[VAE] Saved stats to: {vae_stats_path}')
elif choice == '3':
    print("\n[INFO] Training SRAN / Residual NN (Gaussian z(3) -> residual)...")
    independent_save_dir = os.path.join(model_PATH, f'noise_{args.NOISE_LEVEL}', f'second_stage_{args.RESIDUAL_SAMPLES}_independent')
    os.makedirs(independent_save_dir, exist_ok=True)
    print(f'[INFO] Using independent save directory: {independent_save_dir}')

    data_path = dataset_path
    if not os.path.exists(data_path):
        raise RuntimeError('[ERROR] data has not been generated, you should run the first_stage_deterministic.py first')
    data = np.load(data_path)
    dt = 0.01

    def learned_model_wrapper(x):
        return FEX_model_learned(
            x,
            model_name=args.Model,
            params_name=args.params_name,
            noise_level=args.NOISE_LEVEL,
            device=device,
        )

    def learned_model_with_force_wrapper(x):
        return FEX_with_force_model_learned(
            x,
            model_name=args.Model,
            params_name=args.params_name,
            noise_level=args.NOISE_LEVEL,
            device=device,
        )

    if args.params_name in ['equipart', 'cascade', 'dual_cascade', 'random_cascade', 'perturbed_cascade']:
        residuals, _, _ = generate_euler_residue(learned_model_wrapper, data, dt)
    elif args.params_name in ['periodic_cascade', 'random_cascade_deterministic']:
        residuals, _, _ = generate_euler_residue(learned_model_with_force_wrapper, data, dt)
    else:
        raise ValueError(f"Unsupported params_name for residue generation: {args.params_name}")

    # Build paired dataset: input Gaussian z ~ N(0, I), target residual increment r(t).
    if residuals.ndim != 3:
        raise RuntimeError(f"[ERROR] Unexpected residuals shape: {residuals.shape}")

    if residuals.shape[1] == 3:
        r_flat = residuals.transpose(0, 2, 1).reshape(-1, 3)
    elif residuals.shape[2] == 3:
        r_flat = residuals.reshape(-1, 3)
    else:
        raise RuntimeError(f"[ERROR] residuals must contain 3 components, got shape {residuals.shape}")

    n_use = min(100000, r_flat.shape[0])
    sel = np.random.permutation(r_flat.shape[0])[:n_use]
    U_data = np.random.randn(n_use, 3).astype(np.float32)
    R_data = r_flat[sel].astype(np.float32)

    # Match directions as well as radii while preserving the empirical residual distribution.
    R_data = pair_gaussian_residuals(U_data, R_data)

    # Normalization stats for inference.
    U_mean = np.mean(U_data, axis=0, keepdims=True)
    U_std = np.std(U_data, axis=0, keepdims=True)
    R_mean = np.mean(R_data, axis=0, keepdims=True)
    R_std = np.std(R_data, axis=0, keepdims=True)
    U_std = np.maximum(U_std, 1e-12)
    R_std = np.maximum(R_std, 1e-12)

    perm = np.random.permutation(n_use)
    U_data = U_data[perm]
    R_data = R_data[perm]
    n_train = int(0.8 * n_use)
    U_train = U_data[:n_train]
    R_train = R_data[:n_train]
    U_test = U_data[n_train:]
    R_test = R_data[n_train:]

    U_train_n = torch.tensor((U_train - U_mean) / U_std, dtype=torch.float32, device=device)
    R_train_n = torch.tensor((R_train - R_mean) / R_std, dtype=torch.float32, device=device)
    U_test_n = torch.tensor((U_test - U_mean) / U_std, dtype=torch.float32, device=device)
    R_test_n = torch.tensor((R_test - R_mean) / R_std, dtype=torch.float32, device=device)
    R_mean_t = torch.tensor(R_mean, dtype=torch.float32, device=device)
    R_std_t = torch.tensor(R_std, dtype=torch.float32, device=device)

    residual_nn_path = os.path.join(save_dir, 'Residual_Network.pth')
    residual_stats_path = os.path.join(independent_save_dir, 'data_inference_residual.pt')

    if not os.path.exists(residual_nn_path):
        model = FN_Net(3, 3, 50).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-6)
        mse = nn.MSELoss()
        lambda_id = 0.1
        n_iter = 2000
        best_valid = float('inf')
        best_state = None
        target_phys = R_train_n * R_std_t + R_mean_t
        target_gram = (target_phys.T @ target_phys) / (len(target_phys) * dt)
        target_val_phys = R_test_n * R_std_t + R_mean_t
        target_val_gram = (target_val_phys.T @ target_val_phys) / (len(target_val_phys) * dt)

        for ep in range(n_iter):
            optimizer.zero_grad()
            pred_n = model(U_train_n)
            pred_phys = pred_n * R_std_t + R_mean_t

            # Supervised residual fit + empirical second-moment regularization.
            fit_loss = mse(pred_n, R_train_n)
            gram = (pred_phys.T @ pred_phys) / (pred_phys.shape[0] * dt)
            id_loss = mse(gram, target_gram)
            loss = fit_loss + lambda_id * id_loss

            loss.backward()
            optimizer.step()

            with torch.no_grad():
                pred_n_val = model(U_test_n)
                pred_phys_val = pred_n_val * R_std_t + R_mean_t
                fit_val = mse(pred_n_val, R_test_n)
                gram_val = (pred_phys_val.T @ pred_phys_val) / (pred_phys_val.shape[0] * dt)
                id_val = mse(gram_val, target_val_gram)
                valid_loss = fit_val + lambda_id * id_val

            if valid_loss.item() < best_valid:
                best_valid = valid_loss.item()
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if ep % 100 == 0:
                print(
                    f"[ResidualNN] epoch {ep+1}; fit={fit_loss.item():.6f}; "
                    f"id={id_loss.item():.6f}; valid={valid_loss.item():.6f}"
                )

        if best_state is not None:
            model.load_state_dict(best_state)
        torch.save(model.state_dict(), residual_nn_path)
        print(f"[ResidualNN] Saved model to: {residual_nn_path}")
    else:
        print('[INFO] Residual_Network already exists, skip training.')

    torch.save(
        {
            'U_mean': torch.tensor(U_mean, dtype=torch.float32),
            'U_std': torch.tensor(U_std, dtype=torch.float32),
            'RES_mean': torch.tensor(R_mean, dtype=torch.float32),
            'RES_std': torch.tensor(R_std, dtype=torch.float32),
            'diff_scale': 1.0,
        },
        residual_stats_path,
    )
    print(f"[ResidualNN] Saved stats to: {residual_stats_path}")
elif choice == '4':
    print("\n[INFO] Skipping training and generating prediction results...")
     # Add comprehensive testing section
    print("\n" + "="*60)
    print("COMPREHENSIVE TRAJECTORY TESTING FOR BOTH MODELS")
    print("="*60)
    
    print("\n[INFO] Running comprehensive trajectory testing...")
    m0,var0 = MC_triad_initial_value()
    params = params_init(args.params_name, perturb_epsilon=args.PERTURB_EPSILON)
    if args.params_name in ['periodic_cascade', 'random_cascade_deterministic']:
        FEX_model_check = FEX_with_force_model_learned
    else:
        FEX_model_check = FEX_model_learned

    L = params['L']
    G = params['G']
    B = params['B']
    
    TIME_AMOUNT = 20
    dt = 0.01
    NPATH = 5000
    initial_state = np.random.normal(loc=m0, scale=np.sqrt(var0), size=(NPATH, 3))    
    x_pred_initial = torch.ones(NPATH, 3).to(device,dtype=torch.float32) * torch.tensor(m0).to(device,dtype=torch.float32)
    scaler = args.DIFF_SCALE
    
    Nt_eval = int(TIME_AMOUNT / dt)
    # Use the forcing/noise scaling defined by `params_init`.
    # For example, `dual_cascade` has a *constant* forcing tmM = [0, -1, 1],
    # so hard-coding tmM=0 breaks the deterministic mean balance.
    tmM = build_tmM_eval(Nt_eval, params, args.params_name)
    tmS = np.zeros(Nt_eval, dtype=np.float32)
    if 'tmS' in params and params['tmS'] is not None:
        tmS_src = np.asarray(params['tmS'], dtype=np.float32)
        if tmS_src.shape[0] == Nt_eval:
            tmS = tmS_src
        else:
            reps = int(np.ceil(Nt_eval / tmS_src.shape[0]))
            tmS = np.tile(tmS_src, reps)[:Nt_eval]
    mean_state_pred = np.zeros((3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    mean_state_record = np.zeros((3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    mean_state_record[:, 0] = np.mean(initial_state, axis=0)
    mean_state_pred[:, 0] = np.mean(initial_state, axis=0)

    # Add separate mean arrays for single and ensemble
    mean_state_single = np.zeros((3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    mean_state_single[:, 0] = np.mean(initial_state, axis=0)
    mean_state_ensemble = np.zeros((3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    mean_state_ensemble[:, 0] = np.mean(initial_state, axis=0)
    mean_state_tfdm = np.zeros((3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    mean_state_vae = np.zeros((3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    mean_state_tfdm[:, 0] = np.mean(initial_state, axis=0)
    mean_state_vae[:, 0] = np.mean(initial_state, axis=0)

    cov_state_pred = np.zeros((3, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    cov_state_record = np.zeros((3, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    cov_state_record[:, :, 0] = np.cov(initial_state, rowvar=False)
    cov_state_pred[:, :, 0] = np.cov(initial_state, rowvar=False)

    # Add separate covariance arrays for single and ensemble
    cov_state_single = np.zeros((3, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    cov_state_single[:, :, 0] = np.cov(initial_state, rowvar=False)
    cov_state_ensemble = np.zeros((3, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    cov_state_ensemble[:, :, 0] = np.cov(initial_state, rowvar=False)
    cov_state_tfdm = np.zeros((3, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    cov_state_vae = np.zeros((3, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    cov_state_tfdm[:, :, 0] = np.cov(initial_state, rowvar=False)
    cov_state_vae[:, :, 0] = np.cov(initial_state, rowvar=False)

    u_all = np.zeros((NPATH, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    u_all[:,:,0] = initial_state
    u_pred_all = np.zeros((NPATH, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    u_pred_all[:,:,0] = initial_state

    # Add separate arrays for single and ensemble predictions
    u_pred_single = np.zeros((NPATH, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    u_pred_single[:,:,0] = initial_state
    u_pred_ensemble = np.zeros((NPATH, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    u_pred_ensemble[:,:,0] = initial_state
    u_pred_tfdm = np.zeros((NPATH, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    u_pred_vae = np.zeros((NPATH, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    u_pred_tfdm[:, :, 0] = initial_state
    u_pred_vae[:, :, 0] = initial_state

    moment3_state_record = np.zeros((3, 3, 3,int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    moment3_state_pred = np.zeros((3, 3, 3,int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    moment3_state_single = np.zeros((3, 3, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    moment3_state_tfdm = np.zeros((3, 3, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    moment3_state_vae = np.zeros((3, 3, 3, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    moment3_first,_ = compute_third_order_moments(initial_state)
    moment3_state_record[:,:,:,0] = moment3_first
    moment3_state_pred[:,:,:,0] = moment3_first
    moment3_state_single[:,:,:,0] = moment3_first
    moment3_state_tfdm[:,:,:,0] = moment3_first
    moment3_state_vae[:,:,:,0] = moment3_first

    _nt_m = int(TIME_AMOUNT / dt) + 1
    moment4_state_record = np.zeros((4, _nt_m), dtype=np.float32)
    moment4_state_pred = np.zeros((4, _nt_m), dtype=np.float32)
    moment4_state_single = np.zeros((4, _nt_m), dtype=np.float32)
    moment4_state_tfdm = np.zeros((4, _nt_m), dtype=np.float32)
    moment4_state_vae = np.zeros((4, _nt_m), dtype=np.float32)
    moment5_state_record = np.zeros((4, _nt_m), dtype=np.float32)
    moment5_state_pred = np.zeros((4, _nt_m), dtype=np.float32)
    moment5_state_single = np.zeros((4, _nt_m), dtype=np.float32)
    moment5_state_tfdm = np.zeros((4, _nt_m), dtype=np.float32)
    moment5_state_vae = np.zeros((4, _nt_m), dtype=np.float32)
    moment6_state_record = np.zeros((4, _nt_m), dtype=np.float32)
    moment6_state_pred = np.zeros((4, _nt_m), dtype=np.float32)
    moment6_state_single = np.zeros((4, _nt_m), dtype=np.float32)
    moment6_state_tfdm = np.zeros((4, _nt_m), dtype=np.float32)
    moment6_state_vae = np.zeros((4, _nt_m), dtype=np.float32)
    moment7_state_record = np.zeros((4, _nt_m), dtype=np.float32)
    moment7_state_pred = np.zeros((4, _nt_m), dtype=np.float32)
    moment7_state_single = np.zeros((4, _nt_m), dtype=np.float32)
    moment7_state_tfdm = np.zeros((4, _nt_m), dtype=np.float32)
    moment7_state_vae = np.zeros((4, _nt_m), dtype=np.float32)
    _m4_0 = compute_selected_nth_order_moments(initial_state, MOMENT_4_INDICES)
    _m5_0 = compute_selected_nth_order_moments(initial_state, MOMENT_5_INDICES)
    _m6_0 = compute_selected_nth_order_moments(initial_state, MOMENT_6_INDICES)
    _m7_0 = compute_selected_nth_order_moments(initial_state, MOMENT_7_INDICES)
    for _arr in (
        moment4_state_record,
        moment4_state_pred,
        moment4_state_single,
        moment4_state_tfdm,
        moment4_state_vae,
    ):
        _arr[:, 0] = _m4_0
    for _arr in (
        moment5_state_record,
        moment5_state_pred,
        moment5_state_single,
        moment5_state_tfdm,
        moment5_state_vae,
    ):
        _arr[:, 0] = _m5_0
    for _arr in (
        moment6_state_record,
        moment6_state_pred,
        moment6_state_single,
        moment6_state_tfdm,
        moment6_state_vae,
    ):
        _arr[:, 0] = _m6_0
    for _arr in (
        moment7_state_record,
        moment7_state_pred,
        moment7_state_single,
        moment7_state_tfdm,
        moment7_state_vae,
    ):
        _arr[:, 0] = _m7_0

    Energy_MC_all = np.zeros((4, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    Energy_MC_pred = np.zeros((4, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    Energy_MC_single = np.zeros((4, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    Energy_MC_tfdm = np.zeros((4, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    Energy_MC_vae = np.zeros((4, int(TIME_AMOUNT/dt)+1), dtype=np.float32)

    current_state = initial_state
    current_pred_state = initial_state
    current_pred_state_nn = initial_state.copy()
    current_pred_state_tfdm = initial_state.copy()
    current_pred_state_vae = initial_state.copy()

    Energy_update_record = np.zeros(4, dtype=np.float32)
    Energy_update_pred = np.zeros(4, dtype=np.float32)
    Energy_dyn_record = np.zeros((4, int(TIME_AMOUNT/dt)+1), dtype=np.float32)
    Energy_dyn_pred = np.zeros((4, int(TIME_AMOUNT/dt)+1), dtype=np.float32)

    # At t=0
    Energy_update_pred[:] = [
        0.5 * np.sum(mean_state_pred[:, 0] ** 2) + 0.5 * np.trace(cov_state_pred[:, :, 0]),
        0.5 * (mean_state_pred[0, 0] ** 2 + cov_state_pred[0, 0, 0]),
        0.5 * (mean_state_pred[1, 0] ** 2 + cov_state_pred[1, 1, 0]),
        0.5 * (mean_state_pred[2, 0] ** 2 + cov_state_pred[2, 2, 0]),
    ]
    Energy_dyn_pred[:, 0] = Energy_update_pred
    Energy_MC_single[:, 0] = Energy_update_pred
    Energy_MC_tfdm[:, 0] = Energy_update_pred
    Energy_MC_vae[:, 0] = Energy_update_pred

    Energy_update_record[:] = [
        0.5 * np.sum(mean_state_record[:, 0] ** 2) + 0.5 * np.trace(cov_state_record[:, :, 0]),
        0.5 * (mean_state_record[0, 0] ** 2 + cov_state_record[0, 0, 0]),
        0.5 * (mean_state_record[1, 0] ** 2 + cov_state_record[1, 1, 0]),
        0.5 * (mean_state_record[2, 0] ** 2 + cov_state_record[2, 2, 0]),
    ]
    Energy_dyn_record[:, 0] = Energy_update_record

    # Load neural network models once at the beginning
    print("Loading neural network models...")
    single_models = {}
    single_norms = {}
    ensemble_models = {}
    ensemble_norms = {}

    # Keep exactly the same absolute directory convention as training options.
    # Using relative ../src paths here can silently load mismatched/stale assets.
    noise_str = f'noise_{args.NOISE_LEVEL}'
    save_dir = os.path.join(
        model_PATH,
        noise_str,
        f'second_stage_{args.RESIDUAL_SAMPLES}_constant',
    )
    independent_save_dir = os.path.join(
        model_PATH,
        noise_str,
        f'second_stage_{args.RESIDUAL_SAMPLES}_independent',
    )

    dataname = os.path.join(independent_save_dir, 'data_inference.pt')
    vae_stats_path = os.path.join(independent_save_dir, 'data_inference_vae.pt')
    residual_stats_path = os.path.join(independent_save_dir, 'data_inference_residual.pt')
    nn_path = os.path.join(save_dir, 'Neural_Network.pth')
    vae_path = os.path.join(save_dir, 'ResidualVAE.pth')
    residual_nn_path = os.path.join(save_dir, 'Residual_Network.pth')

    # NN assets (legacy: Gaussian z -> ODE residual)
    has_nn_legacy = os.path.exists(nn_path) and os.path.exists(dataname)
    Neural_Network = None
    ZT_mean_nn = ZT_std_nn = ODE_mean = ODE_std = None
    diff_scale_nn = args.DIFF_SCALE

    if has_nn_legacy:
        print(f"[INFO] Loading Neural_Network from: {nn_path}")
        data_inference = torch.load(dataname, map_location=device)
        ZT_mean_nn = data_inference['ZT_mean'].to(device)
        ZT_std_nn = data_inference['ZT_std'].to(device)
        ODE_mean = data_inference['ODE_mean'].to(device)
        ODE_std = data_inference['ODE_std'].to(device)
        diff_scale_nn = data_inference.get('diff_scale', args.DIFF_SCALE)
        if torch.is_tensor(diff_scale_nn):
            diff_scale_nn = diff_scale_nn.item()

        Neural_Network = FN_Net(3, 3, 50).to(device)
        Neural_Network.load_state_dict(torch.load(nn_path, map_location=device))
        Neural_Network.eval()
    else:
        print("[INFO] Legacy Neural_Network assets not found.")

    # Residual NN assets (new: state u -> residual)
    has_residual_nn = os.path.exists(residual_nn_path) and os.path.exists(residual_stats_path)
    Residual_Network = None
    U_mean_res = U_std_res = RES_mean_res = RES_std_res = None
    diff_scale_res = 1.0
    if has_residual_nn:
        print(f"[INFO] Loading Residual_Network from: {residual_nn_path}")
        residual_stats = torch.load(residual_stats_path, map_location=device)
        U_mean_res = residual_stats['U_mean'].to(device)
        U_std_res = residual_stats['U_std'].to(device)
        RES_mean_res = residual_stats['RES_mean'].to(device)
        RES_std_res = residual_stats['RES_std'].to(device)
        diff_scale_res = residual_stats.get('diff_scale', 1.0)
        if torch.is_tensor(diff_scale_res):
            diff_scale_res = diff_scale_res.item()

        Residual_Network = FN_Net(3, 3, 50).to(device)
        Residual_Network.load_state_dict(torch.load(residual_nn_path, map_location=device))
        Residual_Network.eval()
    else:
        print("[INFO] Residual_Network assets not found.")

    # Legacy selected path prefers the new Residual_Network when available.
    has_nn = has_residual_nn or has_nn_legacy

    # VAE assets
    has_vae = os.path.exists(vae_path) and os.path.exists(vae_stats_path)
    Residual_VAE = None
    ZT_mean_vae = ZT_std_vae = RES_mean = RES_std = None
    diff_scale_vae = args.DIFF_SCALE
    vae_format = 1
    vae_latent_dim = 8

    if has_vae:
        print(f"[INFO] Loading ResidualVAE from: {vae_path}")
        vae_stats = torch.load(vae_stats_path, map_location=device)
        vae_format = int(vae_stats.get('vae_format', 1))
        vae_latent_dim = int(vae_stats.get('latent_dim', 8))
        hid_dim = 50

        Residual_VAE = ResidualVAE(3, 3, latent_dim=vae_latent_dim, hid_dim=hid_dim).to(device)
        Residual_VAE.load_state_dict(torch.load(vae_path, map_location=device))
        Residual_VAE.eval()

        ZT_mean_vae = ZT_std_vae = None
        if vae_format < 2:
            ZT_mean_vae = vae_stats['ZT_mean'].to(device)
            ZT_std_vae = vae_stats['ZT_std'].to(device)
            print("[INFO] VAE stats: legacy format (encoder input = Winc). Retrain choice 2 for encode-R + prior sampling.")
        else:
            print("[INFO] VAE stats: encode R in training; rollout uses z ~ N(0,I) and decoder only.")

        RES_mean = vae_stats['RES_mean'].to(device)
        RES_std = vae_stats['RES_std'].to(device)
        diff_scale_vae = vae_stats.get('diff_scale', args.DIFF_SCALE)
        if torch.is_tensor(diff_scale_vae):
            diff_scale_vae = diff_scale_vae.item()
    else:
        print("[INFO] ResidualVAE assets not found; VAE comparison disabled.")

    if not has_nn and not has_vae:
        raise RuntimeError(
            "[ERROR] No stochastic model available. "
            "Run option 1/2/3 first to train at least one model."
        )

    # Primary model for rollout: prefer VAE when available.
    use_vae = has_vae
    tM = np.zeros((int(TIME_AMOUNT/dt),3), dtype=np.float32)
    ones_mc = np.ones((NPATH, 1), dtype=np.float64)
    L64 = np.asarray(L, dtype=np.float64)
    G64 = np.asarray(G, dtype=np.float64)
    B64 = np.asarray(B, dtype=np.float64)
    dt64 = float(dt)
    nl64 = float(args.NOISE_LEVEL)
    for idx in range(1,int(TIME_AMOUNT/dt)+1):
        # Ground truth: Heun / RK2 on the drift, then additive diffusion (same pattern as
        # `discussion_test.py`). More stable than Euler drift for long horizons (e.g. equipart).
        # Training NPZ from `MC_triad_direct(..., method='Euler')` is only exact match for
        # Euler–Maruyama; RK2 shifts statistics slightly on [0, T_data].
        tm_row = np.asarray(tmM[idx - 1, :], dtype=np.float64)
        cs = np.asarray(current_state, dtype=np.float64)
        k1 = (L64 @ cs.T).T - cs @ G64 + nonlinear_triad_drift(params, cs) + ones_mc * tm_row
        u1 = cs + dt64 * k1
        k2 = (L64 @ u1.T).T - u1 @ G64 + nonlinear_triad_drift(params, u1) + ones_mc * tm_row
        next_det = cs + dt64 * (k1 + k2) / 2.0
        SS = np.asarray(
            params['SS'] + tmS[idx - 1] ** 2 * (params['SSt'] - params['SS']),
            dtype=np.float64,
        )
        Winc = np.random.randn(NPATH, 3).astype(np.float64)
        next_state = next_det + np.sqrt(dt64) * nl64 * (Winc @ SS)
        next_state = np.asarray(next_state, dtype=np.result_type(current_state, np.float32))
        u_all[:, :, idx] = next_state

    
        mean_state_record[:,idx] = np.mean(next_state, axis=0)
        cov_state_record[:,:,idx] = np.cov(next_state, rowvar=False)
        moment3_state_record[:,:,:,idx],_ = compute_third_order_moments(next_state)
        moment4_state_record[:, idx] = compute_selected_nth_order_moments(
            next_state, MOMENT_4_INDICES
        )
        moment5_state_record[:, idx] = compute_selected_nth_order_moments(
            next_state, MOMENT_5_INDICES
        )
        moment6_state_record[:, idx] = compute_selected_nth_order_moments(
            next_state, MOMENT_6_INDICES
        )
        moment7_state_record[:, idx] = compute_selected_nth_order_moments(
            next_state, MOMENT_7_INDICES
        )
        Energy_MC_all[0, idx] = 0.5 * np.sum(mean_state_record[:,idx] ** 2) + 0.5 * np.trace(cov_state_record[:,:,idx])
        Energy_MC_all[1, idx] = 0.5 * (mean_state_record[0,idx] ** 2 + cov_state_record[0,0,idx])
        Energy_MC_all[2, idx] = 0.5 * (mean_state_record[1,idx] ** 2 + cov_state_record[1,1,idx])
        Energy_MC_all[3, idx] = 0.5 * (mean_state_record[2,idx] ** 2 + cov_state_record[2,2,idx])
        
      
        diag_G = np.diag(G)
        damp1 = np.max(diag_G)
        damp2 = max(np.min(diag_G), 0)
        damp3 = np.mean(diag_G)
        SS_sq_diag = np.diag(SS @ SS.T)
        
      
        Energy_update_record[0] += dt * (
            -np.sum(diag_G * (mean_state_record[:, idx] ** 2 + np.diag(cov_state_record[:, :, idx]))) +
             np.sum(tmM[idx - 1, :] * mean_state_record[:, idx]) +
             0.5 * np.sum(SS_sq_diag)
        )
        Energy_update_record[1] += dt * (-2 * damp1 * Energy_update_record[1] + np.sum(tmM[idx - 1, :] * mean_state_record[:, idx]) + 0.5 * np.sum(SS_sq_diag))
        Energy_update_record[2] += dt * (-2 * damp2 * Energy_update_record[2] + np.sum(tmM[idx - 1, :] * mean_state_record[:, idx]) + 0.5 * np.sum(SS_sq_diag))
        Energy_update_record[3] += dt * (-2 * damp3 * Energy_update_record[3] + np.sum(tmM[idx - 1, :] * mean_state_record[:, idx]) + 0.5 * np.sum(SS_sq_diag))
    
        # u_pred_all[:,:,idx] = current_pred_state
        current_state = next_state

        # Deterministic RK2 update helper (used for each model trajectory)
        def det_update_from_state(state_np):
            state_tensor = torch.tensor(state_np, dtype=torch.float32).to(device)
            if args.params_name in ['periodic_cascade', 'random_cascade_deterministic']:
                # Same convention as `2stage_stochastic_time_dependent.py` (choice-4 rollout).
                current_time = idx * dt
                time_column = torch.full((state_tensor.shape[0], 1), current_time, dtype=torch.float32, device=device)
                state_with_time = torch.cat([state_tensor, time_column], dim=1)
                k1_det = FEX_model_check(
                    state_with_time,
                    model_name=args.Model,
                    params_name=args.params_name,
                    noise_level=args.NOISE_LEVEL,
                    device=device,
                ) * dt
            else:
                k1_det = FEX_model_check(
                    state_tensor,
                    model_name=args.Model,
                    params_name=args.params_name,
                    noise_level=args.NOISE_LEVEL,
                    device=device,
                ) * dt
            u1_det = state_tensor + k1_det
            if args.params_name in ['periodic_cascade', 'random_cascade_deterministic']:
                u1_with_time = torch.cat([u1_det, time_column], dim=1)
                k2_det = FEX_model_check(
                    u1_with_time,
                    model_name=args.Model,
                    params_name=args.params_name,
                    noise_level=args.NOISE_LEVEL,
                    device=device,
                ) * dt
            else:
                k2_det = FEX_model_check(
                    u1_det,
                    model_name=args.Model,
                    params_name=args.params_name,
                    noise_level=args.NOISE_LEVEL,
                    device=device,
                ) * dt
            return ((k1_det + k2_det) / 2).cpu().detach().numpy()

        det_update_nn = det_update_from_state(current_pred_state_nn)
        det_update_tfdm = det_update_from_state(current_pred_state_tfdm)
        det_update_vae = det_update_from_state(current_pred_state_vae)
    
        # Generate stochastic component (just once per step)
        # NN outputs normalized ODE; denormalize (pred = NN*ODE_std + ODE_mean) then divide by diff_scale
        # to match training (residuals were scaled by scaler before ODE solver; use saved diff_scale).
        Npath = current_pred_state.shape[0]
        dim = current_pred_state.shape[1]
        Winc_tensor = torch.Tensor(Winc).to(device, dtype=torch.float32)
        with torch.no_grad():
            stoch_update_nn = None
            stoch_update_nn_legacy = None
            stoch_update_vae = None

            if has_nn_legacy:
                winc_nn = (Winc_tensor - ZT_mean_nn) / ZT_std_nn
                pred_nn = Neural_Network(winc_nn) * ODE_std + ODE_mean
                stoch_update_nn = (pred_nn / diff_scale_nn).cpu().detach().numpy()
            if has_residual_nn:
                z_norm = (Winc_tensor - U_mean_res) / U_std_res
                pred_res = Residual_Network(z_norm) * RES_std_res + RES_mean_res
                stoch_update_nn_legacy = (pred_res / diff_scale_res).cpu().detach().numpy()

            if has_vae:
                if vae_format >= 2:
                    z_prior = torch.randn(
                        Npath, vae_latent_dim, device=device, dtype=torch.float32
                    )
                    y_hat_vae = Residual_VAE.decode(z_prior)
                    pred_vae = y_hat_vae * RES_std + RES_mean
                else:
                    winc_vae = (Winc_tensor - ZT_mean_vae) / ZT_std_vae
                    y_hat_vae, _, _ = Residual_VAE(winc_vae)
                    pred_vae = y_hat_vae * RES_std + RES_mean
                stoch_update_vae = (pred_vae / diff_scale_vae).cpu().detach().numpy()

            if use_vae and stoch_update_vae is not None:
                stoch_update = stoch_update_vae
            elif stoch_update_nn_legacy is not None:
                stoch_update = stoch_update_nn_legacy
            else:
                stoch_update = None
    
        # Simple noise for comparison (same diffusion scale as ground truth MC)
        simple_noise = np.sqrt(dt) * args.NOISE_LEVEL * (Winc @ SS)
        if stoch_update_nn is not None and not np.isfinite(stoch_update_nn).all():
            print("[WARN] Non-finite values in FEX+TFDM stochastic update; fallback to simple noise for this step.")
            stoch_update_nn = simple_noise.copy()
        if stoch_update_nn_legacy is not None and not np.isfinite(stoch_update_nn_legacy).all():
            print("[WARN] Non-finite values in FEX+SRAN stochastic update; fallback to simple noise for this step.")
            stoch_update_nn_legacy = simple_noise.copy()
        if stoch_update_vae is not None and not np.isfinite(stoch_update_vae).all():
            print("[WARN] Non-finite values in FEX+VAE stochastic update; fallback to simple noise for this step.")
            stoch_update_vae = simple_noise.copy()
        # Match NN/VAE stochastic increments to simple-noise first/second moments.
        # This mirrors discussion_test.py and avoids mean bias in trajectories.
        std_simple = np.std(simple_noise, axis=0)
        std_simple = np.maximum(std_simple, 1e-12)
        mean_simple = np.mean(simple_noise, axis=0)
        if stoch_update_nn is not None:
            std_nn = np.std(stoch_update_nn, axis=0)
            mean_nn = np.mean(stoch_update_nn, axis=0)
            scale_nn = np.where(std_nn > 1e-12, std_simple / std_nn, 1.0)
            stoch_update_nn = (stoch_update_nn - mean_nn) * scale_nn + mean_simple
        if stoch_update_nn_legacy is not None:
            std_tfdm = np.std(stoch_update_nn_legacy, axis=0)
            mean_tfdm = np.mean(stoch_update_nn_legacy, axis=0)
            scale_tfdm = np.where(std_tfdm > 1e-12, std_simple / std_tfdm, 1.0)
            stoch_update_nn_legacy = (stoch_update_nn_legacy - mean_tfdm) * scale_tfdm + mean_simple
        if stoch_update_vae is not None:
            std_vae = np.std(stoch_update_vae, axis=0)
            mean_vae = np.mean(stoch_update_vae, axis=0)
            scale_vae = np.where(std_vae > 1e-12, std_simple / std_vae, 1.0)
            stoch_update_vae = (stoch_update_vae - mean_vae) * scale_vae + mean_simple
        if stoch_update is not None:
            std_sel = np.std(stoch_update, axis=0)
            mean_sel = np.mean(stoch_update, axis=0)
            scale_match = np.where(std_sel > 1e-12, std_simple / std_sel, 1.0)
            stoch_update = (stoch_update - mean_sel) * scale_match + mean_simple
    
        # Print comparison every 50 steps
        if idx % 50 == 0:
            print(f"\nStep {idx}: Model Comparison")
            print("=" * 50)
        
            if stoch_update_nn_legacy is not None:
                print(f"FEX+SRAN - Mean: {np.mean(stoch_update_nn_legacy, axis=0)}")
                print(f"FEX+SRAN - Std:  {np.std(stoch_update_nn_legacy, axis=0)}")
            else:
                print("FEX+SRAN - Not available")

            if stoch_update_nn is not None:
                print(f"FEX+TFDM   - Mean: {np.mean(stoch_update_nn, axis=0)}")
                print(f"FEX+TFDM   - Std:  {np.std(stoch_update_nn, axis=0)}")
            else:
                print("FEX+TFDM   - Not available")

            if stoch_update_vae is not None:
                print(f"FEX+VAE - Mean: {np.mean(stoch_update_vae, axis=0)}")
                print(f"FEX+VAE - Std:  {np.std(stoch_update_vae, axis=0)}")
            else:
                print("FEX+VAE - Not available")

            print(f"Simple Noise - Mean: {np.mean(simple_noise, axis=0)}")
            print(f"Simple Noise - Std:  {np.std(simple_noise, axis=0)}")
            print("=" * 50)
    
        
    
        # Build each prediction trajectory explicitly
        next_pred_nn = (
            current_pred_state_nn + det_update_nn + stoch_update_nn
            if stoch_update_nn is not None
            else current_pred_state_nn + det_update_nn + (stoch_update_nn_legacy if stoch_update_nn_legacy is not None else simple_noise)
        )
        next_pred_tfdm = (
            current_pred_state_tfdm + det_update_tfdm + stoch_update_nn_legacy
            if stoch_update_nn_legacy is not None
            else current_pred_state_tfdm + det_update_tfdm + simple_noise
        )
        next_pred_vae = (
            current_pred_state_vae + det_update_vae + stoch_update_vae
            if stoch_update_vae is not None
            else current_pred_state_vae + det_update_vae + simple_noise
        )

        # Use selected model for legacy outputs
        next_pred_state = next_pred_vae if use_vae else next_pred_tfdm
        next_pred_single = next_pred_nn
    
        # Store results for all three predictions
        u_pred_all[:,:,idx] = next_pred_state
        u_pred_single[:,:,idx] = next_pred_single
        u_pred_tfdm[:, :, idx] = next_pred_tfdm
        u_pred_vae[:, :, idx] = next_pred_vae
    
        # Update statistics for all three predictions
        mean_state_pred[:,idx] = np.mean(next_pred_state, axis=0)
        mean_state_single[:,idx] = np.mean(next_pred_single, axis=0)
        mean_state_tfdm[:, idx] = np.mean(next_pred_tfdm, axis=0)
        mean_state_vae[:, idx] = np.mean(next_pred_vae, axis=0)
        
        # Debug: check whether state means match in dual_cascade.
        # This helps isolate whether the constant offset you observe is coming from
        # the deterministic (FEX) update vs the stochastic increment.
        if args.params_name == 'dual_cascade' and idx % 50 == 0:
            gt_mean = mean_state_record[:, idx]
            pred_mean = mean_state_pred[:, idx]  # same as mean_state_single here
            diff = pred_mean - gt_mean
            print(
                f"[dual_cascade][mean_state @ step {idx}] "
                f"gt_mean={gt_mean} pred_mean={pred_mean} diff={diff}"
            )
       
    
        cov_state_pred[:,:,idx] = np.cov(next_pred_state, rowvar=False)
        cov_state_single[:,:,idx] = np.cov(next_pred_single, rowvar=False)
        cov_state_tfdm[:, :, idx] = np.cov(next_pred_tfdm, rowvar=False)
        cov_state_vae[:, :, idx] = np.cov(next_pred_vae, rowvar=False)

        # Calculate energy directly from mean and covariance (same as ground truth)
        Energy_MC_pred[0, idx] = 0.5 * np.sum(mean_state_pred[:, idx] ** 2) + 0.5 * np.trace(cov_state_pred[:, :, idx])
        Energy_MC_pred[1, idx] = 0.5 * (mean_state_pred[0, idx] ** 2 + cov_state_pred[0, 0, idx])
        Energy_MC_pred[2, idx] = 0.5 * (mean_state_pred[1, idx] ** 2 + cov_state_pred[1, 1, idx])
        Energy_MC_pred[3, idx] = 0.5 * (mean_state_pred[2, idx] ** 2 + cov_state_pred[2, 2, idx])
        Energy_MC_single[0, idx] = 0.5 * np.sum(mean_state_single[:, idx] ** 2) + 0.5 * np.trace(cov_state_single[:, :, idx])
        Energy_MC_single[1, idx] = 0.5 * (mean_state_single[0, idx] ** 2 + cov_state_single[0, 0, idx])
        Energy_MC_single[2, idx] = 0.5 * (mean_state_single[1, idx] ** 2 + cov_state_single[1, 1, idx])
        Energy_MC_single[3, idx] = 0.5 * (mean_state_single[2, idx] ** 2 + cov_state_single[2, 2, idx])
        Energy_MC_tfdm[0, idx] = 0.5 * np.sum(mean_state_tfdm[:, idx] ** 2) + 0.5 * np.trace(cov_state_tfdm[:, :, idx])
        Energy_MC_tfdm[1, idx] = 0.5 * (mean_state_tfdm[0, idx] ** 2 + cov_state_tfdm[0, 0, idx])
        Energy_MC_tfdm[2, idx] = 0.5 * (mean_state_tfdm[1, idx] ** 2 + cov_state_tfdm[1, 1, idx])
        Energy_MC_tfdm[3, idx] = 0.5 * (mean_state_tfdm[2, idx] ** 2 + cov_state_tfdm[2, 2, idx])
        Energy_MC_vae[0, idx] = 0.5 * np.sum(mean_state_vae[:, idx] ** 2) + 0.5 * np.trace(cov_state_vae[:, :, idx])
        Energy_MC_vae[1, idx] = 0.5 * (mean_state_vae[0, idx] ** 2 + cov_state_vae[0, 0, idx])
        Energy_MC_vae[2, idx] = 0.5 * (mean_state_vae[1, idx] ** 2 + cov_state_vae[1, 1, idx])
        Energy_MC_vae[3, idx] = 0.5 * (mean_state_vae[2, idx] ** 2 + cov_state_vae[2, 2, idx])
    
        # Calculate third-order moments for prediction
        moment3_pred, _ = compute_third_order_moments(next_pred_state)
        moment3_state_pred[:, :, :, idx] = moment3_pred
        moment3_single, _ = compute_third_order_moments(next_pred_single)
        moment3_state_single[:, :, :, idx] = moment3_single
        moment3_tfdm, _ = compute_third_order_moments(next_pred_tfdm)
        moment3_vae, _ = compute_third_order_moments(next_pred_vae)
        moment3_state_tfdm[:, :, :, idx] = moment3_tfdm
        moment3_state_vae[:, :, :, idx] = moment3_vae

        moment4_state_pred[:, idx] = compute_selected_nth_order_moments(
            next_pred_state, MOMENT_4_INDICES
        )
        moment4_state_single[:, idx] = compute_selected_nth_order_moments(
            next_pred_single, MOMENT_4_INDICES
        )
        moment4_state_tfdm[:, idx] = compute_selected_nth_order_moments(
            next_pred_tfdm, MOMENT_4_INDICES
        )
        moment4_state_vae[:, idx] = compute_selected_nth_order_moments(
            next_pred_vae, MOMENT_4_INDICES
        )
        moment5_state_pred[:, idx] = compute_selected_nth_order_moments(
            next_pred_state, MOMENT_5_INDICES
        )
        moment5_state_single[:, idx] = compute_selected_nth_order_moments(
            next_pred_single, MOMENT_5_INDICES
        )
        moment5_state_tfdm[:, idx] = compute_selected_nth_order_moments(
            next_pred_tfdm, MOMENT_5_INDICES
        )
        moment5_state_vae[:, idx] = compute_selected_nth_order_moments(
            next_pred_vae, MOMENT_5_INDICES
        )
        moment6_state_pred[:, idx] = compute_selected_nth_order_moments(
            next_pred_state, MOMENT_6_INDICES
        )
        moment6_state_single[:, idx] = compute_selected_nth_order_moments(
            next_pred_single, MOMENT_6_INDICES
        )
        moment6_state_tfdm[:, idx] = compute_selected_nth_order_moments(
            next_pred_tfdm, MOMENT_6_INDICES
        )
        moment6_state_vae[:, idx] = compute_selected_nth_order_moments(
            next_pred_vae, MOMENT_6_INDICES
        )

        moment7_state_pred[:, idx] = compute_selected_nth_order_moments(
            next_pred_state, MOMENT_7_INDICES
        )
        moment7_state_single[:, idx] = compute_selected_nth_order_moments(
            next_pred_single, MOMENT_7_INDICES
        )
        moment7_state_tfdm[:, idx] = compute_selected_nth_order_moments(
            next_pred_tfdm, MOMENT_7_INDICES
        )
        moment7_state_vae[:, idx] = compute_selected_nth_order_moments(
            next_pred_vae, MOMENT_7_INDICES
        )

        # Update current state
        current_pred_state = next_pred_state
        current_pred_state_nn = next_pred_nn
        current_pred_state_tfdm = next_pred_tfdm
        current_pred_state_vae = next_pred_vae
    
    np.random.seed(0)
    # Physical time 0 to TIME_AMOUNT (e.g. 0 to 50)
    Time_record = np.arange(int(TIME_AMOUNT/dt)+1) * dt
    # Mean comparison with both stochastic models:
    # orange: FEX+SRAN, green: FEX+VAE
    plot_mean_comparison_tfdm_vae_nn(
        mean_state_record,
        mean_state_single,
        mean_state_tfdm,
        mean_state_vae,
        Time_record,
        save_path=save_dir,
    )
    plot_covariance_comparison_tfdm_vae_nn(
        cov_state_record,
        cov_state_single,
        cov_state_tfdm,
        cov_state_vae,
        Time_record,
        save_path=save_dir,
    )

    # Plot energy comparison
    plot_energy_comparison_tfdm_vae_nn(
        Energy_MC_all,
        Energy_MC_single,
        Energy_MC_tfdm,
        Energy_MC_vae,
        Time_record,
        save_path=save_dir,
    )

    # Plot third-order moments
    plot_third_order_moments_tfdm_vae_nn(
        moment3_state_record,
        moment3_state_single,
        moment3_state_tfdm,
        moment3_state_vae,
        Time_record,
        save_path=save_dir,
    )

    plot_high_order_moments_tfdm_vae_nn(
        moment4_state_record,
        moment4_state_single,
        moment4_state_tfdm,
        moment4_state_vae,
        Time_record,
        4,
        MOMENT_4_INDICES,
        save_path=save_dir,
    )
    plot_high_order_moments_tfdm_vae_nn(
        moment5_state_record,
        moment5_state_single,
        moment5_state_tfdm,
        moment5_state_vae,
        Time_record,
        5,
        MOMENT_5_INDICES,
        save_path=save_dir,
    )
    plot_high_order_moments_tfdm_vae_nn(
        moment6_state_record,
        moment6_state_single,
        moment6_state_tfdm,
        moment6_state_vae,
        Time_record,
        6,
        MOMENT_6_INDICES,
        save_path=save_dir,
    )
    plot_high_order_moments_tfdm_vae_nn(
        moment7_state_record,
        moment7_state_single,
        moment7_state_tfdm,
        moment7_state_vae,
        Time_record,
        7,
        MOMENT_7_INDICES,
        save_path=save_dir,
    )

    # Plot probability distributions
    plot_probability_distributions_tfdm_vae_nn(
        u_all,
        u_pred_single,
        u_pred_tfdm,
        u_pred_vae,
        Time_record,
        save_path=save_dir,
    )
