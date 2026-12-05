import os,sys,warnings
import argparse
import pkg_resources
import subprocess
import shutil
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

warnings.filterwarnings('ignore')

class Config:
    """Singleton configuration class for FEX-DM"""
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(Config, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self._setup_paths()
            self._setup_packages()
            self._setup_arguments()
            Config._initialized = True

    def _setup_paths(self):
        """Setup all path configurations"""
        # Project directory structure
        self.DIR_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.DIR_EXAMPLE = os.path.join(self.DIR_PROJECT, 'src', 'Example')
        # Example directory structure
        self.DIR_TRIAD = os.path.join(self.DIR_PROJECT, 'src','Example', 'MC_triad')
        self.DIR_KDV = os.path.join(self.DIR_PROJECT, 'src','Example', 'KdV')
        self.DIR_EQUIPART = os.path.join(self.DIR_TRIAD, 'Results', 'equipart')
        self.DIR_CASCADE = os.path.join(self.DIR_TRIAD, 'Results', 'cascade')

        # Store file paths instead of loading numpy arrays immediately
        self.TRIAD_MODEL_CONFIG = {
            '1':{
                'name': 'FEX_dim_1',
                'op_seq_equipart_path': os.path.join(self.DIR_EQUIPART, 'optimal_idx_1.npy'),
                'op_seq_cascade_path': os.path.join(self.DIR_CASCADE, 'optimal_idx_1.npy')
            },
            '2':{
                'name': 'FEX_dim_2',
                'op_seq_equipart_path': os.path.join(self.DIR_EQUIPART, 'optimal_idx_2.npy'),
                'op_seq_cascade_path': os.path.join(self.DIR_CASCADE, 'optimal_idx_2.npy')
            },
            '3':{
                'name': 'FEX_dim_3',
                'op_seq_equipart_path': os.path.join(self.DIR_EQUIPART, 'optimal_idx_3.npy'),
                'op_seq_cascade_path': os.path.join(self.DIR_CASCADE, 'optimal_idx_3.npy')
            }
        }
    
    def _setup_packages(self):
        """Setup package management configurations"""
        # Required packages and their versions
        self.REQUIRED_PACKAGES = {
            'faiss-cpu': '1.8.1',
            'sympy': '1.13.1',
            'torch': '2.3.1',
            'torchvision': '0.18.1',
            'numpy': '1.26.4',
            'matplotlib': '3.8.0',
            'scipy': '1.13.0',
            'numba': '0.59.0',
            'scikit-learn': '1.3.2',
            'pysindy': '2.1.0',
        }
        
        # Built-in modules that don't need installation
        self.BUILTIN_MODULES = {
            'typing',  # Built into Python 3.5+
            'dataclasses',  # Built into Python 3.7+
        }
    
    def _setup_arguments(self):
        """Setup argument parser"""
        pass

    def check_and_install_packages(self):
        """Check and install required packages"""
        print('Checking and installing required packages...')
        installed_packages = {pkg.key: pkg.version for pkg in pkg_resources.working_set}
        
        missing_packages = []
        outdated_packages = []

        # Check built-in modules first
        for module in self.BUILTIN_MODULES:
            try:
                __import__(module)
                print(f"[SUCCESS] {module} (built-in) is available")
            except ImportError:
                print(f"[WARNING] {module} (built-in) is not available in this Python version")

        # Check external packages
        for package, version in self.REQUIRED_PACKAGES.items():
            if package not in installed_packages:
                missing_packages.append(package)
            else:
                # check if version is sufficient
                installed_version = pkg_resources.get_distribution(package).version
                if pkg_resources.parse_version(installed_version) < pkg_resources.parse_version(version):
                    outdated_packages.append((package, version, installed_version))

        # If packages are missing, check virtual environment first
        if missing_packages or outdated_packages:
            if not self._is_in_virtual_environment():
                raise ValueError("Please create a virtual environment first.")
        
        # Now install/upgrade packages
        for package, version in self.REQUIRED_PACKAGES.items():
            try:
                # Check if package is installed
                if package not in installed_packages:
                    print(f"Installing {package}...")
                    subprocess.check_call([sys.executable, "-m", "pip", "install", f"{package}>={version}"])
                    print(f"Successfully installed {package}")
                else:
                    # Check if version is sufficient
                    installed_version = pkg_resources.get_distribution(package).version
                    if pkg_resources.parse_version(installed_version) < pkg_resources.parse_version(version):
                        print(f"Upgrading {package} from {installed_version} to {version}...")
                        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", f"{package}>={version}"])
                        print(f"Successfully upgraded {package}")
                    else:
                        print(f"[SUCCESS] {package} {installed_version} is already installed")
            except Exception as e:
                print(f"Error installing {package}: {str(e)}")
                raise

        print("\nAll required packages are installed and up to date!")
    
    def _is_in_virtual_environment(self):
        """Check if the script is running in a virtual environment"""
        return hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)
    
    def _python_executable_for_version(self, python_version: str):
        candidates = [f"python{python_version}", f"python{python_version}m"]
        for c in candidates:
            exe = shutil.which(c)
            if exe:
                return exe
        return None

    def _get_python_version_from_executable(self, python_exe: str):
        try:
            out = subprocess.check_output([python_exe, "--version"], stderr=subprocess.STDOUT)
            txt = out.decode("utf-8", errors="ignore").strip()  # e.g. "Python 3.11.7"
            parts = txt.split()
            if len(parts) >= 2:
                return parts[1]
        except Exception:
            return None
        return None

    def create_virtual_environment(self, env_name='turbulentfex_env'):
        """Create a virtual environment for the project (uses current Python)."""
        env_path = os.path.join(self.DIR_PROJECT, env_name)

        if os.path.exists(env_path):
            print(f"Virtual environment '{env_name}' already exists at {env_path}")
            return env_path

        print(f"Creating virtual environment '{env_name}'...")
        try:
            subprocess.check_call([sys.executable, "-m", "venv", env_path])
            print(f"Successfully created virtual environment at {env_path}")
            return env_path
        except Exception as e:
            print(f"Error creating virtual environment: {str(e)}")
            raise
    
    def activate_virtual_environment(self, env_name='turbulentfex_env'):
        """Activate the virtual environment"""
        import subprocess
        import os
        
        env_path = os.path.join(self.DIR_PROJECT, env_name)
        
        if not os.path.exists(env_path):
            print(f"Virtual environment '{env_name}' does not exist. Creating it first...")
            self.create_virtual_environment(env_name)
        
        # Get the activation script path
        if os.name == 'nt':  # Windows
            activate_script = os.path.join(env_path, 'Scripts', 'activate.bat')
        else:  # Unix/Linux/macOS
            activate_script = os.path.join(env_path, 'bin', 'activate')
        
        if not os.path.exists(activate_script):
            print(f"Activation script not found at {activate_script}")
            return False
        
        print(f"To activate the virtual environment, run:")
        print(f"source {activate_script}")
        print(f"Or on Windows:")
        print(f"{activate_script}")
        
        return True
    
    def setup_environment(self, env_name='turbulentfex_env'):
        """Complete environment setup: create, activate, and install packages"""
        print("Setting up TurbulentFEX environment...")
        
        # Create virtual environment
        env_path = self.create_virtual_environment(env_name)
        
        # Check if we're in the virtual environment
        if not self._is_in_virtual_environment():
            print("Please activate the virtual environment first:")
            if os.name == 'nt':  # Windows
                print(f"{os.path.join(env_path, 'Scripts', 'activate.bat')}")
            else:  # Unix/Linux/macOS
                print(f"source {os.path.join(env_path, 'bin', 'activate')}")
            print("Then run this script again to install packages.")
            return False
        
        # Install packages
        self.check_and_install_packages()
        
        print("Environment setup complete!")
        return True
    
    
    def create_main_parser(self):
        """Create main argument parser"""
        parser = argparse.ArgumentParser(description='QIDIFEX')
        # Example selection
        parser.add_argument('--Model', type=str, 
                            choices = ['MC_triad', 'kdv'],
                            default='MC_triad',
                            help = 'Model to use')
        # Case selection
        parser.add_argument('--params_name', type=str, 
                            choices = ['cascade', 'perturbed_cascade', 'equipart','dual_cascade','periodic_cascade','random_cascade','random_cascade_deterministic', 'kdv'],
                            default='equipart',
                            help='Case to use')
        parser.add_argument('--PERTURB_EPSILON', type=float, default=0.2,
                            help='Rational coupling perturbation for perturbed_cascade (default: 0.2).')
        parser.add_argument('--CASE_DIR', type=str, default=None,
                            help='Explicit case directory for isolated Stage-II training/evaluation (optional).')
        parser.add_argument('--DISCUSSION_CHOICE', choices=[str(i) for i in range(1, 11)], default=None)
        parser.add_argument('--DISCUSSION3_AFTER_STAGE2', choices=['train', 'refit'], default='refit',
                            help='Discussion 3 keeps the original noise figure, then least-squares refits. '
                                 'refit uses a saved Stage-II network only; train fits one case and noise first.')
        parser.add_argument('--DISCUSSION_FEEDBACK', choices=['prepare', 'train', 'plot', 'run'], default=None,
                            help='Discussion 4 feedback phase. Default run writes into each case noise folder.')
        parser.add_argument('--DISCUSSION_FEEDBACK_ROOT', type=str, default=None,
                            help='Optional override. Default saves under <case>/noise_<level>/feedback/<method>.')
        parser.add_argument('--DISCUSSION_END_TIME', type=float, default=20.0,
                            help='Discussion rollout end time, a positive multiple of dt=0.01.')
        parser.add_argument('--DISCUSSION_NOISE_MODE', choices=['raw', 'calibrated'], default='calibrated',
                            help='raw uses learned increments directly; calibrated retains legacy truth mean/std matching.')
        parser.add_argument('--DISCUSSION_REGRESSION_BASELINE', action='store_true',
                            help='Equipartition reviewer comparison: full quadratic OLS + timestamp Gaussian, with/without feedback, raw and calibrated.')
        parser.add_argument('--DISCUSSION_FEEDBACK_ONLY', action='store_true',
                            help='With the reviewer baseline, plot only feedback neural models and feedback Gaussian, plus ground truth.')
        parser.add_argument('--DISCUSSION_REVIEWER_NOISE_MODES', nargs='+', choices=['raw', 'calibrated'],
                            default=['raw', 'calibrated'], help='Reviewer comparisons to render; calibrated reproduces the original mean/std-matched evaluation.')
        parser.add_argument('--DISCUSSION_REGIMES', nargs='+', default=None,
                            choices=['equipart', 'cascade', 'dual_cascade', 'periodic_cascade', 'random_cascade_deterministic'])
        parser.add_argument('--DISCUSSION_FEEDBACK_METHODS', nargs='+', default=['TFDM', 'SRAN', 'VAE'],
                            choices=['TFDM', 'SRAN', 'VAE'], help='Completed feedback methods to include in a partial preview.')
        parser.add_argument('--DISCUSSION_RESULTS_ROOT', type=str, default=None,
                            help='Baseline Results directory, independent of CPU/GPU selection.')
        parser.add_argument('--DISCUSSION_TRAJECTORIES', type=int, default=None,
                            help='Monte Carlo paths per regime; default retains RESIDUAL_SAMPLES * 50 for Discussion 4.')
        parser.add_argument('--DISCUSSION_PERIODIC_EXPRESSION', type=str, default=None,
                            help='Optional saved periodic pool expressions to refit instead of the baseline final expression.')
        parser.add_argument('--KDV_STEP', type=str, default=None,
                            help='KdV pipeline step when --Model kdv / --params_name kdv (stage1, stage1_second, stage2, stage2_alt, feedback, wsindy, ...).')
        parser.add_argument('--KDV_ARGS', type=str, default='',
                            help='Extra argv passed through to the KdV step (shell-split).')
        parser.add_argument('--STAGE2_CHOICE', choices=['1', '2', '3', '4'], default=None,
                            help='Time-independent Stage II: 1=TFDM (ODE targets), 2=VAE, 3=SRAN (direct residual), 4=evaluation; omit for menu.')
        parser.add_argument('--STAGE1_ACTION', choices=['all', 'generate', 'search', 'integrate', 'evaluate', 'self-test'], default=None,
                            help='Optional noninteractive perturbed-cascade workflow in the original Stage-I entry point.')
        parser.add_argument('--STAGE1_SMOKE', action='store_true',
                            help='Tiny infrastructure check for STAGE1_ACTION, not a scientific experiment.')
        parser.add_argument('--STAGE1_THREADS', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)),
                            help='CPU threads for the noninteractive Stage-I workflow.')
        # Seed
        parser.add_argument('--SEED', type=int, 
                            default=1234,
                            help='Seed for random number generator')
        # Hardware selection
        parser.add_argument('--DEVICE', type=str, 
                            choices = ['cpu','cuda:0','auto'],
                            default='cuda:0',
                            help='Device to use')
        # FEX controllersettings
        parser.add_argument('--CONTROLLER_LR', type=float, 
                            default=1e-1,
                            help='Learning rate for controller')
        parser.add_argument('--CONTROLLER_INPUT_SIZE', type=int, 
                            default=20,
                            help='Input size for controller')
        
        parser.add_argument('--CONTROLLER_HIDDEN_SIZE', type=int, 
                            default=30,
                            help='Hidden size for controller')

        parser.add_argument('--CONTROLLER_TOP_SAMPLES_FRACTION', type=float, 
                            default=0.25,
                            help='Top samples fraction for controller')
        
        parser.add_argument('--CONTROLLER_QUANTILE_METHOD', type=str, 
                            choices = ['linear', 'quantile'],
                            default='linear',
                            help='Quantile method for controller')
        # FEX training settings
        parser.add_argument('--EXPLORATION_ITERS', type=int, 
                            default=20,
                            help='Number of exploration iterations')
        parser.add_argument('--NUM_TREES', type=int, 
                            default=200,
                            help='Number of trees in inner iteration')
        parser.add_argument('--TRAINING_DETER_SAMPLES',type=int, default=7000, help ='Number of experiment for testing fewer sample')
        parser.add_argument(
            '--SIM_TRAJECTORIES',
            type=int,
            default=10000,
            help='Number of MC trajectories to generate and save in the npz (1stage_deterministic.py).',
        )
        
        # FEX training integration
        parser.add_argument('--INTEGRATOR_METHOD', type=str, 
                            choices = ['integration-based', 'derivative-based'],
                            default='integration-based',
                            help='Integration method')
        # FEX optimizer settings
        parser.add_argument('--FEX_LR', type=float, 
                            default=8e-3,
                            help='Learning rate for FEX optimizer')
        
        parser.add_argument('--TRAIN_EPOCHS_FIRST', type=int, 
                            default=20,
                            help='Number of epochs for first stage training')
        parser.add_argument('--TRAIN_EPOCHS_SECOND', type=int, 
                            default=50000,
                            help='Number of epochs for second stage training')

        # parser.add_argument('--MULTI_FEX_OPEN',type=float,default = True)
        #FEX-DM settings
        #parser.add_argument('--SECOND_STAGE_OPEN_BOOL',type=bool,default = False)
        parser.add_argument('--DIFF_SCALE',type=float,
                            default = 20,
                            help='Diffusion scale for FEX-DM')
        
        parser.add_argument('--ODESLOVER_TIME_STEPS',type=int,
                            default = 2000,
                            help='Number of time steps for ODE solver')
        
        parser.add_argument('--SHORT_SIZE',type=int,
                            default = 2048,
                            help='Short size for FEX-DM')
        

        
        parser.add_argument('--NN_SOLVER_LR',type=float,
                            default = 0.01,
                            help='Learning rate for NN solver')
        parser.add_argument('--NN_SOLVER_EPOCHS',type=int,
                            default = 2000,
                            help='Number of epochs for NN solver')
        
        parser.add_argument('--RESIDUAL_SAMPLES',type=int,
                            default = 20000,
                            help='Number of samples for DM training.')
        
        parser.add_argument('--TRAIN_WORKING_DIM',type=int,
                            default = 1,
                            help='Working dimension for DM training.')
        parser.add_argument('--TRAIN_DIMS', type=str, default=None,
                            help='Comma-separated Stage-I dimensions for a local perturbed-cascade search, e.g. 2,3. Integrated fitting stays off until requested.')

        parser.add_argument('--NOISE_LEVEL',type=float,
                            default =1.0,
                            help='Noise level for MC simulation.')
        parser.add_argument('--TRAIN_SIZE',type=int,
                            default = 10000,
                            help='Number of samples for DM training.')


        parser.add_argument('--DATA_SAVE_PATH',type=str,
                            default = None,
                            help='Path to save data.')
        parser.add_argument('--LOG_SAVE_PATH',type=str,
                            default = None,
                            help='Path to save log.')
        parser.add_argument('--FIGURE_SAVE_PATH',type=str,
                            default = None,
                            help='Path to save figure.')
        parser.add_argument('--TRAIN_THREE_DIMENSION_INTEGRATED',type=bool,
                            default = False,
                            help='Whether to train the FEX with ground truth data.')
        return parser
    
    def parse_args(self):
        """Parse command line arguments for main program"""
        main_parser = self.create_main_parser()
        return main_parser.parse_args()

    def load_triad_config_data(self, dimension, config_type='equipart'):
        """
        Lazy load numpy arrays for triad configuration
        
        Args:
            dimension (str): Dimension number ('1', '2', '3')
            config_type (str): Either 'equipart' or 'cascade'
            
        Returns:
            numpy.ndarray: Loaded array or None if loading fails
        """
        try:
            import numpy as np
        except ImportError:
            print("Warning: numpy is not installed. Cannot load triad configuration data.")
            return None
        
        if dimension not in self.TRIAD_MODEL_CONFIG:
            print(f"Warning: Dimension {dimension} not found in TRIAD_MODEL_CONFIG")
            return None
            
        if config_type not in ['equipart', 'cascade']:
            print(f"Warning: Config type {config_type} must be 'equipart' or 'cascade'")
            return None
            
        file_path = self.TRIAD_MODEL_CONFIG[dimension][f'op_seq_{config_type}_path']
        
        if not os.path.exists(file_path):
            print(f"Warning: File {file_path} does not exist")
            return None
            
        try:
            return np.load(file_path, allow_pickle=True)
        except Exception as e:
            print(f"Warning: Failed to load {file_path}: {str(e)}")
            return None
    


# Create global instance
config = Config()

# Export commonly used attributes for backward compatibility
DIR_PROJECT = config.DIR_PROJECT
DIR_EXAMPLE = config.DIR_EXAMPLE
DIR_TRIAD = config.DIR_TRIAD
DIR_EQUIPART = config.DIR_EQUIPART
DIR_CASCADE = config.DIR_CASCADE

# Export functions
create_main_parser = config.create_main_parser
parse_args = config.parse_args
check_and_install_packages = config.check_and_install_packages
load_triad_config_data = config.load_triad_config_data
create_virtual_environment = config.create_virtual_environment
activate_virtual_environment = config.activate_virtual_environment
setup_environment = config.setup_environment






# Add project directory to sys.path
sys.path.append(DIR_PROJECT)

# =============================================================================
# CONVENIENT IMPORT HELPER
# =============================================================================

def get_config():
    """Get the global config instance - loads only once"""
    return config



# Make it easy to import specific items
__all__ = [
    'config',
    'get_config',
    'create_main_parser',
    'parse_args',
    'check_and_install_packages',
    'load_triad_config_data',
    'create_virtual_environment',
    'activate_virtual_environment',
    'setup_environment',
    'DIR_PROJECT',
    'DIR_TRIAD',
    'DIR_EQUIPART',
    'DIR_CASCADE',
]


def format_record(values, indent=0):
    """Readable nested key/value records, without JSON punctuation."""
    lines = []
    for key, value in values.items():
        label = str(key).replace('_', ' ')
        if isinstance(value, dict):
            lines.append(' ' * indent + label + ':')
            lines.append(format_record(value, indent + 2).rstrip())
        else:
            lines.append(' ' * indent + f'{label}: {value}')
    return '\n'.join(lines) + '\n'


def write_record(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(format_record(values), encoding='utf-8')
    temporary.replace(path)


def save_record_checkpoint(path, values):
    """Machine-readable resume metadata stays in checkpoint files."""
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    torch.save(values, temporary)
    temporary.replace(path)


def load_record_checkpoint(path, legacy_json=None):
    import torch
    if Path(path).is_file():
        return torch.load(path, map_location='cpu', weights_only=True)
    if legacy_json is not None and Path(legacy_json).is_file():
        return json.loads(Path(legacy_json).read_text())
    return None


_console_record = None


def close_console_record():
    global _console_record
    if _console_record is not None:
        stdout, stderr, stream = _console_record
        sys.stdout, sys.stderr = stdout, stderr
        stream.flush()
        stream.close()
        _console_record = None


def record_console(path):
    """Append stdout AND stderr to a text record while retaining live output."""
    import atexit
    import datetime
    import shlex
    import threading
    global _console_record
    close_console_record()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a', encoding='utf-8', buffering=1)
    lock = threading.RLock()
    stdout, stderr = sys.stdout, sys.stderr

    class RecordStream:
        def __init__(self, terminal):
            self.terminal = terminal

        def write(self, message):
            with lock:
                result = self.terminal.write(message)
                stream.write(message)
                stream.flush()
                self.terminal.flush()
                return result

        def flush(self):
            with lock:
                self.terminal.flush()
                if not stream.closed:
                    stream.flush()

        def __getattr__(self, name):
            return getattr(self.terminal, name)

    _console_record = (stdout, stderr, stream)
    sys.stdout, sys.stderr = RecordStream(stdout), RecordStream(stderr)
    atexit.register(close_console_record)
    print('\n' + '=' * 60)
    print('RUN START:', datetime.datetime.now().astimezone().isoformat())
    print('COMMAND:', shlex.join(sys.argv))
    print('TEXT LOG:', path)
    print('=' * 60, flush=True)
    return path


# Shared Stage-I / time-independent Stage-II result paths and provenance.
@dataclass(frozen=True)
class PerturbedStage2Paths:
    case_dir: Path
    noise_dir: Path
    dataset: Path
    expressions: Path


def uses_cluster_results(device) -> bool:
    """GPU runs use the same Results/Results1/Results tree as the other regimes."""
    return str(device).startswith('cuda')


def case_directory(triad_root, params_name, device, epsilon=0.2, seed=1234) -> Path:
    base = Path(triad_root) / 'Results'
    if uses_cluster_results(device):
        base = base / 'Results1' / 'Results'
    case = base / params_name
    if params_name == 'perturbed_cascade':
        eps = float(epsilon)
        if not math.isfinite(eps) or eps < 0:
            raise ValueError('PERTURB_EPSILON must be finite and nonnegative')
        case = case / f'epsilon_{eps:g}' / f'seed_{int(seed)}'
    return case


def perturbed_epsilon_root(triad_root, device, epsilon) -> Path:
    """Directory that contains ``seed_*`` folders for one epsilon."""
    return case_directory(triad_root, 'perturbed_cascade', device, epsilon, seed=0).parent


def noise_directory(case_dir, noise_level) -> Path:
    return Path(case_dir) / f'noise_{noise_level}'


def dataset_file(case_dir, noise_level) -> Path:
    noise = noise_directory(case_dir, noise_level)
    return noise / f'simulation_results_noise_{noise_level}.npz'


def learned_expression_file(triad_root, params_name, device, noise_level, epsilon=0.2, seed=1234) -> Path:
    case = case_directory(triad_root, params_name, device, epsilon, seed)
    return noise_directory(case, noise_level) / 'deter1000' / 'final_expressions.txt'


def resolve_perturbed_stage2(triad_root, epsilon, seed, noise_level=1.0, case_dir=None, device='cpu'):
    """Locate the Stage-I case using the same tree Stage II uses for other regimes."""
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError('PERTURB_EPSILON must be finite and nonnegative')
    if case_dir is not None:
        selected = Path(case_dir).expanduser().resolve()
    else:
        selected = case_directory(triad_root, 'perturbed_cascade', device, epsilon, seed)
    if selected.name.startswith('seed_') and selected.name != f'seed_{int(seed)}':
        raise ValueError(f'CASE_DIR {selected} does not match --SEED {seed}')
    noise = noise_directory(selected, noise_level)
    dataset = dataset_file(selected, noise_level)
    canonical = noise / 'deter1000' / 'final_expressions.txt'
    legacy = noise / 'final_expressions.txt'
    expressions = canonical if canonical.is_file() or not legacy.is_file() else legacy
    if not expressions.is_file():
        raise FileNotFoundError(
            f'Stage-I expressions missing: {canonical}. Finish Stage I first or set --CASE_DIR.'
        )
    for name, legacy in (('experiment_checkpoint.pt', 'experiment_manifest.json'),
                         ('data_checkpoint.pt', 'data_manifest.json')):
        path = selected / name
        metadata = load_record_checkpoint(path, selected / legacy)
        if metadata is not None:
            if metadata.get('seed', seed) != seed or metadata.get('epsilon', epsilon) != epsilon:
                raise ValueError(f'Stage-I metadata does not match epsilon/seed: {path}')
    return PerturbedStage2Paths(selected, noise, dataset, expressions)


def check_perturbed_dataset(path, epsilon):
    import numpy as np
    if not Path(path).is_file():
        raise FileNotFoundError(f'Stage-I dataset missing: {path}')
    with np.load(path, allow_pickle=False) as data:
        if 'perturb_epsilon' not in data or float(data['perturb_epsilon']) != epsilon:
            raise ValueError(f'Dataset perturbation does not match epsilon={epsilon}: {path}')


def check_stage2_inputs(paths, epsilon, seed, noise_level, case='perturbed_cascade'):
    """Prevent reusing stochastic models/caches after changing the FEX expression."""
    if case == 'perturbed_cascade' and paths.dataset.is_file():
        check_perturbed_dataset(paths.dataset, epsilon)
    provenance = dict(case=case, epsilon=epsilon, seed=seed,
        noise_level=noise_level, expressions=str(paths.expressions),
        expression_sha256=hashlib.sha256(paths.expressions.read_bytes()).hexdigest(),
        dataset=str(paths.dataset))
    target = paths.noise_dir / 'stage2_input_checkpoint.pt'
    previous = load_record_checkpoint(target, paths.noise_dir / 'stage2_input_manifest.json')
    if previous is not None and previous != provenance:
        raise ValueError('Stage-II assets were created from different Stage-I inputs. Use a fresh case directory for this refit.')
    paths.noise_dir.mkdir(parents=True, exist_ok=True)
    save_record_checkpoint(target, provenance)
    write_record(paths.noise_dir / 'stage2_input_record.txt', provenance)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Example usage
    print("Configuration module loaded successfully!")
    
    # Example: Create and setup environment
    # config.create_virtual_environment('turbulentfex_env')
    # config.activate_virtual_environment('turbulentfex_env')
    # config.setup_environment('turbulentfex_env')
    # Get activation instructions
    if not os.path.exists(os.path.join(config.DIR_PROJECT, 'turbulentfex_env')):
        config.create_virtual_environment('turbulentfex_env')
    
    config.activate_virtual_environment('turbulentfex_env')

    # Complete setup (requires manual activation first)
    config.setup_environment('turbulentfex_env')
    # Uncomment to check packages
    # config.check_and_install_packages()
