#!/bin/bash
#SBATCH --time=12:00:00
#SBATCH --job-name=FEX_perturbed
#SBATCH --output=FEX_perturbed_%A_%a.out
#SBATCH --error=FEX_perturbed_%A_%a.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=xingjianxu@ufl.edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6gb
#SBATCH --gres=gpu:1
#SBATCH --array=1-3
#SBATCH --signal=B:USR1@120

# Same HPCC environment and generic GPU request as srun_example.sh.
# Modes: prepare (one task), search (dimensions 1-3), integrate (one task).
# See README.md for the dependency chain; all tasks share seed 1234.
set -eo pipefail
exec 2>&1
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate xxjan
set -u

# SLURM copies this script to a spool directory; do not locate the repo via $0.
repo_root="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
while [[ ! -f "$repo_root/src/1stage_deterministic.py" ]]; do
    if [[ "$repo_root" == / ]]; then
        echo 'Cannot locate the repository. Submit from its root or export REPO_ROOT.' >&2
        exit 2
    fi
    repo_root="$(dirname "$repo_root")"
done
cd "$repo_root"

task_id="${SLURM_ARRAY_TASK_ID:?Submit this script with sbatch as an array}"
mode="${1:-search}"
if [[ ! "$task_id" =~ ^[1-3]$ ]]; then
    echo "Invalid dimension: $task_id (expected 1, 2, or 3)" >&2
    exit 2
fi
case "$mode" in
    search) ;;
    prepare|integrate)
        if [[ "$task_id" != 1 ]]; then
            echo "Submit $mode with --array=1; it runs only once." >&2
            exit 2
        fi ;;
    *) echo "Unknown mode: $mode (prepare/search/integrate)" >&2; exit 2 ;;
esac
seed=1234
epsilon="${PERTURB_EPSILON:-0.2}"
output_root="${OUTPUT_ROOT:-$repo_root/src/Example/MC_triad/Results/Results1/Results/perturbed_cascade/epsilon_$epsilon}"
mkdir -p "$output_root"
case_dir="$output_root/seed_$seed"
if [[ "$mode" != prepare && ! -f "$case_dir/noise_1.0/simulation_results_noise_1.0.npz" ]]; then
    echo 'Shared dataset missing. Run the prepare job first; see README.md.' >&2
    exit 2
fi
if [[ "$mode" == integrate ]]; then
    for dim in 1 2 3; do
        if [[ ! -f "$case_dir/dimension_$dim/selected_candidate.pt" ]]; then
            echo "Missing candidate for dimension $dim. Finish all three search tasks first." >&2
            exit 2
        fi
    done
fi
export MPLCONFIGDIR="$output_root/mpl_cache_${mode}_$task_id"
export XDG_CACHE_HOME="$output_root/cache_${mode}_$task_id"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('No CUDA device is visible in the xxjan environment; check the GPU allocation and PyTorch installation.')
print('PyTorch:', torch.__version__, '| GPU:', torch.cuda.get_device_name(0), flush=True)
PY

common_args=(--params_name perturbed_cascade --PERTURB_EPSILON "$epsilon"
    --SIM_TRAJECTORIES 1000 --TRAINING_DETER_SAMPLES 700
    --SEED "$seed" --DEVICE cuda:0 --STAGE1_THREADS "$OMP_NUM_THREADS"
    --CASE_DIR "$case_dir")
experiment_pid=''
stop_experiment() {
    trap - USR1 TERM INT
    if [[ -n "$experiment_pid" ]]; then
        kill -TERM "$experiment_pid" 2>/dev/null || true
        wait "$experiment_pid" || true
    fi
    exit 143
}
trap stop_experiment USR1 TERM INT
run_stage() {
    python -u src/1stage_deterministic.py "${common_args[@]}" "$@" &
    experiment_pid=$!
    wait "$experiment_pid"
    experiment_pid=''
}
echo "Starting mode=$mode dimension=$task_id epsilon=$epsilon seed=$seed"
case "$mode" in
    prepare) run_stage --STAGE1_ACTION generate ;;
    search) run_stage --STAGE1_ACTION search --TRAIN_WORKING_DIM "$task_id" ;;
    integrate)
        run_stage --STAGE1_ACTION integrate
        run_stage --STAGE1_ACTION evaluate ;;
esac
echo "Finished mode=$mode dimension=$task_id seed=$seed"
