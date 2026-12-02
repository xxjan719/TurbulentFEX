#!/bin/bash
#SBATCH --time=12:00:00
#SBATCH --job-name=FEX_perturbed
#SBATCH --output=FEX_perturbed_%A_%a.out
#SBATCH --error=FEX_perturbed_%A_%a.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=xingjianxu@ufl.edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
#SBATCH --signal=B:USR1@120

# Same HPCC environment and generic GPU request as srun_example.sh.
# Submit from the repository root: sbatch src/slurm/srun_perturbed_cascade.sh
set -eo pipefail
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

seeds=(1234 2345 3456)
task_id="${SLURM_ARRAY_TASK_ID:?Submit this script with sbatch as an array}"
if [[ ! "$task_id" =~ ^[0-2]$ ]]; then
    echo "Invalid array index: $task_id" >&2
    exit 2
fi
seed="${seeds[$task_id]}"
epsilon="${PERTURB_EPSILON:-0.2}"
output_root="${OUTPUT_ROOT:-$repo_root/src/Example/MC_triad/Results/Results1/Results/perturbed_cascade/epsilon_$epsilon}"
mkdir -p "$output_root"
export MPLCONFIGDIR="$output_root/mpl_cache_$task_id"
export XDG_CACHE_HOME="$output_root/cache_$task_id"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('No CUDA device is visible in the xxjan environment; check the GPU allocation and PyTorch installation.')
print('PyTorch:', torch.__version__, '| GPU:', torch.cuda.get_device_name(0), flush=True)
PY

echo "Starting epsilon=$epsilon, seed=$seed, output=$output_root"
python -u src/1stage_deterministic.py --STAGE1_ACTION all \
    --params_name perturbed_cascade --PERTURB_EPSILON "$epsilon" \
    --SIM_TRAJECTORIES 1000 --TRAINING_DETER_SAMPLES 700 \
    --SEED "$seed" --DEVICE cuda:0 --STAGE1_THREADS "$OMP_NUM_THREADS" \
    --CASE_DIR "$output_root/seed_$seed" &
experiment_pid=$!

# At the wall-time warning, stop the worker cleanly. Resubmitting the same
# array resumes saved exploration/epoch boundaries; it never restarts finished work.
stop_experiment() {
    trap - USR1 TERM INT
    kill -TERM "$experiment_pid" 2>/dev/null || true
    wait "$experiment_pid" || true
    exit 143
}
trap stop_experiment USR1 TERM INT
wait "$experiment_pid"
echo "Finished seed=$seed"
