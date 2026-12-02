#!/bin/bash
#SBATCH --time=12:00:00
#SBATCH --job-name=FEX_perturbed_II
#SBATCH --output=FEX_perturbed_II_%j.out
#SBATCH --error=FEX_perturbed_II_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=xingjianxu@ufl.edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10gb
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@120

# One joint stochastic job after Stage-I integration; fixed seed 1234.
set -eo pipefail
exec 2>&1
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate xxjan
set -u
repo_root="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
while [[ ! -f "$repo_root/src/2stage_stochastic_time_independent.py" ]]; do
    if [[ "$repo_root" == / ]]; then
        echo 'Cannot locate repository; submit from its root or export REPO_ROOT.' >&2
        exit 2
    fi
    repo_root="$(dirname "$repo_root")"
done
cd "$repo_root"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo 'Stage II models all three components together. Submit without --array.' >&2
    exit 2
fi
seed=1234
residual_samples="${RESIDUAL_SAMPLES:-20000}"
epsilon="${PERTURB_EPSILON:-0.2}"
output_root="${OUTPUT_ROOT:-$repo_root/src/Example/MC_triad/Results/Results1/Results/perturbed_cascade/epsilon_$epsilon}"
case_dir="$output_root/seed_$seed"
if [[ ! -d "$case_dir" ]]; then
    echo "Stage-I directory missing: $case_dir. Complete Stage I first." >&2
    exit 2
fi
export MPLCONFIGDIR="$output_root/mpl_cache_stage2_$seed"
export XDG_CACHE_HOME="$output_root/cache_stage2_$seed"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('No CUDA device visible; check GPU allocation and the xxjan environment.')
print('PyTorch:', torch.__version__, '| GPU:', torch.cuda.get_device_name(0), flush=True)
PY

read -r -a choices <<< "${STAGE2_CHOICES:-1 2 3 4}"
for choice in "${choices[@]}"; do
    if [[ ! "$choice" =~ ^[1-4]$ ]]; then
        echo "Invalid STAGE2_CHOICES entry: $choice (allowed: 1 2 3 4)" >&2
        exit 2
    fi
done
stage2_pid=''
stop_stage2() {
    trap - USR1 TERM INT
    if [[ -n "$stage2_pid" ]]; then
        kill -TERM "$stage2_pid" 2>/dev/null || true
        wait "$stage2_pid" || true
    fi
    exit 143
}
trap stop_stage2 USR1 TERM INT
for choice in "${choices[@]}"; do
    echo "Stage II: epsilon=$epsilon seed=$seed choice=$choice"
    python -u src/2stage_stochastic_time_independent.py \
        --params_name perturbed_cascade --PERTURB_EPSILON "$epsilon" \
        --SEED "$seed" --NOISE_LEVEL 1.0 --DEVICE cuda:0 \
        --RESIDUAL_SAMPLES "$residual_samples" \
        --CASE_DIR "$case_dir" --STAGE2_CHOICE "$choice" &
    stage2_pid=$!
    wait "$stage2_pid"
    stage2_pid=''
done
echo "Finished Stage II for seed=$seed"
