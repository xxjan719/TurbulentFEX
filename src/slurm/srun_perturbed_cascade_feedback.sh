#!/bin/bash
#SBATCH --time=12:00:00
#SBATCH --job-name=FEX_perturbed_feedback
#SBATCH --output=FEX_perturbed_feedback_%j.out
#SBATCH --error=FEX_perturbed_feedback_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=xingjianxu@ufl.edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10gb
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@120

# One feedback correction, then fresh time-independent Stage-II training/evaluation.
# Submit with afterok on the completed baseline Stage-II job. No array.
set -eo pipefail
exec 2>&1
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate xxjan
set -u
repo_root="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
while [[ ! -f "$repo_root/src/feedback.py" ]]; do
    if [[ "$repo_root" == / ]]; then
        echo 'Cannot locate repository; submit from its root or export REPO_ROOT.' >&2
        exit 2
    fi
    repo_root="$(dirname "$repo_root")"
done
cd "$repo_root"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo 'Feedback updates all three equations jointly. Submit without --array.' >&2
    exit 2
fi
seed=1234
epsilon="${PERTURB_EPSILON:-0.2}"
output_root="${OUTPUT_ROOT:-$repo_root/src/Example/MC_triad/Results/Results1/Results/perturbed_cascade/epsilon_$epsilon}"
input_case="${FEEDBACK_INPUT_CASE_DIR:-$output_root/seed_$seed}"
round="${FEEDBACK_ROUND:-1}"
if [[ ! "$round" =~ ^[1-9][0-9]*$ ]]; then
    echo 'FEEDBACK_ROUND must be a positive integer.' >&2
    exit 2
fi
model="${FEEDBACK_MODEL:-TFDM}"
residual_samples="${RESIDUAL_SAMPLES:-20000}"
feedback_case="$output_root/feedback_round_$round/seed_$seed"
model_dir="$input_case/noise_1.0/second_stage_${residual_samples}_constant"
if [[ ! -f "$input_case/training_indices.npy" ]]; then
    echo "Stage-I training indices missing: $input_case/training_indices.npy" >&2
    exit 2
fi
read -r -a choices <<< "${STAGE2_CHOICES:-1 2 3 4}"
for choice in "${choices[@]}"; do
    if [[ ! "$choice" =~ ^[1-4]$ ]]; then
        echo "Invalid STAGE2_CHOICES entry: $choice" >&2
        exit 2
    fi
done
export MPLCONFIGDIR="$output_root/mpl_cache_feedback_${round}_$seed"
export XDG_CACHE_HOME="$output_root/cache_feedback_${round}_$seed"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('No CUDA device visible; check GPU allocation and the xxjan environment.')
print('PyTorch:', torch.__version__, '| GPU:', torch.cuda.get_device_name(0), flush=True)
PY

worker_pid=''
stop_feedback() {
    trap - USR1 TERM INT
    if [[ -n "$worker_pid" ]]; then
        kill -TERM "$worker_pid" 2>/dev/null || true
        wait "$worker_pid" || true
    fi
    exit 143
}
trap stop_feedback USR1 TERM INT
run_python() {
    python -u "$@" &
    worker_pid=$!
    wait "$worker_pid"
    worker_pid=''
}
echo "Feedback: model=$model seed=$seed epsilon=$epsilon input=$input_case output=$feedback_case"
run_python src/feedback.py --case perturbed_cascade --case-dir "$input_case" \
    --epsilon "$epsilon" --noise-level 1.0 --seed "$seed" \
    --model "$model" --model-dir "$model_dir" --sample-count 100000 --h 0.01 \
    --training-indices "$input_case/training_indices.npy" \
    --out "$feedback_case" --prepare-stage2 --resume

for choice in "${choices[@]}"; do
    echo "Stage II after feedback: choice=$choice case=$feedback_case"
    run_python src/2stage_stochastic_time_independent.py \
        --params_name perturbed_cascade --PERTURB_EPSILON "$epsilon" \
        --SEED "$seed" --NOISE_LEVEL 1.0 --DEVICE cuda:0 \
        --RESIDUAL_SAMPLES "$residual_samples" \
        --CASE_DIR "$feedback_case" --STAGE2_CHOICE "$choice"
done
echo "Feedback and Stage-II rerun completed: $feedback_case"
