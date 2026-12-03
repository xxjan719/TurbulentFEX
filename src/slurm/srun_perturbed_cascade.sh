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
#SBATCH --mem=5gb
#SBATCH --gres=gpu:1
#SBATCH --array=1-3

# Submit from src/slurm, same as srun_example.sh.
# Array task 1, 2, 3 is the FEX search for that equation. Seed is 1234.
echo "===== SLURM JOB STARTED ====="
echo "Date      = $(date)"
echo "Host      = $(hostname -s)"
echo "Start Dir = $(pwd)"
echo "Dimension = ${SLURM_ARRAY_TASK_ID}  Seed = 1234"

module load conda
conda activate xxjan

cd ..
data="Example/MC_triad/Results/Results1/Results/perturbed_cascade/epsilon_0.2/seed_1234/noise_1.0/simulation_results_noise_1.0.npz"
if [[ "${SLURM_ARRAY_TASK_ID}" != 1 ]]; then
    echo "Waiting for the shared dataset from dimension 1"
    while [[ ! -f "$data" ]]; do sleep 30; done
fi
python -u 1stage_deterministic.py \
    --params_name perturbed_cascade \
    --SEED 1234 \
    --DEVICE cuda:0 \
    --TRAIN_WORKING_DIM "${SLURM_ARRAY_TASK_ID}"

echo "===== JOB FINISHED ====="
date
