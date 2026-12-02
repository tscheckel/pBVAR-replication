#!/bin/bash

#SBATCH --job-name=pBVAR_sim
#SBATCH --array=1-24000
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=30000
#SBATCH --time=08:00:00
#SBATCH -e 000log_pBVAR_sim/estim_%x_%A_%a_e.out
#SBATCH -o 000log_pBVAR_sim/estim_%x_%A_%a_o.out

echo "Running job $SLURM_JOB_NAME with ID $SLURM_ARRAY_TASK_ID"

# run from the repo root: the submit_*.sh wrappers sbatch from there (override with PBVAR_REPO)
cd "${PBVAR_REPO:-$SLURM_SUBMIT_DIR}"

module use ~/.juliaup/bin

echo "Estimate pBVAR simulations"
julia --project=. 01codes/estimation_pBVAR_sim.jl
