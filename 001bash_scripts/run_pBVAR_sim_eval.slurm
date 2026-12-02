#!/bin/bash

#SBATCH --job-name=pBVAR_sim-eval
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=16000
#SBATCH --time=02:00:00
#SBATCH -e 000log_pBVAR_sim/%x_%A_e.out
#SBATCH -o 000log_pBVAR_sim/%x_%A_o.out

echo "Running job $SLURM_JOB_NAME"

# run from the repo root: the submit_*.sh wrappers sbatch from there (override with PBVAR_REPO)
cd "${PBVAR_REPO:-$SLURM_SUBMIT_DIR}"

module use ~/.juliaup/bin

julia --project=. 01codes/evaluation_pVAR_sim.jl
