#!/bin/bash

#SBATCH --job-name=pBVAR-case-study
#SBATCH --array=1-5500
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=6000
#SBATCH --time=03:00:00
#SBATCH -e 00log_pBVAR_case-study/%x_%A_%a_e.out
#SBATCH -o 00log_pBVAR_case-study/%x_%A_%a_o.out

echo "Running job $SLURM_JOB_NAME with ID $SLURM_ARRAY_TASK_ID"

# run from the repo root: the submit_*.sh wrappers sbatch from there (override with PBVAR_REPO)
cd "${PBVAR_REPO:-$SLURM_SUBMIT_DIR}"

module use ~/.juliaup/bin

julia --project=. 01codes/estimation_pBVAR_case-study.jl
