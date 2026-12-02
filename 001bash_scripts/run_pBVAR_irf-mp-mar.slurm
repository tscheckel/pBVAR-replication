#!/bin/bash

#SBATCH --job-name=pBVAR-irf-mp-mar
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8000
#SBATCH --time=04:00:00
#SBATCH -e 00log_pBVAR_irf-mp-mar/%x_%A_e.out
#SBATCH -o 00log_pBVAR_irf-mp-mar/%x_%A_o.out

echo "Running job $SLURM_JOB_NAME"

# run from the repo root: the submit_*.sh wrappers sbatch from there (override with PBVAR_REPO)
cd "${PBVAR_REPO:-$SLURM_SUBMIT_DIR}"

module use ~/.juliaup/bin

julia --project=. 01codes/estimation_pBVAR_irf-mp-mar.jl
