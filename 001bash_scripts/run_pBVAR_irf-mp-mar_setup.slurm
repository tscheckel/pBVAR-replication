#!/bin/bash

#SBATCH --job-name=pBVAR-irf-mp-mar-setup
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4000
#SBATCH --time=00:30:00
#SBATCH -e 00log_pBVAR_irf-mp-mar/%x_%A_e.out
#SBATCH -o 00log_pBVAR_irf-mp-mar/%x_%A_o.out

echo "Running job $SLURM_JOB_NAME"

# run from the repo root: the submit_*.sh wrappers sbatch from there (override with PBVAR_REPO)
cd "${PBVAR_REPO:-$SLURM_SUBMIT_DIR}"

# rebuild the application input data set (FRED-MD + MA&R instrument)
pixi run Rscript 01codes/create_data_pBVAR-irf-mar.R
