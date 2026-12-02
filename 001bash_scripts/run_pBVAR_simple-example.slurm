#!/bin/bash

#SBATCH --job-name=pBVAR-simple-example
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2000
#SBATCH --time=02:00:00
#SBATCH -e 00log_pBVAR_simple-example/%x_%A_e.out
#SBATCH -o 00log_pBVAR_simple-example/%x_%A_o.out

echo "Running job $SLURM_JOB_NAME"

# run from the repo root: the submit_*.sh wrappers sbatch from there (override with PBVAR_REPO)
cd "${PBVAR_REPO:-$SLURM_SUBMIT_DIR}"

# Table 1 simple example: 500 replications per cell, forked over the allocated
# cores (pass them explicitly: detectCores() would see the whole node).
# Seeds are fixed per cell and replication, so the core count does not matter.
pixi run Rscript 01codes/estimation_pBVAR_simple-example.R 500 "$SLURM_CPUS_PER_TASK"
