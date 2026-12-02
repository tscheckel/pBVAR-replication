#!/bin/bash

#SBATCH --job-name=pBVAR-simple-example-eval
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2000
#SBATCH --time=00:10:00
#SBATCH -e 00log_pBVAR_simple-example/%x_%A_e.out
#SBATCH -o 00log_pBVAR_simple-example/%x_%A_o.out

echo "Running job $SLURM_JOB_NAME"

# run from the repo root: the submit_*.sh wrappers sbatch from there (override with PBVAR_REPO)
cd "${PBVAR_REPO:-$SLURM_SUBMIT_DIR}"

# LaTeX body rows of Table 1 (tab:simple_example)
pixi run Rscript 01codes/evaluation_pBVAR_simple-example.R
