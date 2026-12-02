#!/bin/bash

#SBATCH --job-name=pBVAR-case-study-eval
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8000
#SBATCH --time=00:30:00
#SBATCH -e 00log_pBVAR_case-study/%x_%A_e.out
#SBATCH -o 00log_pBVAR_case-study/%x_%A_o.out

echo "Running job $SLURM_JOB_NAME"

# run from the repo root: the submit_*.sh wrappers sbatch from there (override with PBVAR_REPO)
cd "${PBVAR_REPO:-$SLURM_SUBMIT_DIR}"

module use ~/.juliaup/bin

julia --project=. 01codes/evaluation_pBVAR_case-study.jl

# Appendix C figure (case_study_box_phi_wide.pdf) from the case_study_phi.csv
# the Julia eval just wrote
pixi run Rscript 01codes/evaluation_pBVAR_case-study_wide.R
