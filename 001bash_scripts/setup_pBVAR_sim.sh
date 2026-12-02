#!/bin/bash

#SBATCH --job-name=setup_pBVAR
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=20000
#SBATCH --time=08:00:00
#SBATCH -e 000log_pBVAR_sim/setup_%j_e.out
#SBATCH -o 000log_pBVAR_sim/setup_%j_o.out

# Setup script for pBVAR simulations
# Submit with: sbatch 00bash_scripts/setup_pBVAR_sim.sh
# Then submit array job with: sbatch run_pBVAR_sim.slurm
# dependencies: pixi, Julia with Pkg environments (amend according to your own specifications)

set -e  # Exit on error

echo "Step 1: Prepare data"
pixi run R < 01codes/create_data_pBVAR.R --vanilla

echo "Step 2: Calibrate simulations"
module use ~/.juliaup/bin
julia --project=. 01codes/calibrate_sims_pBVAR.jl
