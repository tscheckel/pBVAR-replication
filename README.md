# Robust Bayesian VARs through Power Posteriors — replication code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24756305.svg)](https://doi.org/10.5281/zenodo.24756305)

Replication package for

> Huber, F., Marcellino, M., and Scheckel, T. (2026). Robust Bayesian VARs through Power Posteriors.
> *Journal of Business & Economic Statistics*, forthcoming.

An earlier version circulated as *"Coarsened Bayesian VARs – Correcting BVARs for Incorrect Specification"*;
files named `cBVAR` refer to the same method.

The **powered BVAR (pBVAR)** raises each equation's likelihood to a power `phi_i ∈ (0,1]` (a power, or
Gibbs, posterior). Under the asymmetric conjugate prior of Chan (2022) each equation's power posterior is
Normal-Inverse-Gamma in closed form. The SafeBayes algorithm (Grünwald and van Ommen, 2017) selects `phi_i`
together with the Minnesota shrinkage hyperparameters, equation by equation. With `phi_i = 1` the model
reduces to a standard BVAR, which is the benchmark throughout the paper.

## Exhibits and the code that produces them

Exhibit numbers refer to the published article. "Pipeline" names the wrapper in `001bash_scripts/` that
runs the full chain (see [Running the code](#running-the-code)).

| Exhibit | Content | Pipeline | Script that writes it | Output file |
|---|---|---|---|---|
| Table 1 | Learning rates selected in the simple AR example (Sec. 2) | `submit_simple-example.sh` | `evaluation_pBVAR_simple-example.R` | `03results_pBVAR_simple-example/table_rows_simple_example.tex` |
| Table 2 | Monte Carlo: IRF RMSE, pBVAR vs BVAR | `submit_sim.sh` | `evaluation_pVAR_sim.jl` | `03results_pBVAR_sim/RMSE_compact.tex` |
| Table 3 | Monte Carlo: IRF log scores, pBVAR vs BVAR | `submit_sim.sh` | `evaluation_pVAR_sim.jl` | `03results_pBVAR_sim/LS_compact.tex` |
| Table 4 | Application: selected `phi`, `kappa_1`, `kappa_2` | `submit_app.sh` | `evaluation_pBVAR_irf-mp-mar.jl` | `03results_pBVAR_irf-mp-mar/param_wide.tex` |
| Table 5 | Application: forecast error variance decompositions | `submit_app.sh` | `evaluation_pBVAR_irf-mp-mar.jl` | `03results_pBVAR_irf-mp-mar/FEVD_compact.tex` |
| Figure 1 | Application: IRFs to a monetary policy shock | `submit_app.sh` | `evaluation_pBVAR_irf-mp-mar.jl` | `03results_pBVAR_irf-mp-mar/figures/irf_{INDPRO,CPIAUCSL,GS1}_{short,long}.pdf` |
| Figure 2 | Application: joint posterior of the INDPRO and CPIAUCSL responses | `submit_app.sh` | `evaluation_pBVAR_irf-mp-mar.jl` (with `aux_functions/plot_joint3d_compare_makie.jl`) | `03results_pBVAR_irf-mp-mar/figures/irf_joint_nhor={0,3,12}_{short,long}.png` |
| Figure 3 | Application: historical decomposition and counterfactual of INDPRO | `submit_app.sh` | `evaluation_pBVAR_irf-mp-mar.jl` | `03results_pBVAR_irf-mp-mar/figures/hist_{decomp,counterfactual}_mp_{short,long}.pdf` |
| Table B.1 | Monte Carlo: coverage of 90% credible intervals | `submit_sim.sh` | `evaluation_pVAR_sim.jl` | `03results_pBVAR_sim/CR_90.tex` |
| Figure B.1 | Controlled experiment: selected learning rates | `submit_case-study.sh` | `evaluation_pBVAR_case-study_wide.R` | `03results_pBVAR_case-study/figures/case_study_box_phi_wide.pdf` |
| Table B.2 | Controlled experiment: IRF accuracy tests | `submit_case-study.sh` | `evaluation_pBVAR_case-study.jl` | `03results_pBVAR_case-study/case_study_ttest.tex` |
| Table C.1 | Data used to calibrate the Monte Carlo DGPs | `submit_sim.sh` (setup step) | `create_data_pBVAR.R` | `04appendix/tables_appendix/data_app.tex` |

"short" and "long" are the specifications with P = 12 and P = 24 lags.

## Repository structure

```
src/                          Julia estimator (module pBVAR)
  run_pBVAR.jl                  run_pBVAR(): SafeBayes selection of phi and kappa, then posterior sampling
  get_ppost_mom.jl              power-posterior moments and power marginal likelihood for one equation
  pBVAR.jl                      module entry
01codes/                      scripts, one per pipeline step (see the table above)
  create_data_pBVAR.R           FRED-MD data for the Monte Carlo calibration (+ Table C.1)
  calibrate_sims_pBVAR.jl       estimates the DGP parameters -> 02inputs/sims/calibration.h5
  estimation_pBVAR_sim.jl       Monte Carlo: one replication of one DGP per call
  evaluation_pVAR_sim.jl        Monte Carlo tables
  estimation_pBVAR_case-study.jl / evaluation_pBVAR_case-study.jl / evaluation_pBVAR_case-study_wide.R
                                controlled experiment (Appendix B.2)
  create_data_pBVAR-irf-mar.R   data for the application
  estimation_pBVAR_irf-mp-mar.jl / evaluation_pBVAR_irf-mp-mar.jl
                                monetary policy application (Section 4)
  estimation_pBVAR_simple-example.R / evaluation_pBVAR_simple-example.R
                                simple AR example (Table 1), self-contained R
  aux_functions/                DGP simulator, FRED-MD transformations, joint-posterior plot
02inputs/data_source/         raw data (see Data availability)
02inputs/data_use/            processed data, written by the create_data_* scripts
02inputs/sims/                calibration.h5, written by calibrate_sims_pBVAR.jl
001bash_scripts/              SLURM job scripts and the submit_*.sh wrappers
03results_*/                  outputs; the exhibits in the paper are included (see Pre-computed results)
04appendix/                   Table C.1
Project.toml, Manifest.toml   Julia environment (exact versions)
```

## Software

- **Julia 1.12.5.** All package versions are pinned in `Manifest.toml`. Install them with
  ```bash
  julia --project=. -e 'using Pkg; Pkg.instantiate()'
  ```
  The helper package `BayesTime` is not in the General registry; `Pkg.instantiate()` fetches it from
  <https://github.com/tscheckel/BayesTime> at the commit recorded in the Manifest (tag `v0.1.0`). `BayesTime` depends on
  `RCall`, so R must be installed before instantiating the Julia environment.
- **R 4.5.2** (data preparation, the simple example, Figure B.1) with these packages, at the versions used:

  | Package | Version | Source |
  |---|---|---|
  | BVAR | 1.0.5 | CRAN |
  | dplyr | 1.1.4 | CRAN |
  | kableExtra | 1.4.1 | CRAN |
  | readxl | 1.4.5 | CRAN |
  | tidyr | 1.3.2 | CRAN |
  | tseries | 0.10-59 | CRAN |
  | zoo | 1.8-15 | CRAN |
  | fbi | 0.7.0 | GitHub, `remotes::install_github("cykbennie/fbi@9de0e1552245a76a917782fccecbb5650c85bd46")` |

  On our cluster R is provided through [pixi](https://pixi.sh), so the job scripts call
  `pixi run Rscript <script>`. Replace this with `Rscript <script>` (or your own environment manager).
- **SLURM** for the Monte Carlo and the controlled experiment (see runtimes below). Everything else runs on a
  workstation.

The code was run on Linux (Ubuntu 24.04 LTS and a RHEL 9 SLURM cluster).

## Data availability

All empirical inputs are in `02inputs/data_source/`:

- `fredmd_10-24.csv` — the FRED-MD monthly database (McCracken and Ng, 2016), vintage 2024-10, from
  <https://research.stlouisfed.org/econ/mccracken/fred-databases/>. Used for INDPRO, CPIAUCSL and GS1 in the
  application and for all series in the Monte Carlo calibration (Table C.1). Transformations follow
  Table C.1 and are applied by `aux_functions/transx.R`.
- `ff4_instruments_shared.xlsx` — the high-frequency monetary policy instrument of Miranda-Agrippino and
  Ricco (2021), extended by Degasperi and Ricco (2021), available January 1991 to December 2015.

The processed files in `02inputs/data_use/` and the calibration `02inputs/sims/calibration.h5` used for the
paper are included. The pipelines regenerate them (the processed data byte for byte).

## Pre-computed results

The repository contains the outputs behind every exhibit in the paper, so the tables and figures can be
inspected or compiled without rerunning anything: the LaTeX tables, figures and summary CSVs in
`03results_pBVAR_sim/`, `03results_pBVAR_irf-mp-mar/`, `03results_pBVAR_case-study/`,
`03results_pBVAR_simple-example/` and `04appendix/tables_appendix/`. The posterior draws the evaluation
scripts read (`store/` folders and `outputs.jld2`, several GB) are not included; the estimation pipelines
write them. Note that the `submit_*.sh` wrappers delete a section's old outputs before rerunning it.

## Running the code

### On a SLURM cluster (as done for the paper)

Each section of the paper has one wrapper. It removes that section's old outputs and submits the chain of
jobs with SLURM dependencies (data preparation → estimation → evaluation). Run it from the repository
root:

```bash
001bash_scripts/submit_simple-example.sh   # Table 1
001bash_scripts/submit_sim.sh              # Tables 2, 3, B.1, C.1
001bash_scripts/submit_case-study.sh       # Figure B.1, Table B.2
001bash_scripts/submit_app.sh              # Tables 4, 5, Figures 1-3
```

The four chains are independent, except that `submit_sim.sh` and `submit_case-study.sh` both rebuild
`calibration.h5` in their setup step; do not run them at the same time. `submit_sim.sh` and
`submit_case-study.sh` accept `REUSE_CALIB=1` to skip that step and use the calibration already on disk.

Before the first run, adapt the job scripts to your cluster: the `#SBATCH` resource lines, the line
`module use ~/.juliaup/bin`, which puts Julia on the path on our cluster, and the `pixi run` prefix of the R
calls (see Software).

### Without SLURM

Every estimation script reads the task index from `SLURM_ARRAY_TASK_ID`, so a single replication can be run
directly, e.g.

```bash
SLURM_ARRAY_TASK_ID=1 julia --project=. 01codes/estimation_pBVAR_sim.jl
```

The order of the steps is the one in the corresponding `submit_*.sh` and `.slurm` files. The application
needs no array:

```bash
Rscript 01codes/create_data_pBVAR-irf-mar.R
julia --project=. 01codes/estimation_pBVAR_irf-mp-mar.jl
julia --project=. 01codes/evaluation_pBVAR_irf-mp-mar.jl
```

### Runtimes

Measured on single cores of our cluster:

| Pipeline | Jobs | Time per job | Total |
|---|---|---|---|
| Simple example | 1 job, 16 cores | — | job time limit 2 hours |
| Monte Carlo | 24,000 array tasks | 3.3 min median, 17 min max | about 1,300 core-hours |
| Controlled experiment | 5,500 array tasks | 1.7 min median | about 155 core-hours |
| Application | 1 estimation job | about 40 min | under 1 hour |

Data preparation and the evaluation steps take a few minutes each.

### Environment variables

| Variable | Default | Effect |
|---|---|---|
| `PBVAR_REPO` | the repository containing the script | repository root used by the wrappers and jobs |
| `PBVAR_PLOTTING` | `0` | `1` displays diagnostic figures while running; output files are written either way |
| `PBVAR_BLAS_THREADS` | unset (BLAS default) | number of BLAS threads; `1` helps when many single-core tasks share a node |
| `PBVAR_RES_DIR` | `03results_pBVAR_sim/` | output directory of `estimation_pBVAR_sim.jl` |
| `PBVAR_SIM_T` | `600` | sample length in the Monte Carlo |
| `PBVAR_SIM_GRID` | `full` | `linear-gaussian` restricts the Monte Carlo to the correctly specified DGP |
| `REUSE_CALIB` | `0` | `1` makes `submit_sim.sh` / `submit_case-study.sh` reuse `calibration.h5` |

## Reproducibility

Random seeds are fixed in every script. Monte Carlo and controlled-experiment replication `r` uses seed
`10000 r`, so each array task is reproducible on its own; the application uses seed 5020. Results from different BLAS libraries or thread counts can differ
in the last digits.

## Citation

```
Huber, F., Marcellino, M., and Scheckel, T. (2026). Robust Bayesian VARs through Power Posteriors.
Journal of Business & Economic Statistics, forthcoming.
```

Replication package: Huber, F., Marcellino, M., and Scheckel, T. (2026). Replication package for
"Robust Bayesian VARs through Power Posteriors". Zenodo. <https://doi.org/10.5281/zenodo.24756305>

## License

MIT License, see `LICENSE`.

## Contact

Tobias Scheckel — tobias.scheckel@plus.ac.at
