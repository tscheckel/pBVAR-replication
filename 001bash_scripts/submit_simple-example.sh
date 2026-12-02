#!/bin/bash
# submit_simple-example.sh — canonical entry point for the SIMPLE EXAMPLE
# (Section 2.5 / Appendix A.2, Table 1: learning rates selected by SafeBayes for
# an AR(24) fitted to AR(1) data with SV or Student-t errors).
#
# Workflow: targeted-clean old outputs -> submit the estimation job (R, forked
# over 16 cores) -> submit eval chained afterok the estimation, which writes the
# LaTeX rows of Table 1. No data or calibration step: the DGP is fully specified
# in the estimation script.
# ALWAYS launch the simple example through this wrapper, never by sbatch'ing
# the .slurm files directly: a raw sbatch skips the clean.
#
# HPC-rule compliant: only bare `rm <file>` is used (no rm -r / -rf / -f).
# Empty globs are guarded by nullglob so `rm` is never called with a stray arg.

set -uo pipefail
shopt -s nullglob

# repo root = the parent of this script's folder (override with PBVAR_REPO)
REPO="${PBVAR_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RES="$REPO/03results_pBVAR_simple-example"
LOG="$REPO/00log_pBVAR_simple-example"
SLURM_EST="001bash_scripts/run_pBVAR_simple-example.slurm"
SLURM_EVAL="001bash_scripts/run_pBVAR_simple-example_eval.slurm"

cd "$REPO"

# rm a glob's worth of files with bare `rm` only; no-op if nothing matches.
rm_glob() { local f=("$@"); [ "${#f[@]}" -gt 0 ] && rm "${f[@]}"; }


echo "== Cleaning old simple-example outputs (targeted) =="
rm_glob "$LOG"/*                     # SLURM stdout/stderr from the previous run
for x in "$RES/simple_example.csv" "$RES/simple_example.rds" "$RES/table_rows_simple_example.tex"; do
    [ -f "$x" ] && rm "$x"
done

mkdir -p "$RES" "$LOG"

echo "== Submitting estimation job =="
EST_ID=$(sbatch --parsable "$SLURM_EST")
if [ -z "${EST_ID:-}" ]; then
    echo "ERROR: estimation sbatch failed; not submitting eval." >&2
    exit 1
fi
echo "  estimation job: $EST_ID"

echo "== Submitting eval (afterok the estimation) =="
EVAL_ID=$(sbatch --parsable --dependency=afterok:"$EST_ID" "$SLURM_EVAL")
echo "  eval job: ${EVAL_ID:-<submit failed>} (depends on $EST_ID)"

echo
echo "Done. Monitor with:  squeue -u \$USER"
