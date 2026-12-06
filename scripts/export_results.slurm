#!/usr/bin/env bash
#SBATCH --job-name=ar-paper-export
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=ar-paper-export-%j.out
#SBATCH --error=ar-paper-export-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the ar-tracking repository root}"

export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/ar-export-mpl-${SLURM_JOB_ID}"
export SUNPY_CONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/ar-export-sunpy-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR" "$SUNPY_CONFIGDIR"

srun --ntasks=1 --cpus-per-task=1 \
    uv run --frozen --no-sync python -u scripts/export_research_results.py "$@"
