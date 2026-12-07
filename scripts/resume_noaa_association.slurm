#!/usr/bin/env bash
#SBATCH --job-name=ar-noaa-resume
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=ar-noaa-resume-%j.out
#SBATCH --error=ar-noaa-resume-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the ar-tracking repository root}"

export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/ar-noaa-mpl-${SLURM_JOB_ID}"
export SUNPY_CONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/ar-noaa-sunpy-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR" "$SUNPY_CONFIGDIR"

srun --ntasks=1 --cpus-per-task=1 \
    uv run --frozen --no-sync python -u scripts/resume_noaa_association.py "$@"
