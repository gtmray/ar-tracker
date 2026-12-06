#!/usr/bin/env bash
#SBATCH --job-name=ar-paper-eval
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=ar-paper-eval-%j.out
#SBATCH --error=ar-paper-eval-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the ar-tracking repository root}"
if [[ ! -f pyproject.toml || ! -d src/ar_tracker ]]; then
    echo "Submit from the ar-tracking repository root." >&2
    exit 1
fi
command -v uv >/dev/null || { echo "uv must be available on the compute node." >&2; exit 1; }

export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/ar-evaluation-mpl-${SLURM_JOB_ID}"
export SUNPY_CONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/ar-evaluation-sunpy-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR" "$SUNPY_CONFIGDIR"

srun --ntasks=1 --cpus-per-task=1 \
    uv run --frozen --no-sync python -u scripts/run_tracking_evaluation.py "$@"
