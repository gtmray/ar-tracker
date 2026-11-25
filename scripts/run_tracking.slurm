#!/usr/bin/env bash
#SBATCH --job-name=ar-tracking
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=48:00:00
#SBATCH --output=ar-tracking-%j.out
#SBATCH --error=ar-tracking-%j.err

set -euo pipefail

# Submit from the repository root. Add your cluster's module loads if required.
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
if [[ ! -f pyproject.toml || ! -d src/ar_tracker ]]; then
    echo "Submit scripts/run_tracking.slurm from the ar-tracking repository root." >&2
    exit 1
fi
command -v uv >/dev/null || { echo "uv must be available on the compute node." >&2; exit 1; }

export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OPENCV_FOR_THREADS_NUM=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/ar-tracking-mpl-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"

# Install/build once before submission; compute nodes can then run without PyPI.
# Later command-line options override these defaults.
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    uv run --frozen --no-sync python -u main.py \
    --config configs/tracking_server.toml --workers 16 --prefetch 16 "$@"
