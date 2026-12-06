#!/usr/bin/env bash
#SBATCH --job-name=ar-tracking
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --output=ar-tracking-%j.out
#SBATCH --error=ar-tracking-%j.out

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
export SUNPY_CONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/ar-tracking-sunpy-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR" "$SUNPY_CONFIGDIR"

# FDARP runtime dependencies
FDARP_BIN="$PWD/FDARP/detection/build/fdarp_detect"

if [[ -n "${AR_TRACKING_FDARP_MODULES:-}" ]]; then
    read -r -a fdarp_modules <<< "$AR_TRACKING_FDARP_MODULES"
    module load "${fdarp_modules[@]}"
fi

export LD_LIBRARY_PATH="$HOME/.local/opencv/lib:$HOME/.local/cfitsio/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ -n "${AR_TRACKING_FDARP_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="$AR_TRACKING_FDARP_LIBRARY_PATH:$LD_LIBRARY_PATH"
fi

export LD_LIBRARY_PATH="$HOME/.local/fdarp-libs:$HOME/.local/opencv/lib:$HOME/.local/cfitsio/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "Running on $(hostname)"
echo "FDARP runtime libraries:"
ldd "$FDARP_BIN"

if ldd "$FDARP_BIN" | grep -q "not found"; then
    echo "ERROR: FDARP has missing shared libraries."
    exit 1
fi

# Install/build once before submission; compute nodes can then run without PyPI.
# Run tracking, independent NOAA association, archive, and analysis by default.
# Later command-line options override these defaults, including --stage.
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    uv run --frozen --no-sync python -u main.py \
    --config configs/tracking_server.toml --stage all --workers 16 --prefetch 16 "$@"
