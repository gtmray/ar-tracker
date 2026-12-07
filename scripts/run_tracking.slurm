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
export SLURM_EXPORT_ENV=ALL
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OPENCV_FOR_THREADS_NUM=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/ar-tracking-mpl-${SLURM_JOB_ID}"
export SUNPY_CONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/ar-tracking-sunpy-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR" "$SUNPY_CONFIGDIR"

if [[ -n "${AR_TRACKING_DETECTOR_MODULES:-}" ]]; then
    read -r -a detector_modules <<< "$AR_TRACKING_DETECTOR_MODULES"
    module load "${detector_modules[@]}"
fi

export LD_LIBRARY_PATH="$HOME/.local/detector-libs:$HOME/.local/opencv/lib:$HOME/.local/cfitsio/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ -n "${AR_TRACKING_DETECTOR_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="$AR_TRACKING_DETECTOR_LIBRARY_PATH:$LD_LIBRARY_PATH"
fi

echo "Running on $(hostname)"

DETECTOR_SOURCE="$PWD/src/ar_tracker/detection"
DETECTOR_BUILD="$DETECTOR_SOURCE/build"
DETECTOR_BIN="$DETECTOR_BUILD/ar_detect"

project_detector_is_current() {
    local changed_source
    [[ -x "$DETECTOR_BIN" ]] || return 1
    changed_source="$(find "$DETECTOR_SOURCE" \
        -path "$DETECTOR_BUILD" -prune -o \
        -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' \
        -o -name '*.cmake' -o -name CMakeLists.txt \) \
        -newer "$DETECTOR_BIN" -print -quit)" || return 1
    [[ -z "$changed_source" ]]
}

echo "Synchronizing Python dependencies"
uv sync --frozen

pipeline_args=(--config configs/tracking_server.toml --stage all "$@")
echo "Validating pipeline configuration"
uv run --frozen --no-sync python main.py "${pipeline_args[@]}" --dry-run > /dev/null

if [[ -n "${AR_TRACKING_DETECTOR_BINARY:-}" ]]; then
    DETECTOR_BIN="$(uv run --frozen --no-sync python -c \
        'from ar_tracker.detection import detector_executable; print(detector_executable())')"
    export AR_TRACKING_DETECTOR_BINARY="$DETECTOR_BIN"
    echo "Using selected detector executable: $DETECTOR_BIN"
elif project_detector_is_current; then
    echo "Using up-to-date project detector: $DETECTOR_BIN"
else
    echo "Project detector is missing or its native sources changed; building from source."
    echo "Configuring AR/PIL detector"
    if ! uv run --frozen --no-sync cmake -S "$DETECTOR_SOURCE" -B "$DETECTOR_BUILD"; then
        echo "ERROR: Detector configuration failed. Compiler diagnostics follow:" >&2
        echo "If compute nodes lack development headers, build src/ar_tracker/detection on the login node, then resubmit. An up-to-date project binary is reused automatically." >&2
        uv run --frozen --no-sync python - "$DETECTOR_BUILD" <<'DIAGNOSTICS' || true
from pathlib import Path
import sys

build = Path(sys.argv[1])
cache = build / "CMakeCache.txt"
if cache.is_file():
    print("Selected compiler and dependency paths:")
    for line in cache.read_text(errors="replace").splitlines():
        if line.startswith(("CMAKE_CXX_COMPILER:", "HDF5_", "OpenCV_DIR:", "CFITSIO_")):
            print(line)

for name in ("CMakeConfigureLog.yaml", "CMakeError.log"):
    path = build / "CMakeFiles" / name
    if not path.is_file():
        continue
    lines = path.read_text(errors="replace").splitlines()[-2000:]
    hits = [index for index, line in enumerate(lines) if "hdf5" in line.lower() or "h5c++" in line]
    if hits:
        print(f"HDF5 diagnostics from {path}:")
        selected = set()
        for index in hits[-4:]:
            selected.update(range(max(0, index - 5), min(len(lines), index + 60)))
        for index in sorted(selected):
            print(lines[index])
    else:
        print(f"Recent diagnostics from {path}:")
        print("\n".join(lines[-80:]))
DIAGNOSTICS
        exit 1
    fi

    echo "Building AR/PIL detector with ${SLURM_CPUS_PER_TASK} allocated CPUs"
    uv run --frozen --no-sync cmake --build "$DETECTOR_BUILD" \
        --parallel "$SLURM_CPUS_PER_TASK"
fi

if [[ ! -x "$DETECTOR_BIN" ]]; then
    echo "ERROR: Detector executable is missing or not executable: $DETECTOR_BIN" >&2
    exit 1
fi

echo "AR/PIL detector runtime libraries:"
if ! detector_libraries="$(ldd "$DETECTOR_BIN" 2>&1)"; then
    echo "$detector_libraries" >&2
    echo "ERROR: Cannot inspect the detector's libraries. Check the executable and loaded library modules." >&2
    exit 1
fi
printf '%s\n' "$detector_libraries"

if [[ "$detector_libraries" == *"not found"* ]]; then
    echo "ERROR: AR/PIL detector has missing shared libraries."
    exit 1
fi

# Run tracking, independent NOAA association, archive, and analysis by default.
# Later command-line options override these defaults, including --stage.
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    uv run --frozen --no-sync python -u main.py \
    "${pipeline_args[@]}"
