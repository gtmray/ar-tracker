# Solar Active-Region Tracking

Track solar active regions in HMI magnetograms using threshold-based segmentation, vector-based spatial representation, solar differential rotation, and global temporal association through Integer Linear Programming (ILP). The framework models region evolution, including continuation, splitting, merging, appearance, and disappearance, as a directed acyclic graph (DAG). NOAA SRS provide independent reference-based evaluation. Outputs include tracking tables, lineage graphs, catalog reviews, and visible-disk animations.

## Project directories

| Directory | Purpose |
|---|---|
| `src/ar_tracker/` | Tracking package, including the native AR/PIL detector. |
| `configs/` | TOML settings for observation periods, storage, execution, and analysis. |
| `scripts/` | Slurm launchers, result exports, and evaluation utilities. |

Inside `src/ar_tracker/`, `detection/` contains the C++ detector; `data/` and
`surya/` handle input data; `geometry/` handles coordinates and polygons;
`tracking/` and `pipeline/` perform association and run orchestration.
`catalogs/` provides NOAA/HARP checks, `storage/` manages archives, `evaluation/`
compares tracking methods, and `visualization/` produces figures and animations.

## Setup and local run

Requires Python 3.13+, `uv`, CMake, a C++17 compiler, and development libraries for
OpenCV (core/imgproc), HDF5 C++, yaml-cpp, and CFITSIO. Run these commands from
the repository root:

```bash
uv sync --frozen
uv run cmake -S src/ar_tracker/detection -B src/ar_tracker/detection/build
uv run cmake --build src/ar_tracker/detection/build -j 8
```

CMake searches for CFITSIO in system locations, `$HOME/.local/cfitsio`, and
`$HOME/.local`. For another installation, pass its prefix explicitly:

```bash
uv run cmake -S src/ar_tracker/detection -B src/ar_tracker/detection/build \
  -DCFITSIO_ROOT="$HOME/.local/cfitsio" && \
uv run cmake --build src/ar_tracker/detection/build -j 8
```

The prefix must contain `include/fitsio.h` (or `include/cfitsio/fitsio.h`) and
`lib/libcfitsio.so` on Linux; `lib64/` and macOS `.dylib` libraries are also
supported. A cluster module may provide the same files. Configuration must finish
successfully before the build command can run; a failed configuration does not
generate a Makefile.

Detector sources and configuration live in `src/ar_tracker/detection`; the
comparison geometry helpers live in `src/ar_tracker/geometry/baseline_geometry.py`.
The tracker uses the bundled detector by default. A custom `detector_root` points
directly to a directory containing `config.yaml` and `build/ar_detect`.
The temporal CLI accepts the same override as `--detector-root`. Slurm library
and module overrides use `AR_TRACKING_DETECTOR_LIBRARY_PATH` and
`AR_TRACKING_DETECTOR_MODULES`.

Edit [configs/tracking_server.toml](configs/tracking_server.toml) to choose the UTC
start, frame count, and cadence. This configuration defaults to a cluster scratch
directory; the local example below overrides it with `artifacts/local_run`.
First inspect the resolved settings, then run:

```bash
uv run ar-tracker --config configs/tracking_server.toml \
  --output artifacts/local_run --workers 4 --prefetch 4 --dry-run
uv run ar-tracker --config configs/tracking_server.toml \
  --output artifacts/local_run --workers 4 --prefetch 4
```

`uv run python main.py` is an equivalent entry point. TOML paths resolve relative
to the configuration file; a relative `--output` resolves from the working
directory. Use `uv run ar-tracker --help` to list available options.

Uncached observations require internet access. Repeat the same command to resume.
Use `--offline` when observation and NOAA SRS caches are available, or
`--stage track` to run through tracking and stop before visualization and catalog
analysis. The default run also creates figures, independent NOAA association,
an archive, and research exports.

## Slurm

Complete setup on the cluster, then submit from the repository root:

```bash
sbatch scripts/run_tracking.slurm --workers 16 --prefetch 16
```

The launcher uses `configs/tracking_server.toml`; edit its output path for your
cluster. Adjust the time limit, partition, account, and module loads as needed.
The script requests 32 CPUs and 240 GB RAM. Progress is saved to
`ar-tracking-<job-id>.out` and `<output>/logs/pipeline.log`.

## Main algorithms

| Step | Method |
|---|---|
| Detect | Signed magnetic thresholds, connected components, dilation, and bipolar overlap. |
| Vectorize | Rasterio/Shapely polygons on native pixel edges. |
| Predict | Howard differential rotation and solar disk projection. |
| Track | Polygon overlap, centroid proximity, and shape scores; global binary MILP association through SciPy HiGHS. |
| Review | Independent NOAA  comparisons and visual inspection. |

Split/merge labels describe component connectivity; they do not confirm physical
events. Missing observations and uncertain matches remain explicit.
