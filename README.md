# Solar Active-Region Tracking

Track solar active regions in HMI magnetograms using threshold based active regions detection, global
temporal association, and recurrence matching across solar rotations. NOAA SRS
and HARP catalogs provide independent validation. Outputs include tracking tables,
magnetic evidence, HTML reviews, and animations.

## Setup and local run

Requires Python 3.13+, `uv`, CMake, a C++17 compiler, and development libraries for
OpenCV (core/imgproc), HDF5 C++, yaml-cpp, and CFITSIO.

```bash
uv sync --frozen
uv run cmake -S FDARP/detection -B FDARP/detection/build
uv run cmake --build FDARP/detection/build -j 8
```

Edit [configs/tracking_server.toml](configs/tracking_server.toml) to choose the UTC
start, frame count, cadence, and output directory. Run from the repository root:

```bash
uv run python main.py --config configs/tracking_server.toml --dry-run
uv run python main.py --config configs/tracking_server.toml --workers 4 --prefetch 4
```

Uncached observations require internet access. Repeat the command to resume;
use `--offline` with existing caches or `--stage track` to stop after tracking.

## Slurm

Complete setup on the cluster, then submit from the repository root:

```bash
sbatch scripts/run_tracking.slurm --workers 16 --prefetch 16
```

Adjust resources, partition, account, and module loads for your cluster. The
launcher defaults to 32 CPUs, 240 GB RAM, and 48 hours. Progress is saved to
`ar-tracking-<job-id>.out` and `<output>/logs/pipeline.log`.

## Main algorithms

| Step | Method |
|---|---|
| Detect | Signed magnetic thresholds, connected components, dilation, and bipolar overlap. |
| Vectorize | Rasterio/Shapely polygons on native pixel edges. |
| Predict | Howard differential rotation and solar disk projection. |
| Track | Polygon overlap, centroid proximity, and shape scores; global binary MILP association through SciPy HiGHS. |
| Match returns | Carrington-coordinate motion fits, magnetic FFT correlation, and gated global linear assignment. |
| Review | Independent NOAA/HARP comparisons and visual inspection. |

Split/merge labels describe component connectivity; they do not confirm physical
events. Missing observations and uncertain matches remain explicit.

## Tests and details

```bash
uv run python -m unittest discover -s tests -t . -v
```