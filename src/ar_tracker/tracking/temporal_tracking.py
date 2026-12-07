"""Download a small LOS-only sequence and solve offline AR temporal tracking."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.error import HTTPError

import click
import h5netcdf
import h5py
import numpy as np
import pandas as pd
import shapely
from astropy.io import fits
from astropy.time import Time
from loguru import logger
from rasterio.features import shapes
from rasterio.transform import Affine
from scipy import ndimage
from shapely.geometry import mapping, shape

from ar_tracker.data.detection import (
    generate_detection_mask,
    validate_detector_installation,
)
from ar_tracker.detection import DETECTOR_ROOT, detector_executable
from ar_tracker.geometry.disk_grid import DiskGrid
from ar_tracker.geometry.mask_vectors import load_frame_vectors, save_frame_vectors
from ar_tracker.surya.transfer import RangeReader
from ar_tracker.tracking.temporal import (
    ARDetection,
    ARFrame,
    TemporalSettings,
    solve_events,
)


def fetch_los(stamp: str, destination: Path, local: Path | None) -> None:
    """Cache just hmi_m and its metadata, using public S3 byte ranges."""
    if destination.exists():
        return
    url = (
        f"https://nasa-surya-bench.s3.amazonaws.com/{stamp[:4]}/{stamp[4:6]}/{stamp}.nc"
    )
    if local is not None and local.is_file():
        with h5netcdf.File(local, "r") as source:
            plane = np.asarray(source.variables["hmi_m"][:], dtype=np.float32)
            attrs = dict(source.variables["hmi_m"].attrs)
            nominal = str(source.attrs["data_time"])
        provenance = dict(source=str(local.resolve()), downloaded_bytes=0)
    else:
        with RangeReader(url) as remote:
            with h5py.File(remote, "r") as source:
                nominal = source.attrs["data_time"]
                if isinstance(nominal, bytes):
                    nominal = nominal.decode()
                plane = np.asarray(source["hmi_m"][:], dtype=np.float32)
                attrs = dict(source["hmi_m"].attrs)
            provenance = dict(
                source=url,
                source_etag=remote.etag,
                downloaded_bytes=remote.bytes_received,
                source_bytes=remote.size,
            )
    if nominal != stamp or plane.ndim != 2:
        raise ValueError(f"Source timestamp/shape mismatch for {stamp}.")
    metadata = {
        key: value.decode() if isinstance(value, bytes) else str(value)
        for key, value in attrs.items()
        if key in ("t_obs", "meta_0", "meta_1", "qflag")
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".part.npz")
    np.savez_compressed(
        temporary,
        magnetogram=plane,
        metadata=json.dumps(metadata),
        provenance=json.dumps(provenance),
    )
    temporary.replace(destination)


def observation_utc(t_obs: str) -> str:
    """Convert the explicitly supplied HMI TAI observation time to UTC."""
    if not t_obs.endswith("_TAI"):
        raise ValueError(f"Expected explicit TAI observation time, got {t_obs!r}.")
    date, clock, _ = t_obs.split("_")
    return Time(f"{date.replace('.', '-')}T{clock}", scale="tai").utc.isot + "Z"


def fetch_scheduled(arguments: tuple[str, Path, Path | None]) -> str:
    """Fetch one scheduled source, preserving explicit missing-source status."""
    try:
        fetch_los(*arguments)
        return "ok"
    except HTTPError as error:
        if error.code != 404:
            raise
        return "missing"


def _read_feature_cache(path: Path) -> dict | None:
    """Read cached features, treating damaged compressed JSON as a cache miss."""
    try:
        record = json.loads(gzip.decompress(path.read_bytes()))
    except (
        gzip.BadGzipFile,
        EOFError,
        zlib.error,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as error:
        logger.warning("Rebuilding unreadable feature cache {}: {}", path, error)
        return None
    if not isinstance(record, dict):
        logger.warning(
            "Rebuilding unreadable feature cache {}: expected JSON object", path
        )
        return None
    return record


def _write_feature_cache(path: Path, record: dict) -> None:
    """Publish compressed features only after a complete write on the same filesystem."""
    content = gzip.compress(json.dumps(record).encode(), mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_frame(
    cache: Path,
    output: Path,
    detector_root: Path,
    index: int,
    timestamp: str,
) -> ARFrame:
    """Detect ARs on the native grid and cache exact pixel-edge polygons."""
    stamp = pd.Timestamp(timestamp).strftime("%Y%m%d_%H%M")
    feature_path = output / "frames" / f"{stamp}.json.gz"
    with np.load(cache, allow_pickle=False) as bundle:
        metadata = json.loads(str(bundle["metadata"]))
        provenance = json.loads(str(bundle["provenance"]))
        magnetogram = bundle["magnetogram"]
    detector_config = validate_detector_installation(detector_root)
    signature = hashlib.sha256(
        json.dumps(
            dict(
                parameters=detector_config["parameters"],
                metadata=metadata,
                los_sha256=hashlib.sha256(magnetogram.tobytes()).hexdigest(),
                source=provenance,
                binary_sha256=hashlib.sha256(
                    detector_executable(detector_root).read_bytes()
                ).hexdigest(),
            ),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if feature_path.exists():
        cached = _read_feature_cache(feature_path)
        if cached is not None and cached.get("signature") == signature:
            save_frame_vectors(output / "frames" / f"{stamp}.npz", cached)
            return load_frame(feature_path, index)
    if int(metadata.get("qflag", "0")) != 0:
        return ARFrame(
            index,
            timestamp,
            observation_utc(metadata["t_obs"]),
            None,
            (),
            status="quality_rejected",
        )
    processed = json.loads(metadata["meta_1"])
    header = fits.Header()
    for key, value in processed.items():
        if value is not None and len(key) <= 8 and isinstance(value, (str, int, float)):
            header[key.upper()] = value
    observed = observation_utc(metadata["t_obs"])
    header["DATE-OBS"] = observed.removesuffix("Z")
    with TemporaryDirectory(prefix="detector-temporal-") as directory:
        work = Path(directory)
        source = work / "magnetogram.fits"
        fits.PrimaryHDU(data=magnetogram, header=header).writeto(source)
        mask_path = generate_detection_mask(
            source, work / "mask.h5", detector_root=detector_root
        )
        with h5py.File(mask_path) as mask_file:
            labels, count = ndimage.label(
                mask_file["union_with_intersect"][:] > 0,
                structure=np.ones((3, 3), dtype=int),
            )
            measured = json.loads(mask_file.attrs["geometry_json"])
    geometry = DiskGrid.from_header(header, measured)
    parts: dict[int, list[shapely.Geometry]] = {}
    for polygon, label in shapes(
        labels.astype(np.int32),
        mask=labels > 0,
        connectivity=4,
        transform=Affine.translation(-0.5, -0.5),
    ):
        parts.setdefault(int(label), []).append(shape(polygon))
    features = []
    for component_id, pieces in sorted(parts.items()):
        polygon = shapely.union_all(pieces)
        if not polygon.is_valid or polygon.area != np.count_nonzero(
            labels == component_id
        ):
            raise ValueError(f"Invalid polygon footprint at {stamp}/{component_id}.")
        features.append(dict(component_id=component_id, geometry=mapping(polygon)))
    raw_geometry = asdict(geometry)
    raw_geometry["orientation"] = geometry.orientation.tolist()
    record = dict(
        timestamp=timestamp,
        observed_utc=observed,
        input_t_obs=metadata["t_obs"],
        geometry=raw_geometry,
        signature=signature,
        detector_parameters=detector_config["parameters"],
        provenance=provenance,
        shape=list(labels.shape),
        regions=count,
        features=features,
    )
    _write_feature_cache(feature_path, record)
    save_frame_vectors(output / "frames" / f"{stamp}.npz", record)
    return load_frame(feature_path, index)


def load_frame(path: Path, index: int) -> ARFrame:
    """Load cached polygons, preserving schedule position and local IDs."""
    record = (
        load_frame_vectors(path)
        if path.suffix == ".npz"
        else json.loads(gzip.decompress(path.read_bytes()))
    )
    raw = record["geometry"]
    raw["orientation"] = np.array(raw["orientation"])
    geometry = DiskGrid(**raw)
    detections = tuple(
        ARDetection(
            node_id=f"{index:03d}:{item['component_id']:04d}",
            frame=index,
            timestamp=record["timestamp"],
            component_id=item["component_id"],
            polygon=shape(item["geometry"]),
        )
        for item in record["features"]
    )
    return ARFrame(
        index,
        record["timestamp"],
        record["observed_utc"],
        geometry,
        detections,
    )


def export_tracking(
    frames: list[ARFrame], output: Path, settings: TemporalSettings
) -> dict:
    """Write readable tables, full event lineage, candidates, and solver audit."""
    nodes, events, candidates, audit = solve_events(frames, settings)
    for name, table in (
        ("nodes", nodes),
        ("events", events),
        ("candidates", candidates),
    ):
        exported = table.copy()
        for column in exported:
            if exported[column].map(lambda item: isinstance(item, list)).any():
                exported[column] = exported[column].map(json.dumps)
        exported.to_csv(output / f"{name}.csv", index=False)
    edges = [
        dict(
            source=p,
            target=c,
            event_id=row.event_id,
            kind=row.kind,
            interpretation=row.interpretation,
        )
        for row in events.itertuples()
        for p in row.parents
        for c in row.children
    ]
    lineage = dict(
        nodes=nodes.to_dict("records"),
        edges=edges,
        events=events.to_dict("records"),
    )
    (output / "lineage.json").write_text(json.dumps(lineage, indent=2))
    audit.update(
        settings=asdict(settings),
        requested_frames=len(frames),
        successful_frames=sum(f.status == "ok" for f in frames),
        quality_rejected_frames=sum(f.status == "quality_rejected" for f in frames),
        missing_frames=sum(f.status == "missing" for f in frames),
        event_counts=events.kind.value_counts().to_dict(),
        tracks=int(nodes.track_id.nunique()),
        active_region_ids=int(nodes.explode("ar_ids").ar_ids.nunique()),
        interpretation_counts=events.interpretation.value_counts().to_dict(),
        rotation="Howard latitude-dependent rotation; mean synodic correction",
        geometry="SunPy heliographic SIN WCS; measured disk; processed meta_1 orientation/B0",
        scope="visible-disk component associations and persistent AR grouping; branch candidates are not physical confirmations; no far-side re-identification",
    )
    (output / "tracking_summary.json").write_text(json.dumps(audit, indent=2))
    return audit


def retrack_cached(
    source: Path,
    output: Path,
    settings: TemporalSettings | None = None,
    *,
    count: int | None = None,
) -> dict:
    """Solve cached detections into a separate output without rerunning the detector.

    Input image and polygon caches are linked rather than copied. Keeping the
    source output intact allows direct comparisons with earlier associations.

    Parameters
    ----------
    source : pathlib.Path
        Existing tracking run with cached detections and an inventory.
    output : pathlib.Path
        Separate destination for the new association results.
    settings : TemporalSettings, optional
        Association settings. Defaults to the standard tracking settings.
    count : int, optional
        Number of initial scheduled observations to use, including missing or
        rejected slots. Must be between two and the source inventory length.

    Returns
    -------
    dict
        Solver audit and tracking summary for the selected observations.
    """
    source, output = source.resolve(), output.resolve()
    if source == output:
        raise ValueError("Use a separate output directory to preserve the source run.")
    inventory = pd.read_csv(source / "inventory.csv")
    if count is not None:
        if type(count) is not int or not 2 <= count <= len(inventory):
            raise ValueError(
                f"count must be an integer between 2 and {len(inventory)}."
            )
        inventory = inventory.iloc[:count].copy()
    frames = []
    for row in inventory.itertuples():
        if row.status == "ok":
            stamp = pd.Timestamp(row.timestamp).strftime("%Y%m%d_%H%M")
            frame = load_frame(source / "frames" / f"{stamp}.json.gz", row.frame)
        else:
            frame = ARFrame(
                row.frame, row.timestamp, row.timestamp, None, (), status=row.status
            )
        frames.append(frame)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("frames", "los"):
        target = output / name
        if target.exists() and target.resolve() != (source / name).resolve():
            raise ValueError(f"Output cache belongs to a different sequence: {target}")
        if not target.exists():
            target.symlink_to(
                os.path.relpath(source / name, output), target_is_directory=True
            )
    inventory.to_csv(output / "inventory.csv", index=False)
    config = json.loads((source / "sequence_config.json").read_text())
    config["count"] = len(inventory)
    (output / "sequence_config.json").write_text(json.dumps(config, indent=2))
    return export_tracking(frames, output, settings or TemporalSettings())


@click.command()
@click.option("--start", default="2014-10-20T00:00:00Z", show_default=True)
@click.option("--count", default=40, type=click.IntRange(2), show_default=True)
@click.option(
    "--cadence-minutes", default=60, type=click.IntRange(1), show_default=True
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default="notebooks/artifacts/detector_temporal_40",
)
@click.option(
    "--detector-root",
    type=click.Path(path_type=Path),
    default=DETECTOR_ROOT,
    show_default=True,
    help="Detector directory containing config.yaml and build/ar_detect.",
)
@click.option(
    "--local-first",
    type=click.Path(path_type=Path),
    default="20141020_0000.nc",
)
@click.option(
    "--download-only",
    is_flag=True,
    help="Populate LOS cache without detection/tracking.",
)
@click.option("--workers", default=3, type=click.IntRange(1, 4), show_default=True)
@click.option(
    "--search-px",
    default=100.0,
    type=click.FloatRange(min=0, min_open=True),
    show_default=True,
)
@click.option(
    "--max-missing-frames",
    default=2,
    type=click.IntRange(0),
    show_default=True,
)
@click.option(
    "--min-score", default=0.25, type=click.FloatRange(0, 1), show_default=True
)
@click.option(
    "--max-association-hours",
    default=12.0,
    type=click.FloatRange(min=0, min_open=True),
    show_default=True,
)
@click.option(
    "--fragmentation-max-frames", default=2, type=click.IntRange(0), show_default=True
)
@click.option(
    "--fragmentation-distance-px",
    default=30.0,
    type=click.FloatRange(min=0),
    show_default=True,
)
@click.option(
    "--branch-persistence-frames", default=3, type=click.IntRange(2), show_default=True
)
@click.option(
    "--branch-min-area-fraction",
    default=0.10,
    type=click.FloatRange(min=0, max=0.5, min_open=True),
    show_default=True,
)
@click.option(
    "--branch-separation-px",
    default=20.0,
    type=click.FloatRange(min=0),
    show_default=True,
)
@click.option(
    "--branch-divergence-px",
    default=5.0,
    type=click.FloatRange(min=0),
    show_default=True,
)
def main(
    start: str,
    count: int,
    cadence_minutes: int,
    output: Path,
    detector_root: Path,
    local_first: Path,
    download_only: bool,
    workers: int,
    search_px: float,
    max_missing_frames: int,
    min_score: float,
    max_association_hours: float,
    fragmentation_max_frames: int,
    fragmentation_distance_px: float,
    branch_persistence_frames: int,
    branch_min_area_fraction: float,
    branch_separation_px: float,
    branch_divergence_px: float,
) -> None:
    """Download COUNT scheduled frames, detect ARs, and solve their event DAG."""
    start_time = pd.Timestamp(start)
    if start_time.tzinfo is None:
        start_time = start_time.tz_localize("UTC")
    start_time = start_time.tz_convert("UTC")
    if start_time.second or start_time.microsecond:
        raise click.ClickException("Start must fall on a whole nominal minute.")
    output.mkdir(parents=True, exist_ok=True)
    config = dict(
        start=start_time.isoformat(),
        count=count,
        cadence_minutes=cadence_minutes,
    )
    config_path = output / "sequence_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise click.ClickException(
            "Output already belongs to a different sequence; choose another --output."
        )
    config_path.write_text(json.dumps(config, indent=2))
    if not download_only:
        validate_detector_installation(detector_root)
    schedule = pd.date_range(start_time, periods=count, freq=f"{cadence_minutes}min")
    requests = []
    for at in schedule:
        stamp = at.strftime("%Y%m%d_%H%M")
        requests.append(
            (
                stamp,
                output / "los" / f"{stamp}.npz",
                local_first if local_first.stem == stamp else None,
            )
        )
    # Processes avoid holding HDF5's global lock across concurrent HTTP reads.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, status in enumerate(pool.map(fetch_scheduled, requests)):
            click.echo(f"Fetched [{index + 1}/{count}] {requests[index][0]}: {status}")
    frames, inventory = [], []
    for index, at in enumerate(schedule):
        stamp = at.strftime("%Y%m%d_%H%M")
        cache = output / "los" / f"{stamp}.npz"
        click.echo(f"[{index + 1}/{count}] {stamp}")
        timestamp = at.isoformat()
        try:
            local = local_first if local_first.stem == stamp else None
            fetch_los(stamp, cache, local)
            frame = (
                None
                if download_only
                else prepare_frame(cache, output, detector_root, index, timestamp)
            )
            if frame is not None:
                frames.append(frame)
            inventory.append(
                dict(
                    frame=index,
                    timestamp=timestamp,
                    status=frame.status if frame else "ok",
                    regions=len(frame.detections) if frame else None,
                    error=(
                        "Nonzero hmi_m qflag"
                        if frame and frame.status == "quality_rejected"
                        else ""
                    ),
                )
            )
        except HTTPError as error:
            if error.code != 404:
                raise
            frames.append(
                ARFrame(index, timestamp, timestamp, None, (), status="missing")
            )
            inventory.append(
                dict(
                    frame=index,
                    timestamp=timestamp,
                    status="missing",
                    regions=0,
                    error=str(error),
                )
            )
            click.echo(f"  Missing source: {error}")
        pd.DataFrame(inventory).to_csv(output / "inventory.csv", index=False)
    if not download_only:
        settings = TemporalSettings(
            search_px=search_px,
            max_missing_frames=max_missing_frames,
            min_score=min_score,
            max_association_hours=max_association_hours,
            fragmentation_max_frames=fragmentation_max_frames,
            fragmentation_distance_px=fragmentation_distance_px,
            branch_persistence_frames=branch_persistence_frames,
            branch_min_area_fraction=branch_min_area_fraction,
            branch_separation_px=branch_separation_px,
            branch_divergence_px=branch_divergence_px,
        )
        summary = export_tracking(frames, output, settings)
        click.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
