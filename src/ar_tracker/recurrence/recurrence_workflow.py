"""Build magnetic passage evidence from cached FDARP runs and audit recurrence."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import click
import numpy as np
import pandas as pd
import shapely
from loguru import logger
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import shape

from ar_tracker.geometry.disk_grid import DiskGrid
from ar_tracker.recurrence.recurrence import (
    MagneticObservation,
    RecurrenceSettings,
    build_passages,
    wrap_degrees,
)
from ar_tracker.recurrence.recurrence_updates import (
    replay_recurrence,
    returning_fragment_candidates,
)
from ar_tracker.data.tracking_io import read_frame, read_metadata


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _weighted_position(
    latitude: np.ndarray, longitude: np.ndarray, weights: np.ndarray
) -> tuple[float, float]:
    if weights.sum() <= 0:
        return np.nan, np.nan
    radians = np.deg2rad(longitude)
    circular = (
        np.rad2deg(
            np.arctan2(
                np.sum(np.sin(radians) * weights), np.sum(np.cos(radians) * weights)
            )
        )
        % 360
    )
    return float(np.average(latitude, weights=weights)), float(circular)


def _observation(
    identifier: str,
    members: pd.DataFrame,
    frame: dict,
    field: np.ndarray,
    metadata: dict,
    settings: RecurrenceSettings,
) -> MagneticObservation | None:
    raw_geometry = {
        **frame["geometry"],
        "orientation": np.array(frame["geometry"]["orientation"]),
    }
    geometry = DiskGrid(**raw_geometry)
    source = json.loads(metadata["meta_0"])
    processed = json.loads(metadata["meta_1"])
    required = ["crln_obs", "dsun_obs", "rsun_ref"]
    if any(key not in source for key in required):
        raise ValueError("Original HMI observer metadata is required for recurrence.")
    if int(metadata.get("qflag", "0")) != 0:
        raise ValueError(
            "Quality-rejected magnetogram cannot supply recurrence evidence."
        )
    observer = float(source["crln_obs"])
    polygons = [
        shape(item["geometry"])
        for item in frame["features"]
        if item["component_id"] in set(members.component_id)
    ]
    polygon = shapely.union_all(polygons)
    x0, y0, x1, y1 = polygon.bounds
    x0, y0 = np.maximum(np.floor([x0, y0]).astype(int), 0)
    x1, y1 = np.minimum(np.ceil([x1, y1]).astype(int) + 1, field.shape[::-1])
    mask = rasterize(
        [(polygon, 1)],
        out_shape=(y1 - y0, x1 - x0),
        transform=Affine.translation(x0 - 0.5, y0 - 0.5),
        dtype="uint8",
    )
    yy, xx = np.nonzero(mask)
    if len(xx) != int(members.area_px2.sum()):
        raise ValueError("Node areas differ from their cached component footprints.")
    values = field[y0 + yy, x0 + xx].astype(float)
    latitude, stonyhurst, mu = geometry.surface_coordinates(
        x0 + xx,
        y0 + yy,
        float(processed.get("dsun_obs", source["dsun_obs"])),
        float(source["rsun_ref"]),
    )
    usable = (
        np.isfinite(values)
        & np.isfinite(latitude)
        & (mu >= 0.20)
        & (np.abs(values) >= settings.field_threshold_gauss)
    )
    if np.count_nonzero(usable) < 10:
        return None
    latitude, stonyhurst, mu, values = [
        array[usable] for array in (latitude, stonyhurst, mu, values)
    ]
    longitude = (stonyhurst + observer) % 360
    location_weights = np.abs(values)
    center_lat, center_lon = _weighted_position(latitude, longitude, location_weights)
    center_stony = float(wrap_degrees(center_lon - observer))
    effective_mu = float(np.average(mu, weights=location_weights))
    # LOS / mu is only a radial-field proxy; surface area adds a second 1/mu.
    flux = (
        np.abs(values)
        / mu**2
        * (float(source["rsun_ref"]) / geometry.radius_px * 100) ** 2
    )
    positive = np.where(values > 0, flux, 0)
    negative = np.where(values < 0, flux, 0)
    positive_centroid = _weighted_position(latitude, longitude, positive)
    negative_centroid = _weighted_position(latitude, longitude, negative)
    total = positive.sum() + negative.sum()
    reliable = (
        abs(center_stony) <= settings.reliable_longitude_deg
        and effective_mu >= 0.55
        and min(positive.sum(), negative.sum()) / total
        >= settings.min_polarity_fraction
    )
    offsets = np.column_stack(
        [
            latitude - center_lat,
            wrap_degrees(longitude - center_lon) * np.cos(np.deg2rad(center_lat)),
        ]
    )
    count = round(2 * settings.grid_half_width_deg / settings.grid_step_deg)
    maps = np.stack(
        [
            np.histogram2d(
                offsets[:, 0],
                offsets[:, 1],
                bins=count,
                range=[[-settings.grid_half_width_deg, settings.grid_half_width_deg]]
                * 2,
                weights=weights,
            )[0]
            / total
            for weights in (positive, negative)
        ]
    )
    return MagneticObservation(
        identifier,
        tuple(members.node_id),
        frame["observed_utc"],
        center_lat,
        center_lon,
        center_stony,
        observer,
        effective_mu,
        float(positive.sum()),
        float(negative.sum()),
        positive_centroid,
        negative_centroid,
        bool(reliable),
        maps,
    )


def extract_observations(
    tracking: Path, cache: Path, settings: RecurrenceSettings
) -> list[MagneticObservation]:
    """Extract union-of-components evidence; exclude unresolved multi-AR blends."""
    nodes = pd.read_csv(tracking / "nodes.csv")
    if "ar_id" not in nodes:
        raise ValueError(
            "Run the persistent AR tracker before extracting recurrence evidence."
        )
    inventory = pd.read_csv(tracking / "inventory.csv")
    cache.mkdir(parents=True, exist_ok=True)
    logger.info("Recurrence evidence: checking input hashes for {}", tracking)
    inputs = {
        name: _sha256(tracking / name)
        for name in ("nodes.csv", "inventory.csv", "tracking_summary.json")
    }
    for row in inventory.itertuples():
        if row.status == "ok":
            stamp = pd.Timestamp(row.timestamp).strftime("%Y%m%d_%H%M")
            for name in (f"frames/{stamp}.json.gz", f"los/{stamp}.npz"):
                inputs[name] = _sha256(tracking / name)
    signature = hashlib.sha256(
        json.dumps(inputs, sort_keys=True).encode()
        + json.dumps(asdict(settings), sort_keys=True).encode()
        + Path(__file__).read_bytes()
    ).hexdigest()
    manifest = cache / "observations.json"
    if manifest.exists():
        payload = json.loads(manifest.read_text())
        if payload.get("signature") == signature:
            logger.info(
                "Recurrence evidence: loading {} cached observations from {}",
                len(payload["observations"]),
                cache,
            )
            observations = []
            for row in payload["observations"]:
                row = dict(row)
                with np.load(cache / row.pop("map_file"), allow_pickle=False) as data:
                    row["magnetic_map"] = data["magnetic_map"]
                row["node_ids"] = tuple(row["node_ids"])
                row["positive_centroid"] = tuple(row["positive_centroid"])
                row["negative_centroid"] = tuple(row["negative_centroid"])
                observations.append(MagneticObservation(**row))
            return observations
    observations = []
    provenance = []
    for row in inventory.itertuples():
        if row.status != "ok":
            continue
        members = nodes[(nodes.frame == row.frame) & nodes.ar_id.notna()]
        if members.empty:
            continue
        stamp = pd.Timestamp(row.timestamp).strftime("%Y%m%d_%H%M")
        frame = read_frame(tracking, row.timestamp)
        path = tracking / "los" / f"{stamp}.npz"
        metadata = read_metadata(path)
        with np.load(path, allow_pickle=False) as data:
            field = data["magnetogram"]
        provenance.append(
            {
                "frame": row.frame,
                "frame_signature": frame["signature"],
                "observer_carrington_deg": float(
                    json.loads(metadata["meta_0"])["crln_obs"]
                ),
            }
        )
        for identity, group in members.groupby("ar_id"):
            observation = _observation(
                f"{tracking.name}:A{int(identity)}",
                group,
                frame,
                field,
                metadata,
                settings,
            )
            if observation is not None:
                observations.append(observation)
        print(
            f"Extracted recurrence evidence: {tracking.name} frame {row.frame}",
            flush=True,
        )
    logger.info(
        "Recurrence evidence: saving {} magnetic maps to {}",
        len(observations),
        cache,
    )
    exported = []
    reported_at = time.monotonic()
    for index, observation in enumerate(observations):
        row = asdict(observation)
        magnetic_map = row.pop("magnetic_map")
        row["map_file"] = f"map_{index:05d}.npz"
        np.savez_compressed(cache / row["map_file"], magnetic_map=magnetic_map)
        exported.append(row)
        now = time.monotonic()
        if (index + 1) % 1000 == 0 or now - reported_at >= 30:
            logger.info(
                "Recurrence evidence: saved {}/{} magnetic maps",
                index + 1,
                len(observations),
            )
            reported_at = now
    logger.info("Recurrence evidence: writing observation manifest {}", manifest)
    manifest.write_text(
        json.dumps(
            {
                "signature": signature,
                "tracking_source": str(tracking.resolve()),
                "input_sha256": inputs,
                "frames": provenance,
                "observations": exported,
            },
            indent=2,
            allow_nan=True,
        )
    )
    logger.info("Recurrence evidence: saved {} observations", len(observations))
    return observations


def run_recurrence(
    tracking_paths: list[Path], output: Path, settings: RecurrenceSettings | None = None
) -> dict[str, pd.DataFrame]:
    """Write recurrence families, all alternatives, observed nodes, and provenance."""
    settings = settings or RecurrenceSettings()
    tracking_paths = [path.resolve() for path in tracking_paths]
    output = output.resolve()
    if not tracking_paths or output in tracking_paths:
        raise ValueError(
            "Provide source runs and a separate recurrence output directory."
        )
    if len({path.name for path in tracking_paths}) != len(tracking_paths):
        raise ValueError("Tracking directories must have unique names for passage IDs.")
    output.mkdir(parents=True, exist_ok=True)
    observations = [
        observation
        for path in tracking_paths
        for observation in extract_observations(
            path, output / "evidence" / path.name, settings
        )
    ]
    logger.info("Recurrence: building passages from {} observations", len(observations))
    passages = build_passages(observations, settings)
    logger.info("Recurrence: built {} passages", len(passages))
    run_times = [
        pd.to_datetime(pd.read_csv(path / "inventory.csv").timestamp, utc=True).max()
        for path in tracking_paths
    ]
    observation_times = [pd.Timestamp(o.timestamp) for o in observations]
    end = max([at for at in run_times + observation_times if pd.notna(at)], default=None)
    updates = replay_recurrence(
        observations, settings, observed_at=end.isoformat() if end is not None else None,
        checkpoint_path=output / "replay_checkpoint.pkl",
    )
    logger.info("Recurrence: replay complete; assembling result tables")
    candidates, families = updates.candidates, updates.families
    passage_rows = []
    for passage in passages:
        passage_rows.append(
            {
                "passage_id": passage.passage_id,
                "first_seen": passage.observations[0].timestamp,
                "last_seen": passage.observations[-1].timestamp,
                "observations": len(passage.observations),
                "reliable_observations": sum(o.reliable for o in passage.observations),
                "reference_time": passage.reference_time,
                "latitude_deg": passage.latitude_deg,
                "carrington_deg": passage.carrington_deg,
                "rotation_residual_deg_day": passage.rotation_residual_deg_day,
                "rate_uncertainty_deg_day": passage.rate_uncertainty_deg_day,
                "departure_evidence": passage.departure_evidence,
                "arrival_evidence": passage.arrival_evidence,
            }
        )
    passage_table = (
        pd.DataFrame(passage_rows).merge(
            families, on="passage_id", validate="one_to_one"
        )
        if passage_rows
        else families.copy()
    )
    observed_rows = []
    for observation in observations:
        row = asdict(observation)
        row.pop("magnetic_map")
        observed_rows.append(row)
    observed = pd.DataFrame(observed_rows)
    node_tables = []
    for path in tracking_paths:
        nodes = pd.read_csv(path / "nodes.csv")
        nodes["tracking_run"] = path.name
        nodes["passage_id"] = [
            f"{path.name}:A{int(identity)}" if pd.notna(identity) else None
            for identity in nodes.ar_id
        ]
        node_tables.append(
            nodes.merge(families, on="passage_id", how="left", validate="many_to_one")
        )
    logger.info(
        "Recurrence: checking returning fragments across {} passages", len(passages)
    )
    fragments = returning_fragment_candidates(passages, settings)
    logger.info("Recurrence: found {} returning fragment candidates", len(fragments))
    tables = {
        "passages": passage_table,
        "candidates": candidates,
        "families": families,
        "observations": observed,
        "nodes": pd.concat(node_tables, ignore_index=True),
        "decision_history": updates.history,
        "returning_fragments": fragments,
    }
    for name, table in tables.items():
        logger.info(
            "Recurrence: writing {} ({} rows)", output / f"{name}.csv", len(table)
        )
        exported = table.copy()
        for column in exported:
            if (
                exported[column]
                .map(lambda value: isinstance(value, (list, tuple)))
                .any()
            ):
                exported[column] = exported[column].map(
                    lambda value: (
                        json.dumps(value) if isinstance(value, (list, tuple)) else value
                    )
                )
        exported.to_csv(output / f"{name}.csv", index=False)
    (output / "recurrence_config.json").write_text(
        json.dumps(
            {
                "settings": asdict(settings),
                "score_is_probability": False,
                "source_runs": [str(path) for path in tracking_paths],
                "rotation_frame": "Carrington; Howard sidereal minus 14.1844 deg/day; recorded CRLN_OBS",
                "geometry": "finite observer distance; measured disk; spherical photosphere",
                "magnetic_field": "LOS/mu radial proxy; surface area approximately 1/mu; not vector-field flux",
                "family_policy": "only supported recurrence links combine families; related activity remains separate",
                "decision_policy": "chronological recurrence replay; pending eastern returns expire after return_wait_days or on reaching the western half; supported links remain revisable",
                "replay_scope": "recurrence evidence only; passage membership comes from the retrospective visible tracker",
                "fragment_policy": "review only; eastern breaks within 2 days, 5 degrees longitude and 3 degrees latitude; no automatic stitching",
                "input_sha256": {
                    str(path / name): hashlib.sha256(
                        (path / name).read_bytes()
                    ).hexdigest()
                    for path in tracking_paths
                    for name in ("nodes.csv", "inventory.csv", "tracking_summary.json")
                },
                "code_sha256": {
                    name: hashlib.sha256(
                        Path(__file__).with_name(name).read_bytes()
                    ).hexdigest()
                    for name in ("recurrence.py", "recurrence_workflow.py", "recurrence_updates.py")
                },
            },
            indent=2,
        )
    )
    return tables


@click.command()
@click.option(
    "--tracking",
    "tracking_paths",
    multiple=True,
    required=True,
    type=click.Path(exists=True, path_type=Path),
)
@click.option("--output", required=True, type=click.Path(path_type=Path))
@click.option(
    "--return-wait-days",
    default=7.0,
    show_default=True,
    type=click.FloatRange(min=0, min_open=True),
    help="Maximum pending interval from the first return observation.",
)
@click.option(
    "--min-score",
    default=0.70,
    show_default=True,
    type=click.FloatRange(min=0, max=1, min_open=True),
)
@click.option(
    "--min-margin",
    default=0.10,
    show_default=True,
    type=click.FloatRange(min=0, max=1, min_open=True),
)
def main(
    tracking_paths: tuple[Path, ...], output: Path, min_score: float, min_margin: float,
    return_wait_days: float,
) -> None:
    """Associate cached disk passages; never download images or rewrite source IDs."""
    tables = run_recurrence(
        list(tracking_paths),
        output,
        RecurrenceSettings(
            min_score=min_score, min_margin=min_margin, return_wait_days=return_wait_days
        ),
    )
    click.echo(tables["candidates"].status.value_counts().to_string())
    click.echo(f"Saved recurrence audit: {output}")


if __name__ == "__main__":
    main()
