"""Track definitive HARP identities and label persistent NOAA count transitions."""

from __future__ import annotations

import gzip
import hashlib
import inspect
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import click
import numpy as np
import pandas as pd
import shapely
from rasterio.features import rasterize, shapes
from rasterio.transform import Affine
from shapely.geometry import mapping, shape

from ar_tracker.catalogs.harp_validation import fetch_reference, registered_labels
from ar_tracker.catalogs.noaa import NOAAMatchSettings, project_regions
from ar_tracker.catalogs.noaa_review import load_srs
from ar_tracker.catalogs.noaa_transitions import (
    TransitionSettings,
    find_transitions,
    include_harp_absences,
)
from ar_tracker.data.tracking_io import read_frame, read_metadata
from ar_tracker.geometry.disk_grid import DiskGrid


@dataclass(frozen=True)
class HARPSettings:
    """Spatial gates for assigning current NOAA positions to HARP footprints."""

    min_noaa_coverage: float = 0.10
    min_noaa_margin: float = 0.10
    limb_radius_fraction: float = 0.97

    def __post_init__(self) -> None:
        for name in ("min_noaa_coverage", "min_noaa_margin", "limb_radius_fraction"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be finite and in (0, 1].")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _polygons(labels: np.ndarray) -> list[dict[str, Any]]:
    groups: dict[int, list] = {}
    for geometry, value in shapes(
        labels, mask=labels > 0, transform=Affine.translation(-0.5, -0.5)
    ):
        groups.setdefault(int(value), []).append(shape(geometry))
    return [
        {"harpnum": number, "geometry": mapping(shapely.union_all(parts))}
        for number, parts in sorted(groups.items())
    ]


def registered_frame(
    frame: dict[str, Any], metadata: dict[str, Any], reference: dict[str, Any],
    reference_cache: Path, destination: Path, stamp: str,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Cache exact-slot HARP registration with input and code fingerprints."""
    destination.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(json.dumps({
        "metadata": metadata, "geometry": frame["geometry"], "shape": frame["shape"],
        "reference": reference,
        "bitmaps": {patch["file"]: _sha256(reference_cache / patch["file"])
                    for patch in reference["patches"]},
        "code": {
            "footprints": hashlib.sha256(inspect.getsource(_polygons).encode()).hexdigest(),
            "registration": hashlib.sha256(inspect.getsource(registered_frame).encode()).hexdigest(),
            "harp_validation.py": _sha256(Path(__file__).with_name("harp_validation.py")),
        },
    }, sort_keys=True).encode()).hexdigest()
    archive = destination / f"{stamp}.npz"
    features_path = destination / f"{stamp}.json.gz"
    if archive.is_file() and features_path.is_file():
        with np.load(archive, allow_pickle=False) as cached:
            if str(cached["signature"]) == signature:
                record = json.loads(gzip.decompress(features_path.read_bytes()))
                if record.get("signature") == signature:
                    return cached["labels"], record["features"]
    labels = registered_labels(
        metadata, reference, reference_cache, tuple(frame["shape"]), frame["geometry"]
    )
    features = _polygons(labels)
    np.savez_compressed(archive, labels=labels, signature=np.array(signature))
    record = {
        "signature": signature, "timestamp": frame["timestamp"],
        "observed_utc": frame["observed_utc"], "geometry": frame["geometry"],
        "shape": frame["shape"], "features": features,
    }
    features_path.write_bytes(gzip.compress(json.dumps(record).encode(), mtime=0))
    return labels, features


def associate_noaa(
    labels: np.ndarray, regions: list[dict[str, Any]], settings: HARPSettings
) -> tuple[dict[int, list[int]], set[int], list[dict[str, Any]]]:
    """Assign each current NOAA region to at most one HARP, preserving ambiguity.

    Exact catalog-center membership takes priority. Otherwise NOAA-envelope
    coverage must pass both a minimum and a runner-up margin. A conflict pixel
    or competing assignments marks affected HARPs ambiguous. HARP-level
    NOAA_ARS metadata is deliberately not an input.
    """
    assigned = {int(number): [] for number in np.unique(labels[labels > 0])}
    ambiguous: set[int] = set()
    evidence = []
    height, width = labels.shape
    for region in regions:
        x0, y0, x1, y1 = region["envelope"].bounds
        x0, y0 = np.maximum(np.floor([x0, y0]).astype(int), 0)
        x1, y1 = np.minimum(np.ceil([x1, y1]).astype(int) + 1, [width, height])
        if x1 <= x0 or y1 <= y0:
            continue
        mask = rasterize(
            [(region["envelope"], 1)], out_shape=(y1 - y0, x1 - x0),
            transform=Affine.translation(x0 - 0.5, y0 - 0.5), dtype="uint8",
        ).astype(bool)
        area = int(mask.sum())
        if not area:
            continue
        values, counts = np.unique(labels[y0:y1, x0:x1][mask], return_counts=True)
        coverage = {int(number): int(count) / area for number, count in zip(values, counts)
                    if number > 0}
        x, y = np.rint([region["center"].x, region["center"].y]).astype(int)
        center_label = int(labels[y, x]) if 0 <= x < width and 0 <= y < height else 0
        ranked = sorted(coverage, key=lambda number: (-coverage[number], number))
        winner = None
        status = "unmatched"
        if center_label > 0:
            winner, status = center_label, "center_match"
        elif center_label == -1:
            status = "ambiguous"
        elif ranked:
            best = coverage[ranked[0]]
            runner_up = coverage[ranked[1]] if len(ranked) > 1 else 0.0
            if best >= settings.min_noaa_coverage:
                if best - runner_up >= settings.min_noaa_margin:
                    winner, status = ranked[0], "envelope_match"
                else:
                    status = "ambiguous"
        if winner is not None:
            assigned[winner].append(region["noaa_id"])
        elif coverage:
            if status == "unmatched":
                status = "insufficient_overlap"
            ambiguous.update(coverage)
        evidence.append({
            "noaa_id": region["noaa_id"], "assigned_harpnum": winner,
            "status": status, "catalog_x_px": region["center"].x,
            "catalog_y_px": region["center"].y, "report_url": region["report_url"],
            "srs_valid_at": region["valid_at"], "report_age_hours": region["age_hours"],
            "candidate_harps": ranked,
            "candidate_coverages": [coverage[number] for number in ranked],
        })
    return {number: sorted(set(ids)) for number, ids in assigned.items()}, ambiguous, evidence


def _observation(
    feature: dict[str, Any], frame: dict[str, Any], index: int,
    ids: list[int], ambiguous: set[int], settings: HARPSettings,
) -> dict[str, Any]:
    raw = dict(frame["geometry"])
    raw["orientation"] = np.array(raw["orientation"])
    geometry = DiskGrid(**raw)
    polygon = shape(feature["geometry"])
    center = polygon.centroid
    position = geometry.pixel_to_world(center.x, center.y)
    coordinates = shapely.get_coordinates(polygon)
    radii = np.linalg.norm(
        coordinates - [geometry.cx, geometry.cy], axis=1
    ) / geometry.radius_px
    number = feature["harpnum"]
    status = (
        "ambiguous" if number in ambiguous else "unassigned" if not ids
        else "limb" if np.max(radii) >= settings.limb_radius_fraction
        else "resolved"
    )
    return {
        "frame": index, "timestamp": frame["timestamp"],
        "observed_utc": frame["observed_utc"], "harpnum": number,
        "noaa_ids": ids, "noaa_count": len(ids) if status == "resolved" else None,
        "noaa_status": status, "area_px2": polygon.area,
        "centroid_x_px": center.x, "centroid_y_px": center.y,
        "latitude_deg": float(position.lat.deg),
        "longitude_deg": float(position.lon.deg),
    }


def _write_csv(table: pd.DataFrame, path: Path) -> None:
    exported = table.copy()
    for column in exported:
        if exported[column].map(lambda value: isinstance(value, list)).any():
            exported[column] = exported[column].map(json.dumps)
    exported.to_csv(path, index=False)


def run_harp_tracking(
    source: Path, output: Path, reference_cache: Path, srs_cache: Path,
    *, count: int = 100, offline: bool = False,
    base_url: str = "http://jsoc.stanford.edu", number_offset: int = 10000,
    harp_settings: HARPSettings | None = None,
    noaa_settings: NOAAMatchSettings | None = None,
    transition_settings: TransitionSettings | None = None,
) -> dict[str, pd.DataFrame]:
    """Adopt definitive HARP tracks and assess persistent current NOAA counts.

    Parameters
    ----------
    source : pathlib.Path
        Cached observation inventory, LOS data, and measured frame geometry.
        detected component IDs, associations, and event tables are not read.
    output : pathlib.Path
        Separate output for HARP observations, transitions, and diagnostics.
    reference_cache : pathlib.Path
        Exact-slot definitive HARP metadata and original bitmap cache.
    srs_cache : pathlib.Path
        Original daily NOAA report cache.
    count : int, optional
        Initial scheduled slots, including missing/quality-rejected observations.
    offline : bool, optional
        Forbid HARP and NOAA downloads and require complete cached inputs.
    base_url : str, optional
        JSOC origin serving definitive HARP metadata and bitmap segments.
    number_offset : int, optional
        Prefix for four-digit SRS numbers; 10000 for the 2014 experiment.
    harp_settings, noaa_settings, transition_settings : dataclass, optional
        Explicit association and independent persistence gates.

    Returns
    -------
    dict of str to pandas.DataFrame
        Inventory, HARP observations/tracks, NOAA associations, and transitions.

    Notes
    -----
    Definitive HARPNUM provides retrospective identity. Different HARPNUMs are
    never joined using NOAA counts. NOAA-defined events are operational catalog
    transitions and do not confirm physical splitting or merging.
    """
    source, output = source.resolve(), output.resolve()
    if source == output:
        raise ValueError("Preserve the source observation cache in a separate directory.")
    harp_settings = harp_settings or HARPSettings()
    noaa_settings = noaa_settings or NOAAMatchSettings()
    transition_settings = transition_settings or TransitionSettings()
    inventory = pd.read_csv(source / "inventory.csv")
    if type(count) is not int or not 2 <= count <= len(inventory):
        raise ValueError(f"count must be between 2 and {len(inventory)}.")
    inventory = inventory.iloc[:count].copy()
    output.mkdir(parents=True, exist_ok=True)
    observations, evidence, reference_records = [], [], []
    catalogs, reports = {}, {}
    for row in inventory.itertuples():
        if row.status != "ok":
            continue
        stamp = pd.Timestamp(row.timestamp).strftime("%Y%m%d_%H%M")
        metadata = read_metadata(source / "los" / f"{stamp}.npz")
        frame = read_frame(source, row.timestamp)
        reference = fetch_reference(metadata, reference_cache, base_url, offline=offline)
        labels, features = registered_frame(
            frame, metadata, reference, reference_cache, output / "harp_frames", stamp
        )
        day = pd.Timestamp(frame["observed_utc"]).tz_convert("UTC").normalize()
        if day not in catalogs:
            catalogs[day], reports[day] = load_srs(
                day, srs_cache, offline=offline, number_offset=number_offset
            )
        raw_geometry = dict(frame["geometry"])
        raw_geometry["orientation"] = np.array(raw_geometry["orientation"])
        regions = project_regions(
            catalogs[day], DiskGrid(**raw_geometry), frame["observed_utc"], noaa_settings
        )
        assigned, ambiguous, candidates = associate_noaa(labels, regions, harp_settings)
        for feature in features:
            observation = _observation(
                feature, frame, row.frame, assigned[feature["harpnum"]], ambiguous, harp_settings
            )
            observation["srs_valid_at"] = catalogs[day].attrs["valid_at"]
            observation["report_url"] = reports[day]["url"]
            observations.append(observation)
        evidence.extend({"frame": row.frame, "timestamp": row.timestamp, **candidate}
                        for candidate in candidates)
        reference_records.append({
            "frame": row.frame, "t_rec": reference["t_rec"],
            "query_url": reference["query_url"],
            "bitmap_sha256": {patch["file"]: _sha256(reference_cache / patch["file"])
                              for patch in reference["patches"]},
        })
        if row.frame % 10 == 0:
            click.echo(f"HARP tracking: frame {row.frame + 1}/{count}")
    observed = pd.DataFrame(observations, columns=[
        "frame", "timestamp", "observed_utc", "harpnum", "noaa_ids", "noaa_count",
        "noaa_status", "area_px2", "centroid_x_px", "centroid_y_px",
        "latitude_deg", "longitude_deg", "srs_valid_at", "report_url",
    ])
    observed = include_harp_absences(observed, inventory)
    transitions = find_transitions(observed, transition_settings)
    tracks = pd.DataFrame([
        {"harpnum": int(number),
         "observations": int(group.noaa_status.ne("harp_absent").sum()),
         "absent_slots": int(group.noaa_status.eq("harp_absent").sum()),
         "first_observed": group.observed_utc.iloc[0],
         "last_observed": group.observed_utc.iloc[-1],
         "noaa_ids_seen": sorted({value for ids in group.noaa_ids for value in ids}),
         "resolved_observations": int(group.noaa_status.eq("resolved").sum())}
        for number, group in observed.groupby("harpnum", sort=True)
    ], columns=["harpnum", "observations", "absent_slots", "first_observed", "last_observed",
                "noaa_ids_seen", "resolved_observations"])
    candidates = pd.DataFrame(evidence, columns=[
        "frame", "timestamp", "noaa_id", "assigned_harpnum", "status",
        "catalog_x_px", "catalog_y_px", "report_url", "srs_valid_at",
        "report_age_hours", "candidate_harps", "candidate_coverages",
    ])
    tables = {"inventory": inventory, "observations": observed, "tracks": tracks,
              "transitions": transitions, "noaa_associations": candidates}
    for name, table in tables.items():
        _write_csv(table, output / f"{name}.csv")
    manifest = {
        "source": str(source), "series": "hmi.Mharp_720s", "requested_frames": count,
        "tracking_identity": "definitive HARPNUM; no component-event solver",
        "noaa_source": "time-specific NOAA SRS spatial associations; not HARP NOAA_ARS",
        "harp_settings": asdict(harp_settings), "noaa_settings": asdict(noaa_settings),
        "transition_settings": asdict(transition_settings), "number_offset": number_offset,
        "harp_cache": str(reference_cache.resolve()), "base_url": base_url,
        "reports": list(reports.values()), "references": reference_records,
        "code_sha256": {name: _sha256(Path(__file__).with_name(name)) for name in (
            "harp_tracking.py", "harp_validation.py", "noaa_transitions.py", "noaa.py",
        )},
        "decision_counts": transitions.decision.value_counts().to_dict(),
        "scope": "retrospective NOAA-defined count transitions, not physical-event confirmation",
    }
    (output / "tracking_manifest.json").write_text(json.dumps(manifest, indent=2))
    return tables


@click.command()
@click.option("--source", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--output", required=True, type=click.Path(path_type=Path))
@click.option("--harp-cache", required=True, type=click.Path(path_type=Path))
@click.option("--srs-cache", required=True, type=click.Path(path_type=Path))
@click.option("--count", default=100, type=click.IntRange(min=2), show_default=True)
@click.option("--offline", is_flag=True)
@click.option("--base-url", default="http://jsoc.stanford.edu", show_default=True)
def main(source: Path, output: Path, harp_cache: Path, srs_cache: Path,
         count: int, offline: bool, base_url: str) -> None:
    """Track definitive HARPs and detect persistent NOAA-defined split/merge events."""
    tables = run_harp_tracking(
        source, output, harp_cache, srs_cache, count=count, offline=offline, base_url=base_url
    )
    click.echo(tables["transitions"].decision.value_counts().to_string())


if __name__ == "__main__":
    main()
