"""Legacy component-branch NOAA review, plus shared SRS cache utilities."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import urlopen

import click
import numpy as np
import pandas as pd
from loguru import logger

from ar_tracker.catalogs.noaa import (
    NOAAMatchSettings,
    assess_events,
    match_frame,
    parse_srs,
    srs_url,
)
from ar_tracker.tracking.temporal_tracking import load_frame


def load_srs(
    day: pd.Timestamp,
    cache: Path,
    *,
    offline: bool,
    number_offset: int,
    allow_invalid: bool = False,
    allow_missing: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read one exact-date report; optionally record malformed data as unavailable.

    Notes
    -----
    Invalid reports fail by default. With ``allow_invalid``, their original
    bytes and error are retained, and the returned record marks reference
    availability explicitly. A malformed report is never a valid empty catalog.
    With ``allow_missing``, HTTP 404 responses are recorded as unavailable
    without caching a placeholder report. Other download errors and absent
    offline reports still fail.
    """
    cache.mkdir(parents=True, exist_ok=True)
    if type(number_offset) is not int or number_offset < 0 or number_offset % 10000:
        raise ValueError("number_offset must be a nonnegative multiple of 10000.")
    path = cache / f"{day:%Y%m%d}SRS.txt"
    url = srs_url(day)
    if not path.is_file():
        if offline:
            raise FileNotFoundError(f"Missing NOAA report: {path}; source: {url}")
        try:
            with urlopen(url, timeout=30) as response:
                content = response.read().decode("utf-8")
        except HTTPError as error:
            message = f"NOAA SRS report for {day:%Y-%m-%d}: {error.reason}; source: {url}"
            if error.code != 404 or not allow_missing:
                raise HTTPError(
                    url, error.code, message, error.headers, error.fp
                ) from error
            logger.warning("Missing NOAA SRS report: {}", message)
            return pd.DataFrame(), {
                "path": None,
                "url": url,
                "sha256": None,
                "availability": "unavailable",
                "requested_valid_at": day.isoformat(),
                "http_status": error.code,
                "error": message,
            }
        # Keep the original response as evidence, including malformed reports.
        path.write_text(content)
    text = path.read_text()
    record = {
        "path": str(path.resolve()),
        "url": url,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    try:
        catalog = parse_srs(text, number_offset=number_offset, source_url=url)
        if pd.Timestamp(catalog.attrs["valid_at"]) != day:
            raise ValueError("NOAA report date does not match its cache filename.")
    except ValueError as error:
        if not allow_invalid:
            raise ValueError(f"Invalid NOAA report {path} ({url}): {error}") from error
        record.update(
            availability="unavailable",
            requested_valid_at=day.isoformat(),
            error=str(error),
        )
        return pd.DataFrame(), record
    record.update(availability="available", **catalog.attrs)
    return catalog, record


def _read_table(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path, low_memory=False)
    for column in (
        "parents",
        "children",
        "parent_ids",
        "ar_ids",
        "parent_ar_ids",
        "child_ar_ids",
    ):
        if column in table:
            table[column] = table[column].map(json.loads)
    return table


def _write_table(table: pd.DataFrame, path: Path) -> None:
    exported = table.copy()
    for column in exported:
        if exported[column].map(lambda value: isinstance(value, list)).any():
            exported[column] = exported[column].map(json.dumps)
    exported.to_csv(path, index=False)


def review_noaa(
    tracking: Path,
    output: Path,
    cache: Path,
    settings: NOAAMatchSettings | None = None,
    *,
    offline: bool = False,
    number_offset: int = 10000,
    allow_invalid_reports: bool = False,
    allow_missing_reports: bool = False,
) -> dict[str, pd.DataFrame]:
    """Associate every observed component with NOAA and decide catalog branches.

    Parameters
    ----------
    tracking : pathlib.Path
        Component tracking run. Its masks and raw lineage remain unchanged.
    output : pathlib.Path
        Separate destination for NOAA nodes, events, candidates, and provenance.
    cache : pathlib.Path
        Cache of original daily NOAA Solar Region Summary reports.
    settings : NOAAMatchSettings, optional
        Explicit spatial association gates, never physical-event thresholds.
    offline : bool, optional
        Require cached reports and prohibit report downloads.
    number_offset : int, optional
        Prefix for four-digit SRS numbers, 10000 for the 2014 experiment.
    allow_invalid_reports : bool, optional
        Preserve malformed reports and mark affected detections as
        ``reference_unavailable``, rather than as unmatched to a valid catalog.
    allow_missing_reports : bool, optional
        Record HTTP 404 reports as unavailable and continue association.
        Other download failures and missing offline cache files still fail.

    Returns
    -------
    dict of str to pandas.DataFrame
        NOAA node assignments, event decisions, and spatial match evidence.

    Notes
    -----
    NOAA numbers exclusively determine the reported identity/branch decisions.
    Morphological AR IDs and persistence interpretations are excluded from the
    decision inputs. SRS matching remains a spatial association hypothesis:
    ambiguous matches abstain. This offline review may use a report issued
    shortly after its midnight position-validity time.
    """
    tracking, output = tracking.resolve(), output.resolve()
    if tracking == output:
        raise ValueError("NOAA review must preserve the component tracking run.")
    settings = settings or NOAAMatchSettings()
    inventory = pd.read_csv(tracking / "inventory.csv")
    original_nodes = _read_table(tracking / "nodes.csv")
    original_events = _read_table(tracking / "events.csv")
    catalogs, reports = {}, {}
    matched, evidence = [], []
    for row in inventory.itertuples():
        if row.status != "ok":
            continue
        stamp = pd.Timestamp(row.timestamp).strftime("%Y%m%d_%H%M")
        frame = load_frame(tracking / "frames" / f"{stamp}.json.gz", row.frame)
        day = pd.Timestamp(frame.observed_utc).tz_convert("UTC").normalize()
        if day not in catalogs:
            catalogs[day], reports[day] = load_srs(
                day,
                cache,
                offline=offline,
                number_offset=number_offset,
                allow_invalid=allow_invalid_reports,
                allow_missing=allow_missing_reports,
            )
        if reports[day]["availability"] == "unavailable":
            matched.extend(
                {
                    "node_id": detection.node_id,
                    "noaa_ids": [],
                    "noaa_match_status": "reference_unavailable",
                }
                for detection in frame.detections
            )
            continue
        frame_matches, candidates = match_frame(frame, catalogs[day], settings)
        matched.extend(frame_matches)
        evidence.extend(candidates)
    matches = pd.DataFrame(
        matched, columns=["node_id", "noaa_ids", "noaa_match_status"]
    )
    nodes = original_nodes.drop(
        columns=[
            "ar_id",
            "ar_ids",
            "parent_ar_ids",
            "incoming_interpretation",
            "outgoing_interpretation",
        ],
        errors="ignore",
    ).merge(matches, on="node_id", validate="one_to_one", how="left")
    if nodes.noaa_match_status.isna().any():
        raise ValueError("A tracked detection lacks a NOAA matching assessment.")
    nodes["noaa_id"] = pd.array(
        [ids[0] if len(ids) == 1 else None for ids in nodes.noaa_ids], dtype="Int64"
    )
    events = assess_events(
        nodes,
        original_events.drop(
            columns=[
                "parent_ar_ids",
                "child_ar_ids",
                "support_observations",
                "separation_px",
                "residual_divergence_px",
                "persistent_branch",
            ],
            errors="ignore",
        ),
    )
    node_frames = nodes.set_index("node_id").frame
    schedule = inventory.set_index("frame").timestamp
    events["timestamp"] = [
        schedule.loc[int(node_frames.loc[(event.children or event.parents)[0]])]
        for event in events.itertuples()
    ]
    candidates = pd.DataFrame(
        evidence,
        columns=[
            "node_id",
            "noaa_id",
            "component_coverage",
            "passes_coverage_gate",
            "contains_catalog_center",
            "catalog_x_px",
            "catalog_y_px",
            "report_url",
            "issued_at",
            "valid_at",
            "report_age_hours",
        ],
    )
    tables = {"nodes": nodes, "events": events, "candidates": candidates}
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        _write_table(table, output / f"noaa_{name}.csv")
    manifest = {
        "tracking": str(tracking),
        "settings": asdict(settings),
        "number_offset": number_offset,
        "requested_frames": len(inventory),
        "match_status_counts": nodes.noaa_match_status.value_counts().to_dict(),
        "decision_counts": events.decision.value_counts().to_dict(),
        "reports": list(reports.values()),
        "allow_invalid_reports": allow_invalid_reports,
        "allow_missing_reports": allow_missing_reports,
        "unavailable_reports": sum(
            report["availability"] == "unavailable" for report in reports.values()
        ),
        "reference_unavailable_detections": int(
            nodes.noaa_match_status.eq("reference_unavailable").sum()
        ),
        "input_sha256": {
            name: hashlib.sha256((tracking / name).read_bytes()).hexdigest()
            for name in ("inventory.csv", "nodes.csv", "events.csv")
        },
        "policy": "NOAA identity conservation; same-number fragmentation/reconnection is not an AR split/merge",
        "scope": "offline spatial SRS associations; NOAA split/merge means deblending/blending catalog identities, not a confirmed physical event",
    }
    (output / "noaa_review.json").write_text(json.dumps(manifest, indent=2))
    return tables


def plot_event(
    tracking: Path, nodes: pd.DataFrame, candidates: pd.DataFrame, event: Any
) -> Any:
    """Show a shared crop before/after a component branch using NOAA labels."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    inventory = pd.read_csv(tracking / "inventory.csv").set_index("frame")
    lookup = nodes.set_index("node_id")
    members = event.parents + event.children
    selected = lookup.loc[members]
    first = max(int(selected.frame.min()) - 1, int(inventory.index.min()))
    last = min(int(selected.frame.max()) + 1, int(inventory.index.max()))
    indices = list(range(first, last + 1))
    frames, bounds = {}, []
    for index in indices:
        if inventory.loc[index, "status"] != "ok":
            continue
        stamp = pd.Timestamp(inventory.loc[index, "timestamp"]).strftime("%Y%m%d_%H%M")
        frame = load_frame(tracking / "frames" / f"{stamp}.json.gz", index)
        frames[index] = (frame, stamp)
        bounds.extend(
            d.polygon.bounds for d in frame.detections if d.node_id in members
        )
    bounds_array = np.asarray(bounds)
    xmin, ymin = bounds_array[:, :2].min(axis=0)
    xmax, ymax = bounds_array[:, 2:].max(axis=0)
    padding = max(30, 0.25 * max(xmax - xmin, ymax - ymin))
    figure, axes = plt.subplots(
        1, len(indices), figsize=(5 * len(indices), 5), squeeze=False
    )
    for axis, index in zip(axes.flat, indices, strict=True):
        timestamp = pd.Timestamp(inventory.loc[index, "timestamp"])
        axis.set_title(timestamp.strftime("%b %d %H:%M UTC"))
        axis.set_xticks([])
        axis.set_yticks([])
        if index not in frames:
            axis.text(
                0.5,
                0.5,
                inventory.loc[index, "status"],
                transform=axis.transAxes,
                ha="center",
            )
            continue
        frame, stamp = frames[index]
        with np.load(tracking / "los" / f"{stamp}.npz", allow_pickle=False) as data:
            field = data["magnetogram"]
        height, width = field.shape
        axis.imshow(
            field[::4, ::4],
            origin="lower",
            cmap="gray",
            vmin=-200,
            vmax=200,
            extent=(-0.5, width - 0.5, -0.5, height - 0.5),
        )
        for detection in frame.detections:
            node = lookup.loc[detection.node_id]
            parts = (
                list(detection.polygon.geoms)
                if hasattr(detection.polygon, "geoms")
                else [detection.polygon]
            )
            rings = [
                np.asarray(ring.coords)
                for part in parts
                for ring in [part.exterior, *part.interiors]
            ]
            color = "#43dd81" if node.noaa_match_status == "matched" else "#ffba49"
            axis.add_collection(LineCollection(rings, colors=[color], linewidths=1))
            label = (
                "NOAA " + ",".join(map(str, node.noaa_ids))
                if node.noaa_ids
                else node.noaa_match_status
            )
            axis.text(
                detection.polygon.centroid.x,
                detection.polygon.centroid.y,
                f"{label} / C{detection.component_id}",
                color="white",
                fontsize=6,
                ha="center",
                clip_on=True,
                bbox={"facecolor": "black", "alpha": 0.6, "pad": 0.5},
            )
        frame_ids = {d.node_id for d in frame.detections}
        reference = candidates[candidates.node_id.isin(frame_ids)].drop_duplicates(
            "noaa_id"
        )
        for region in reference.itertuples():
            axis.plot(
                region.catalog_x_px,
                region.catalog_y_px,
                marker="+",
                color="cyan",
                markersize=10,
            )
        axis.set_xlim(xmin - padding, xmax + padding)
        axis.set_ylim(ymin - padding, ymax + padding)
    figure.suptitle(
        f"Event {event.event_id}: {event.decision}\n"
        f"NOAA {event.parent_noaa_ids} → {event.child_noaa_ids}; component {event.component_kind}"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.86))
    return figure


@click.command()
@click.option("--tracking", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--output", required=True, type=click.Path(path_type=Path))
@click.option("--cache", required=True, type=click.Path(path_type=Path))
@click.option("--offline", is_flag=True)
@click.option(
    "--number-offset", default=10000, type=click.IntRange(min=0), show_default=True
)
def main(
    tracking: Path, output: Path, cache: Path, offline: bool, number_offset: int
) -> None:
    """Review cached component connections using NOAA identities exclusively."""
    tables = review_noaa(
        tracking, output, cache, offline=offline, number_offset=number_offset
    )
    click.echo(tables["events"].decision.value_counts().to_string())


if __name__ == "__main__":
    main()
