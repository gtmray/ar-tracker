"""Audit component fragmentation without treating catalog agreement as truth."""

from __future__ import annotations

import gzip
import hashlib
import html
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import click
import duckdb
import numpy as np
import pandas as pd

LIST_COLUMNS = {
    "parents",
    "children",
    "parent_ids",
    "ar_ids",
    "parent_ar_ids",
    "child_ar_ids",
    "noaa_ids",
}


def checksum(path: Path) -> str:
    """Return a streaming SHA-256 digest."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_table(path: Path) -> pd.DataFrame:
    """Read native CSV or archive Parquet tables with decoded list columns."""
    if path.suffix == ".parquet":
        with duckdb.connect() as connection:
            connection.execute("SET TimeZone='UTC'")
            table = connection.read_parquet(str(path)).fetchdf()
    else:
        table = pd.read_csv(path)
    for name in LIST_COLUMNS.intersection(table):
        table[name] = table[name].map(
            lambda value: json.loads(value) if isinstance(value, str) else list(value)
        )
    for name in ("timestamp", "observed_utc"):
        if name in table:
            table[name] = pd.to_datetime(table[name], utc=True, format="mixed")
    return table


def frame_metadata(
    frames: Path, timestamp: pd.Timestamp
) -> tuple[dict[str, Any], Path] | None:
    """Read calibration metadata without unpacking polygon or image arrays."""
    stamp = timestamp.strftime("%Y%m%d_%H%M")
    path = frames / f"{stamp}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as bundle:
            return json.loads(str(bundle["metadata"])), path
    path = frames / f"{stamp}.json.gz"
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes())), path
    return None


def read_inventory(source: Path) -> pd.DataFrame:
    """Read measured acquisition times, recovering legacy omissions from frames."""
    path = source / "inventory.parquet"
    if not path.exists():
        path = source / "inventory.csv"
    table = read_table(path)
    if "observed_utc" not in table:
        table["observed_utc"] = pd.Series(
            pd.NaT, index=table.index, dtype="datetime64[ns, UTC]"
        )
        for row in table[table.status.eq("ok")].itertuples():
            evidence = frame_metadata(source / "frames", row.timestamp)
            if (
                evidence is None
                or pd.Timestamp(evidence[0]["timestamp"]) != row.timestamp
            ):
                raise ValueError(
                    "Missing measured acquisition times; supply original frame metadata."
                )
            table.loc[row.Index, "observed_utc"] = pd.Timestamp(
                evidence[0]["observed_utc"]
            )
    return table


@dataclass
class AuditData:
    """One identified tracking run and optional external catalog evidence."""

    nodes: pd.DataFrame
    events: pd.DataFrame
    inventory: pd.DataFrame
    candidates: pd.DataFrame
    settings: dict[str, Any]
    noaa: pd.DataFrame | None = None
    inputs: dict[str, str] = field(default_factory=dict)


def load_audit_data(source: Path, noaa_directory: Path | None = None) -> AuditData:
    """Load a single run and reject mixed snapshots or stale NOAA associations."""
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    tables, inputs = {}, {}
    for name in ("nodes", "events", "inventory", "candidates"):
        path = source / f"{name}.parquet"
        if not path.exists():
            path = source / f"{name}.csv"
        digest = checksum(path)
        expected = manifest.get("tables", {}).get(name, {}).get("sha256")
        if expected and digest != expected:
            raise ValueError(f"Archive checksum mismatch: {path}")
        tables[name] = (
            read_inventory(source) if name == "inventory" else read_table(path)
        )
        inputs[str(path.resolve())] = digest
    if manifest_path.exists():
        inputs[str(manifest_path.resolve())] = checksum(manifest_path)
    scopes = [
        set(table[["run_id", "tracking_run"]].itertuples(index=False, name=None))
        for table in tables.values()
        if {"run_id", "tracking_run"}.issubset(table)
    ]
    if scopes and (
        any(len(scope) != 1 for scope in scopes)
        or any(scope != scopes[0] for scope in scopes)
    ):
        raise ValueError("Audit requires exactly one consistent run/snapshot.")
    summary_path = source / "tracking_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        inputs[str(summary_path.resolve())] = checksum(summary_path)
    else:
        run = next(iter(scopes[0]))[1] if scopes else "visible_tracking"
        summary = manifest.get("metadata", {}).get(run, {})
    if "settings" not in summary:
        raise ValueError("A tracking summary with the original settings is required.")
    noaa = None
    if noaa_directory is not None:
        path = noaa_directory / "noaa_nodes.csv"
        if not path.exists():
            path = noaa_directory / "validated_nodes.csv"
        noaa = read_table(path)
        validate_noaa(tables["nodes"], noaa)
        inputs[str(path.resolve())] = checksum(path)
        review = noaa_directory / "noaa_review.json"
        if review.exists():
            inputs[str(review.resolve())] = checksum(review)
            for name, expected in (
                json.loads(review.read_text()).get("input_sha256", {}).items()
            ):
                original = source / name
                if original.is_file() and checksum(original) != expected:
                    raise ValueError(f"NOAA input fingerprint mismatch: {original}")
    data = AuditData(**tables, settings=summary["settings"], noaa=noaa, inputs=inputs)
    validate_data(data)
    return data


def validate_noaa(nodes: pd.DataFrame, noaa: pd.DataFrame) -> None:
    """Require exact tracking coverage and matching detection/link metadata."""
    if noaa.node_id.duplicated().any() or set(nodes.node_id) != set(noaa.node_id):
        raise ValueError("NOAA detections do not match the tracking run.")
    columns = [
        "frame",
        "track_id",
        "timestamp",
        "area_px2",
        "centroid_x_px",
        "centroid_y_px",
        "parent_ids",
    ]
    reference, actual = (
        nodes.set_index("node_id").sort_index(),
        noaa.set_index("node_id").sort_index(),
    )
    for name in columns:
        if name not in actual:
            raise ValueError(f"NOAA evidence lacks tracking column: {name}")
        if pd.api.types.is_numeric_dtype(reference[name]):
            equal = np.allclose(reference[name], actual[name], atol=1e-8, rtol=1e-12)
        else:
            equal = reference[name].tolist() == actual[name].tolist()
        if not equal:
            raise ValueError(f"Stale NOAA evidence: tracking {name} differs.")
    for row in noaa.itertuples():
        if row.noaa_match_status == "matched" and len(row.noaa_ids) != 1:
            raise ValueError("Unique NOAA matches must contain exactly one catalog ID.")


def validate_data(data: AuditData) -> None:
    """Check schedule, event participation, lineage direction, and identities."""
    nodes, events, schedule = (
        data.nodes,
        data.events,
        data.inventory.sort_values("frame"),
    )
    if (
        nodes.empty
        or nodes.node_id.duplicated().any()
        or events.event_id.duplicated().any()
    ):
        raise ValueError(
            "Detections and events must have unique IDs and cannot be empty."
        )
    if (
        schedule.frame.tolist() != list(range(len(schedule)))
        or not schedule.timestamp.is_monotonic_increasing
        or schedule.timestamp.duplicated().any()
    ):
        raise ValueError(
            "The schedule must have consecutive indices and increasing times."
        )
    frame_by_node = dict(zip(nodes.node_id, nodes.frame, strict=True))
    known = set(frame_by_node)
    counts: dict[str, Counter] = {
        direction: Counter() for direction in ("parents", "children")
    }
    for row in events.itertuples():
        for direction, count in counts.items():
            members = list(getattr(row, direction))
            if len(set(members)) != len(members) or not set(members).issubset(known):
                raise ValueError("Event members must be distinct known detections.")
            count.update(members)
        if (
            row.parents
            and row.children
            and max(frame_by_node[node] for node in row.parents)
            >= min(frame_by_node[node] for node in row.children)
        ):
            raise ValueError("Lineage edges must advance in time.")
    if any(
        set(count) != known or set(count.values()) != {1} for count in counts.values()
    ):
        raise ValueError(
            "Every detection needs exactly one incoming and outgoing event."
        )
    slots = nodes.merge(
        schedule[["frame", "timestamp", "observed_utc", "status"]],
        on="frame",
        suffixes=("", "_schedule"),
        validate="many_to_one",
    )
    if (
        len(slots) != len(nodes)
        or not slots.status.eq("ok").all()
        or not slots.timestamp.eq(slots.timestamp_schedule).all()
        or slots.observed_utc.isna().any()
    ):
        raise ValueError("Detections must belong to accepted scheduled observations.")
    if nodes.ar_ids.map(lambda ids: not ids or len(set(ids)) != len(ids)).any():
        raise ValueError("Every detection needs a nonempty, unique AR identity set.")
    for group in nodes.groupby("track_id"):
        if group[1].frame.duplicated().any():
            raise ValueError(
                "A component track cannot contain two detections in one frame."
            )


def history_tables(data: AuditData) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize observed samples and elapsed spans separately for tracks and ARs."""
    nodes = data.nodes.merge(
        data.inventory[["frame", "observed_utc"]], on="frame", validate="many_to_one"
    )
    if data.noaa is not None:
        nodes = nodes.merge(
            data.noaa[["node_id", "noaa_match_status"]],
            on="node_id",
            validate="one_to_one",
        )
    nodes["has_unique_noaa"] = nodes.get(
        "noaa_match_status", pd.Series("unavailable", index=nodes.index)
    ).eq("matched")
    tracks = (
        nodes.groupby("track_id")
        .agg(
            detections=("node_id", "size"),
            observed_frames=("frame", "nunique"),
            first_frame=("frame", "min"),
            last_frame=("frame", "max"),
            first_observed_utc=("observed_utc", "min"),
            last_observed_utc=("observed_utc", "max"),
            ever_unique_noaa=("has_unique_noaa", "any"),
        )
        .reset_index()
    )
    memberships = nodes.explode("ar_ids").rename(columns={"ar_ids": "identity_id"})
    identities = (
        memberships.groupby("identity_id")
        .agg(
            detections=("node_id", "size"),
            observed_frames=("frame", "nunique"),
            component_tracks=("track_id", "nunique"),
            first_frame=("frame", "min"),
            last_frame=("frame", "max"),
            first_observed_utc=("observed_utc", "min"),
            last_observed_utc=("observed_utc", "max"),
            ever_unique_noaa=("has_unique_noaa", "any"),
        )
        .reset_index()
    )
    rows = []
    for kind, table in (("component_track", tracks), ("ar_hypothesis", identities)):
        table["span_hours"] = (
            table.last_observed_utc - table.first_observed_utc
        ).dt.total_seconds() / 3600
        table["touches_schedule_start"] = table.first_frame.eq(
            data.inventory.frame.min()
        )
        table["touches_schedule_end"] = table.last_frame.eq(data.inventory.frame.max())
        for label, selected in (
            ("all", table),
            ("ever_unique_noaa", table[table.ever_unique_noaa]),
            ("never_unique_noaa", table[~table.ever_unique_noaa]),
        ):
            if selected.empty:
                continue
            counts = selected.observed_frames
            rows.append(
                {
                    "history_type": kind,
                    "subset": label,
                    "histories": len(selected),
                    "single_frame_histories": int(counts.eq(1).sum()),
                    "single_frame_percent": 100 * counts.eq(1).mean(),
                    "mean_observed_frames": counts.mean(),
                    "median_observed_frames": counts.median(),
                    "p90_observed_frames": counts.quantile(0.9),
                    "max_observed_frames": counts.max(),
                    "median_span_hours": selected.span_hours.median(),
                    "p90_span_hours": selected.span_hours.quantile(0.9),
                    "touches_schedule_boundary": int(
                        (
                            selected.touches_schedule_start
                            | selected.touches_schedule_end
                        ).sum()
                    ),
                }
            )
    return tracks, identities, pd.DataFrame(rows)


def pair_links(data: AuditData) -> pd.DataFrame:
    """Return selected continuation/gap endpoints, including actual time spans."""
    records = [
        {
            "event_id": row.event_id,
            "kind": row.kind,
            "parent": row.parents[0],
            "child": row.children[0],
            "missing_frames": row.missing_frames,
        }
        for row in data.events.itertuples()
        if row.kind in {"continuation", "gap"}
    ]
    links = pd.DataFrame(
        records, columns=["event_id", "kind", "parent", "child", "missing_frames"]
    )
    lookup = data.nodes.set_index("node_id")
    for side in ("parent", "child"):
        links[f"{side}_frame"] = links[side].map(lookup.frame)
    return links


def gap_table(data: AuditData, links: pd.DataFrame) -> pd.DataFrame:
    """Distinguish unavailable observations from accepted images crossed by gaps."""
    gaps = links[links.kind.eq("gap")].copy()
    available = data.inventory.set_index("frame").status.eq("ok").astype(int)
    prefix = np.concatenate([[0], available.to_numpy().cumsum()])
    gaps["accepted_intervening_frames"] = [
        int(prefix[int(row.child_frame)] - prefix[int(row.parent_frame) + 1])
        for row in gaps.itertuples()
    ]
    gaps["unavailable_intervening_frames"] = (
        gaps.missing_frames - gaps.accepted_intervening_frames
    )
    gaps["only_unavailable"] = gaps.accepted_intervening_frames.eq(0)
    return gaps


def catalog_tables(
    data: AuditData, links: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Count unique-endpoint catalog changes with explicit eligible denominators."""
    if data.noaa is None:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    lookup = data.noaa.set_index("node_id")
    enriched = links.copy()
    for side in ("parent", "child"):
        enriched[f"{side}_unique"] = (
            enriched[side].map(lookup.noaa_match_status).eq("matched")
        )
        enriched[f"{side}_noaa"] = enriched[side].map(
            lookup.noaa_ids.map(lambda ids: ids[0] if len(ids) == 1 else None)
        )
    enriched["eligible"] = enriched.parent_unique & enriched.child_unique
    enriched["different_noaa"] = enriched.eligible & enriched.parent_noaa.ne(
        enriched.child_noaa
    )
    records = []
    for kind, group in enriched.groupby("kind"):
        eligible = int(group.eligible.sum())
        different = int(group.different_noaa.sum())
        records.append(
            {
                "kind": kind,
                "selected_links": len(group),
                "unique_endpoint_links": eligible,
                "same_noaa_links": eligible - different,
                "different_noaa_links": different,
                "unresolved_links": len(group) - eligible,
                "different_percent_of_eligible": 100 * different / eligible
                if eligible
                else None,
            }
        )
    nodes = data.nodes.merge(
        data.noaa[["node_id", "noaa_ids", "noaa_match_status"]],
        on="node_id",
        validate="one_to_one",
    )
    nodes = nodes[nodes.noaa_match_status.eq("matched")].copy()
    nodes["noaa_id"] = nodes.noaa_ids.map(lambda ids: ids[0])
    regions = []
    for number, group in nodes.groupby("noaa_id"):
        memberships = group.explode("ar_ids")
        coverage = (
            memberships.groupby("ar_ids").frame.nunique().sort_values(ascending=False)
        )
        dominant = coverage.index[0]
        regions.append(
            {
                "noaa_id": int(number),
                "detections": len(group),
                "observed_frames": group.frame.nunique(),
                "component_tracks": group.track_id.nunique(),
                "ar_hypotheses": len(coverage),
                "unblended_ar_hypotheses": group.loc[
                    group.ar_ids.map(len).eq(1), "ar_id"
                ].nunique(),
                "dominant_ar_id": int(dominant),
                "dominant_identity_frame_fraction": coverage.iloc[0]
                / group.frame.nunique(),
                "first_frame": group.frame.min(),
                "last_frame": group.frame.max(),
            }
        )
    region_table = (
        pd.DataFrame(regions).sort_values("ar_hypotheses", ascending=False)
        if regions
        else pd.DataFrame()
    )
    return pd.DataFrame(records), region_table, enriched


def endpoint_table(data: AuditData) -> pd.DataFrame:
    """Diagnose event endpoints using observation availability and candidate gates."""
    available = data.inventory[data.inventory.status.eq("ok")].sort_values("frame")
    accepted = available.frame.to_numpy()
    times = available.set_index("frame").observed_utc
    candidates = data.candidates[data.candidates.score.ge(data.settings["min_score"])]
    rows = []
    for kind, marker, direction, index_name in (
        ("appearance", "incoming_event", -1, "child"),
        ("disappearance", "outgoing_event", 1, "parent"),
    ):
        counts = candidates.groupby(index_name).size()
        best = candidates.groupby(index_name).score.max()
        for node in data.nodes[data.nodes[marker].eq(kind)].itertuples():
            index = int(np.searchsorted(accepted, node.frame)) + direction
            neighbor = int(accepted[index]) if 0 <= index < len(accepted) else None
            skipped = abs(neighbor - node.frame) - 1 if neighbor is not None else None
            hours = (
                abs((times.loc[neighbor] - times.loc[node.frame]).total_seconds())
                / 3600
                if neighbor is not None
                else None
            )
            context = (
                "no_accepted_neighbor"
                if neighbor is None
                else "beyond_temporal_gate"
                if skipped > data.settings["max_missing_frames"]
                or hours > data.settings["max_association_hours"]
                else "accepted_neighbor_within_gate"
            )
            rows.append(
                {
                    "node_id": node.node_id,
                    "frame": node.frame,
                    "track_id": node.track_id,
                    "kind": kind,
                    "neighbor_accepted_frame": neighbor,
                    "neighbor_elapsed_hours": hours,
                    "availability_context": context,
                    "eligible_pair_candidates": int(counts.get(node.node_id, 0)),
                    "best_eligible_pair_score": best.get(node.node_id, np.nan),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "node_id",
            "frame",
            "track_id",
            "kind",
            "neighbor_accepted_frame",
            "neighbor_elapsed_hours",
            "availability_context",
            "eligible_pair_candidates",
            "best_eligible_pair_score",
        ],
    )


def disk_positions(data: AuditData, frames: Path | None) -> pd.DataFrame:
    """Read measured geometry and report longitude without assuming disk pointing."""
    positions = data.nodes[["node_id", "frame"]].copy()
    positions["radius_fraction"] = np.nan
    positions["abs_longitude_deg"] = np.nan
    if frames is not None:
        from ar_tracker.geometry.disk_grid import DiskGrid

        schedule = data.inventory.set_index("frame")
        for index, group in data.nodes.groupby("frame"):
            slot = schedule.loc[index]
            evidence = frame_metadata(frames, slot.timestamp)
            if evidence is None:
                continue
            record, path = evidence
            if (
                pd.Timestamp(record["timestamp"]) != slot.timestamp
                or pd.Timestamp(record["observed_utc"]) != slot.observed_utc
            ):
                raise ValueError(
                    f"Geometry timestamps do not match the study schedule: {path}"
                )
            geometry = DiskGrid(
                **{
                    **record["geometry"],
                    "orientation": np.asarray(record["geometry"]["orientation"]),
                }
            )
            x, y = group.centroid_x_px.to_numpy(), group.centroid_y_px.to_numpy()
            coordinates = geometry.pixel_to_world(x, y)
            positions.loc[group.index, "radius_fraction"] = (
                np.hypot(x - geometry.cx, y - geometry.cy) / geometry.radius_px
            )
            positions.loc[group.index, "abs_longitude_deg"] = np.abs(
                coordinates.lon.wrap_at("180d").degree
            )
            data.inputs[str(path.resolve())] = checksum(path)
    positions["longitude_bin"] = (
        pd.cut(
            positions.abs_longitude_deg,
            [0, 30, 60, 90],
            right=False,
            labels=["0-30", "30-60", "60-90"],
        )
        .astype("string")
        .fillna("unknown")
    )
    return positions


def branch_table(data: AuditData) -> pd.DataFrame:
    """Expose which persistence gates each selected branch actually passes."""
    branches = data.events[data.events.kind.isin(["split", "merge"])].copy()
    for column in ("support_observations", "separation_px", "residual_divergence_px"):
        if column not in branches:
            branches[column] = np.nan
    branches["passes_support"] = branches.support_observations.ge(
        data.settings["branch_persistence_frames"]
    )
    branches["passes_separation"] = branches.separation_px.ge(
        data.settings["branch_separation_px"]
    )
    branches["passes_divergence"] = branches.residual_divergence_px.ge(
        data.settings["branch_divergence_px"]
    )
    return branches[
        [
            "event_id",
            "kind",
            "interpretation",
            "support_observations",
            "separation_px",
            "residual_divergence_px",
            "passes_support",
            "passes_separation",
            "passes_divergence",
        ]
    ]


def audit_tables(
    data: AuditData, frames: Path | None = None
) -> dict[str, pd.DataFrame]:
    """Compute descriptive tables while preserving unresolved evidence."""
    tracks, identities, summary = history_tables(data)
    links = pair_links(data)
    consistency, regions, catalog_links = catalog_tables(data, links)
    endpoints = endpoint_table(data)
    positions = disk_positions(data, frames)
    exposures = (
        positions.groupby("longitude_bin", dropna=False)
        .size()
        .rename("component_observations")
    )
    endpoints = endpoints.merge(
        positions, on=["node_id", "frame"], validate="many_to_one"
    )
    if data.noaa is not None:
        endpoints = endpoints.merge(
            data.noaa[["node_id", "noaa_match_status", "noaa_ids"]],
            on="node_id",
            validate="many_to_one",
        )
    spatial = (
        endpoints.groupby(["kind", "longitude_bin"])
        .size()
        .rename("endpoints")
        .reset_index()
    )
    spatial = spatial.merge(exposures, on="longitude_bin", validate="many_to_one")
    spatial["endpoints_per_1000_component_observations"] = (
        1000 * spatial.endpoints / spatial.component_observations
    )
    return {
        "history_summary": summary,
        "component_tracks": tracks,
        "ar_hypotheses": identities,
        "gap_diagnostics": gap_table(data, links),
        "noaa_link_consistency": consistency,
        "noaa_link_details": catalog_links,
        "noaa_region_fragmentation": regions,
        "endpoint_diagnostics": endpoints,
        "endpoint_longitude_rates": spatial,
        "disk_positions": positions,
        "branch_gates": branch_table(data),
    }


def write_audit(
    data: AuditData, output: Path, frames: Path | None = None
) -> dict[str, Any]:
    """Write an isolated HTML report, numerical tables, plot, and provenance."""
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty audit output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    tables = audit_tables(data, frames)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        figure, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), layout="constrained")
        for name, label, color in (
            ("component_tracks", "Component tracks", "#0072B2"),
            ("ar_hypotheses", "AR hypotheses", "#D55E00"),
        ):
            values = np.sort(tables[name].observed_frames)
            axes[0].step(
                values,
                np.arange(1, len(values) + 1) / len(values),
                label=label,
                color=color,
            )
        axes[0].set(
            xscale="log",
            xlabel="Distinct observed frames",
            ylabel="Fraction of histories",
        )
        axes[0].legend(frameon=False, fontsize=7)
        regions = tables["noaa_region_fragmentation"]
        if len(regions):
            values = np.sort(regions.ar_hypotheses)
            axes[1].step(
                values, np.arange(1, len(values) + 1) / len(values), color="#009E73"
            )
            axes[1].set(
                xlabel="AR hypotheses per NOAA number",
                ylabel="Fraction of NOAA numbers",
            )
        else:
            axes[1].text(
                0.5,
                0.5,
                "NOAA evidence unavailable",
                transform=axes[1].transAxes,
                ha="center",
            )
        for axis in axes:
            axis.spines[["top", "right"]].set_visible(False)
        for suffix in ("pdf", "png"):
            figure.savefig(
                output / f"fragmentation.{suffix}", dpi=350, bbox_inches="tight"
            )
        plt.close(figure)
    gaps, endpoints = tables["gap_diagnostics"], tables["endpoint_diagnostics"]
    branch_summary = []
    for kind, group in tables["branch_gates"].groupby("kind"):
        branch_summary.append(
            {
                "kind": kind,
                "events": len(group),
                "passes_support": int(group.passes_support.sum()),
                "passes_separation": int(group.passes_separation.sum()),
                "passes_divergence": int(group.passes_divergence.sum()),
                "passes_all_gates": int(
                    (
                        group.passes_support
                        & group.passes_separation
                        & group.passes_divergence
                    ).sum()
                ),
                "max_separation_px": float(group.separation_px.max()),
            }
        )
    summary = {
        "scheduled_frames": len(data.inventory),
        "accepted_frames": int(data.inventory.status.eq("ok").sum()),
        "detections": len(data.nodes),
        "component_tracks": len(tables["component_tracks"]),
        "ar_hypotheses": len(tables["ar_hypotheses"]),
        "singleton_tracks": int(tables["component_tracks"].observed_frames.eq(1).sum()),
        "singleton_track_detections_percent": 100
        * tables["component_tracks"].observed_frames.eq(1).sum()
        / len(data.nodes),
        "single_frame_ar_hypotheses": int(
            tables["ar_hypotheses"].observed_frames.eq(1).sum()
        ),
        "distinct_uniquely_matched_noaa_numbers": len(
            tables["noaa_region_fragmentation"]
        ),
        "gaps_only_unavailable": int(gaps.only_unavailable.sum()),
        "gaps_crossing_accepted_frames": int((~gaps.only_unavailable).sum()),
        "detections_with_measured_disk_position": int(
            tables["disk_positions"].abs_longitude_deg.notna().sum()
        ),
        "endpoint_availability": endpoints.groupby(["kind", "availability_context"])
        .size()
        .reset_index(name="endpoints")
        .to_dict("records"),
        "endpoints_without_eligible_pairs": endpoints.groupby("kind")
        .eligible_pair_candidates.apply(lambda values: int(values.eq(0).sum()))
        .to_dict(),
        "history_summary": tables["history_summary"].to_dict("records"),
        "noaa_link_consistency": tables["noaa_link_consistency"].to_dict("records"),
        "branch_gate_summary": branch_summary,
        "settings": data.settings,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_value, allow_nan=False) + "\n"
    )
    sections = []
    for name in (
        "history_summary",
        "noaa_link_consistency",
        "endpoint_longitude_rates",
    ):
        sections.append(
            f"<h2>{html.escape(name.replace('_', ' ').title())}</h2>"
            + tables[name].to_html(
                index=False, float_format=lambda value: f"{value:.3f}"
            )
        )
    sections.append(
        "<h2>NOAA regions with the most inferred identities</h2>"
        + regions.head(20).to_html(
            index=False, float_format=lambda value: f"{value:.3f}"
        )
    )
    sections.append(
        "<h2>Selected branch gates</h2>"
        + pd.DataFrame(branch_summary).to_html(index=False)
    )
    report = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Tracking fragmentation audit</title>
<style>body{{font:15px system-ui;max-width:1200px;margin:32px auto;padding:0 20px}}table{{border-collapse:collapse;font-size:12px;display:block;overflow:auto}}td,th{{padding:7px;border:1px solid #ddd}}img{{max-width:100%}}</style>
<h1>Tracking fragmentation audit</h1><p>{len(data.nodes):,} detections; {len(data.inventory):,} scheduled observations.</p>
<p>Observed spans are measured from first to last accepted acquisition; a single observation has zero elapsed span. Histories may be censored by schedule boundaries, gaps, detection loss, splits, or merges. AR hypothesis membership can overlap in blended components, so membership totals are not independent detection counts.</p>
<p>NOAA comparisons below use only links with uniquely matched endpoints. A different NOAA number is a catalog inconsistency proxy, not a confirmed tracking error. NOAA region counts cover detected matches, not every region in SRS reports.</p>
<p>Measured longitude is available for {summary["detections_with_measured_disk_position"]:,}/{len(data.nodes):,} detections. Unknown positions are kept separate; no assumed disk center or radius is substituted. Endpoint rates use component observations as their denominator, not physical AR exposure time.</p>
<img src="fragmentation.png" alt="Observed history distributions and identities per matched NOAA number">
{"".join(sections)}<p>See summary.json, branch_gates.csv, endpoint_diagnostics.csv, gap_diagnostics.csv, and provenance.json for full numerical results and input fingerprints.</p></html>"""
    (output / "report.html").write_text(report)
    provenance = {
        "inputs": data.inputs,
        "code_sha256": checksum(Path(__file__)),
        "interpretation": "Descriptive histories and catalog proxies; no independent accuracy labels.",
        "outputs": {
            path.name: checksum(path) for path in output.iterdir() if path.is_file()
        },
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return summary


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Unsupported JSON value: {type(value)}")


@click.command()
@click.option(
    "--source",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option(
    "--noaa",
    "noaa_directory",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option("--frames", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--output", required=True, type=click.Path(file_okay=False, path_type=Path)
)
def main(
    source: Path, noaa_directory: Path | None, frames: Path | None, output: Path
) -> None:
    """Audit a native tracking directory or one exported archive snapshot."""
    try:
        summary = write_audit(load_audit_data(source, noaa_directory), output, frames)
    except (ValueError, OSError, KeyError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(json.dumps(summary, indent=2, default=_json_value))
    click.echo(f"Report: {output / 'report.html'}")


if __name__ == "__main__":
    main()
