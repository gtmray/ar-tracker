"""Export immutable tracking results"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import tempfile
import textwrap
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

import click
import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from ar_tracker.geometry.solar_rotation import carrington_rate
from ar_tracker.tracking.temporal import ARFrame
from ar_tracker.tracking.temporal_tracking import load_frame

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
LIST_COLUMNS = {
    "parents",
    "children",
    "ar_ids",
    "parent_ids",
    "parent_ar_ids",
    "child_ar_ids",
}


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON mapping from disk."""
    return json.loads(path.read_text())


def read_table(path: Path) -> pd.DataFrame:
    """Read a result table and restore its serialized identity lists."""
    table = pd.read_csv(path)
    for column in LIST_COLUMNS.intersection(table.columns):
        table[column] = table[column].map(json.loads)
    return table


def checksum(path: Path) -> str:
    """Hash a file incrementally, including large candidate tables."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_state(path: Path) -> tuple[int, int]:
    """Record file size and modification time to detect concurrent writes."""
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


@dataclass
class Export:
    """Collect figure files, captions, input provenance, and a multipage PDF."""

    directory: Path
    dpi: int
    pdf: PdfPages
    inputs: dict[Path, tuple[int, int]] = field(default_factory=dict)
    figures: list[dict[str, Any]] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)

    def watch(self, path: Path) -> None:
        """Remember a source before reading it; never write into source runs."""
        if path.is_file():
            self.inputs.setdefault(path.resolve(), file_state(path))

    def table(self, table: pd.DataFrame, name: str) -> None:
        """Save the numerical data underlying a figure or summary."""
        table.to_csv(self.directory / "data" / f"{name}.csv", index=False)

    def figure(self, figure: Figure, name: str, caption: str) -> None:
        """Save vector PDF/SVG, a high-resolution PNG, and a report page."""
        for suffix in ("pdf", "svg", "png"):
            path = self.directory / "figures" / f"{name}.{suffix}"
            figure.savefig(
                path, dpi=self.dpi, facecolor="white", bbox_inches="tight"
            )
        footer = figure.text(
            0.99,
            0.005,
            f"{len(self.figures) + 1} · {name}",
            ha="right",
            fontsize=6,
            color="#666666",
        )
        self.pdf.savefig(
            figure, dpi=self.dpi, facecolor="white", bbox_inches="tight"
        )
        footer.remove()
        plt.close(figure)
        self.figures.append({"figure": name, "caption": caption})
        click.echo(f"Exported {name}")


def text_page(title: str, paragraphs: list[str]) -> Figure:
    """Build a readable report page with wrapped paragraphs."""
    figure = plt.figure(figsize=(8.27, 11.69))
    figure.text(
        0.08,
        0.94,
        title,
        fontsize=19,
        weight="bold",
        va="top",
        color="#123047",
    )
    wrapped = [
        textwrap.wrap(paragraph, width=88, break_long_words=False)
        for paragraph in paragraphs
    ]
    pitch = min(0.024, 0.77 / (sum(map(len, wrapped)) + len(wrapped)))
    font_size = min(10.5, pitch * 11.69 * 72 / 1.5)
    if font_size < 8:
        raise ValueError(
            "Report text exceeds one readable page; shorten its paragraphs."
        )
    y = 0.875
    for lines in wrapped:
        figure.text(
            0.08,
            y,
            "\n".join(lines),
            fontsize=font_size,
            va="top",
            linespacing=1.5,
        )
        y -= pitch * (len(lines) + 1)
    return figure


def date_axis(axis: plt.Axes) -> None:
    """Use compact UTC calendar labels without overlapping dates."""
    locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axis.set_xlabel("Observation schedule (UTC)")


def snapshot_sources(
    export: Export, run_root: Path, tracking_only: bool
) -> tuple[Path, Path | None]:
    """Require finished source stages and include only completed recurrence tables."""
    tracking = run_root / "visible_tracking"
    required = [
        tracking / name
        for name in (
            "inventory.csv",
            "nodes.csv",
            "events.csv",
            "tracking_summary.json",
        )
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(
                f"Completed visible tracking is required: {path}"
            )
        export.watch(path)
    for name in ("resolved_config.json", "run_manifest.json"):
        path = run_root / name
        if path.is_file():
            # The overall manifest may change when other pipeline stages finish.
            shutil.copyfile(path, export.directory / "data" / name)
    for name in ("track", "recurrence"):
        marker = run_root / "state" / f"{name}.json"
        if marker.is_file() and (name == "track" or not tracking_only):
            export.watch(marker)
            shutil.copyfile(
                marker, export.directory / "data" / f"{name}_stage.json"
            )
    if (run_root / "run_manifest.json").is_file() and not (
        run_root / "state/track.json"
    ).is_file():
        raise ValueError(
            "The server track stage has not completed; its stage checkpoint is absent."
        )
    if tracking_only:
        export.notices.append(
            "Visible-tracking export only. Recurrence is intentionally excluded and no recurrence result is claimed."
        )
        return tracking, None
    association = run_root / "association"
    required_recurrence = [
        association / name
        for name in (
            "passages.csv",
            "families.csv",
            "candidates.csv",
            "observations.csv",
            "recurrence_config.json",
        )
    ]
    if (run_root / "run_manifest.json").is_file() and not (
        run_root / "state/recurrence.json"
    ).is_file():
        raise ValueError(
            "Recurrence stage is not complete. Use --tracking-only for a presentation export while replay runs."
        )
    for path in required_recurrence:
        if not path.is_file():
            raise FileNotFoundError(
                f"Completed recurrence is required: {path}. Use --tracking-only while replay runs."
            )
        export.watch(path)
    config = read_json(association / "recurrence_config.json")
    source_names = {Path(path).name for path in config["source_runs"]}
    if source_names != {tracking.name}:
        raise ValueError(
            "This exporter expects recurrence derived from this single visible_tracking run."
        )
    for original, expected in config.get("input_sha256", {}).items():
        path = tracking / Path(original).name
        if path.name not in {
            "nodes.csv",
            "inventory.csv",
            "tracking_summary.json",
        }:
            raise ValueError(f"Unexpected recurrence input: {original}")
        if checksum(path) != expected:
            raise ValueError(
                f"Recurrence input fingerprint differs from the visible run: {path}"
            )
    shutil.copyfile(
        association / "recurrence_config.json",
        export.directory / "data/recurrence_config.json",
    )
    return tracking, association


def tracking_figures(
    export: Export, tracking: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Summarize every scheduled frame, component segment, and selected event."""
    inventory = read_table(tracking / "inventory.csv").sort_values("frame")
    nodes = read_table(tracking / "nodes.csv")
    events = read_table(tracking / "events.csv")
    summary = read_json(tracking / "tracking_summary.json")
    if (
        len(nodes) != summary["detections"]
        or len(inventory) != summary["requested_frames"]
    ):
        raise ValueError(
            "Inventory/nodes disagree with tracking_summary.json; export a completed stable run."
        )
    if not summary.get("entry_exit_constraints_verified") or not summary.get(
        "dag_verified"
    ):
        raise ValueError(
            "Tracking did not record verified conservation and forward-time lineage."
        )
    if float(summary.get("mip_gap", np.inf)) != 0:
        raise ValueError(
            "Paper export requires the tracker's configured zero-gap optimization certificate."
        )
    stamps = pd.to_datetime(inventory.timestamp, utc=True)
    first, last = stamps.min(), stamps.max()
    counts = inventory.status.value_counts()
    ar_ids = (
        {identity for identities in nodes.ar_ids for identity in identities}
        if "ar_ids" in nodes
        else set(nodes.ar_id.dropna())
    )
    metrics = {
        "first_scheduled_utc": first.isoformat(),
        "last_scheduled_utc": last.isoformat(),
        "scheduled_slots": len(inventory),
        "accepted_frames": int(counts.get("ok", 0)),
        "missing_frames": int(counts.get("missing", 0)),
        "quality_rejected_frames": int(counts.get("quality_rejected", 0)),
        "component_detections": len(nodes),
        "component_segments": nodes.track_id.nunique(),
        "visible_ar_hypotheses": len(ar_ids),
        "milp_relative_gap": summary["mip_gap"],
    }
    export.table(pd.DataFrame([metrics]), "tracking_metrics")
    for name, table in (
        ("inventory", inventory),
        ("nodes", nodes),
        ("events", events),
    ):
        if name == "inventory":
            export.table(table, name)
        else:
            shutil.copyfile(
                tracking / f"{name}.csv",
                export.directory / "data" / f"{name}.csv",
            )
    shutil.copyfile(
        tracking / "tracking_summary.json",
        export.directory / "data/tracking_summary.json",
    )
    paragraphs = [
        "Full server-run evidence snapshot. "
        + (
            "Visible tracking only; recurrence is still excluded."
            if any(
                "Recurrence is intentionally" in note
                for note in export.notices
            )
            else "Completed visible tracking and recurrence association."
        ),
        f"Actual observation schedule: {first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M} UTC. The report does not describe this as calendar year 2014 unless the input schedule is exactly that interval.",
        f"Coverage: {len(inventory):,} scheduled slots; {counts.get('ok', 0):,} accepted frames; {counts.get('missing', 0):,} missing; {counts.get('quality_rejected', 0):,} quality-rejected. These statuses remain in the denominators.",
        f"Tracking: {len(nodes):,} component detections, {nodes.track_id.nunique():,} component segments, and {len(ar_ids):,} visible-disk AR identity hypotheses. These are different quantities, and none is a count of independently confirmed physical regions.",
        f"Optimization: {summary['status']}; relative MIP gap {summary['mip_gap']}. Detection entry/exit conservation and time-directed lineage were verified by the tracker.",
        "Figures are supplied as vector PDF/SVG and high-resolution PNG. Numerical tables, figure captions, original settings, and SHA-256 provenance accompany the multipage report. No tracking, segmentation, matching, or manual labels are changed by this exporter.",
    ]
    export.figure(
        text_page("Solar active-region tracking", paragraphs),
        "00_run_summary",
        "Dataset scope, coverage, identifier counts, and solver certificate from the full server run.",
    )

    figure, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), layout="constrained")
    daily = pd.crosstab(stamps.dt.floor("D"), inventory.status)
    status_colors = {
        "ok": COLORS[0],
        "missing": COLORS[1],
        "quality_rejected": COLORS[4],
    }
    daily.plot.bar(
        stacked=True,
        ax=axes[0],
        color=[
            status_colors.get(status, "#888888") for status in daily.columns
        ],
        width=0.9,
    )
    axes[0].set(
        title="Scheduled observation coverage",
        xlabel="UTC calendar day",
        ylabel="Scheduled slots",
    )
    step = max(1, len(daily) // 7)
    positions = np.arange(0, len(daily), step)
    axes[0].set_xticks(
        positions,
        [day.strftime("%d %b %Y") for day in daily.index[positions]],
        rotation=20,
        ha="right",
    )
    axes[0].legend(
        title="Frame status", fontsize=7, ncols=min(3, len(daily.columns))
    )
    per_frame = (
        nodes.groupby("frame")
        .size()
        .reindex(inventory.frame, fill_value=0)
        .to_numpy(float)
    )
    per_frame[inventory.status.to_numpy() != "ok"] = np.nan
    axes[1].plot(stamps, per_frame, color=COLORS[0], linewidth=0.7)
    axes[1].set(
        ylabel="Detected components",
        title="Accepted-frame detections; missing/rejected slots are gaps",
    )
    date_axis(axes[1])
    export.table(daily.rename_axis("utc_day").reset_index(), "coverage_by_day")
    export.table(
        pd.DataFrame(
            {"timestamp": inventory.timestamp, "components": per_frame}
        ),
        "components_by_frame",
    )
    export.figure(
        figure,
        "01_coverage",
        "Scheduled coverage and detected-component counts. Missing and quality-rejected observations are shown explicitly and never interpreted as a zero-detection observation.",
    )

    interpretation = (
        events.get("interpretation", events.kind)
        .value_counts()
        .rename_axis("interpretation")
        .reset_index(name="events")
    )
    export.table(interpretation, "event_interpretations")
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained")
    labels = interpretation.interpretation.str.replace("_", " ")
    axes[0].barh(labels, interpretation.events, color=COLORS[0])
    axes[0].invert_yaxis()
    axes[0].set(
        xlabel="Selected events (log scale)",
        xscale="log",
        title="Component connectivity and interpretation",
    )
    scored = events[
        events.kind.isin(["continuation", "gap", "split", "merge"])
    ]
    for index, (kind, group) in enumerate(scored.groupby("kind")):
        axes[1].hist(
            group.score.dropna(),
            bins=np.linspace(0, 1, 26),
            histtype="step",
            density=True,
            label=f"{kind} (n={len(group):,})",
            color=COLORS[index % len(COLORS)],
            linewidth=1.5,
        )
    axes[1].set(
        xlabel="Geometric association score",
        ylabel="Density within event kind",
        title="Selected associations; scores are not probabilities",
    )
    if not scored.empty:
        axes[1].legend(fontsize=7)
    export.table(
        scored[
            [
                column
                for column in (
                    "event_id",
                    "kind",
                    "interpretation",
                    "score",
                    "missing_frames",
                )
                if column in scored
            ]
        ],
        "selected_association_scores",
    )
    export.figure(
        figure,
        "02_events",
        "Event interpretations and geometric scores for selected associations. Component splits/merges, temporary fragmentation, and branch candidates are not independently confirmed physical solar events. Coverage boundaries are censored.",
    )

    node_times = pd.to_datetime(nodes.timestamp, utc=True)
    segments = (
        nodes.assign(observed_at=node_times)
        .groupby("track_id")
        .agg(
            first_seen=("observed_at", "min"),
            last_seen=("observed_at", "max"),
            observations=("node_id", "size"),
            median_area_px2=("area_px2", "median"),
        )
    )
    segments["observed_span_hours"] = (
        segments.last_seen - segments.first_seen
    ).dt.total_seconds() / 3600
    export.table(segments.reset_index(), "segment_statistics")
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained")
    axes[0].hist(segments.observed_span_hours, bins=35, color=COLORS[0])
    axes[0].set(
        xlabel="Observed component-segment span (h)",
        ylabel="Segments",
        title="Observed span, not physical lifetime",
    )
    axes[1].hist(
        np.log10(nodes.area_px2[nodes.area_px2 > 0]), bins=35, color=COLORS[2]
    )
    axes[1].set(
        xlabel="log10(projected area / pixel²)",
        ylabel="Detections",
        title="Native-grid footprint area",
    )
    export.figure(
        figure,
        "03_segment_statistics",
        "Observed component-segment spans and projected footprint areas. Spans include unobserved intervals and can be censored by limb passage, detection loss, or schedule boundaries; projected pixel areas are not deprojected physical areas.",
    )
    return inventory, nodes, events, summary


def load_cached_frame(export: Export, tracking: Path, slot: Any) -> ARFrame:
    """Load exact cached polygons using either supported vector-cache format."""
    stamp = pd.Timestamp(slot.timestamp).strftime("%Y%m%d_%H%M")
    path = tracking / "frames" / f"{stamp}.npz"
    if not path.is_file():
        path = tracking / "frames" / f"{stamp}.json.gz"
    export.watch(path)
    return load_frame(path, int(slot.frame))


def polygon_outline(axis: plt.Axes, polygon: Any, color: str) -> None:
    """Draw exact exterior and interior rings on the native image grid."""
    parts = polygon.geoms if hasattr(polygon, "geoms") else [polygon]
    for part in parts:
        if part.geom_type == "Polygon":
            for ring in [part.exterior, *part.interiors]:
                coordinates = np.asarray(ring.coords)
                axis.plot(
                    coordinates[:, 0],
                    coordinates[:, 1],
                    color=color,
                    linewidth=0.8,
                )


def event_examples(
    export: Export,
    tracking: Path,
    inventory: pd.DataFrame,
    nodes: pd.DataFrame,
    events: pd.DataFrame,
    count: int,
    max_missing: int,
) -> None:
    """Select morphology examples and show fixed-scale images above directed lineage."""
    lookup = nodes.set_index("node_id")
    schedule = inventory.set_index("frame", drop=False)
    selected = []
    edges = [
        (parent, child, row.kind)
        for row in events.itertuples()
        for parent, child in product(row.parents, row.children)
    ]
    for kind in ("continuation", "split", "merge", "disappearance"):
        candidates = []
        for event in events[events.kind.eq(kind)].itertuples():
            endpoints = lookup.loc[event.parents + event.children]
            first, last = int(endpoints.frame.min()), int(
                endpoints.frame.max()
            )
            if kind == "disappearance":
                followup = inventory[
                    (inventory.frame > last) & inventory.status.eq("ok")
                ]
                if (
                    len(followup) < 3
                    or int(followup.iloc[2].frame) - last <= max_missing
                ):
                    continue
            candidates.append(
                (float(endpoints.area_px2.sum()), event, first, last)
            )
        chosen = sorted(
            candidates, key=lambda item: (-item[0], item[1].event_id)
        )[:count]
        if len(chosen) < count:
            export.notices.append(
                f"Only {len(chosen)} eligible {kind} examples available for the requested {count}; no example was fabricated."
            )
        for _, event, first, last in chosen:
            indices = sorted(
                {
                    max(int(inventory.frame.min()), first - 1),
                    first,
                    last,
                    min(int(inventory.frame.max()), max(first + 1, last) + 1),
                }
            )
            window = nodes[nodes.frame.between(min(indices), max(indices))]
            window_ids = set(window.node_id)
            local_edges = [
                edge
                for edge in edges
                if edge[0] in window_ids and edge[1] in window_ids
            ]
            members = set(event.parents + event.children)
            while True:
                expanded = members | {
                    node
                    for parent, child, _ in local_edges
                    if parent in members or child in members
                    for node in (parent, child)
                }
                if expanded == members:
                    break
                members = expanded
            context = window[window.node_id.isin(members)]
            tracks = set(context.track_id)
            frames = {
                index: load_cached_frame(export, tracking, schedule.loc[index])
                for index in indices
                if schedule.loc[index, "status"] == "ok"
            }
            polygons = [
                d.polygon
                for frame in frames.values()
                for d in frame.detections
                if d.node_id in members
            ]
            if not polygons:
                raise ValueError(
                    f"No cached endpoint polygons for event {event.event_id}."
                )
            bounds = np.asarray([polygon.bounds for polygon in polygons])
            low, high = bounds[:, :2].min(axis=0), bounds[:, 2:].max(axis=0)
            pad = max(40, 0.2 * np.max(high - low))
            x0, y0 = np.maximum(np.floor(low - pad).astype(int), 0)
            x1, y1 = np.ceil(high + pad).astype(int) + 1
            figure = plt.figure(figsize=(10, 6), layout="constrained")
            grid = figure.add_gridspec(2, len(indices), height_ratios=[1.6, 1])
            image_axes, artist = [], None
            track_order = sorted(tracks)
            colors = {
                track: COLORS[i % len(COLORS)]
                for i, track in enumerate(track_order)
            }
            for column, index in enumerate(indices):
                axis = figure.add_subplot(grid[0, column])
                image_axes.append(axis)
                slot = schedule.loc[index]
                axis.set_title(
                    pd.Timestamp(slot.timestamp).strftime(
                        "%d %b %Y\n%H:%M UTC"
                    ),
                    fontsize=8,
                )
                if index not in frames:
                    axis.text(
                        0.5,
                        0.5,
                        slot.status.replace("_", " "),
                        transform=axis.transAxes,
                        ha="center",
                    )
                else:
                    stamp = pd.Timestamp(slot.timestamp).strftime(
                        "%Y%m%d_%H%M"
                    )
                    path = tracking / "los" / f"{stamp}.npz"
                    export.watch(path)
                    with np.load(path, allow_pickle=False) as bundle:
                        image = bundle["magnetogram"][y0:y1, x0:x1].copy()
                    artist = axis.imshow(
                        image,
                        origin="lower",
                        cmap="RdBu_r",
                        vmin=-300,
                        vmax=300,
                        interpolation="none",
                        extent=(
                            x0 - 0.5,
                            x0 + image.shape[1] - 0.5,
                            y0 - 0.5,
                            y0 + image.shape[0] - 0.5,
                        ),
                    )
                    for detection in frames[index].detections:
                        if detection.node_id in members:
                            track = lookup.loc[detection.node_id, "track_id"]
                            polygon_outline(
                                axis, detection.polygon, colors[track]
                            )
                axis.set(
                    xlim=(x0 - 0.5, x1 - 0.5),
                    ylim=(y0 - 0.5, y1 - 0.5),
                    xlabel="Native x (pixel)",
                    aspect="equal",
                )
                if column == 0:
                    axis.set_ylabel("Native y (pixel)")
            if artist is not None:
                figure.colorbar(
                    artist,
                    ax=image_axes,
                    shrink=0.65,
                    label="LOS magnetic field (G)",
                )
            axis = figure.add_subplot(grid[1, :])
            positions = {
                row.node_id: (row.frame, track_order.index(row.track_id))
                for row in context.itertuples()
            }
            for parent, child, edge_kind in local_edges:
                if parent in positions and child in positions:
                    axis.annotate(
                        "",
                        xy=positions[child],
                        xytext=positions[parent],
                        arrowprops={
                            "arrowstyle": "->",
                            "color": "#777777",
                            "lw": 1.1,
                            "linestyle": "--" if edge_kind == "gap" else "-",
                        },
                    )
            for row in context.itertuples():
                x, y = positions[row.node_id]
                axis.scatter(x, y, color=colors[row.track_id], s=35, zorder=3)
                axis.annotate(
                    row.node_id,
                    (x, y),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=6,
                )
            axis.set(
                yticks=range(len(track_order)),
                yticklabels=[f"Segment T{track}" for track in track_order],
                xlabel="Scheduled frame; arrows show selected temporal links",
                ylim=(-0.7, len(track_order) - 0.3),
                xticks=indices,
            )
            interpretation = getattr(
                event, "interpretation", event.kind
            ).replace("_", " ")
            figure.suptitle(
                f"Component {kind} · event {event.event_id}\n{interpretation}; physical interpretation unconfirmed",
                fontsize=11,
            )
            name = f"event_{kind}_{event.event_id:06d}"
            export.table(context, f"{name}_nodes")
            export.table(
                pd.DataFrame(
                    [
                        {"source": parent, "target": child, "kind": edge_kind}
                        for parent, child, edge_kind in local_edges
                        if parent in members and child in members
                    ],
                    columns=["source", "target", "kind"],
                ),
                f"{name}_edges",
            )
            export.figure(
                figure,
                name,
                f"Morphology-selected component {kind}, event {event.event_id}, interpreted as {interpretation}. All image panels share native coordinates, crop and ±300 G color limits. Directed links connect observed detections, with dashed gap links. Detection loss does not establish physical decay, and component branches do not establish physical splits/merges. Catalog identities did not select the example.",
            )
            selected.append(
                {
                    "event_id": event.event_id,
                    "kind": kind,
                    "interpretation": interpretation,
                    "first_frame": first,
                    "last_frame": last,
                    "selection": "largest endpoint footprint among eligible events of this kind",
                }
            )
    export.table(pd.DataFrame(selected), "selected_examples")


def recurrence_candidates(
    path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate large candidate CSVs with bounded memory and retain supported pairs."""
    header = pd.read_csv(path, nrows=0).columns
    columns = [
        column
        for column in (
            "source_passage",
            "target_passage",
            "status",
            "score",
            "gap_days",
            "magnetic_similarity",
            "position_score",
            "polarity_cosine",
            "flux_ratio",
        )
        if column in header
    ]
    counts: dict[str, int] = {}
    histograms: dict[str, np.ndarray] = {}
    supported = []
    bins = np.linspace(0, 1, 41)
    for chunk in pd.read_csv(path, usecols=columns, chunksize=100_000):
        for status, count in chunk.status.value_counts().items():
            counts[status] = counts.get(status, 0) + int(count)
        for status, group in chunk[
            ~chunk.status.str.startswith("rejected_")
        ].groupby("status"):
            histogram, _ = np.histogram(group.score.dropna(), bins=bins)
            histograms[status] = (
                histograms.get(status, np.zeros(len(bins) - 1, dtype=np.int64))
                + histogram
            )
        supported.append(chunk[chunk.status.eq("supported_recurrence")])
    statuses = pd.DataFrame(
        [
            {"status": status, "pairs": count}
            for status, count in counts.items()
        ]
    )
    histogram_rows = [
        {
            "status": status,
            "score_bin_left": bins[i],
            "score_bin_right": bins[i + 1],
            "pairs": int(value),
        }
        for status, values in histograms.items()
        for i, value in enumerate(values)
    ]
    pairs = (
        pd.concat(supported, ignore_index=True)
        if supported
        else pd.DataFrame(columns=columns)
    )
    return statuses, pd.DataFrame(histogram_rows), pairs


def recurrence_figures(
    export: Export, association: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Report final passage/family decisions without rerunning recurrence matching."""
    passages = read_table(association / "passages.csv")
    families = read_table(association / "families.csv")
    observations = read_table(association / "observations.csv")
    statuses, histograms, supported = recurrence_candidates(
        association / "candidates.csv"
    )
    for name, table in (
        ("passages", passages),
        ("families", families),
        ("candidate_status_counts", statuses),
        ("candidate_score_histogram", histograms),
        ("supported_recurrence_pairs", supported),
    ):
        export.table(table, f"recurrence_{name}")
    shutil.copyfile(
        association / "observations.csv",
        export.directory / "data/recurrence_observations.csv",
    )
    export.table(
        pd.DataFrame(
            [
                {
                    "passages": len(passages),
                    "families": families.recurrent_family_id.nunique(),
                    "supported_links": len(supported),
                    "observations": len(observations),
                    "candidate_pairs": (
                        int(statuses.pairs.sum()) if len(statuses) else 0
                    ),
                }
            ]
        ),
        "recurrence_metrics",
    )
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    if len(statuses):
        axes[0].barh(
            statuses.status.str.replace("_", " "),
            statuses.pairs,
            color=COLORS[0],
        )
        axes[0].set_xscale("log")
    axes[0].set(
        xlabel="Passage pairs (log scale)",
        title="Final recurrence evidence status",
    )
    for index, (status, group) in enumerate(
        histograms.groupby("status") if len(histograms) else []
    ):
        axes[1].stairs(
            group.pairs,
            np.r_[group.score_bin_left, group.score_bin_right.iloc[-1]],
            color=COLORS[index % len(COLORS)],
            label=status.replace("_", " "),
            linewidth=1.2,
        )
    axes[1].set(
        xlabel="Combined recurrence score",
        ylabel="Pairs",
        title="Non-rejected candidate scores",
    )
    if len(histograms):
        axes[1].legend(fontsize=6)
    export.figure(
        figure,
        "04_recurrence_decisions",
        "Final recurrence candidate statuses and combined evidence scores. Time/geometry-rejected rows do not enter the score histogram. Scores are exploratory similarities, not probabilities or measured accuracy; supported links remain association hypotheses.",
    )

    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), layout="constrained")
    family_sizes = (
        families.groupby("recurrent_family_id")
        .size()
        .value_counts()
        .sort_index()
    )
    axes[0].bar(family_sizes.index, family_sizes, color=COLORS[2])
    axes[0].set(
        xlabel="Observed passages per recurrent family",
        ylabel="Families",
        title="Observed recurrence grouping",
    )
    if len(supported):
        axes[1].scatter(
            supported.gap_days,
            supported.score,
            s=12,
            alpha=0.7,
            color=COLORS[0],
            rasterized=True,
        )
    else:
        axes[1].text(
            0.5,
            0.5,
            "No supported recurrence links",
            transform=axes[1].transAxes,
            ha="center",
        )
    axes[1].set(
        xlabel="Gap from departure to return (days)",
        ylabel="Saved recurrence score",
        ylim=(0, 1.02),
        title="Supported passage links",
    )
    export.figure(
        figure,
        "05_recurrence_families",
        "Observed passage counts per recurrent family and the saved score/gap of supported links. Unmatched passages remain separate families. Gaps measure the interval between last and first supplied observations, not a directly observed far-side transit.",
    )
    decision_column = (
        "decision_status"
        if "decision_status" in families
        else "recurrence_status"
    )
    export.table(
        families[decision_column]
        .value_counts()
        .rename_axis("status")
        .reset_index(name="passages"),
        "recurrence_passage_decisions",
    )
    if (association / "returning_fragments.csv").is_file():
        export.watch(association / "returning_fragments.csv")
        shutil.copyfile(
            association / "returning_fragments.csv",
            export.directory / "data/returning_fragments.csv",
        )
    return passages, supported


def recurrence_examples(
    export: Export,
    association: Path,
    passages: pd.DataFrame,
    supported: pd.DataFrame,
    maximum: int,
) -> None:
    """Show observed magnetic prototypes and a clearly labeled modeled gap."""
    if supported.empty or maximum == 0:
        export.notices.append(
            "No supported recurrence magnetic examples exported."
            if supported.empty
            else "Recurrence image examples disabled."
        )
        return
    selected = supported.sort_values(
        ["score", "source_passage", "target_passage"],
        ascending=[False, True, True],
    ).head(maximum)
    wanted = set(selected.source_passage) | set(selected.target_passage)
    records: dict[str, list[tuple[dict[str, Any], Path]]] = {}
    for path in sorted((association / "evidence").glob("*/observations.json")):
        export.watch(path)
        for row in read_json(path)["observations"]:
            if row["passage_id"] in wanted:
                records.setdefault(row["passage_id"], []).append(
                    (row, path.parent)
                )
    config = read_json(association / "recurrence_config.json")
    half_width = config["settings"]["grid_half_width_deg"]
    map_size = round(2 * half_width / config["settings"]["grid_step_deg"])
    lookup = passages.set_index("passage_id")
    for index, pair in enumerate(selected.itertuples(), start=1):
        prototypes, arrays, series = [], [], []
        for identifier in (pair.source_passage, pair.target_passage):
            choices = records.get(identifier, [])
            if not choices:
                raise FileNotFoundError(
                    f"Missing recurrence evidence observations for {identifier}."
                )
            reliable = [item for item in choices if item[0]["reliable"]]
            row, directory = min(
                reliable or choices,
                key=lambda item: abs(item[0]["stonyhurst_deg"]),
            )
            path = directory / row["map_file"]
            export.watch(path)
            with np.load(path, allow_pickle=False) as bundle:
                data = bundle["magnetic_map"]
                if (
                    data.shape != (2, map_size, map_size)
                    or not np.isfinite(data).all()
                ):
                    raise ValueError(
                        f"Invalid magnetic prototype dimensions or values: {path}"
                    )
                arrays.append(data[0] - data[1])
            prototypes.append(row)
            series.append(
                pd.DataFrame([item[0] for item in choices]).sort_values(
                    "timestamp"
                )
            )
            export.table(
                pd.DataFrame(arrays[-1]),
                f"recurrence_pair_{index}_map_{len(arrays)}",
            )
        figure = plt.figure(figsize=(8, 6.5), layout="constrained")
        grid = figure.add_gridspec(2, 2, height_ratios=[1.3, 1])
        image_axes, artist = [], None
        limit = max(float(np.max(np.abs(array))) for array in arrays)
        for column, (row, data) in enumerate(
            zip(prototypes, arrays, strict=True)
        ):
            axis = figure.add_subplot(grid[0, column])
            image_axes.append(axis)
            artist = axis.imshow(
                data,
                origin="lower",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                extent=(-half_width, half_width, -half_width, half_width),
                interpolation="none",
            )
            axis.set(
                title=f"{row['passage_id']}\n{pd.Timestamp(row['timestamp']):%d %b %Y %H:%M UTC}",
                xlabel="Local longitude × cos(latitude) (deg)",
                ylabel="Local latitude (deg)",
            )
        figure.colorbar(
            artist,
            ax=image_axes,
            shrink=0.7,
            label="Signed normalized flux proxy per bin",
        )
        axis = figure.add_subplot(grid[1, :])
        old = lookup.loc[pair.source_passage]
        anchor = float(old.carrington_deg)
        for color, observed in zip(COLORS, series):
            longitude = (
                anchor + (observed.carrington_deg - anchor + 180) % 360 - 180
            )
            axis.plot(
                pd.to_datetime(observed.timestamp, utc=True),
                longitude,
                ".",
                color=color,
                markersize=3,
            )
        dates = pd.date_range(
            old.reference_time, series[1].timestamp.iloc[-1], periods=150
        )
        days = (
            dates - pd.Timestamp(old.reference_time)
        ).total_seconds() / 86400
        longitude = (
            anchor
            + (
                float(carrington_rate(old.latitude_deg))
                + old.rotation_residual_deg_day
            )
            * days
        )
        axis.plot(
            dates,
            longitude,
            "--",
            color="#555555",
            linewidth=1,
            label="Modeled rotation forecast",
        )
        axis.axvspan(
            pd.Timestamp(series[0].timestamp.iloc[-1]),
            pd.Timestamp(series[1].timestamp.iloc[0]),
            color="#dddddd",
            alpha=0.55,
            label="Unobserved interval",
        )
        date_axis(axis)
        axis.set_ylabel("Unwrapped Carrington longitude (deg)")
        axis.legend(fontsize=7)
        figure.suptitle(
            f"Supported recurrence candidate · saved score {pair.score:.3f}\nObserved prototypes are shown without shift alignment",
            fontsize=11,
        )
        export.figure(
            figure,
            f"recurrence_example_{index:02d}",
            f"High-score supported link {pair.source_passage} to {pair.target_passage}, selected by saved score without consulting catalog agreement. One reliable central prototype per passage is shown unaligned; the saved score used the full multi-prototype evidence policy. The dashed curve and shaded far-side gap are modeled, not observations. Signed maps are normalized LOS-derived flux proxies, not vector-field measurements.",
        )


def validation_figure(
    export: Export, directory: Path | None, tracking: Path
) -> None:
    """Include independent catalog coverage only when supplied for this server run."""
    if directory is None:
        export.notices.append(
            "No independent NOAA/HARP or human validation supplied. No precision, recall, or physical-event accuracy is claimed."
        )
        return
    path = directory / "validated_nodes.csv"
    manifest_path = directory / "validation_manifest.json"
    export.watch(manifest_path)
    for name, expected in read_json(manifest_path)["tracking_sha256"].items():
        source = tracking / name
        export.watch(source)
        if checksum(source) != expected:
            raise ValueError(
                f"Reference audit belongs to a different tracking run: {source}"
            )
    export.watch(path)
    table = pd.read_csv(path)
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), layout="constrained")
    for axis, column, title in zip(
        axes,
        ("noaa_match_status", "match_status"),
        ("NOAA position-envelope audit", "HARP membership audit"),
        strict=True,
    ):
        if column not in table:
            axis.text(
                0.5,
                0.5,
                "Reference audit unavailable",
                transform=axis.transAxes,
                ha="center",
            )
        else:
            counts = table[column].fillna("not assessed").value_counts()
            axis.barh(
                counts.index.str.replace("_", " "), counts, color=COLORS[0]
            )
            export.table(
                counts.rename_axis("status").reset_index(name="detections"),
                f"validation_{column}",
            )
        axis.set(title=title, xlabel="Detections")
    export.figure(
        figure,
        "06_reference_audits",
        "Independent reference-association coverage supplied with the server run. Catalog consistency is not manually established identity accuracy and does not confirm physical splits, merges, or magnetic continuity.",
    )


def export_results(
    run_root: Path,
    output: Path,
    *,
    tracking_only: bool = False,
    dpi: int = 400,
    examples_per_kind: int = 1,
    recurrence_pairs: int = 2,
    validation_dir: Path | None = None,
) -> Path:
    """Publish an atomic, reproducible figure/data bundle from completed server stages.

    Parameters
    ----------
    run_root : pathlib.Path
        Server run containing visible_tracking and, for a final report, association.
    output : pathlib.Path
        New destination directory outside the source run.
    tracking_only : bool, optional
        Export the completed visible stage while recurrence is still running.
    dpi : int, optional
        Resolution for raster magnetograms and standalone PNG figures.
    examples_per_kind : int, optional
        Morphology-selected examples for each available component event kind.
    recurrence_pairs : int, optional
        High-score supported recurrence links illustrated from saved evidence.
    validation_dir : pathlib.Path, optional
        Matching independent review directory with validated_nodes.csv.

    Returns
    -------
    pathlib.Path
        New directory containing results.pdf, individual figures, data, and manifest.
    """
    run_root, output = run_root.resolve(), output.resolve()
    if (
        output == run_root
        or run_root in output.parents
        or output in run_root.parents
    ):
        raise ValueError(
            "Use an export destination separate from the source run."
        )
    if output.exists():
        raise FileExistsError(
            f"Export destination exists; choose a new --output: {output}"
        )
    if dpi < 300 or examples_per_kind < 0 or recurrence_pairs < 0:
        raise ValueError(
            "dpi must be at least 300 and example counts must be nonnegative."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    }
    with (
        tempfile.TemporaryDirectory(
            prefix=f".{output.name}-", dir=output.parent
        ) as temporary,
        plt.rc_context(style),
    ):
        staging = Path(temporary) / "bundle"
        (staging / "figures").mkdir(parents=True)
        (staging / "data").mkdir()
        with PdfPages(
            staging / "results.pdf",
            metadata={
                "Title": "Solar active-region tracking: server-run evidence",
                "Author": "ar-tracking",
                "Subject": "Observed results, modeled recurrence, and validation limits",
            },
        ) as pdf:
            export = Export(staging, dpi, pdf)
            tracking, association = snapshot_sources(
                export, run_root, tracking_only
            )
            inventory, nodes, events, summary = tracking_figures(
                export, tracking
            )
            event_examples(
                export,
                tracking,
                inventory,
                nodes,
                events,
                examples_per_kind,
                summary["settings"]["max_missing_frames"],
            )
            if association is not None:
                passages, supported = recurrence_figures(export, association)
                recurrence_examples(
                    export, association, passages, supported, recurrence_pairs
                )
            validation_figure(export, validation_dir, tracking)
            settings = summary["settings"]
            paragraphs = [
                "Detection: signed magnetic thresholds, component filtering, dilation and bipolar overlap in FDARP. Visible prediction: Howard differential rotation and calibrated orthographic projection.",
                f"Visible association: score = 0.55 IoU + 0.25 centroid proximity + 0.20 aligned-shape IoU; binary MILP with exactly one incoming and outgoing event per detection. Minimum score {settings['min_score']}; baseline search {settings['search_px']} px; maximum skipped frames {settings['max_missing_frames']}; maximum association interval {settings['max_association_hours']} h.",
                "Recurrence, when included: Carrington-frame motion fits, signed magnetic prototypes with differential shear and bounded FFT alignment, evidence gates, and one-to-one linear assignment with unmatched options. Passage membership is supplied retrospectively by visible tracking; replay is not an end-to-end online tracker.",
                "Interpretation limits: component identity is not a NOAA number; projected area is not physical surface area; LOS/mu is a radial-field proxy; similarity scores are not calibrated probabilities. Missing frames, schedule boundaries, unresolved blends and insufficient reference coverage remain explicit.",
                *export.notices,
                "Reproducibility: the bundle contains original result tables used here, derived figure data and captions. Full candidate tables, native images and caches stay in the source run; their used-file checksums are recorded. Archive the source run as well for a research-paper release.",
            ]
            export.figure(
                text_page("Methods and interpretation", paragraphs),
                "99_methods_and_limits",
                "Analysis methods, fixed parameters, dataset limitations, missing outputs, and boundaries of supported claims.",
            )
        pd.DataFrame(export.figures).to_csv(
            staging / "captions.csv", index=False
        )
        inputs = {}
        for path, state in export.inputs.items():
            if file_state(path) != state:
                raise RuntimeError(
                    f"Source changed while exporting; retry after its stage finishes: {path}"
                )
            inputs[str(path)] = {
                "size_bytes": state[0],
                "sha256": checksum(path),
            }
            if file_state(path) != state:
                raise RuntimeError(
                    f"Source changed during provenance hashing: {path}"
                )
        manifest = {
            "created_utc": datetime.now(UTC).isoformat(),
            "source_run": str(run_root),
            "scope": (
                "completed visible tracking only"
                if tracking_only
                else "completed visible tracking and recurrence"
            ),
            "dpi": dpi,
            "python": platform.python_version(),
            "exporter_sha256": checksum(Path(__file__)),
            "input_files": inputs,
            "notices": export.notices,
            "figures": export.figures,
            "full_candidate_tables_copied": False,
        }
        manifest["output_files"] = {
            str(path.relative_to(staging)): {
                "sha256": checksum(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        staging.rename(output)
    return output


@click.command()
@click.option(
    "--run-root",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option(
    "--output", required=True, type=click.Path(file_okay=False, path_type=Path)
)
@click.option(
    "--tracking-only",
    is_flag=True,
    help="Export completed visible tracking while recurrence continues.",
)
@click.option(
    "--dpi", default=400, show_default=True, type=click.IntRange(300)
)
@click.option(
    "--examples-per-kind", default=1, show_default=True, type=click.IntRange(0)
)
@click.option(
    "--recurrence-pairs", default=2, show_default=True, type=click.IntRange(0)
)
@click.option(
    "--validation-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
def main(
    run_root: Path,
    output: Path,
    tracking_only: bool,
    dpi: int,
    examples_per_kind: int,
    recurrence_pairs: int,
    validation_dir: Path | None,
) -> None:
    """Create PDF/SVG/PNG figures and numerical tables without rerunning tracking."""
    try:
        result = export_results(
            run_root,
            output,
            tracking_only=tracking_only,
            dpi=dpi,
            examples_per_kind=examples_per_kind,
            recurrence_pairs=recurrence_pairs,
            validation_dir=validation_dir,
        )
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"Saved paper/presentation bundle: {result}")


if __name__ == "__main__":
    main()
