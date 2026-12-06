"""Observed full-disk tracking movies from existing native-grid caches."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from ar_tracker.tracking.temporal import ARFrame
from ar_tracker.tracking.temporal_tracking import load_frame


@dataclass(frozen=True)
class TrackingMovieSettings:
    """UTC bounds and bounded sampling for an observed time-lapse."""

    start_utc: str | None = None
    end_utc: str | None = None
    stride: int = 4
    max_frames: int = 64
    fps: int = 6
    trail_hours: float = 36

    def __post_init__(self) -> None:
        if self.stride < 1 or self.max_frames < 2 or self.fps < 1:
            raise ValueError("stride/fps must be positive and max_frames at least two.")
        if not np.isfinite(self.trail_hours) or self.trail_hours < 0:
            raise ValueError("trail_hours must be finite and nonnegative.")
        for value in (self.start_utc, self.end_utc):
            if value is not None:
                at = pd.Timestamp(value)
                if pd.isna(at) or at.tzinfo is None:
                    raise ValueError(
                        "Movie timestamps must include a timezone, such as Z."
                    )


@dataclass(frozen=True)
class TrackingMovieResult:
    """Saved animation metadata and a static figure for the paper."""

    figure: Figure
    metadata: dict[str, Any]


def _schedule(
    tracking: Path, settings: TrackingMovieSettings
) -> tuple[pd.DataFrame, pd.DataFrame]:
    inventory = pd.read_csv(tracking / "inventory.csv").sort_values("frame")
    times = pd.to_datetime(inventory.timestamp, utc=True)
    start = pd.Timestamp(settings.start_utc) if settings.start_utc else times.min()
    end = pd.Timestamp(settings.end_utc) if settings.end_utc else times.max()
    if start > end:
        raise ValueError("Movie end_utc must be at or after start_utc.")
    window = inventory.loc[times.between(start, end)].copy()
    if len(window) < 2:
        raise FileNotFoundError(
            "Movie UTC bounds contain fewer than two scheduled observations."
        )
    selected = pd.concat([window.iloc[:: settings.stride], window.iloc[[-1]]])
    selected = selected.drop_duplicates("frame").sort_values("frame")
    if len(selected) > settings.max_frames:
        positions = (
            np.linspace(0, len(selected) - 1, settings.max_frames).round().astype(int)
        )
        selected = selected.iloc[positions]
    selected = selected.reset_index(drop=True)
    selected["render_status"] = selected.status.astype(str)
    selected["observed_utc"] = ""
    for index, slot in selected.iterrows():
        if slot.status != "ok":
            continue
        stamp = pd.Timestamp(slot.timestamp).strftime("%Y%m%d_%H%M")
        vectors = tracking / "frames" / f"{stamp}.npz"
        if not vectors.is_file():
            vectors = tracking / "frames" / f"{stamp}.json.gz"
        field = tracking / "los" / f"{stamp}.npz"
        selected.loc[index, "vector_path"] = str(vectors.resolve())
        selected.loc[index, "field_path"] = str(field.resolve())
        if not vectors.is_file() or not field.is_file():
            selected.loc[index, "render_status"] = "cache_unavailable"
    if not selected.render_status.eq("ok").any():
        raise FileNotFoundError(
            "No accepted image/polygon caches in the movie UTC bounds."
        )
    return window, selected


def _centroid_history(nodes: pd.DataFrame) -> dict[int, pd.DataFrame]:
    single = nodes[nodes.ar_ids.map(len).eq(1)].copy()
    single["identity"] = single.ar_ids.map(lambda ids: int(ids[0]))
    single["weighted_x"] = single.centroid_x_px * single.area_px2
    single["weighted_y"] = single.centroid_y_px * single.area_px2
    grouped = (
        single.groupby(["identity", "frame"])
        .agg(
            area=("area_px2", "sum"),
            x=("weighted_x", "sum"),
            y=("weighted_y", "sum"),
            timestamp=("timestamp", "first"),
        )
        .reset_index()
    )
    grouped["x"] /= grouped.area
    grouped["y"] /= grouped.area
    grouped["time"] = pd.to_datetime(grouped.timestamp, utc=True)
    return {
        int(identity): group.sort_values("frame")
        for identity, group in grouped.groupby("identity")
    }


def _color(identity: int) -> Any:
    return plt.colormaps["tab20"]((identity - 1) % 20)


def _snapshot(
    axis: Axes,
    slot: pd.Series,
    lookup: dict[str, Any],
    histories: dict[int, pd.DataFrame],
    reference: ARFrame,
    trail_hours: float,
    *,
    label_size: float = 7,
) -> str:
    """Draw one real exposure or a labeled gap; never synthesize magnetic pixels."""
    axis.clear()
    geometry = reference.geometry
    padding = geometry.radius_px * 1.06
    axis.set(
        xlim=(geometry.cx - padding, geometry.cx + padding),
        ylim=(geometry.cy - padding, geometry.cy + padding),
        aspect="equal",
    )
    axis.axis("off")
    axis.add_patch(
        Circle(
            (geometry.cx, geometry.cy),
            geometry.radius_px,
            facecolor="#f0f2f5",
            edgecolor="#b3bcc4",
            lw=0.8,
            zorder=0,
        )
    )
    if slot.render_status != "ok":
        reason = str(slot.render_status).replace("_", " ").upper()
        axis.text(
            0.5,
            0.53,
            reason,
            transform=axis.transAxes,
            ha="center",
            fontsize=13,
            fontweight="bold",
            color="#707b85",
        )
        axis.text(
            0.5,
            0.46,
            "No accepted observation displayed",
            transform=axis.transAxes,
            ha="center",
            fontsize=10,
            color="#707b85",
        )
        return str(slot.timestamp)

    frame = load_frame(Path(slot.vector_path), int(slot.frame))
    geometry = frame.geometry
    with np.load(slot.field_path, allow_pickle=False) as archive:
        field = archive["magnetogram"]
    height, width = field.shape
    factor = 4 if height % 4 == width % 4 == 0 else 1
    preview = field.reshape(height // factor, factor, width // factor, factor).mean(
        axis=(1, 3)
    )
    del field
    yy, xx = np.indices(preview.shape)
    radius = np.hypot(
        (xx + 0.5) * factor - 0.5 - geometry.cx, (yy + 0.5) * factor - 0.5 - geometry.cy
    )
    preview[radius >= geometry.radius_px] = np.nan
    axis.imshow(
        preview,
        origin="lower",
        cmap=plt.colormaps["gray"].with_extremes(bad="#f0f2f5"),
        vmin=-250,
        vmax=250,
        extent=(-0.5, width - 0.5, -0.5, height - 0.5),
        interpolation="nearest",
        rasterized=True,
        zorder=1,
    )
    present = set()
    for detection in frame.detections:
        node = lookup[detection.node_id]
        identities = node.ar_ids
        color = _color(identities[0]) if len(identities) == 1 else "#d6931e"
        rings = [
            np.asarray(ring.coords)
            for part in (
                detection.polygon.geoms
                if hasattr(detection.polygon, "geoms")
                else [detection.polygon]
            )
            if part.geom_type == "Polygon"
            for ring in (part.exterior, *part.interiors)
        ]
        axis.add_collection(
            LineCollection(rings, colors=[color], linewidths=1.1, zorder=3)
        )
        if len(identities) == 1:
            present.add(int(identities[0]))
        else:
            axis.text(
                detection.polygon.centroid.x,
                detection.polygon.centroid.y,
                "{" + ",".join(f"A{i}" for i in identities) + "}",
                color="white",
                ha="center",
                fontsize=label_size,
                bbox={"facecolor": "#303740", "alpha": 0.85, "pad": 1.5},
                zorder=5,
            )
    now = pd.Timestamp(slot.timestamp)
    for identity in sorted(present):
        history = histories[identity]
        history = history[
            (history.frame <= slot.frame)
            & (history.time >= now - pd.Timedelta(hours=trail_hours))
        ]
        if history.empty:
            continue
        if trail_hours > 0:
            for segment in np.split(
                np.arange(len(history)), np.flatnonzero(np.diff(history.frame) > 1) + 1
            ):
                points = history.iloc[segment]
                axis.plot(
                    points.x,
                    points.y,
                    ":",
                    color=_color(identity),
                    lw=1.6,
                    marker=".",
                    markersize=2,
                    alpha=0.85,
                    zorder=2,
                )
        point = history.iloc[-1]
        axis.scatter(point.x, point.y, s=12, color=_color(identity), zorder=4)
        axis.annotate(
            f"A{identity}",
            (point.x, point.y),
            xytext=(4, 4),
            textcoords="offset points",
            color="white",
            fontsize=label_size,
            bbox={
                "facecolor": "#303740",
                "alpha": 0.85,
                "edgecolor": "none",
                "pad": 1.5,
            },
            zorder=5,
        )
    return frame.observed_utc


def render_tracking_movie(
    tracking: Path,
    output: Path,
    nodes: pd.DataFrame,
    settings: TrackingMovieSettings,
) -> TrackingMovieResult:
    """Export an observed full-disk time-lapse, sample inventory, and snapshots.

    Parameters
    ----------
    tracking : pathlib.Path
        Existing tracking run with inventory, polygon frames, and LOS caches.
    output : pathlib.Path
        Separate destination for animation and its frame inventory.
    nodes : pandas.DataFrame
        Read-only detection table with decoded ``ar_ids`` lists.
    settings : TrackingMovieSettings
        UTC bounds, stride, frame limit, playback speed, and centroid trail span.

    Returns
    -------
    TrackingMovieResult
        Four-frame paper figure and animation metadata. Movie frames are real
        accepted exposures or explicit gap cards. Playback has a fixed FPS;
        timestamps and the moving time cursor retain uneven physical intervals.
    """
    if nodes.empty:
        raise FileNotFoundError(
            "No tracked detections available for a full-disk movie."
        )
    window, selected = _schedule(tracking, settings)
    histories = _centroid_history(nodes)
    lookup = {node.node_id: node for node in nodes.itertuples()}
    first = selected[selected.render_status.eq("ok")].iloc[0]
    reference = load_frame(Path(first.vector_path), int(first.frame))
    figure = plt.figure(figsize=(8.6, 9.2), layout="constrained")
    grid = figure.add_gridspec(2, 1, height_ratios=[15, 1])
    disk = figure.add_subplot(grid[0])
    timeline = figure.add_subplot(grid[1])
    timeline.set(
        ylim=(-0.7, 0.7),
        yticks=[],
        xlabel="Scheduled UTC · cursor shows physical elapsed time",
    )
    for status, color, marker in (
        ("ok", "#729caf", "."),
        ("missing", "#89939d", "x"),
        ("quality_rejected", "#cb3c43", "|"),
    ):
        subset = window[window.status.eq(status)]
        timeline.scatter(
            pd.to_datetime(subset.timestamp, utc=True),
            np.zeros(len(subset)),
            color=color,
            marker=marker,
            s=18,
            label=status.replace("_", " "),
        )
    locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
    timeline.xaxis.set_major_locator(locator)
    timeline.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    timeline.spines[["top", "right", "left"]].set_visible(False)
    timeline.legend(loc="upper center", bbox_to_anchor=(0.5, -1.15), ncol=3, fontsize=8)
    start = pd.Timestamp(selected.iloc[0].timestamp)
    cursor = timeline.axvline(start, color="#16836d", lw=2)
    figure.suptitle("Observed full-disk AR tracking", fontsize=14, fontweight="bold")

    def update(index: int) -> None:
        slot = selected.iloc[index]
        observed = _snapshot(
            disk, slot, lookup, histories, reference, settings.trail_hours
        )
        if slot.render_status == "ok":
            selected.loc[index, "observed_utc"] = observed
        elapsed = (pd.Timestamp(slot.timestamp) - start).total_seconds() / 86400
        disk.set_title(
            f"{pd.Timestamp(observed).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
            f"Elapsed {elapsed:.2f} days · frame {index + 1}/{len(selected)} · {slot.render_status.replace('_', ' ')}",
            fontsize=11,
            pad=9,
        )
        date = mdates.date2num(pd.Timestamp(slot.timestamp).to_pydatetime())
        cursor.set_xdata([date, date])

    figure.text(
        0.5,
        0.005,
        f"A = persistent AR hypothesis · solid: detection · dotted: past {settings.trail_hours:g} h of observed centroids\n"
        "Fixed-speed playback; UTC labels show true intervals. Colors repeat every 20 IDs.",
        ha="center",
        fontsize=8,
    )
    figure.get_layout_engine().set(rect=(0, 0.075, 1, 0.925))
    path = output / "03_full_disk_tracking.gif"
    animation = FuncAnimation(
        figure,
        update,
        frames=range(len(selected)),
        blit=False,
        repeat=True,
        cache_frame_data=False,
    )
    try:
        animation.save(path, writer=PillowWriter(fps=settings.fps), dpi=95)
    finally:
        plt.close(figure)
    selected.to_csv(output / "03_full_disk_tracking_frames.csv", index=False)

    accepted = selected[selected.render_status.eq("ok")]
    indices = (
        np.linspace(0, len(accepted) - 1, min(4, len(accepted))).round().astype(int)
    )
    paper, axes = plt.subplots(
        1,
        len(indices),
        figsize=(4.4 * len(indices), 4.9),
        layout="constrained",
        squeeze=False,
    )
    for axis, index in zip(axes.flat, indices, strict=True):
        slot = accepted.iloc[index]
        observed = _snapshot(
            axis, slot, lookup, histories, reference, settings.trail_hours, label_size=6
        )
        axis.set_title(
            pd.Timestamp(observed).strftime("%Y-%m-%d\n%H:%M UTC"), fontsize=10
        )
    paper.suptitle(
        "Observed full-disk tracking · persistent identities moving across the disk",
        fontsize=13,
    )
    metadata = {
        "gif": path.name,
        "frames_csv": "03_full_disk_tracking_frames.csv",
        "settings": asdict(settings),
        "frames": len(selected),
        "accepted_frames": int(selected.render_status.eq("ok").sum()),
        "gap_frames": int(selected.render_status.ne("ok").sum()),
        "start_scheduled_utc": str(selected.iloc[0].timestamp),
        "end_scheduled_utc": str(selected.iloc[-1].timestamp),
        "provenance": "OBSERVED · cached magnetograms and persistent AR identities; fixed-FPS time-lapse",
    }
    return TrackingMovieResult(paper, metadata)
