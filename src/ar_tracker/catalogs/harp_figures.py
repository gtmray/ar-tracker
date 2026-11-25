"""Figures for definitive HARP tracking and NOAA count-transition evidence."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from shapely.geometry import shape

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def plot_tracks(observations: pd.DataFrame, transitions: pd.DataFrame) -> Figure:
    """Show every numbered HARP history with current NOAA counts and uncertainty."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    numbered = sorted({int(row.harpnum) for row in observations.itertuples() if row.noaa_ids})
    if not numbered:
        numbered = sorted(observations.harpnum.unique())[:12]
    figure, axis = plt.subplots(figsize=(14, max(3, len(numbered) * 0.5 + 1)))
    positions = {number: index for index, number in enumerate(numbered)}
    colors = {1: "#477aab", 2: "#df8a16"}
    for number in numbered:
        history = observations[observations.harpnum == number]
        for row in history.itertuples():
            color = colors.get(len(row.noaa_ids), "#209961") if row.noaa_status == "resolved" else "#aaaaaa"
            axis.scatter(pd.Timestamp(row.observed_utc), positions[number], color=color, s=18)
    for event in transitions.itertuples():
        if event.harpnum in positions:
            color = "#d23c55" if event.decision in {"noaa_split", "noaa_merge"} else "#555555"
            axis.scatter(pd.Timestamp(event.transition_end), positions[event.harpnum],
                         marker="v", color=color, s=60, zorder=5)
    axis.set_yticks(range(len(numbered)), [f"HARP {number}" for number in numbered])
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    axis.set_xlabel("Observation time (UTC); each dot is a measured exposure")
    axis.set_title("HARP identities with current NOAA region counts")
    axis.legend(handles=[
        Line2D([], [], marker="o", linestyle="", color="#477aab", label="One NOAA"),
        Line2D([], [], marker="o", linestyle="", color="#df8a16", label="Two NOAA"),
        Line2D([], [], marker="o", linestyle="", color="#209961", label="Three or more NOAA"),
        Line2D([], [], marker="o", linestyle="", color="#aaaaaa", label="Unassigned / uncertain / limb"),
        Line2D([], [], marker="v", linestyle="", color="#555555", label="Observed state change"),
    ], loc="upper left", bbox_to_anchor=(1, 1))
    figure.tight_layout()
    return figure


def plot_harp(
    source: Path, output: Path, observations: pd.DataFrame,
    associations: pd.DataFrame, harpnum: int, *, event: Any | None = None,
) -> Figure:
    """Show one tracked HARP before/after a transition, or across its history."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    history = observations[observations.harpnum == harpnum].sort_values("frame")
    if history.empty:
        raise ValueError(f"No observed history for HARP {harpnum}.")
    if event is not None:
        frames = sorted({max(int(history.frame.min()), event.before_frame - 1),
                         event.before_frame, event.after_frame,
                         min(int(history.frame.max()), event.after_frame + 1)})
    else:
        frames = sorted({int(history.iloc[index].frame)
                         for index in (0, len(history) // 2, len(history) - 1)})
    inventory = pd.read_csv(output / "inventory.csv").set_index("frame")
    panels, bounds = {}, []
    for index in frames:
        stamp = pd.Timestamp(inventory.loc[index, "timestamp"]).strftime("%Y%m%d_%H%M")
        path = output / "harp_frames" / f"{stamp}.json.gz"
        if inventory.loc[index, "status"] != "ok" or not path.is_file():
            continue
        record = json.loads(gzip.decompress(path.read_bytes()))
        polygons = [shape(feature["geometry"]) for feature in record["features"]
                    if feature["harpnum"] == harpnum]
        panels[index] = (record, stamp, polygons)
        bounds.extend(polygon.bounds for polygon in polygons)
    if not bounds:
        raise ValueError(f"No registered footprint for HARP {harpnum} in these panels.")
    raw_bounds = np.asarray(bounds)
    xmin, ymin = raw_bounds[:, :2].min(axis=0)
    xmax, ymax = raw_bounds[:, 2:].max(axis=0)
    padding = max(30, 0.1 * max(xmax - xmin, ymax - ymin))
    figure, axes = plt.subplots(1, len(frames), figsize=(5 * len(frames), 5), squeeze=False)
    for axis, index in zip(axes.flat, frames, strict=True):
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(pd.Timestamp(inventory.loc[index, "timestamp"]).strftime("%b %d %H:%M UTC"))
        if index not in panels:
            axis.text(0.5, 0.5, str(inventory.loc[index, "status"]),
                      ha="center", transform=axis.transAxes)
            continue
        record, stamp, polygons = panels[index]
        with np.load(source / "los" / f"{stamp}.npz", allow_pickle=False) as cached:
            field = cached["magnetogram"]
        height, width = field.shape
        axis.imshow(field[::4, ::4], origin="lower", cmap="gray", vmin=-200, vmax=200,
                    extent=(-0.5, width - 0.5, -0.5, height - 0.5))
        for polygon in polygons:
            parts = list(polygon.geoms) if hasattr(polygon, "geoms") else [polygon]
            rings = [np.asarray(ring.coords) for part in parts
                     for ring in [part.exterior, *part.interiors]]
            axis.add_collection(LineCollection(rings, colors=["#43dd81"], linewidths=1))
        row = history[history.frame == index]
        if not row.empty:
            selected = row.iloc[0]
            title = f"NOAA {selected.noaa_ids}\n{selected.noaa_status}"
        else:
            title = "HARP absent"
        axis.text(0.03, 0.97, title, ha="left", va="top", transform=axis.transAxes,
                  fontsize=9, color="white", bbox={"facecolor": "black", "alpha": 0.6})
        references = associations[
            (associations.frame == index) & associations.assigned_harpnum.eq(harpnum)
        ]
        for region in references.itertuples():
            axis.plot(region.catalog_x_px, region.catalog_y_px, "+", color="cyan", markersize=9)
            axis.annotate(str(region.noaa_id), (region.catalog_x_px, region.catalog_y_px),
                          xytext=(4, 4), textcoords="offset points", color="cyan",
                          fontsize=7, clip_on=True)
        axis.set_xlim(xmin - padding, xmax + padding)
        axis.set_ylim(ymin - padding, ymax + padding)
    assessment = f"{event.decision}: {event.before_noaa_ids} → {event.after_noaa_ids}" if event is not None else "tracked magnetic complex"
    figure.suptitle(f"HARP {harpnum} — {assessment}")
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    return figure
