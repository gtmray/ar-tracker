"""Render the AR tracking experiment as figures and an animated GIF."""

from __future__ import annotations

import json
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from PIL import Image

from ar_tracker.tracking.temporal_tracking import load_frame

EVENT_COLORS = {
    "continuation": "#477aab",
    "gap": "#9952b8",
    "split": "#df8a16",
    "merge": "#d23c55",
    "appearance": "#209961",
    "disappearance": "#333333",
    "coverage_start": "#7d8790",
    "coverage_end": "#7d8790",
    "temporary_fragmentation": "#209961",
    "temporary_reconnection": "#209961",
    "unconfirmed_component_split": "#7d8790",
    "unconfirmed_component_merge": "#7d8790",
    "split_candidate": "#df8a16",
    "merge_candidate": "#d23c55",
    "component_reconnection": "#209961",
    "unresolved_blend_split": "#7d8790",
}


def draw_frame(ax: plt.Axes, output: Path, frame_index: int, lookup: dict) -> None:
    """Draw native-grid polygons over a reduced magnetogram preview."""
    config = json.loads((output / "sequence_config.json").read_text())
    timestamp = pd.Timestamp(config["start"]) + pd.Timedelta(
        minutes=config["cadence_minutes"] * frame_index
    )
    stamp = timestamp.strftime("%Y%m%d_%H%M")
    feature = output / "frames" / f"{stamp}.json.gz"
    cache = output / "los" / f"{stamp}.npz"
    inventory = pd.read_csv(output / "inventory.csv").set_index("frame")
    status = inventory.loc[frame_index, "status"]
    if status != "ok" or not feature.exists() or not cache.exists():
        message = (
            "Quality rejected (HMI qflag)"
            if status == "quality_rejected"
            else "Missing observation"
        )
        ax.text(
            0.5,
            0.5,
            message,
            transform=ax.transAxes,
            ha="center",
        )
        ax.set_title(timestamp.strftime("%b %d %H:%M"))
        return
    frame = load_frame(feature, frame_index)
    with np.load(cache, allow_pickle=False) as data:
        field = data["magnetogram"]
    height, width = field.shape
    ax.imshow(
        field[::4, ::4],
        origin="lower",
        cmap="gray",
        vmin=-200,
        vmax=200,
        extent=(-0.5, width - 0.5, -0.5, height - 0.5),
    )
    for detection in frame.detections:
        node = lookup[detection.node_id]
        track = node["track_id"]
        identity = node.get("ar_id", track)
        color = (
            plt.colormaps["tab20"]((identity - 1) % 20)
            if identity is not None
            else "#999999"
        )
        label = str(track)
        if "ar_ids" in node:
            label = f"A{','.join(map(str, node['ar_ids']))} / T{track}"
        if "noaa_ids" in node:
            noaa = ",".join(map(str, node["noaa_ids"]))
            label += f"\nNOAA {noaa}" if noaa else f"\n{node['noaa_match_status']}"
        polygon = detection.polygon
        parts = polygon.geoms if hasattr(polygon, "geoms") else [polygon]
        rings = [
            np.asarray(ring.coords)
            for part in parts
            if part.geom_type == "Polygon"
            for ring in [part.exterior, *part.interiors]
        ]
        ax.add_collection(LineCollection(rings, colors=[color], linewidths=1))
        ax.text(
            polygon.centroid.x,
            polygon.centroid.y,
            label,
            color="white",
            fontsize=6,
            ha="center",
            bbox=dict(facecolor="black", alpha=0.5, pad=0.5),
        )
    ax.set(xlim=(-0.5, width - 0.5), ylim=(-0.5, height - 0.5))
    ax.set_title(timestamp.strftime("%b %d %H:%M"))
    ax.set_xticks([])
    ax.set_yticks([])


def render_figures(output: Path, animate: bool = True) -> list[Path]:
    """Save sequence overview, focus lineage, diagnostics, and optional GIF."""
    lineage = json.loads((output / "lineage.json").read_text())
    summary = json.loads((output / "tracking_summary.json").read_text())
    config = json.loads((output / "sequence_config.json").read_text())
    lookup = {node["node_id"]: node for node in lineage["nodes"]}
    persistent = "ar_ids" in lineage["nodes"][0]
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    paths = []

    def save(fig: plt.Figure, name: str) -> None:
        for suffix in ("png", "svg"):
            path = figures / f"{name}.{suffix}"
            fig.savefig(path, dpi=160, facecolor="white")
            paths.append(path)
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    for ax, index in zip(
        axes.flat,
        np.linspace(0, config["count"] - 1, 6).astype(int),
        strict=True,
    ):
        draw_frame(ax, output, int(index), lookup)
    fig.suptitle(
        f"Solar active-region tracking · {config['count']} scheduled observations\n"
        f"{summary['successful_frames']} accepted frames · "
        + (
            "A: persistent AR hypothesis; T: component segment; colors repeat every 20 AR IDs"
            if persistent
            else "numbers are track segments; colors repeat every 20 tracks"
        ),
        fontsize=16,
    )
    save(fig, "01_temporal_overview")

    first = min(n["frame"] for n in lineage["nodes"])
    seed = max(
        (n for n in lineage["nodes"] if n["frame"] == first),
        key=lambda n: n["area_px2"],
    )
    adjacency: dict[str, set[str]] = {key: set() for key in lookup}
    for edge in lineage["edges"]:
        adjacency[edge["source"]].add(edge["target"])
        adjacency[edge["target"]].add(edge["source"])
    family = {seed["node_id"]}
    pending = list(family)
    while pending:
        for neighbor in adjacency[pending.pop()]:
            if neighbor not in family:
                family.add(neighbor)
                pending.append(neighbor)
    tracks = sorted({lookup[key]["track_id"] for key in family})
    track_y = {track: index for index, track in enumerate(tracks)}
    fig, ax = plt.subplots(
        figsize=(16, max(5, min(12, len(tracks) * 0.5))), layout="constrained"
    )
    used = set()
    for edge in lineage["edges"]:
        if edge["source"] not in family:
            continue
        parent, child = lookup[edge["source"]], lookup[edge["target"]]
        kind = edge.get("interpretation", edge["kind"])
        ax.plot(
            [parent["frame"], child["frame"]],
            [track_y[parent["track_id"]], track_y[child["track_id"]]],
            color=EVENT_COLORS[kind],
            linestyle="--" if kind == "gap" else "-",
            linewidth=2,
            label=kind if kind not in used else None,
        )
        used.add(kind)
    for key in family:
        node = lookup[key]
        ax.scatter(
            node["frame"],
            track_y[node["track_id"]],
            color="#263646",
            s=22,
            zorder=3,
        )
    ax.set(
        yticks=range(len(tracks)),
        yticklabels=[f"Track {t}" for t in tracks],
        xlabel=f"Scheduled frame ({config['cadence_minutes']} minutes per step)",
        ylabel="Track segment",
        title="Lineage of the largest initial AR · all connected ancestors and descendants",
    )
    ax.grid(alpha=0.15)
    if used:
        ax.legend(loc="best")
    save(fig, "02_focus_lineage")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    kinds, counts = (
        list(summary.get("interpretation_counts", summary["event_counts"])),
        list(summary.get("interpretation_counts", summary["event_counts"]).values()),
    )
    axes[0].barh(kinds, counts, color=[EVENT_COLORS[k] for k in kinds])
    axes[0].set(
        xlabel="Component associations by interpretation",
        title="Association interpretation; branches remain candidates",
    )
    frame_counts = pd.Series([n["frame"] for n in lineage["nodes"]]).value_counts()
    per_frame = [frame_counts.get(index, 0) for index in range(config["count"])]
    axes[1].plot(per_frame, marker=".")
    axes[1].set(
        xlabel="Scheduled frame",
        ylabel="Detected AR components",
        title=f"{summary['detections']} detections · {summary['tracks']} track segments",
    )
    save(fig, "03_event_diagnostics")

    if animate:
        images = []
        for index in range(config["count"]):
            fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
            draw_frame(ax, output, index, lookup)
            fig.suptitle(
                "Solar AR tracking · persistent AR hypothesis / component segment"
                if persistent
                else "Solar AR tracks · segment ID",
                fontsize=14,
            )
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            images.append(
                Image.fromarray(rgba[:, :, :3].copy()).convert(
                    "P", palette=Image.Palette.ADAPTIVE
                )
            )
            plt.close(fig)
        path = figures / "04_tracks.gif"
        images[0].save(
            path, save_all=True, append_images=images[1:], duration=350, loop=0
        )
        paths.append(path)
    return paths


@click.command()
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default="notebooks/artifacts/detector_temporal_40",
)
@click.option("--animate/--no-animate", default=True)
def main(output: Path, animate: bool) -> None:
    """Render figures from a completed temporal-tracking experiment."""
    for path in render_figures(output, animate):
        click.echo(path)


if __name__ == "__main__":
    main()
