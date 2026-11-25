"""Paper figures, event GIFs, and directed lineage exports for polygon tracks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from PIL import Image

from ar_tracker.catalogs.independent_review import (
    example_frames,
    fingerprints,
    read_table,
)
from ar_tracker.tracking.temporal import ARFrame
from ar_tracker.visualization.temporal_figures import EVENT_COLORS
from ar_tracker.tracking.temporal_tracking import load_frame


class ReviewFigures:
    """Load immutable tracking and separate validation evidence for rendering."""

    def __init__(self, tracking: Path) -> None:
        self.tracking = tracking
        self.inventory = pd.read_csv(tracking / "inventory.csv").set_index("frame")
        self.nodes = read_table(tracking / "review/validated_nodes.csv").set_index(
            "node_id"
        )
        self.events = read_table(tracking / "events.csv").set_index("event_id")
        self.examples = read_table(tracking / "review/examples.csv")
        self.lineage = json.loads((tracking / "lineage.json").read_text())
        self.frames: dict[int, ARFrame] = {}

    def frame(self, index: int) -> ARFrame:
        """Load a polygon frame without retaining large image arrays."""
        if index not in self.frames:
            row = self.inventory.loc[index]
            stamp = pd.Timestamp(row.timestamp).strftime("%Y%m%d_%H%M")
            self.frames[index] = load_frame(
                self.tracking / "frames" / f"{stamp}.json.gz", index
            )
        return self.frames[index]

    def context(
        self, event_id: int, radius: int = 3
    ) -> tuple[list[int], set[str], tuple[int, int, int, int]]:
        """Follow actual DAG neighbors near an event and fix a common crop."""
        event = self.events.loc[event_id]
        members = set(event.parents + event.children)
        endpoints = self.nodes.loc[list(members)]
        low = max(0, int(endpoints.frame.min()) - radius)
        high = min(int(self.inventory.index.max()), int(endpoints.frame.max()) + radius)
        edges = [
            edge
            for edge in self.lineage["edges"]
            if low <= self.nodes.loc[edge["source"], "frame"]
            and self.nodes.loc[edge["target"], "frame"] <= high
        ]
        while True:
            expanded = members | {
                node
                for edge in edges
                if edge["source"] in members or edge["target"] in members
                for node in (edge["source"], edge["target"])
            }
            if expanded == members:
                break
            members = expanded
        bounds = []
        for index in sorted(set(self.nodes.loc[list(members)].frame)):
            bounds.extend(
                d.polygon.bounds
                for d in self.frame(int(index)).detections
                if d.node_id in members
            )
        coordinates = np.asarray(bounds)
        xmin, ymin = coordinates[:, :2].min(axis=0)
        xmax, ymax = coordinates[:, 2:].max(axis=0)
        padding = max(24, 0.18 * max(xmax - xmin, ymax - ymin))
        return (
            list(range(low, high + 1)),
            members,
            (
                max(0, int(xmin - padding)),
                int(xmax + padding) + 1,
                max(0, int(ymin - padding)),
                int(ymax + padding) + 1,
            ),
        )

    def image(
        self, index: int, bounds: tuple[int, int, int, int], continuum: bool
    ) -> np.ndarray | None:
        """Read a native-resolution crop; no resampling is used for paper panels."""
        row = self.inventory.loc[index]
        if row.status != "ok":
            return None
        stamp = pd.Timestamp(row.timestamp).strftime("%Y%m%d_%H%M")
        path = (
            self.tracking / "review/continuum" / f"{stamp}_registered.npz"
            if continuum
            else self.tracking / "los" / f"{stamp}.npz"
        )
        if not path.exists():
            return None
        xmin, xmax, ymin, ymax = bounds
        with np.load(path, allow_pickle=False) as bundle:
            return bundle["continuum" if continuum else "magnetogram"][
                ymin:ymax, xmin:xmax
            ].copy()

    def draw_image(
        self,
        axis: plt.Axes,
        index: int,
        members: set[str],
        bounds: tuple[int, int, int, int],
        *,
        continuum: bool = False,
        intensity_limits: tuple[float, float] | None = None,
    ) -> AxesImage | None:
        """Overlay polygon tracks; reference labels remain explicitly separate."""
        image = self.image(index, bounds, continuum)
        row = self.inventory.loc[index]
        observed = (
            self.frame(index).observed_utc if row.status == "ok" else row.timestamp
        )
        axis.set_title(
            pd.Timestamp(observed).strftime("%d %b %H:%M:%S UTC"), fontsize=9
        )
        xmin, xmax, ymin, ymax = bounds
        axis.set(xlim=(xmin - 0.5, xmax - 0.5), ylim=(ymin - 0.5, ymax - 0.5))
        axis.set_aspect("equal")
        if image is None:
            message = (
                row.status.replace("_", " ")
                if row.status != "ok"
                else "Continuum unavailable\nReview pending"
            )
            axis.text(
                0.5,
                0.5,
                message,
                transform=axis.transAxes,
                ha="center",
                va="center",
                fontsize=10,
            )
            axis.set_facecolor("#f1f3f5")
            return None
        limits = intensity_limits if continuum else (-300, 300)
        artist = axis.imshow(
            image,
            origin="lower",
            cmap="gray" if continuum else "RdBu_r",
            vmin=limits[0],
            vmax=limits[1],
            interpolation="none",
            extent=(
                xmin - 0.5,
                xmin + image.shape[1] - 0.5,
                ymin - 0.5,
                ymin + image.shape[0] - 0.5,
            ),
        )
        for detection in self.frame(index).detections:
            bx0, by0, bx1, by1 = detection.polygon.bounds
            if bx1 < xmin or bx0 > xmax or by1 < ymin or by0 > ymax:
                continue
            focus = detection.node_id in members
            node = self.nodes.loc[detection.node_id]
            color = (
                plt.colormaps["tab10"]((int(node.track_id) - 1) % 10)
                if focus
                else "#999999"
            )
            parts = (
                detection.polygon.geoms
                if hasattr(detection.polygon, "geoms")
                else [detection.polygon]
            )
            rings = [
                np.asarray(ring.coords)
                for part in parts
                if part.geom_type == "Polygon"
                for ring in (part.exterior, *part.interiors)
            ]
            axis.add_collection(
                LineCollection(rings, colors=[color], linewidths=1.1 if focus else 0.45)
            )
            if focus:
                identity = ",".join(map(str, node.ar_ids))
                label = f"T{node.track_id} / A{identity}"
                axis.annotate(
                    label,
                    (detection.polygon.centroid.x, detection.polygon.centroid.y),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color="white",
                    bbox={
                        "facecolor": "#17212b",
                        "alpha": 0.8,
                        "edgecolor": "none",
                        "pad": 1.5,
                    },
                )
        axis.tick_params(labelsize=7)
        return artist

    def draw_dag(
        self, axis: plt.Axes, event_id: int, indices: list[int], members: set[str]
    ) -> None:
        """Draw directed detection-level lineage, including a distinct loss sink."""
        selected = self.nodes.loc[sorted(members)]
        selected = selected[selected.frame.isin(indices)]
        members = set(selected.index)
        tracks = sorted(selected.track_id.unique())
        positions = {
            node: (int(row.frame), tracks.index(row.track_id))
            for node, row in selected.iterrows()
        }
        used = set()
        for edge in self.lineage["edges"]:
            if edge["source"] not in members or edge["target"] not in members:
                continue
            kind = edge["kind"]
            color = EVENT_COLORS.get(kind, "#777777")
            axis.annotate(
                "",
                xy=positions[edge["target"]],
                xytext=positions[edge["source"]],
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "lw": 1.6,
                    "linestyle": "--" if kind == "gap" else "-",
                    "shrinkA": 25,
                    "shrinkB": 25,
                },
            )
            if kind not in used:
                axis.plot([], [], color=color, label=kind, lw=1.6)
                used.add(kind)
        for node, row in selected.iterrows():
            identity = ",".join(map(str, row.ar_ids))
            axis.text(
                *positions[node],
                f"T{row.track_id} / A{identity}\n{node}",
                fontsize=7,
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=.3", "fc": "white", "ec": "#34495e"},
                zorder=3,
            )
        event = self.events.loc[event_id]
        if event.kind == "disappearance":
            source = event.parents[0]
            x, y = positions[source]
            axis.annotate(
                "Detection loss\n(no physical decay claim)",
                xy=(x, y),
                xytext=(x + 1.2, y + 0.55),
                ha="center",
                va="center",
                fontsize=8,
                bbox={"boxstyle": "round", "fc": "#eeeeee", "ec": "#333333"},
                arrowprops={
                    "arrowstyle": "<-",
                    "color": "#333333",
                    "shrinkA": 6,
                    "shrinkB": 25,
                },
            )
        axis.set(
            xlim=(min(indices) - 0.5, max(indices) + 0.8),
            ylim=(-0.65, max(1, len(tracks)) - 0.35),
            yticks=[],
            xticks=indices,
            xticklabels=[
                pd.Timestamp(self.inventory.loc[i, "timestamp"]).strftime(
                    "%d %b\n%H:%M"
                )
                for i in indices
            ],
            xlabel="Scheduled time (UTC); arrows follow observed lineage",
        )
        axis.set_title(
            "Directed acyclic lineage · T: component segment · A: independent AR hypothesis",
            fontsize=10,
            loc="left",
        )
        axis.tick_params(labelsize=8)
        if used:
            axis.legend(loc="upper right", fontsize=7, ncols=len(used))
        axis.spines[["top", "left", "right"]].set_visible(False)

    def event_figure(self, event_id: int) -> Figure:
        """Compare magnetogram and continuum evolution above the lineage DAG."""
        event = self.events.loc[event_id]
        endpoints = self.nodes.loc[event.parents + event.children]
        indices = example_frames(
            int(endpoints.frame.min()),
            int(endpoints.frame.max()),
            int(self.inventory.index.max()),
        )
        _, members, bounds = self.context(event_id)
        figure = plt.figure(figsize=(14, 10), layout="constrained")
        grid = figure.add_gridspec(3, len(indices), height_ratios=(1, 1, 0.8))
        continuum_tiles = [self.image(i, bounds, True) for i in indices]
        finite = [
            tile[np.isfinite(tile)] for tile in continuum_tiles if tile is not None
        ]
        finite = [tile for tile in finite if tile.size]
        limits = (
            tuple(np.percentile(np.concatenate(finite), [1, 99.5]))
            if finite
            else (0, 1)
        )
        for row, continuum in enumerate((False, True)):
            axes, artist = [], None
            for column, index in enumerate(indices):
                axis = figure.add_subplot(grid[row, column])
                axes.append(axis)
                result = self.draw_image(
                    axis,
                    index,
                    members,
                    bounds,
                    continuum=continuum,
                    intensity_limits=limits,
                )
                if result is not None:
                    artist = result
                if column == 0:
                    axis.set_ylabel(
                        "HMI continuum\nProcessed y (pixels)"
                        if continuum
                        else "HMI LOS magnetogram\nProcessed y (pixels)",
                        fontsize=9,
                    )
                axis.set_xlabel("Processed x (pixels)", fontsize=8)
            if artist is not None:
                figure.colorbar(
                    artist,
                    ax=axes,
                    shrink=0.75,
                    pad=0.01,
                    label="Intensity (DN s⁻¹)"
                    if continuum
                    else "LOS magnetic field (G)",
                )
        self.draw_dag(figure.add_subplot(grid[2, :]), event_id, indices, members)
        reference = []
        for node_id, node in endpoints.iterrows():
            harp = str(int(node.harpnum)) if pd.notna(node.harpnum) else "?"
            noaa = ",".join(map(str, node.noaa_ids)) or "?"
            reference.append(f"{node_id}: HARP {harp}, NOAA {noaa}")
        title = f"{event.kind.capitalize()} · event {event_id} · {event.interpretation.replace('_', ' ')}"
        if event.kind in {"split", "merge"}:
            title += " · manual review pending"
        figure.suptitle(
            title + "\nReference identities only: " + " | ".join(reference), fontsize=11
        )
        return figure

    def event_gif(self, event_id: int, path: Path) -> None:
        """Animate every scheduled context slot with a fixed crop and scale."""
        indices, members, bounds = self.context(event_id)
        event = self.events.loc[event_id]
        images = []
        for index in indices:
            figure, axis = plt.subplots(figsize=(7, 6), dpi=130, layout="constrained")
            artist = self.draw_image(axis, index, members, bounds)
            if artist is not None:
                figure.colorbar(artist, ax=axis, shrink=0.8, label="LOS field (G)")
            figure.suptitle(
                f"Event {event_id}: {event.kind} · {event.interpretation.replace('_', ' ')}",
                fontsize=10,
            )
            axis.set(xlabel="Processed x (pixels)", ylabel="Processed y (pixels)")
            figure.canvas.draw()
            images.append(
                Image.fromarray(
                    np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy()
                ).convert("P", palette=Image.Palette.ADAPTIVE)
            )
            plt.close(figure)
        images[0].save(
            path,
            save_all=True,
            append_images=images[1:],
            duration=650,
            loop=0,
            disposal=2,
        )
        for image in images:
            image.close()


def export_dag(tracking: Path) -> Path:
    """Save the complete detection DAG in portable Graphviz DOT syntax."""
    lineage = json.loads((tracking / "lineage.json").read_text())
    lookup = {node["node_id"]: node for node in lineage["nodes"]}
    lines = ["digraph lineage {", "  rankdir=LR;"]
    for node_id, node in lookup.items():
        label = (
            f"{node_id} / T{node['track_id']} / A{','.join(map(str, node['ar_ids']))}"
        )
        lines.append(f"  {json.dumps(node_id)} [label={json.dumps(label)}];")
    for edge in lineage["edges"]:
        if lookup[edge["source"]]["frame"] >= lookup[edge["target"]]["frame"]:
            raise ValueError("Lineage edge does not advance in time.")
        label = f"{edge['kind']}: {edge['interpretation']}"
        lines.append(
            f"  {json.dumps(edge['source'])} -> {json.dumps(edge['target'])} [label={json.dumps(label)}];"
        )
    lines.append("}")
    path = tracking / "review/lineage.dot"
    path.write_text("\n".join(lines) + "\n")
    return path


def render_publication(tracking: Path, *, dpi: int = 300, animate: bool = True) -> dict:
    """Export every selected example, its DAG, and a reproducible manifest."""
    renderer = ReviewFigures(tracking)
    output = tracking / "review/figures"
    output.mkdir(exist_ok=True)
    before = fingerprints(tracking)
    paths = [export_dag(tracking)]
    animation_frames = []
    for example in renderer.examples.itertuples():
        name = f"{example.kind}_{example.event_id:04d}"
        figure = renderer.event_figure(example.event_id)
        for suffix in ("png", "pdf", "svg"):
            path = output / f"{name}.{suffix}"
            figure.savefig(
                path,
                dpi=dpi,
                facecolor="white",
                metadata={"Creator": "ar-tracking"} if suffix == "pdf" else None,
            )
            paths.append(path)
        plt.close(figure)
        indices, members, _ = renderer.context(example.event_id)
        figure, axis = plt.subplots(figsize=(12, 4), layout="constrained")
        renderer.draw_dag(axis, example.event_id, indices, members)
        for suffix in ("png", "pdf", "svg"):
            path = output / f"{name}_dag.{suffix}"
            figure.savefig(path, dpi=dpi, facecolor="white")
            paths.append(path)
        plt.close(figure)
        if animate:
            path = output / f"{name}.gif"
            renderer.event_gif(example.event_id, path)
            paths.append(path)
            animation_frames.append(
                {
                    "event_id": example.event_id,
                    "path": str(path.relative_to(tracking)),
                    "frames": [
                        {
                            "frame": index,
                            "timestamp": renderer.inventory.loc[index, "timestamp"],
                            "status": renderer.inventory.loc[index, "status"],
                        }
                        for index in indices
                    ],
                }
            )
        print(
            f"Saved {name}: paper panels, directed DAG" + (", GIF" if animate else ""),
            flush=True,
        )
    if before != fingerprints(tracking):
        raise RuntimeError("Figure rendering changed tracking results.")
    manifest = {
        "dpi": dpi,
        "tracking_sha256": before,
        "examples": len(renderer.examples),
        "selection": "morphology and area only; catalogs never select or revise events",
        "gif_duration_ms": 650,
        "magnetogram_limits_gauss": [-300, 300],
        "animation_frames": animation_frames,
        "files": [
            {
                "path": str(path.relative_to(tracking)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in paths
        ],
    }
    (tracking / "review/figure_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    return manifest


@click.command()
@click.option("--tracking", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--dpi", type=click.IntRange(150), default=300, show_default=True)
@click.option("--animate/--no-animate", default=True)
def main(tracking: Path, dpi: int, animate: bool) -> None:
    """Export paper panels, lineage graphs, and tracking GIFs."""
    render_publication(tracking, dpi=dpi, animate=animate)


if __name__ == "__main__":
    main()
