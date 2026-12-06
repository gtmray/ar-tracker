"""Small, read-only method demonstrations for the visualization notebook."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from functools import cached_property, lru_cache
from importlib.metadata import version
from pathlib import Path
from textwrap import fill
from typing import Any

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from astropy.coordinates import SkyCoord
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from rasterio.features import rasterize, shapes
from rasterio.transform import Affine
from scipy.ndimage import gaussian_filter
from scipy.signal import correlate
from shapely.affinity import translate
from shapely.geometry import box, shape

from ar_tracker.geometry.disk_grid import DiskGrid
from ar_tracker.geometry.solar_rotation import howard_rate
from ar_tracker.recurrence.recurrence import (
    MagneticObservation,
    Passage,
    RecurrenceSettings,
    advect_magnetic_map,
    build_passages,
    magnetic_evidence,
    predict_position,
    resolve_recurrences,
    wrap_degrees,
)
from ar_tracker.recurrence.recurrence_updates import RecurrenceUpdater
from ar_tracker.tracking.temporal import (
    ARDetection,
    ARFrame,
    TemporalSettings,
    build_hypotheses,
    rotate_polygon,
    similarity,
    solve_events,
)
from ar_tracker.tracking.temporal_tracking import load_frame
from ar_tracker.visualization.tracking_movie import (
    TrackingMovieSettings,
    render_tracking_movie,
)

BLUE = "#1764ab"
RED = "#cb3c43"
GREEN = "#16836d"
GOLD = "#c48311"
GRAY = "#89939d"


@dataclass(frozen=True)
class WalkthroughConfig:
    """Bounded rendering settings; paths refer to existing caches only."""

    tracking: Path
    recurrence: Path
    output: Path
    dpi: int = 200
    animation_frames: int = 36
    fps: int = 9

    def __post_init__(self) -> None:
        if self.dpi <= 0 or self.fps <= 0 or self.animation_frames < 2:
            raise ValueError(
                "DPI/FPS must be positive and animation_frames at least two."
            )
        if self.output.resolve() in {
            self.tracking.resolve(),
            self.recurrence.resolve(),
        }:
            raise ValueError("Choose a separate output directory for visualizations.")


def read_table(path: Path) -> pd.DataFrame:
    """Decode the JSON list columns used in tracking tables."""
    table = pd.read_csv(path)
    for column in ("parents", "children", "parent_ids", "ar_ids"):
        if column in table:
            table[column] = table[column].map(json.loads)
    return table


@lru_cache(maxsize=8)
def _cached_frame(path: Path, index: int) -> ARFrame:
    return load_frame(path, index)


@lru_cache(maxsize=2)
def _cached_field(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        return archive["magnetogram"]


def draw_polygon(
    axis: Axes, polygon: shapely.Geometry, color: str = BLUE, **kwargs: Any
) -> None:
    """Draw all native boundaries, including holes and disconnected parts."""
    for part in shapely.get_parts(polygon):
        if part.geom_type == "Polygon":
            for ring in (part.exterior, *part.interiors):
                x, y = ring.xy
                axis.plot(x, y, color=color, **kwargs)
                kwargs.pop("label", None)


def tidy(axis: Axes, title: str, *, pixels: bool = True) -> None:
    axis.set_title(title, loc="left", fontweight="bold", pad=12)
    axis.spines[["top", "right"]].set_visible(False)
    if pixels:
        axis.set_aspect("equal")
        axis.set_xlabel("Image x [pixel]")
        axis.set_ylabel("Image y [pixel]")


class MethodWalkthrough:
    """Render independent figures without changing tracking or recurrence data.

    Notes
    -----
    Native observations, controlled algorithm demonstrations, and schematic
    illustrations have explicit provenance labels. Only tiny controlled MILPs
    and a two-passage recurrence replay are solved here.
    """

    def __init__(self, config: WalkthroughConfig) -> None:
        self.config = config
        config.output.mkdir(parents=True, exist_ok=True)
        self.figures: list[dict[str, Any]] = []
        self.animations: list[dict[str, Any]] = []
        self.skipped: list[dict[str, str]] = []
        self._report = PdfPages(config.output / "paper_figures.pdf")
        self._closed = False
        self.nodes = self.events = pd.DataFrame()
        if all(
            (config.tracking / name).is_file() for name in ("nodes.csv", "events.csv")
        ):
            self.nodes = read_table(config.tracking / "nodes.csv")
            self.events = read_table(config.tracking / "events.csv")
        summary = config.tracking / "tracking_summary.json"
        settings = (
            json.loads(summary.read_text()).get("settings", {})
            if summary.is_file()
            else {}
        )
        names = {field.name for field in fields(TemporalSettings)}
        self.tracking_settings = TemporalSettings(
            **{k: v for k, v in settings.items() if k in names}
        )

    def skip(self, section: str, reason: str) -> None:
        self.skipped.append({"section": section, "reason": reason})
        print(f"Skipped {section}: {reason}")

    def save(self, figure: Figure, name: str, caption: str, provenance: str) -> Figure:
        """Export a paper PDF, a slide PNG, and a page in the figure collection."""
        if self._closed:
            raise RuntimeError(
                "Create a new walkthrough before exporting more figures."
            )
        figure.get_layout_engine().set(rect=(0, 0.06, 1, 0.94))
        figure.text(
            0.01,
            0.01,
            fill(provenance, width=int(figure.get_figwidth() * 16)),
            fontsize=8,
            color="#56616c",
            va="bottom",
        )
        figure.savefig(
            self.config.output / f"{name}.png", dpi=self.config.dpi, bbox_inches="tight"
        )
        figure.savefig(self.config.output / f"{name}.pdf", bbox_inches="tight")
        self._report.savefig(figure, bbox_inches="tight")
        self.figures.append(
            {
                "name": name,
                "caption": caption,
                "provenance": provenance,
                "png": f"{name}.png",
                "pdf": f"{name}.pdf",
            }
        )
        return figure

    def finish(self) -> pd.DataFrame:
        """Close the paper collection and save captions, configuration, and skips."""
        if not self._closed:
            self._report.close()
            self._closed = True
        inputs = [
            self.config.tracking / name
            for name in (
                "nodes.csv",
                "events.csv",
                "candidates.csv",
                "tracking_summary.json",
                "inventory.csv",
            )
        ]
        inputs += [
            self.config.recurrence / name
            for name in ("candidates.csv", "recurrence_config.json")
        ]
        inputs += sorted(
            (self.config.recurrence / "evidence").rglob("observations.json")
        )
        hashes = {
            str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in inputs
            if path.is_file()
        }
        manifest = {
            "config": {
                k: str(v) if isinstance(v, Path) else v
                for k, v in asdict(self.config).items()
            },
            "figures": self.figures,
            "animations": self.animations,
            "skipped": self.skipped,
            "input_sha256": hashes,
            "helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "movie_renderer_sha256": hashlib.sha256(
                Path(__file__).with_name("tracking_movie.py").read_bytes()
            ).hexdigest(),
            "versions": {
                name: version(name)
                for name in ("numpy", "scipy", "sunpy", "matplotlib", "shapely")
            },
            "scope": "Method visualizations; selected examples are not validation statistics.",
        }
        (self.config.output / "manifest.json").write_text(
            json.dumps(manifest, indent=2)
        )
        table = pd.DataFrame(self.figures)
        table.to_csv(self.config.output / "captions.csv", index=False)
        pd.DataFrame(self.skipped, columns=["section", "reason"]).to_csv(
            self.config.output / "skipped.csv", index=False
        )
        return table

    def frame(self, index: int) -> ARFrame:
        row = self.nodes.loc[self.nodes.frame.eq(index)].iloc[0]
        stamp = pd.Timestamp(row.timestamp).strftime("%Y%m%d_%H%M")
        directory = self.config.tracking / "frames"
        path = directory / f"{stamp}.npz"
        if not path.is_file():
            path = directory / f"{stamp}.json.gz"
        return _cached_frame(path, index)

    def field(self, index: int) -> np.ndarray:
        stamp = pd.Timestamp(self.frame(index).timestamp).strftime("%Y%m%d_%H%M")
        return _cached_field(self.config.tracking / "los" / f"{stamp}.npz")

    def detection(self, node_id: str) -> tuple[ARFrame, ARDetection]:
        row = self.nodes.loc[self.nodes.node_id.eq(node_id)].iloc[0]
        frame = self.frame(int(row.frame))
        return frame, next(d for d in frame.detections if d.node_id == node_id)

    def example(self) -> tuple[ARFrame, ARDetection]:
        """Choose a large, non-limb detection with a cached full-disk image."""
        if self.nodes.empty:
            raise FileNotFoundError("No cached tracking nodes in the selected run.")
        for index in self.nodes.frame.drop_duplicates().head(12):
            try:
                frame = self.frame(int(index))
                self.field(int(index))
            except FileNotFoundError:
                continue
            geometry = frame.geometry
            candidates = [
                d
                for d in frame.detections
                if np.hypot(
                    d.polygon.centroid.x - geometry.cx,
                    d.polygon.centroid.y - geometry.cy,
                )
                < 0.75 * geometry.radius_px
            ]
            if candidates:
                return frame, max(candidates, key=lambda d: d.polygon.area)
        raise FileNotFoundError(
            "No central detection with an image in the first 12 cached frames."
        )

    def detection_figure(self) -> Figure:
        """Show exactly the full-disk input and detected-region output."""
        frame, _ = self.example()
        field = self.field(frame.index)
        figure, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
        image = None
        for axis, title in zip(
            axes,
            ("Input · full-disk LOS magnetogram", "Output · detected active regions"),
            strict=True,
        ):
            image = axis.imshow(
                field[::4, ::4],
                origin="lower",
                cmap="gray",
                vmin=-250,
                vmax=250,
                extent=(-0.5, field.shape[1] - 0.5, -0.5, field.shape[0] - 0.5),
                rasterized=True,
            )
            tidy(axis, title)
        for detection in frame.detections:
            draw_polygon(axes[1], detection.polygon, color=RED, linewidth=1.3)
        figure.colorbar(image, ax=axes, label=r"$B_{\mathrm{LOS}}$ [G]", shrink=0.65)
        figure.suptitle(
            frame.observed_utc + f" · {len(frame.detections)} detections", fontsize=13
        )
        return self.save(
            figure,
            "01_detection",
            "Full-disk HMI LOS magnetogram and cached FDARP detection boundaries. Display downsampling does not change native detection geometry.",
            f"OBSERVED · {self.config.tracking.name} · frame {frame.index}; display sampled every 4 pixels",
        )

    def vectorization_figure(self) -> Figure:
        frame, detection = self.example()
        polygon = detection.polygon
        x0, y0, x1, y1 = np.rint(polygon.bounds).astype(int)
        x0, y0, x1, y1 = x0 - 15, y0 - 15, x1 + 16, y1 + 16
        transform = Affine.translation(x0 - 0.5, y0 - 0.5)
        mask = rasterize(
            [(polygon, 1)], out_shape=(y1 - y0, x1 - x0), transform=transform
        )
        parts = [
            shape(geometry)
            for geometry, label in shapes(
                mask, mask=mask.astype(bool), transform=transform
            )
            if label == 1
        ]
        vector = shapely.union_all(parts)
        assert vector.symmetric_difference(polygon).area == 0
        assert vector.area == int(mask.sum())
        figure, axes = plt.subplots(1, 3, figsize=(14, 5.2), layout="constrained")
        extent = (x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5)
        axes[0].imshow(
            self.field(frame.index)[y0:y1, x0:x1],
            origin="lower",
            cmap="gray",
            vmin=-300,
            vmax=300,
            extent=extent,
        )
        axes[1].imshow(
            mask,
            origin="lower",
            cmap="Blues",
            vmin=0,
            vmax=1,
            extent=extent,
            interpolation="nearest",
        )
        draw_polygon(axes[2], vector, linewidth=1.2)
        vertices = shapely.get_coordinates(vector)
        axes[2].scatter(vertices[:, 0], vertices[:, 1], s=3, color=RED)
        for axis, title in zip(
            axes,
            (
                "Magnetic image · AR crop",
                "Raster · component pixels",
                "Vector · native pixel edges",
            ),
            strict=True,
        ):
            tidy(axis, title)
            axis.set_xlim(x0, x1)
            axis.set_ylim(y0, y1)
        figure.suptitle(
            f"{int(mask.sum()):,} pixels → {vector.area:,.0f} pixel² · exact footprint retained",
            fontsize=13,
        )
        return self.save(
            figure,
            "02_vectorization",
            "Rasterization and Rasterio/Shapely vectorization preserve the detected component area, holes, and native pixel boundaries. Red points mark polygon vertices.",
            f"OBSERVED FOOTPRINT · {detection.node_id} · round-trip symmetric-difference area = 0",
        )

    def coordinate_figure(self) -> Figure:
        """Compare a rotated footprint with a later observed detection.

        Notes
        -----
        Selection uses the same cached track segment, retrospectively, and
        prefers an exposure 24 hours later. The inverse-coordinate residual
        is saved separately from agreement with the observed target footprint.
        """
        frame, detection = self.example()
        geometry = frame.geometry
        polygon = detection.polygon
        source = self.nodes.loc[self.nodes.node_id.eq(detection.node_id)].iloc[0]
        later = self.nodes[
            self.nodes.track_id.eq(source.track_id) & self.nodes.frame.gt(frame.index)
        ].copy()
        later["target_offset"] = (
            pd.to_datetime(later.timestamp, utc=True)
            - pd.Timestamp(frame.timestamp)
            - pd.Timedelta(days=1)
        ).abs()
        target_frame = observed = moved = None
        for row in later.sort_values("target_offset").head(8).itertuples():
            try:
                candidate_frame, candidate = self.detection(row.node_id)
                self.field(candidate_frame.index)
            except FileNotFoundError:
                continue
            elapsed = (
                pd.Timestamp(candidate_frame.observed_utc)
                - pd.Timestamp(frame.observed_utc)
            ).total_seconds() / 86400
            predicted = rotate_polygon(
                polygon, geometry, candidate_frame.geometry, elapsed
            )
            if not predicted.is_empty:
                target_frame, observed, moved = candidate_frame, candidate, predicted
                break
        if target_frame is None:
            raise FileNotFoundError(
                "No later image/detection on the source track supports a motion comparison."
            )

        points = shapely.get_coordinates(polygon)
        world = geometry.pixel_to_world(points[:, 0], points[:, 1])
        longitude = world.lon.to_value(u.deg)
        latitude = world.lat.to_value(u.deg)
        advanced = longitude + howard_rate(latitude, frame_time="synodic") * elapsed
        x_back, y_back = geometry.world_to_pixel(world)
        error = float(np.max(np.hypot(x_back - points[:, 0], y_back - points[:, 1])))
        assert error < 1e-5
        measured = similarity(moved, observed.polygon, self.tracking_settings.search_px)
        baseline = similarity(
            polygon, observed.polygon, self.tracking_settings.search_px
        )
        pd.DataFrame(
            [
                {
                    "source_node": detection.node_id,
                    "target_node": observed.node_id,
                    "source_observed_utc": frame.observed_utc,
                    "target_observed_utc": target_frame.observed_utc,
                    "elapsed_hours": elapsed * 24,
                    "coordinate_inverse_residual_px": error,
                    "predicted_iou": measured["iou"],
                    "predicted_centroid_difference_px": measured[
                        "centroid_distance_px"
                    ],
                    "unrotated_iou": baseline["iou"],
                    "unrotated_centroid_difference_px": baseline[
                        "centroid_distance_px"
                    ],
                }
            ]
        ).to_csv(self.config.output / "03_motion_comparison.csv", index=False)
        figure, axes = plt.subplots(1, 3, figsize=(16, 5.8), layout="constrained")
        source_image = self.field(frame.index)
        axes[0].imshow(
            source_image[::4, ::4],
            origin="lower",
            cmap="gray",
            vmin=-250,
            vmax=250,
            extent=(
                -0.5,
                source_image.shape[1] - 0.5,
                -0.5,
                source_image.shape[0] - 0.5,
            ),
        )
        draw_polygon(axes[0], polygon, RED, linewidth=1.3)
        tidy(axes[0], "1 · Observed input at t₀")
        axes[0].set_xlabel(frame.observed_utc[:19] + " UTC")
        source_surface = shapely.set_coordinates(
            polygon, np.column_stack((longitude, latitude))
        )
        predicted_surface = shapely.set_coordinates(
            polygon, np.column_stack((advanced, latitude))
        )
        draw_polygon(axes[1], source_surface, RED, linewidth=1, label="Input at t₀")
        draw_polygon(
            axes[1],
            predicted_surface,
            BLUE,
            linewidth=1,
            label="Howard propagation to t₁",
        )
        axes[1].set_xlabel("Observer-relative longitude [deg]")
        axes[1].set_ylabel("Heliographic latitude [deg]")
        tidy(axes[1], "2 · Transform, then advance longitude", pixels=False)
        axes[1].set_aspect("equal", adjustable="datalim")
        axes[1].legend(fontsize=9)
        target_image = self.field(target_frame.index)
        bounds = shapely.union_all([moved, observed.polygon]).bounds
        x0, y0 = np.maximum(np.floor(np.array(bounds[:2]) - 35).astype(int), 0)
        x1, y1 = np.minimum(
            np.ceil(np.array(bounds[2:]) + 35).astype(int), target_image.shape[::-1]
        )
        axes[2].imshow(
            target_image[y0:y1, x0:x1],
            origin="lower",
            cmap="gray",
            vmin=-250,
            vmax=250,
            extent=(x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5),
        )
        draw_polygon(axes[2], moved, BLUE, linewidth=1.4, label="Predicted at t₁")
        draw_polygon(
            axes[2], observed.polygon, GREEN, linewidth=1.4, label="Detected at t₁"
        )
        tidy(axes[2], "3 · Reproject onto the actual later image")
        axes[2].set_xlabel(target_frame.observed_utc[:19] + " UTC")
        axes[2].legend(fontsize=9)
        figure.suptitle(
            f"Agreement with later detection · Δt = {elapsed * 24:.2f} h · IoU = {measured['iou']:.3f} · centroid difference = {measured['centroid_distance_px']:.1f} px",
            fontsize=13,
        )
        return self.save(
            figure,
            "03_coordinate_transform",
            "The input boundary is mapped to heliographic coordinates, advanced with Howard synodic rotation, and reprojected using the actual target disk geometry and exposure interval. Blue prediction and green later detection share the target image. IoU and centroid difference quantify their agreement for a retrospectively selected track pair; the separate inverse-coordinate residual is only a numerical consistency check.",
            f"OBSERVED PAIR + ROTATION MODEL · {detection.node_id} → {observed.node_id} · same cached track segment; orthographic geometry, not a full observer-ephemeris model",
        )

    def rotation_figure(self) -> Figure:
        """Create a differential-rotation GIF and a static time sequence."""
        latitudes = np.array([-60, -30, 0, 30, 60])
        rates = howard_rate(latitudes, frame_time="synodic")
        grid = DiskGrid(0, 0, 1, 696, 0, np.eye(2))

        def panel(axis: Axes, days: float) -> None:
            axis.clear()
            axis.add_patch(Circle((0, 0), 1, facecolor="#f2f5f8", edgecolor=GRAY))
            for latitude, rate in zip(latitudes, rates, strict=True):
                longs = np.linspace(-65, -65 + rate * days, 70)
                world = SkyCoord(
                    longs * u.deg,
                    np.full(70, latitude) * u.deg,
                    frame=grid.coordinate_frame,
                )
                x, y = grid.world_to_pixel(world)
                color = plt.get_cmap("viridis")((latitude + 60) / 120)
                axis.plot(x, y, color=color, linewidth=2)
                axis.scatter(x[-1], y[-1], s=55, color=color, zorder=3)
                axis.text(
                    -1.08,
                    np.sin(np.deg2rad(latitude)),
                    f"{latitude:+d}°",
                    ha="right",
                    va="center",
                    fontsize=9,
                )
            axis.set(xlim=(-1.4, 1.15), ylim=(-1.1, 1.1), aspect="equal")
            axis.set_title(f"Day {days:.1f}", fontweight="bold")
            axis.axis("off")

        figure, axes = plt.subplots(1, 4, figsize=(15, 4.5), layout="constrained")
        for axis, days in zip(axes[:3], (0, 4, 8), strict=True):
            panel(axis, days)
        latitude_curve = np.linspace(-75, 75, 151)
        axes[3].plot(
            howard_rate(latitude_curve, frame_time="synodic"),
            latitude_curve,
            color=BLUE,
        )
        axes[3].set(
            xlabel="Synodic rotation [deg/day]",
            ylabel="Latitude [deg]",
            title="Equator advances faster",
        )
        axes[3].grid(alpha=0.2)
        figure.suptitle(
            "Howard differential rotation · same initial longitude, different latitudes",
            fontsize=14,
        )
        movie, axis = plt.subplots(figsize=(6.5, 5.5), layout="constrained")
        movie.suptitle(
            "Howard rotation · equator overtakes higher latitudes", fontsize=12
        )
        movie.text(
            0.02,
            0.01,
            "MODEL DEMONSTRATION · fixed observer · elapsed solar days",
            fontsize=9,
        )
        animation = FuncAnimation(
            movie,
            lambda day: panel(axis, float(day)),
            frames=np.linspace(0, 8, self.config.animation_frames),
            blit=False,
        )
        animation.save(
            self.config.output / "03_howard_rotation.gif",
            writer=PillowWriter(fps=self.config.fps),
            dpi=100,
        )
        plt.close(movie)
        self.animations.append(
            {
                "gif": "03_howard_rotation.gif",
                "frames": self.config.animation_frames,
                "fps": self.config.fps,
                "provenance": "MODEL DEMONSTRATION · fixed observer, elapsed solar days",
            }
        )
        return self.save(
            figure,
            "03_howard_rotation",
            "Solar tracers start at the same observer-relative longitude and advance with SunPy's Howard synodic rate. Latitude-dependent rotation shears their alignment. Snapshots correspond to the accompanying GIF.",
            "MODEL DEMONSTRATION · SunPy Howard: (2.894 − 0.428 sin²φ − 0.370 sin⁴φ) µrad/s; synodic correction −0.9856 deg/day",
        )

    def full_disk_tracking_figure(
        self, settings: TrackingMovieSettings | None = None
    ) -> Figure:
        """Export an observed disk-tracking movie and matching paper snapshots."""
        result = render_tracking_movie(
            self.config.tracking,
            self.config.output,
            self.nodes,
            settings or TrackingMovieSettings(),
        )
        self.animations.append(result.metadata)
        return self.save(
            result.figure,
            "03_full_disk_tracking",
            "Four accepted exposures from an observed full-disk AR tracking time-lapse. "
            "Stable labels identify persistent AR hypotheses. Solid curves are detected "
            "footprints; dotted trails join recent observed centroids and break when "
            "detections are absent. Sampled missing/rejected slots become gap cards in "
            "the GIF. Display images are block-averaged; native polygon coordinates "
            "are retained. Fixed-FPS playback compresses physical time; timestamps "
            "and a time cursor show the actual interval.",
            f"OBSERVED FULL-DISK SEQUENCE · {result.metadata['accepted_frames']} exposures "
            f"+ {result.metadata['gap_frames']} sampled gaps · colors repeat every 20 IDs",
        )

    def similarity_figure(self) -> Figure:
        candidates = pd.read_csv(self.config.tracking / "candidates.csv")
        candidates = candidates[
            candidates.iou.between(0.3, 0.85)
            & candidates.missing_frames.eq(0)
            & candidates.shape_score.ge(0.45)
        ]
        if candidates.empty:
            raise FileNotFoundError(
                "No adjacent candidate with moderate overlap and shape IoU ≥ 0.45."
            )
        row = candidates.sort_values("centroid_distance_px", ascending=False).iloc[0]
        old, parent = self.detection(row.parent)
        new, child = self.detection(row.child)
        days = (
            pd.Timestamp(new.observed_utc) - pd.Timestamp(old.observed_utc)
        ).total_seconds() / 86400
        predicted = rotate_polygon(parent.polygon, old.geometry, new.geometry, days)
        inventory = pd.read_csv(self.config.tracking / "inventory.csv")
        times = pd.to_datetime(inventory.timestamp, utc=True)
        nominal_hours = (
            float(times.diff().dt.total_seconds().dropna().median() / 3600)
            if len(times) > 1
            else 1.0
        )
        search = self.tracking_settings.search_px * days * 24 / nominal_hours
        scores = similarity(predicted, child.polygon, search)
        shifted = translate(
            predicted,
            child.polygon.centroid.x - predicted.centroid.x,
            child.polygon.centroid.y - predicted.centroid.y,
        )
        figure, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
        for axis in axes:
            draw_polygon(axis, child.polygon, RED, linewidth=1.5)
        draw_polygon(axes[0], predicted, BLUE, linewidth=1.5)
        intersection = predicted.intersection(child.polygon)
        for part in shapely.get_parts(intersection):
            if part.geom_type == "Polygon":
                axes[0].fill(*part.exterior.xy, color=GREEN, alpha=0.3)
        draw_polygon(axes[1], predicted, BLUE, linewidth=1.5)
        p, q = predicted.centroid, child.polygon.centroid
        axes[1].scatter([p.x, q.x], [p.y, q.y], color=[BLUE, RED], s=35)
        axes[1].annotate(
            "",
            xy=(q.x, q.y),
            xytext=(p.x, p.y),
            arrowprops={"arrowstyle": "<->", "color": GOLD, "lw": 2},
        )
        draw_polygon(axes[2], shifted, BLUE, linewidth=1.5)
        for axis, title in zip(
            axes,
            (
                f"Overlap · IoU = {scores['iou']:.3f}",
                f"Centroids · distance = {scores['centroid_distance_px']:.1f} px",
                f"Aligned shape · IoU = {scores['shape_score']:.3f}",
            ),
            strict=True,
        ):
            tidy(axis, title)
        figure.suptitle(
            f"Blue: rotation prediction · red: next detection | S = 0.55 IoU + 0.25 proximity + 0.20 shape = {scores['score']:.3f}",
            fontsize=12,
        )
        pd.DataFrame(
            [
                dict(
                    parent=row.parent,
                    child=row.child,
                    search_px=search,
                    cached_score=float(row.score),
                    **scores,
                )
            ]
        ).to_csv(self.config.output / "04_pair_scores.csv", index=False)
        return self.save(
            figure,
            "04_similarity",
            "An observed candidate pair is compared after differential-rotation compensation. Green indicates shared area; the middle panel joins centroids; the last panel removes translation before comparing shapes.",
            f"OBSERVED CANDIDATE · {row.parent} → {row.child} · proximity = max(0, 1 − distance/{search:g})",
        )

    def event_gallery(self) -> Figure:
        """Visual grammar for all events, with time increasing to the right."""
        figure, axes = plt.subplots(2, 4, figsize=(14, 6.5), layout="constrained")
        patterns = [
            ("Continuation", [(0, 0)], [(2, 0)], False),
            ("Gap", [(0, 0)], [(2, 0)], True),
            ("Split", [(0, 0)], [(2, -0.4), (2, 0.4)], False),
            ("Merge", [(0, -0.4), (0, 0.4)], [(2, 0)], False),
            ("Appearance", [], [(2, 0)], False),
            ("Disappearance", [(0, 0)], [], False),
        ]
        for axis, (title, parents, children, gap) in zip(axes.flat, patterns):
            for x, y in parents + children:
                axis.add_patch(Circle((x, y), 0.16, facecolor=BLUE if x == 0 else RED))
            for parent in parents:
                for child in children:
                    axis.annotate(
                        "",
                        xy=child,
                        xytext=parent,
                        arrowprops={
                            "arrowstyle": "->",
                            "color": GRAY,
                            "linestyle": "--" if gap else "-",
                        },
                    )
            if gap:
                axis.text(1, -0.5, "unobserved / undetected", ha="center", fontsize=8)
            if not parents:
                axis.text(0.7, 0, "∅ →", fontsize=16)
            if not children:
                axis.text(1.0, 0, "→ ∅", fontsize=16)
            axis.set_title(title, loc="left", fontweight="bold")
            axis.set(xlim=(-0.4, 2.5), ylim=(-0.85, 0.85))
            axis.axis("off")
        axis = axes[1, 2]
        locations = [(0, 0), (1, 0.4), (1, -0.4), (2, 0)]
        for x, y in locations:
            axis.add_patch(Circle((x, y), 0.14, color=GREEN))
        for start, end in [(0, 1), (0, 2), (1, 3), (2, 3)]:
            axis.annotate(
                "",
                xy=locations[end],
                xytext=locations[start],
                arrowprops={"arrowstyle": "->", "color": GREEN},
            )
        axis.set_title("Temporary split / rejoin", loc="left", fontweight="bold")
        axis.set(xlim=(-0.4, 2.5), ylim=(-0.85, 0.85))
        axis.axis("off")
        axes[1, 3].axis("off")
        axes[1, 3].text(
            0,
            0.75,
            "One grouped hypothesis\ncovers the whole brief episode.\n\nArrows advance in time.\nEvents compete for endpoints.",
            fontsize=11,
            va="top",
        )
        figure.suptitle("Competing event hypotheses", fontsize=15)
        return self.save(
            figure,
            "04_event_hypotheses",
            "Event diagrams illustrate the competing temporal associations. A grouped split/rejoin hypothesis consumes the internal detections atomically. Component splitting and merging are operational hypotheses.",
            "SCHEMATIC · event topology, not observed physical events",
        )

    def milp_figure(self) -> Figure:
        """Solve and expose an actual small binary event-selection problem."""
        grid = DiskGrid(100, 100, 100, 696, 0, np.eye(2))
        footprints = [
            [box(65, 80, 85, 100), box(105, 80, 125, 100)],
            [box(68, 80, 88, 100), box(108, 80, 128, 100)],
            [box(71, 80, 91, 100), box(111, 80, 131, 100)],
        ]
        frames = []
        for index, polygons in enumerate(footprints):
            timestamp = (
                pd.Timestamp("2014-10-20T00:00Z") + pd.Timedelta(hours=index)
            ).isoformat()
            detections = tuple(
                ARDetection(f"{index}:{local}", index, timestamp, local, polygon)
                for local, polygon in enumerate(polygons)
            )
            frames.append(ARFrame(index, timestamp, timestamp, grid, detections))
        settings = TemporalSettings(search_px=70, max_missing_frames=1)
        hypotheses, _ = build_hypotheses(frames, settings)
        nodes, selected, _, audit = solve_events(frames, settings)
        keys = {
            (e.kind, tuple(e.parents), tuple(e.children)) for e in selected.itertuples()
        }
        locations = {
            d.node_id: (d.frame, 1 - int(d.node_id.split(":")[1]))
            for f in frames
            for d in f.detections
        }
        figure, axes = plt.subplots(1, 2, figsize=(13, 5.3), layout="constrained")
        for event in hypotheses:
            if len(event.parents) == len(event.children) == 1:
                p, q = locations[event.parents[0]], locations[event.children[0]]
                chosen = (event.kind, event.parents, event.children) in keys
                axes[0].annotate(
                    "",
                    xy=q,
                    xytext=p,
                    arrowprops={
                        "arrowstyle": "->",
                        "color": GREEN if chosen else "#d3d8de",
                        "lw": 2.5 if chosen else 1,
                        "linestyle": "-" if chosen else "--",
                    },
                )
        for identifier, (x, y) in locations.items():
            axes[0].scatter(x, y, color=BLUE, s=160, zorder=3)
            axes[0].text(x, y + 0.12, identifier, ha="center")
        axes[0].set(
            xlim=(-0.3, 2.3),
            ylim=(-0.4, 1.4),
            xticks=[0, 1, 2],
            yticks=[],
            xlabel="Observation index",
            title="Candidate edges → selected global lineage",
        )
        counts = np.array(
            [
                [
                    sum(node in e.children for e in selected.itertuples()),
                    sum(node in e.parents for e in selected.itertuples()),
                ]
                for node in nodes.node_id
            ]
        )
        assert np.all(counts == 1) and audit["entry_exit_constraints_verified"]
        axes[1].imshow(counts, cmap="Greens", vmin=0, vmax=1, aspect="auto")
        axes[1].set(
            xticks=[0, 1],
            xticklabels=["Selected incoming", "Selected outgoing"],
            yticks=range(len(nodes)),
            yticklabels=nodes.node_id,
            title="Every detection: exactly one entry and exit",
        )
        for i in range(len(nodes)):
            for j in range(2):
                axes[1].text(
                    j,
                    i,
                    "1",
                    color="white",
                    ha="center",
                    va="center",
                    fontweight="bold",
                )
        figure.suptitle(
            r"$\min\;\sum_e c_e x_e,\quad x_e\in\{0,1\},\quad A x=\mathbf{1}$"
            + f" · objective {audit['objective']:.3f}",
            fontsize=16,
        )
        selected.to_csv(self.config.output / "04_milp_selected_events.csv", index=False)
        return self.save(
            figure,
            "04_global_milp",
            "The repository's SciPy/HiGHS binary MILP selects events for six controlled detections. Green links are selected; gray links compete. The endpoint matrix includes boundary appearance/disappearance events.",
            "CONTROLLED ALGORITHM DEMONSTRATION · real solve_events; no empirical performance claim",
        )

    def identity_figure(self) -> Figure:
        """Show the actual cached footprints in a temporary fragmentation episode."""
        if self.events.empty:
            raise FileNotFoundError("No cached tracking events in the selected run.")
        splits = self.events[self.events.interpretation.eq("temporary_fragmentation")]
        if splits.empty:
            raise FileNotFoundError("No temporary fragmentation episode in this run.")
        event = splits.iloc[0]
        merge = self.events[
            self.events.kind.eq("merge")
            & self.events.parents.map(lambda p: set(p) == set(event.children))
        ].iloc[0]
        groups = [event.parents, event.children, merge.children]
        detections = [[self.detection(node) for node in group] for group in groups]
        extent = shapely.union_all(
            [d.polygon for group in detections for _, d in group]
        ).bounds
        x0, y0, x1, y1 = extent
        margin = max(30, 0.15 * max(x1 - x0, y1 - y0))
        figure, axes = plt.subplots(1, 3, figsize=(14, 5.2), layout="constrained")
        for axis, group, title in zip(
            axes,
            detections,
            ("One component", "Two nearby fragments", "One rejoined component"),
            strict=True,
        ):
            frame = group[0][0]
            image = self.field(frame.index)
            xmin, xmax = (
                max(0, int(x0 - margin)),
                min(image.shape[1], int(x1 + margin) + 1),
            )
            ymin, ymax = (
                max(0, int(y0 - margin)),
                min(image.shape[0], int(y1 + margin) + 1),
            )
            axis.imshow(
                image[ymin:ymax, xmin:xmax],
                origin="lower",
                cmap="gray",
                vmin=-300,
                vmax=300,
                extent=(xmin - 0.5, xmax - 0.5, ymin - 0.5, ymax - 0.5),
            )
            for _, detection in group:
                draw_polygon(axis, detection.polygon, GREEN, linewidth=1.6)
                identity = self.nodes[self.nodes.node_id.eq(detection.node_id)].iloc[0]
                axis.text(
                    detection.polygon.centroid.x,
                    detection.polygon.centroid.y,
                    f"T{identity.track_id}\nA{int(identity.ar_id)}",
                    ha="center",
                    fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
                )
            tidy(axis, title)
            axis.set_xlim(x0 - margin, x1 + margin)
            axis.set_ylim(y0 - margin, y1 + margin)
            axis.set_xlabel(frame.observed_utc[:19] + " UTC")
        figure.suptitle(
            "Component track IDs change · the persistent AR identity is retained",
            fontsize=14,
        )
        return self.save(
            figure,
            "05_identity_observed",
            "Three observed frames show a grouped temporary split/rejoin episode. T labels identify component segments; the A label is the persistent active-region hypothesis shared across the episode.",
            f"OBSERVED · cached event {event.event_id}; {event.interpretation} → {merge.interpretation}",
        )

    def identity_rules_figure(self) -> Figure:
        grid = DiskGrid(100, 100, 100, 696, 0, np.eye(2))
        cases = [
            (
                "Brief fragmentation / rejoin",
                [
                    [box(80, 90, 120, 110)],
                    [box(81, 90, 100, 110), box(102, 90, 121, 110)],
                    [box(80, 90, 120, 110)],
                ],
            ),
            (
                "Persistent separated branches",
                [
                    [box(80, 90, 120, 110)],
                    [box(72, 90, 90, 110), box(112, 90, 130, 110)],
                    [box(60, 90, 78, 110), box(126, 90, 144, 110)],
                    [box(50, 90, 68, 110), box(140, 90, 158, 110)],
                ],
            ),
            (
                "Blend of distinct AR identities",
                [
                    [box(81, 90, 100, 110), box(102, 90, 121, 110)],
                    [box(80, 90, 120, 110)],
                ],
            ),
        ]
        figure, axes = plt.subplots(3, 1, figsize=(12, 8), layout="constrained")
        labels = []
        for axis, (title, footprints) in zip(axes, cases, strict=True):
            frames = []
            for index, polygons in enumerate(footprints):
                at = (
                    pd.Timestamp("2014-10-20T00:00Z") + pd.Timedelta(hours=index)
                ).isoformat()
                detections = tuple(
                    ARDetection(f"{index}:{local}", index, at, local, polygon)
                    for local, polygon in enumerate(polygons)
                )
                frames.append(ARFrame(index, at, at, grid, detections))
            nodes, events, _, _ = solve_events(frames)
            lookup = {d.node_id: d for frame in frames for d in frame.detections}
            positions = {
                node.node_id: (
                    node.frame,
                    (lookup[node.node_id].polygon.centroid.x - 100) / 25,
                )
                for node in nodes.itertuples()
            }
            for event in events.itertuples():
                for parent in event.parents:
                    for child in event.children:
                        axis.plot(
                            [positions[parent][0], positions[child][0]],
                            [positions[parent][1], positions[child][1]],
                            color=GRAY,
                            zorder=0,
                        )
            for node in nodes.itertuples():
                x, y = positions[node.node_id]
                color = GREEN if len(node.ar_ids) == 1 else GOLD
                axis.scatter(x, y, s=180, color=color)
                axis.text(
                    x + 0.07,
                    y,
                    "{" + ", ".join(f"A{i}" for i in node.ar_ids) + "}",
                    va="center",
                    fontsize=10,
                )
            interpretations = events.loc[
                events.kind.isin(["split", "merge"]), "interpretation"
            ].tolist()
            labels.append(interpretations)
            axis.set_title(
                title + " · " + ", ".join(interpretations),
                loc="left",
                fontsize=11,
                fontweight="bold",
            )
            axis.set(
                xlim=(-0.2, 3.7),
                ylim=(-2.3, 2.3),
                xticks=range(4),
                ylabel="Branch position\n[schematic units]",
            )
            axis.spines[["top", "right"]].set_visible(False)
        axes[-1].set_xlabel("Observation index")
        assert "temporary_fragmentation" in labels[0]
        assert "split_candidate" in labels[1]
        figure.suptitle(
            "Persistence + separation + residual divergence determine identity interpretation",
            fontsize=13,
        )
        return self.save(
            figure,
            "05_identity_rules",
            "Controlled examples use the actual identity annotation rules. Brief fragmentation retains identity; repeated separated, diverging branches can produce a split candidate; a blend retains the set of contributing identities.",
            "CONTROLLED ALGORITHM DEMONSTRATION · split/merge candidates are not physical confirmation",
        )

    @cached_property
    def recurrence_example(
        self,
    ) -> tuple[list[MagneticObservation], RecurrenceSettings, dict[str, Any]]:
        """Load only the two passages of the best stored supported recurrence."""
        root = self.config.recurrence
        candidates = pd.read_csv(root / "candidates.csv")
        supported = candidates[candidates.status.eq("supported_recurrence")]
        if supported.empty:
            raise FileNotFoundError(
                "No supported recurrence in the selected cached association."
            )
        pair = supported.sort_values("score", ascending=False).iloc[0].to_dict()
        selected = {pair["source_passage"], pair["target_passage"]}
        raw = json.loads((root / "recurrence_config.json").read_text()).get(
            "settings", {}
        )
        names = {field.name for field in fields(RecurrenceSettings)}
        settings = RecurrenceSettings(**{k: v for k, v in raw.items() if k in names})
        observations = []
        manifests = sorted((root / "evidence").rglob("observations.json"))
        for manifest in manifests:
            for row in json.loads(manifest.read_text())["observations"]:
                if row["passage_id"] not in selected:
                    continue
                item = dict(row)
                with np.load(
                    manifest.parent / item.pop("map_file"), allow_pickle=False
                ) as archive:
                    item["magnetic_map"] = archive["magnetic_map"]
                for key in ("node_ids", "positive_centroid", "negative_centroid"):
                    item[key] = tuple(item[key])
                observations.append(MagneticObservation(**item))
        if {o.passage_id for o in observations} != selected:
            raise FileNotFoundError(
                "Selected recurrence lacks cached magnetic evidence manifests."
            )
        observations.sort(key=lambda o: pd.Timestamp(o.timestamp))
        return observations, settings, pair

    def _passage_pair(
        self,
    ) -> tuple[Passage, Passage, RecurrenceSettings, dict[str, Any]]:
        observations, settings, pair = self.recurrence_example
        passages = {p.passage_id: p for p in build_passages(observations, settings)}
        return (
            passages[pair["source_passage"]],
            passages[pair["target_passage"]],
            settings,
            pair,
        )

    @staticmethod
    def _prototype(passage: Passage) -> MagneticObservation:
        return min(
            (o for o in passage.observations if o.reliable),
            key=lambda o: abs(o.stonyhurst_deg),
        )

    def passages_figure(self) -> Figure:
        old, new, settings, pair = self._passage_pair()
        figure, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
        extent = [-settings.grid_half_width_deg, settings.grid_half_width_deg] * 2
        for passage, color, row in ((old, BLUE, 0), (new, RED, 1)):
            observations = passage.observations
            times = pd.to_datetime([o.timestamp for o in observations], utc=True)
            longitude = np.array([o.carrington_deg for o in observations])
            longitude = old.carrington_deg + wrap_degrees(
                longitude - old.carrington_deg
            )
            axes[0, 0].plot(
                times,
                longitude,
                "o-",
                color=color,
                label=passage.passage_id,
                markersize=3,
            )
            axes[1, 0].plot(
                times,
                [o.positive_flux_mx_proxy for o in observations],
                color=color,
                label=passage.passage_id + " +",
            )
            axes[1, 0].plot(
                times,
                [o.negative_flux_mx_proxy for o in observations],
                "--",
                color=color,
                label=passage.passage_id + " −",
            )
            prototype = self._prototype(passage)
            for polarity, cmap in ((0, "Reds"), (1, "Blues")):
                axis = axes[row, polarity + 1]
                axis.imshow(
                    prototype.magnetic_map[polarity],
                    origin="lower",
                    extent=extent,
                    cmap=cmap,
                    vmin=0,
                    vmax=max(
                        o.magnetic_map.max()
                        for o in (self._prototype(old), self._prototype(new))
                    ),
                )
                axis.set_title(
                    passage.passage_id
                    + (" · positive" if polarity == 0 else " · negative"),
                    loc="left",
                    fontsize=11,
                )
                axis.set(
                    xlabel="Local longitude × cos(latitude) [deg]",
                    ylabel="Local latitude [deg]",
                )
        axes[0, 0].set(
            ylabel="Carrington longitude [deg, unwrapped]",
            title="Observations grouped by disk passage",
        )
        axes[1, 0].set(
            ylabel="LOS-derived |flux| proxy [Mx]",
            title="Separate polarity flux histories",
        )
        for axis in axes[:, 0]:
            axis.legend(fontsize=8)
            axis.tick_params(axis="x", rotation=25)
            axis.grid(alpha=0.2)
        figure.suptitle(
            "Passage evidence · position, polarity maps, and magnetic-flux proxies",
            fontsize=14,
        )
        return self.save(
            figure,
            "06a_passage_evidence",
            "The selected cached recurrence has two observed passages. Central prototypes retain separate positive and negative maps normalized by total unsigned flux. Flux proxies apply LOS/mu and projected-area corrections and are not vector-field flux measurements.",
            f"OBSERVED EVIDENCE · {pair['source_passage']} → {pair['target_passage']}; cached decision: {pair['status']}",
        )

    def return_prediction_figure(self) -> Figure:
        old, new, settings, pair = self._passage_pair()
        end = pd.Timestamp(new.observations[-1].timestamp)
        times = pd.date_range(old.observations[0].timestamp, end, periods=180)
        predictions = [
            predict_position(old, time.isoformat(), settings) for time in times
        ]
        longitude = old.carrington_deg + wrap_degrees(
            np.array([p["carrington_deg"] for p in predictions]) - old.carrington_deg
        )
        sigma = np.array([p["longitude_sigma_deg"] for p in predictions])
        figure, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        axes[0].plot(
            times, longitude, color=BLUE, label="Earlier-passage fit / propagation"
        )
        axes[0].fill_between(
            times,
            longitude - sigma,
            longitude + sigma,
            color=BLUE,
            alpha=0.18,
            label="Model ±1σ",
        )
        for passage, color in ((old, BLUE), (new, RED)):
            observed = passage.observations
            axes[0].scatter(
                pd.to_datetime([o.timestamp for o in observed], utc=True),
                old.carrington_deg
                + wrap_degrees(
                    np.array([o.carrington_deg for o in observed]) - old.carrington_deg
                ),
                color=color,
                s=20,
                label=passage.passage_id,
            )
        departure = pd.Timestamp(old.observations[-1].timestamp)
        arrival = pd.Timestamp(new.observations[0].timestamp)
        axes[0].axvspan(
            departure, arrival, color=GRAY, alpha=0.12, label="Unobserved interval"
        )
        axes[0].set(
            ylabel="Carrington longitude [deg, unwrapped]",
            title="Possible return position",
        )
        axes[0].legend(fontsize=8)
        axes[0].tick_params(axis="x", rotation=25)
        days = (times - pd.Timestamp(old.reference_time)).total_seconds() / 86400
        axes[1].plot(days, sigma, color=BLUE, label="Longitude σ")
        axes[1].plot(
            days,
            [p["latitude_sigma_deg"] for p in predictions],
            color=RED,
            label="Latitude σ",
        )
        axes[1].axvspan(
            (departure - pd.Timestamp(old.reference_time)).total_seconds() / 86400,
            (arrival - pd.Timestamp(old.reference_time)).total_seconds() / 86400,
            color=GRAY,
            alpha=0.12,
        )
        axes[1].set(
            xlabel="Days from fitted reference",
            ylabel="Model uncertainty [deg]",
            title="Uncertainty grows away from observed support",
        )
        axes[1].legend()
        for axis in axes:
            axis.grid(alpha=0.2)
        figure.suptitle("Carrington-coordinate return prediction", fontsize=14)
        pd.DataFrame(
            {
                "timestamp": times,
                "carrington_deg": longitude,
                "longitude_sigma_deg": sigma,
            }
        ).to_csv(self.config.output / "06b_return_prediction.csv", index=False)
        return self.save(
            figure,
            "06b_return_prediction",
            "An earlier-passage Carrington motion fit predicts possible return locations. The shaded interval has no observations for this pair; it includes expected far-side transit and any additional coverage gaps. Uncertainty is a model scale, not a calibrated confidence interval.",
            f"MODEL FROM OBSERVATIONS · {pair['source_passage']} → {pair['target_passage']} · no interpolation of unobserved magnetic measurements",
        )

    def magnetic_figure(self) -> Figure:
        old, new, settings, pair = self._passage_pair()
        first, second = self._prototype(old), self._prototype(new)
        sheared = advect_magnetic_map(first, second.timestamp, settings)
        sigma = settings.smoothing_deg / settings.grid_step_deg
        source = gaussian_filter(sheared, sigma=(0, sigma, sigma))
        target = gaussian_filter(second.magnetic_map, sigma=(0, sigma, sigma))
        norm = np.linalg.norm(source, axis=(1, 2)) * np.linalg.norm(target, axis=(1, 2))
        correlations = np.stack(
            [
                correlate(b, a, mode="full", method="fft") / denominator
                if denominator > 0
                else np.zeros(tuple(2 * np.array(a.shape) - 1))
                for a, b, denominator in zip(source, target, norm, strict=True)
            ]
        )
        cross = correlations.mean(axis=0)
        yy, xx = np.indices(cross.shape)
        dx = (xx - source.shape[2] + 1) * settings.grid_step_deg
        dy = (yy - source.shape[1] + 1) * settings.grid_step_deg
        prediction = predict_position(old, second.timestamp, settings)
        limit = settings.max_magnetic_shift_deg
        lon_limit = min(
            limit,
            np.hypot(prediction["longitude_sigma_deg"], settings.position_floor_deg)
            * np.cos(np.deg2rad(second.latitude_deg)),
        )
        lat_limit = min(
            limit,
            np.hypot(prediction["latitude_sigma_deg"], settings.position_floor_deg),
        )
        allowed = (
            (dx**2 + dy**2 <= limit**2)
            & (abs(dx) <= lon_limit)
            & (abs(dy) <= lat_limit)
        )
        best = np.unravel_index(
            np.argmax(np.where(allowed, cross, -np.inf)), cross.shape
        )
        evidence = magnetic_evidence(old, new, settings)
        pd.DataFrame([evidence]).to_csv(
            self.config.output / "06c_magnetic_evidence.csv", index=False
        )
        figure, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
        extent = [-settings.grid_half_width_deg, settings.grid_half_width_deg] * 2

        def signed(data: np.ndarray) -> np.ndarray:
            return data[0] - data[1]

        scale = max(
            abs(signed(data)).max()
            for data in (first.magnetic_map, sheared, source, target)
        )
        for axis, data, title in zip(
            axes.flat,
            (first.magnetic_map, sheared, source, target),
            (
                "1 · Earlier polarity map",
                "2 · Differential shear to later date",
                "3 · Gaussian smoothing",
                "4 · Returning map, smoothed",
            ),
        ):
            axis.imshow(
                signed(data),
                origin="lower",
                extent=extent,
                cmap="RdBu_r",
                vmin=-scale,
                vmax=scale,
            )
            axis.set(
                xlabel="Local longitude × cos(latitude) [deg]",
                ylabel="Local latitude [deg]",
                title=title,
            )
            if data is first.magnetic_map or data is target:
                centers = []
                yy_map, xx_map = np.indices(data.shape[1:])
                for channel in data:
                    centers.append(
                        (
                            float(np.sum((xx_map + 0.5) * channel) / channel.sum())
                            * settings.grid_step_deg
                            - settings.grid_half_width_deg,
                            float(np.sum((yy_map + 0.5) * channel) / channel.sum())
                            * settings.grid_step_deg
                            - settings.grid_half_width_deg,
                        )
                    )
                axis.annotate(
                    "",
                    xy=centers[0],
                    xytext=centers[1],
                    arrowprops={"arrowstyle": "->", "color": GOLD, "lw": 1.7},
                )
        axis = axes[1, 1]
        shown = np.ma.masked_where(~allowed, cross)
        axis.imshow(
            shown,
            origin="lower",
            extent=(
                dx.min() - settings.grid_step_deg / 2,
                dx.max() + settings.grid_step_deg / 2,
                dy.min() - settings.grid_step_deg / 2,
                dy.max() + settings.grid_step_deg / 2,
            ),
            cmap="viridis",
            vmin=0,
            vmax=1,
        )
        axis.scatter(dx[best], dy[best], marker="x", color=RED, s=80)
        axis.set(
            xlim=(-limit - 0.5, limit + 0.5),
            ylim=(-limit - 0.5, limit + 0.5),
            xlabel="Common longitude shift [deg]",
            ylabel="Common latitude shift [deg]",
            title=f"5 · Bounded FFT NCC · peak {cross[best]:.3f}",
        )
        axis = axes[1, 2]
        values = [
            evidence["positive_similarity"],
            evidence["negative_similarity"],
            evidence["polarity_cosine"],
        ]
        axis.barh(
            ["Positive NCC", "Negative NCC", "Polarity arrangement"],
            values,
            color=[RED, BLUE, GREEN],
        )
        axis.set(xlim=(0, 1.05), title="6 · Passage evidence")
        axis.text(
            0.02,
            -0.22,
            f"Unsigned flux ratio: {evidence['flux_ratio']:.3f}\nMedian of {evidence['magnetic_comparisons']} prototype pairs",
            transform=axis.transAxes,
            fontsize=10,
        )
        for i, value in enumerate(values):
            axis.text(
                value - 0.02,
                i,
                f"{value:.3f}",
                ha="right",
                va="center",
                color="white",
                fontweight="bold",
            )
        figure.suptitle(
            "Magnetic comparison · the two polarity channels share one alignment shift",
            fontsize=14,
        )
        return self.save(
            figure,
            "06c_magnetic_comparison",
            "A central prototype illustrates differential shear, smoothing, and normalized FFT cross-correlation over a bounded common shift. The bars summarize the actual passage-level median across up to nine prototype pairs, including polarity arrangement and flux consistency.",
            f"OBSERVED MAPS + MODEL SHEAR · {pair['source_passage']} → {pair['target_passage']} · signed colors display two separately compared channels",
        )

    def recurrence_assignment_figure(self) -> Figure:
        """Explain threshold, margin, global assignment, and unmatched options."""
        settings = RecurrenceSettings()
        examples = [
            ("P1", "R1", 0.91),
            ("P1", "R2", 0.64),
            ("P2", "R1", 0.65),
            ("P2", "R2", 0.89),
            ("P3", "R3", 0.85),
            ("P4", "R3", 0.82),
            ("P4", "R4", 0.55),
        ]
        rows = [
            {
                "source_passage": source,
                "target_passage": target,
                "score": score,
                "eligible": score >= settings.min_score,
                "status": "candidate"
                if score >= settings.min_score
                else "insufficient_evidence",
                "reason": "Controlled example: all non-score evidence gates assumed satisfied",
            }
            for source, target, score in examples
        ]
        identifiers = [f"P{i}" for i in range(1, 5)] + [f"R{i}" for i in range(1, 5)]
        candidates, families = resolve_recurrences(identifiers, rows, settings)
        matrix = np.full((4, 4), np.nan)
        figure, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
        for row in candidates.itertuples():
            i, j = int(row.source_passage[1:]) - 1, int(row.target_passage[1:]) - 1
            matrix[i, j] = row.score
        axes[0].imshow(np.ma.masked_invalid(matrix), cmap="Blues", vmin=0.5, vmax=1)
        for row in candidates.itertuples():
            i, j = int(row.source_passage[1:]) - 1, int(row.target_passage[1:]) - 1
            label = (
                "SELECTED"
                if row.status == "supported_recurrence"
                else row.status.replace("_", "\n")
            )
            axes[0].text(
                j,
                i,
                f"{row.score:.2f}\n{label}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if row.score > 0.82 else "black",
            )
        axes[0].set(
            xticks=range(4),
            xticklabels=[f"R{i}" for i in range(1, 5)],
            yticks=range(4),
            yticklabels=[f"P{i}" for i in range(1, 5)],
            xlabel="Returning passages",
            ylabel="Earlier passages",
            title="Evidence gates → margins → global assignment",
        )
        for i in range(4):
            axes[1].scatter(0, i, s=170, color=BLUE)
            axes[1].scatter(1, i, s=170, color=RED)
            axes[1].text(-0.1, i, f"P{i + 1}", ha="right", va="center")
            axes[1].text(1.1, i, f"R{i + 1}", va="center")
        for row in candidates.itertuples():
            i, j = int(row.source_passage[1:]) - 1, int(row.target_passage[1:]) - 1
            selected = row.status == "supported_recurrence"
            ambiguous = row.status == "ambiguous"
            axes[1].plot(
                [0, 1],
                [i, j],
                color=GREEN if selected else GOLD if ambiguous else "#d5d9de",
                lw=3 if selected else 1,
                linestyle="-" if selected else "--",
                zorder=0,
            )
        axes[1].set(
            xlim=(-0.35, 1.65),
            ylim=(3.5, -0.5),
            title="Green: linked · amber: ambiguous\nUnmatched choices remain available",
        )
        axes[1].axis("off")
        figure.suptitle(
            f"Illustrative scores · threshold ≥ {settings.min_score:.2f} · incoming and outgoing margins ≥ {settings.min_margin:.2f}",
            fontsize=13,
        )
        assert (candidates.status.eq("supported_recurrence")).sum() == 2
        assert (candidates.status.eq("ambiguous")).sum() == 2
        candidates.to_csv(self.config.output / "06d_assignment_demo.csv", index=False)
        families.to_csv(self.config.output / "06d_assignment_families.csv", index=False)
        return self.save(
            figure,
            "06d_recurrence_assignment",
            "Controlled evidence scores demonstrate the actual recurrence resolver. Score and competing-margin gates precede linear assignment with dummy unmatched choices. Close competitors remain ambiguous; insufficient and unselected alternatives remain recorded.",
            "CONTROLLED ALGORITHM DEMONSTRATION · invented scores; actual resolve_recurrences; non-score evidence gates assumed satisfied",
        )

    def recurrence_replay_figure(self) -> Figure:
        """Replay the selected observed pair with no future evidence in each update."""
        observations, settings, pair = self.recurrence_example
        updater = RecurrenceUpdater(settings)
        snapshots = []
        for timestamp in sorted({o.timestamp for o in observations}, key=pd.Timestamp):
            batch = [o for o in observations if o.timestamp == timestamp]
            updater.update(batch, timestamp)
            target = updater.families[
                updater.families.passage_id.eq(pair["target_passage"])
            ]
            if target.empty:
                continue
            candidates = updater.candidates
            row = candidates[
                candidates.source_passage.eq(pair["source_passage"])
                & candidates.target_passage.eq(pair["target_passage"])
            ].iloc[0]
            snapshots.append(
                {
                    "timestamp": timestamp,
                    "score": row.score,
                    "decision_status": target.iloc[0].decision_status,
                    "reliable_observations": sum(
                        o.reliable
                        for o in updater.passages[pair["target_passage"]].observations
                    ),
                }
            )
        timeline = pd.DataFrame(snapshots)
        history = updater.history[updater.history.passage_id.eq(pair["target_passage"])]
        timeline.to_csv(self.config.output / "06e_replay_timeline.csv", index=False)
        history.to_csv(self.config.output / "06e_decision_revisions.csv", index=False)
        times = pd.to_datetime(timeline.timestamp, utc=True)
        statuses = timeline.decision_status.drop_duplicates().tolist()
        colors = {
            "pending_evidence": GOLD,
            "supported_recurrence": GREEN,
            "ambiguous": RED,
            "unresolved": GRAY,
            "unmatched_passage": BLUE,
            "related_activity_candidate": "#9553a0",
        }
        figure, axes = plt.subplots(
            2, 1, figsize=(12, 6.8), layout="constrained", sharex=True
        )
        axes[0].plot(
            times, timeline.score, "o-", color=BLUE, label="Recomputed pair score"
        )
        axes[0].axhline(
            settings.min_score,
            color=GRAY,
            linestyle="--",
            label="Score threshold (other gates also required)",
        )
        axes[0].set(
            ylabel="Evidence score",
            ylim=(-0.03, 1.03),
            title="Chronological evidence accumulation",
        )
        axes[0].legend(fontsize=9)
        for status in statuses:
            subset = timeline.decision_status.eq(status)
            axes[1].scatter(
                times[subset],
                timeline.loc[subset, "reliable_observations"],
                color=colors.get(status, GRAY),
                s=60,
                label=status.replace("_", " "),
            )
        axes[1].plot(times, timeline.reliable_observations, color="#ccd2d7", zorder=0)
        axes[1].axhline(
            settings.min_observations, color=GRAY, linestyle="--", alpha=0.6
        )
        axes[1].set(
            ylabel="Reliable return observations",
            xlabel="Decision time [UTC]",
            title="Pending decisions can be revised as observations arrive",
        )
        axes[1].legend(fontsize=9, loc="upper left")
        axes[1].tick_params(axis="x", rotation=20)
        for axis in axes:
            axis.grid(alpha=0.2)
        figure.suptitle(
            f"Selected-pair replay · {pair['source_passage']} → {pair['target_passage']}",
            fontsize=14,
        )
        return self.save(
            figure,
            "06e_chronological_replay",
            "A chronological replay ingests only observations available at each decision time, records status changes, and allows eastern arrivals to remain pending. This bounded two-passage replay excludes other competitors and uses retrospectively supplied visible passage memberships.",
            "OBSERVED PAIR · current RecurrenceUpdater; subset replay is separate from the stored full-run assignment",
        )
