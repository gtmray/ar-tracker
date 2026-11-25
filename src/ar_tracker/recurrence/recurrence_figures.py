"""Review plots for measured passages and uncertain cross-passage associations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.ndimage import shift

from ar_tracker.data.tracking_io import read_frame
from ar_tracker.recurrence.recurrence import (
    RecurrenceSettings,
    advect_magnetic_map,
    build_passages,
    predict_position,
    wrap_degrees,
)
from ar_tracker.recurrence.recurrence_workflow import extract_observations


def focus_passages(
    observed: pd.DataFrame, run_names: list[str], min_observations: int = 3
) -> tuple[str, str]:
    """Choose the largest median-flux reliable grouping in each of two windows."""
    if len(run_names) != 2:
        raise ValueError("The example review requires two disk-passage windows.")
    selected = []
    for name in run_names:
        group = observed[
            observed.passage_id.str.startswith(f"{name}:") & observed.reliable
        ].copy()
        group["flux"] = group.positive_flux_mx_proxy + group.negative_flux_mx_proxy
        ranking = group.groupby("passage_id").agg(
            flux=("flux", "median"), samples=("flux", "size")
        )
        supported = ranking[ranking.samples >= min_observations]
        if supported.empty:
            raise ValueError(f"No well-observed bipolar complex in {name}.")
        selected.append(supported.flux.idxmax())
    return tuple(selected)


def render_review(output: Path) -> list[Path]:
    """Save observed images, signed magnetic maps, and a surface-position forecast."""
    config = json.loads((output / "recurrence_config.json").read_text())
    settings = RecurrenceSettings(**config["settings"])
    sources = [Path(path) for path in config["source_runs"]]
    observations = [
        o
        for source in sources
        for o in extract_observations(
            source, output / "evidence" / source.name, settings
        )
    ]
    observed = pd.read_csv(output / "observations.csv")
    first_id, second_id = focus_passages(
        observed, [source.name for source in sources], settings.min_observations
    )
    by_id = {
        passage.passage_id: passage
        for passage in build_passages(observations, settings)
    }
    before, after = by_id[first_id], by_id[second_id]
    first, second = [
        min(
            (o for o in passage.observations if o.reliable),
            key=lambda o: abs(o.stonyhurst_deg),
        )
        for passage in (before, after)
    ]
    candidates = pd.read_csv(output / "candidates.csv")
    assessment = candidates[
        (candidates.source_passage == first_id)
        & (candidates.target_passage == second_id)
    ].iloc[0]
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    paths = []

    def save(figure: Figure, name: str) -> None:
        for extension in ("png", "svg"):
            path = figures / f"{name}.{extension}"
            figure.savefig(path, dpi=150)
            paths.append(path)
        plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, source, observation in zip(axes, sources, (first, second), strict=True):
        nodes = pd.read_csv(source / "nodes.csv").set_index("node_id")
        members = nodes.loc[list(observation.node_ids)]
        nominal = members.timestamp.iloc[0]
        frame = read_frame(source, nominal)
        stamp = pd.Timestamp(nominal).strftime("%Y%m%d_%H%M")
        with np.load(source / "los" / f"{stamp}.npz", allow_pickle=False) as bundle:
            field = bundle["magnetogram"]
        features = [
            item
            for item in frame["features"]
            if item["component_id"] in set(members.component_id)
        ]
        from shapely.geometry import shape

        polygons = [shape(item["geometry"]) for item in features]
        bounds = np.array([polygon.bounds for polygon in polygons])
        low = np.maximum(np.floor(bounds[:, :2].min(axis=0)).astype(int) - 80, 0)
        high = np.minimum(
            np.ceil(bounds[:, 2:].max(axis=0)).astype(int) + 80, field.shape[::-1]
        )
        ax.imshow(
            field[low[1] : high[1], low[0] : high[0]],
            origin="lower",
            extent=(low[0] - 0.5, high[0] - 0.5, low[1] - 0.5, high[1] - 0.5),
            cmap="gray",
            vmin=-300,
            vmax=300,
        )
        for polygon in polygons:
            parts = polygon.geoms if hasattr(polygon, "geoms") else [polygon]
            for part in parts:
                coords = np.asarray(part.exterior.coords)
                ax.plot(coords[:, 0], coords[:, 1], color="orange", linewidth=1)
        ax.set(
            title=f"{observation.passage_id}\n{pd.Timestamp(observation.timestamp):%Y-%m-%d %H:%M UTC}",
            xlabel="Processed image x [pixel]",
            ylabel="Processed image y [pixel]",
        )
    figure.suptitle("Independent observed passages; source AR IDs remain unchanged")
    save(figure, "01_observed_passages")

    a = advect_magnetic_map(first, second.timestamp, settings)
    b = second.magnetic_map
    aligned = shift(
        a,
        (
            0,
            assessment.magnetic_shift_latitude_deg / settings.grid_step_deg,
            assessment.magnetic_shift_longitude_deg / settings.grid_step_deg,
        ),
        order=1,
        mode="constant",
        cval=0,
    )
    signed = [data[0] - data[1] for data in (a, aligned, b)]
    limit = max(float(np.max(np.abs(data))) for data in signed)
    figure, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    for ax, data, title in zip(
        axes,
        signed,
        (
            f"{first_id}: sheared forward",
            f"Shared translation hypothesis\nΔx={assessment.magnetic_shift_longitude_deg:.1f}°, Δy={assessment.magnetic_shift_latitude_deg:.1f}°",
            f"{second_id}: observed",
        ),
        strict=True,
    ):
        picture = ax.imshow(
            data,
            origin="lower",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            extent=[-settings.grid_half_width_deg, settings.grid_half_width_deg] * 2,
        )
        ax.set(
            xlim=(-15, 15),
            ylim=(-12, 12),
            title=title,
            xlabel="Longitude offset × cos(latitude) [degree]",
            ylabel="Latitude offset [degree]",
        )
    figure.colorbar(
        picture,
        ax=axes,
        label="Signed fraction of total radial-flux proxy per grid cell",
    )
    figure.suptitle(
        f"Magnetic comparison: {assessment.status}\nscore={assessment.score:.3f}; magnetic similarity={assessment.magnetic_similarity:.3f}; polarity cosine={assessment.polarity_cosine:.3f}\n"
        "Scores summarize nine prototype pairs; panels show one image per passage and their median fitted translation"
    )
    save(figure, "02_magnetic_comparison")

    reference = before.carrington_deg
    figure, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    times = pd.date_range(
        before.reference_time, after.observations[-1].timestamp, periods=120
    )
    predictions = [predict_position(before, at.isoformat(), settings) for at in times]
    longitude = np.array(
        [wrap_degrees(item["carrington_deg"] - reference) for item in predictions]
    )
    sigma = np.array([item["longitude_sigma_deg"] for item in predictions])
    ax.plot(
        times,
        longitude,
        "--",
        color="gray",
        label="Unobserved surface-position prediction",
    )
    ax.fill_between(
        times,
        longitude - sigma,
        longitude + sigma,
        color="gray",
        alpha=0.15,
        label="Heuristic uncertainty envelope; not calibrated",
    )
    for passage in (before, after):
        ax.scatter(
            pd.to_datetime([o.timestamp for o in passage.observations]),
            [wrap_degrees(o.carrington_deg - reference) for o in passage.observations],
            label=passage.passage_id,
        )
    ax.set(
        xlabel="UTC",
        ylabel="Carrington longitude relative to archive [degree]",
        title="Measured positions and forecast are kept separate",
    )
    ax.legend(loc="best")
    save(figure, "03_position_forecast")
    return paths
