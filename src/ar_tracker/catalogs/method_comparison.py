"""Controlled NOAA association comparisons and spherical geometry checks."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import ModuleType

import astropy.units as u
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.transform import Affine
from scipy.stats import binomtest
from sunpy.coordinates import sun

from ar_tracker.catalogs.noaa import NOAAMatchSettings, match_frame
from ar_tracker.geometry.disk_grid import DiskGrid
from ar_tracker.geometry.solar_rotation import howard_rate
from ar_tracker.tracking.temporal import ARDetection, ARFrame

METHODS = (
    "fdarp_distance",
    "distance_current_geometry",
    "distance_current_rotation",
    "current_envelope",
)


def load_fdarp_geometry(root: Path) -> ModuleType:
    """Load FDARP's original geometry helpers without requiring Python OpenCV.

    Notes
    -----
    FDARP's association module requires cv2, which this project does not declare
    as a Python dependency. The comparison adapter uses its original geometry,
    rotation, and great-circle functions with exact component pixels instead.
    Its temporary legacy ``paths`` import is restored after loading.
    """
    directory = root / "pipeline"

    def load(name: str, path: Path) -> ModuleType:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load FDARP helper: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    previous = sys.modules.get("paths")
    try:
        sys.modules["paths"] = load("_comparison_fdarp_paths", directory / "paths.py")
        return load("_comparison_fdarp_geometry", directory / "solar_utils.py")
    finally:
        if previous is None:
            sys.modules.pop("paths", None)
        else:
            sys.modules["paths"] = previous


@dataclass(frozen=True)
class LegacyGeometry:
    """FDARP disk measurement and observer tilt at the common observation time."""

    cx: float
    cy: float
    radius_px: float
    b0_deg: float
    flagged: bool = False


def measure_legacy_geometry(
    field: np.ndarray, observed_at: str, helpers: ModuleType
) -> LegacyGeometry:
    """Measure the original FDARP disk and evaluate B0 at the exact UTC time."""
    cx, cy, radius, flagged = helpers.measure_disk(field, threshold=1.0)
    return LegacyGeometry(
        cx, cy, radius, float(sun.B0(observed_at).to_value(u.deg)), flagged
    )


def component_pixels(detection: ARDetection) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize one native-grid component without allocating a full-disk mask."""
    xmin, ymin, xmax, ymax = detection.polygon.bounds
    x0, y0 = np.floor([xmin, ymin]).astype(int)
    x1, y1 = np.ceil([xmax, ymax]).astype(int) + 1
    mask = rasterize(
        [(detection.polygon, 1)],
        out_shape=(y1 - y0, x1 - x0),
        transform=Affine.translation(x0 - 0.5, y0 - 0.5),
        dtype="uint8",
    )
    yy, xx = np.nonzero(mask)
    if len(xx) != detection.polygon.area:
        raise ValueError(f"Rasterized area differs for {detection.node_id}.")
    return xx + x0, yy + y0


def compare_associations(
    frame: ARFrame,
    catalog: pd.DataFrame,
    legacy: LegacyGeometry,
    helpers: ModuleType,
    *,
    threshold_deg: float = 3.0,
    settings: NOAAMatchSettings | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare four policies on identical detections, reports, and UTC times.

    Parameters
    ----------
    frame : ARFrame
        Accepted cached frame with its measured geometry and original polygons.
    catalog : pandas.DataFrame
        Canonical SRS parse shared by all variants; parser differences are excluded.
    legacy : LegacyGeometry
        Original FDARP disk measurement and ephemeris B0.
    helpers : types.ModuleType
        FDARP solar_utils loaded with :func:`load_fdarp_geometry`.
    threshold_deg : float, optional
        Distance from a NOAA center to the nearest exact component pixel.
    settings : NOAAMatchSettings, optional
        Unmodified current envelope policy, including visibility and ambiguity.

    Returns
    -------
    predictions, evidence : tuple of pandas.DataFrame
        One prediction per detection/method and detailed pair evidence.

    Notes
    -----
    The intermediate variants replace geometry, then rotation. The last contrast
    changes the entire envelope policy, including its visibility and abstention
    rules. Multiple distance links retain every identity, as FDARP does; they
    are not forced into a one-to-one assignment.
    """
    if frame.geometry is None or frame.status != "ok":
        raise ValueError("Comparison requires an accepted frame with geometry.")
    if not np.isfinite(threshold_deg) or threshold_deg <= 0:
        raise ValueError("threshold_deg must be positive and finite.")
    settings = settings or NOAAMatchSettings()
    observed = pd.Timestamp(frame.observed_utc)
    regions = []
    for row in catalog.itertuples():
        hours = (observed - pd.Timestamp(row.valid_at)).total_seconds() / 3600
        if not 0 <= hours < 24:
            raise ValueError(
                "All SRS positions must be valid within the preceding 24 hours."
            )
        rigid = helpers.advance_longitudes([{"lon": row.stonyhurst_deg}], hours)[0][
            "lon"
        ]
        differential = (
            row.stonyhurst_deg
            + howard_rate(row.latitude_deg, frame_time="synodic") * hours / 24
        )
        regions.append((int(row.noaa_id), float(row.latitude_deg), rigid, differential))
    matches, current_evidence = match_frame(frame, catalog, settings)
    predictions, evidence = [], []
    for detection in frame.detections:
        xx, yy = component_pixels(detection)
        lat, lon, visible = helpers.pixel_to_latlon(
            xx, yy, legacy.radius_px, legacy.cx, legacy.cy, legacy.b0_deg
        )
        world = frame.geometry.pixel_to_world(xx, yy)
        current_lat, current_lon = world.lat.deg, world.lon.deg
        for method in METHODS[:3]:
            ids = []
            for noaa_id, latitude, rigid, differential in regions:
                longitude = (
                    differential if method == "distance_current_rotation" else rigid
                )
                if method == "fdarp_distance":
                    _, _, center_visible = helpers.latlon_to_pixel(
                        latitude,
                        longitude,
                        legacy.radius_px,
                        legacy.cx,
                        legacy.cy,
                        legacy.b0_deg,
                    )
                    valid = visible & np.isfinite(lat) & np.isfinite(lon)
                    pixel_lat, pixel_lon = lat, lon
                else:
                    center_visible = helpers.is_visible(
                        latitude, longitude, np.rad2deg(frame.geometry.b0_rad)
                    )
                    valid = np.isfinite(current_lat) & np.isfinite(current_lon)
                    pixel_lat, pixel_lon = current_lat, current_lon
                distance = (
                    float(
                        np.min(
                            helpers.great_circle_deg(
                                latitude, longitude, pixel_lat[valid], pixel_lon[valid]
                            )
                        )
                    )
                    if center_visible and valid.any()
                    else np.nan
                )
                linked = bool(np.isfinite(distance) and distance <= threshold_deg)
                if linked:
                    ids.append(noaa_id)
                evidence.append(
                    {
                        "node_id": detection.node_id,
                        "method": method,
                        "noaa_id": noaa_id,
                        "distance_deg": distance,
                        "linked": linked,
                    }
                )
            predictions.append(
                {
                    "node_id": detection.node_id,
                    "method": method,
                    "predicted_ids": sorted(ids),
                    "status": "unmatched"
                    if not ids
                    else "matched"
                    if len(ids) == 1
                    else "multiple_links",
                }
            )
    predictions.extend(
        {
            "node_id": row["node_id"],
            "method": METHODS[-1],
            "predicted_ids": row["noaa_ids"],
            "status": row["noaa_match_status"],
        }
        for row in matches
    )
    assigned = {row["node_id"]: set(row["noaa_ids"]) for row in matches}
    evidence.extend(
        {
            **row,
            "method": METHODS[-1],
            "linked": row["noaa_id"] in assigned[row["node_id"]],
        }
        for row in current_evidence
    )
    return pd.DataFrame(
        predictions, columns=["node_id", "method", "predicted_ids", "status"]
    ), pd.DataFrame(evidence)


def finite_distance_projection(
    latitude_deg: np.ndarray,
    longitude_deg: np.ndarray,
    geometry: DiskGrid,
    distance_m: float,
    radius_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project a known sphere with independent pinhole-camera algebra.

    Notes
    -----
    This is a controlled geometric reference, not measured solar ground truth.
    It shares the supplied pointing, radius, tilt, and orientation assumptions.
    The visible hemisphere satisfies cos(heliocentric angle) > radius/distance.
    """
    if not np.isfinite([distance_m, radius_m]).all() or not 0 < radius_m < distance_m:
        raise ValueError("The observer must be outside a positive-radius sphere.")
    latitude, longitude = np.broadcast_arrays(
        np.deg2rad(latitude_deg), np.deg2rad(longitude_deg)
    )
    b0 = geometry.b0_rad
    east = np.cos(latitude) * np.sin(longitude)
    north = np.sin(latitude) * np.cos(b0) - np.cos(latitude) * np.cos(
        longitude
    ) * np.sin(b0)
    toward = np.sin(latitude) * np.sin(b0) + np.cos(latitude) * np.cos(
        longitude
    ) * np.cos(b0)
    ratio = radius_m / distance_m
    scale = np.sqrt(1 - ratio**2) / (1 - ratio * toward)
    projected = np.linalg.solve(
        geometry.orientation, np.array([east * scale, north * scale]).reshape(2, -1)
    )
    x = geometry.cx + geometry.radius_px * projected[0].reshape(latitude.shape)
    y = geometry.cy + geometry.radius_px * projected[1].reshape(latitude.shape)
    return x, y, toward > ratio


def angular_error(
    latitude: np.ndarray,
    longitude: np.ndarray,
    true_latitude: np.ndarray,
    true_longitude: np.ndarray,
) -> np.ndarray:
    """Compute stable great-circle errors in degrees, including exact agreement."""
    lat, lon, reference_lat, reference_lon = map(
        np.deg2rad, (latitude, longitude, true_latitude, true_longitude)
    )
    value = (
        np.sin((lat - reference_lat) / 2) ** 2
        + np.cos(lat) * np.cos(reference_lat) * np.sin((lon - reference_lon) / 2) ** 2
    )
    return np.rad2deg(2 * np.arcsin(np.sqrt(np.clip(value, 0, 1))))


def geometry_benchmark(
    geometry: DiskGrid,
    legacy: LegacyGeometry,
    helpers: ModuleType,
    distance_m: float,
    radius_m: float,
) -> pd.DataFrame:
    """Compare three inverse geometries against known finite-distance positions."""
    latitude, longitude = np.meshgrid(
        np.linspace(-60, 60, 13), np.linspace(-80, 80, 33)
    )
    xx, yy, visible = finite_distance_projection(
        latitude, longitude, geometry, distance_m, radius_m
    )
    xx, yy, latitude, longitude = [
        array[visible] for array in (xx, yy, latitude, longitude)
    ]
    legacy_lat, legacy_lon, inside = helpers.pixel_to_latlon(
        xx, yy, legacy.radius_px, legacy.cx, legacy.cy, legacy.b0_deg
    )
    legacy_lat, legacy_lon = (
        np.where(inside, legacy_lat, np.nan),
        np.where(inside, legacy_lon, np.nan),
    )
    orthographic = geometry.pixel_to_world(xx, yy)
    finite_lat, finite_lon, _ = geometry.surface_coordinates(
        xx, yy, distance_m, radius_m
    )
    rho = np.hypot(xx - geometry.cx, yy - geometry.cy) / geometry.radius_px
    records = []
    for method, lat, lon in (
        ("fdarp_orthographic", legacy_lat, legacy_lon),
        ("current_orthographic", orthographic.lat.deg, orthographic.lon.deg),
        ("current_finite_distance", finite_lat, finite_lon),
    ):
        error = angular_error(lat, lon, latitude, longitude)
        records.extend(
            {
                "method": method,
                "true_latitude_deg": a,
                "true_longitude_deg": b,
                "radius_fraction": r,
                "zone": disk_zone(r),
                "error_deg": e,
                "valid": bool(np.isfinite(e)),
            }
            for a, b, r, e in zip(latitude, longitude, rho, error, strict=True)
        )
    return pd.DataFrame(records)


def disk_zone(radius_fraction: float) -> str:
    """Group positions by normalized image radius for paired comparisons."""
    return (
        "center"
        if radius_fraction < 0.5
        else "middle"
        if radius_fraction < 0.85
        else "limb"
    )


def agreement_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compare identity sets while keeping agreement separate from accuracy."""
    table = predictions.assign(
        ids=predictions.predicted_ids.map(lambda ids: tuple(sorted(ids)))
    ).pivot(index="node_id", columns="method", values="ids")
    if table.isna().any().any():
        raise ValueError("Agreement requires the same detections for all methods.")
    records = []
    for first, second in pairwise(METHODS):
        records.append(
            {
                "first": first,
                "second": second,
                "detections": len(table),
                "same_ids_fraction": float((table[first] == table[second]).mean()),
            }
        )
    records.append(
        {
            "first": METHODS[0],
            "second": METHODS[-1],
            "detections": len(table),
            "same_ids_fraction": float(
                (table[METHODS[0]] == table[METHODS[-1]]).mean()
            ),
        }
    )
    return pd.DataFrame(records)


def review_sample(
    detections: pd.DataFrame, *, per_zone: int = 15, seed: int = 42
) -> pd.DataFrame:
    """Sample by disk zone before inspecting predictions; preserve sampling weights."""
    if per_zone < 1:
        raise ValueError("per_zone must be positive.")
    groups = []
    for _, group in detections.groupby("zone", sort=True):
        count = min(per_zone, len(group))
        selected = group.sample(n=count, random_state=seed).copy()
        selected["sample_weight"] = len(group) / count
        groups.append(selected)
    if not groups:
        raise ValueError("No detections are available for manual review.")
    sample = pd.concat(groups).sample(frac=1, random_state=seed).reset_index(drop=True)
    sample["review_status"] = "unreviewed"
    sample["truth_ids"] = "[]"
    sample["reference_source"] = ""
    sample["notes"] = ""
    return sample


def read_review(path: Path, expected: pd.DataFrame) -> pd.DataFrame:
    """Validate saved labels against this run; an empty truth set needs review.

    Notes
    -----
    ``reviewed`` requires an independent reference source and a JSON list of
    integer NOAA identities; [] explicitly means no NOAA association. Uncertain
    and unreviewed rows are excluded from accuracy denominators.
    """
    labels = pd.read_csv(path, keep_default_na=False, dtype={"node_id": str})
    required = {"node_id", "review_status", "truth_ids", "reference_source", "notes"}
    if not required.issubset(labels):
        raise ValueError(f"Review file requires columns: {sorted(required)}")
    if labels.node_id.duplicated().any() or set(labels.node_id) != set(
        expected.node_id
    ):
        raise ValueError(
            "Review identities do not match this run's fixed review sample."
        )
    if not labels.review_status.isin(["unreviewed", "reviewed", "uncertain"]).all():
        raise ValueError("Use review_status unreviewed, reviewed, or uncertain.")
    parsed = []
    for row in labels.itertuples():
        try:
            ids = json.loads(row.truth_ids)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid truth_ids JSON for {row.node_id}") from error
        if (
            not isinstance(ids, list)
            or any(type(item) is not int or item <= 0 for item in ids)
            or len(ids) != len(set(ids))
        ):
            raise ValueError(
                f"truth_ids must be a unique list of positive integer NOAA IDs: {row.node_id}"
            )
        if row.review_status == "reviewed" and not row.reference_source.strip():
            raise ValueError(
                f"Reviewed row needs independent reference_source: {row.node_id}"
            )
        parsed.append(sorted(ids))
    labels["truth_ids"] = parsed
    immutable = expected[["node_id", "frame", "zone", "sample_weight"]]
    columns = ["node_id", "review_status", "truth_ids", "reference_source", "notes"]
    return labels[columns].merge(immutable, on="node_id", validate="one_to_one")


def accuracy_tables(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    seed: int = 42,
    bootstrap_samples: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score reviewed identity sets and paired differences with frame bootstraps.

    Returns
    -------
    metrics, paired : tuple of pandas.DataFrame
        Weighted exact-set accuracy and link precision/recall, plus paired
        accuracy differences (current minus FDARP). Confidence intervals resample
        whole frames, not individual correlated components. The exact binomial
        discordance test is descriptive because components may remain dependent.
    """
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive.")
    reviewed = labels[labels.review_status == "reviewed"]
    if reviewed.empty:
        return pd.DataFrame(), pd.DataFrame()
    expected = pd.MultiIndex.from_product(
        [reviewed.node_id, METHODS], names=["node_id", "method"]
    )
    actual = pd.MultiIndex.from_frame(predictions[["node_id", "method"]])
    if actual.has_duplicates or not expected.isin(actual).all():
        raise ValueError(
            "Every reviewed detection must have exactly one prediction per method."
        )
    scored = predictions.merge(reviewed, on="node_id", validate="many_to_one")
    scored["correct"] = scored.status.ne("ambiguous") & np.array(
        [
            set(a) == set(b)
            for a, b in zip(scored.predicted_ids, scored.truth_ids, strict=True)
        ]
    )
    records = []
    for method, group in scored.groupby("method", sort=False):
        weights = group.sample_weight.to_numpy(float)
        tp = sum(
            w * len(set(a) & set(b))
            for w, a, b in zip(
                weights, group.predicted_ids, group.truth_ids, strict=True
            )
        )
        fp = sum(
            w * len(set(a) - set(b))
            for w, a, b in zip(
                weights, group.predicted_ids, group.truth_ids, strict=True
            )
        )
        fn = sum(
            w * len(set(b) - set(a))
            for w, a, b in zip(
                weights, group.predicted_ids, group.truth_ids, strict=True
            )
        )
        records.append(
            {
                "method": method,
                "reviewed": len(group),
                "exact_set_accuracy": np.average(group.correct, weights=weights),
                "link_precision": tp / (tp + fp) if tp + fp else np.nan,
                "link_recall": tp / (tp + fn) if tp + fn else np.nan,
                "link_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
                "decision_coverage": np.average(
                    group.status != "ambiguous", weights=weights
                ),
            }
        )
    correct = scored.pivot(index="node_id", columns="method", values="correct").astype(
        float
    )
    details = reviewed.set_index("node_id").loc[correct.index]
    delta = correct[METHODS[-1]] - correct[METHODS[0]]
    weights = details.sample_weight.to_numpy(float)
    frame_totals = (
        pd.DataFrame(
            {
                "frame": details.frame.to_numpy(),
                "numerator": delta.to_numpy() * weights,
                "denominator": weights,
            }
        )
        .groupby("frame")[["numerator", "denominator"]]
        .sum()
        .to_numpy()
    )
    rng = np.random.default_rng(seed)
    estimates = []
    if len(frame_totals) >= 2:
        for _ in range(bootstrap_samples):
            draw = frame_totals[
                rng.integers(0, len(frame_totals), size=len(frame_totals))
            ].sum(axis=0)
            estimates.append(draw[0] / draw[1])
    wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
    low, high = (
        np.quantile(estimates, [0.025, 0.975]) if estimates else (np.nan, np.nan)
    )
    paired = pd.DataFrame(
        [
            {
                "comparison": "current_envelope minus fdarp_distance",
                "reviewed": len(delta),
                "reviewed_frames": len(frame_totals),
                "accuracy_difference": np.average(delta, weights=weights),
                "frame_bootstrap_ci_low": low,
                "frame_bootstrap_ci_high": high,
                "current_only_correct": wins,
                "fdarp_only_correct": losses,
                "descriptive_discordance_p": binomtest(wins, wins + losses).pvalue
                if wins + losses
                else 1.0,
            }
        ]
    )
    return pd.DataFrame(records), paired
