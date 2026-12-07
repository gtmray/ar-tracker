"""Baseline geometry used by controlled association comparisons."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

type FloatArray = NDArray[np.floating]
type Coordinates = tuple[
    FloatArray | np.float64,
    FloatArray | np.float64,
    NDArray[np.bool_] | np.bool_,
]
type DiskGeometry = tuple[float, float, float]

ROTATION_DEG_PER_DAY = 13.2


def _extent_geometry(xs: NDArray[np.integer], ys: NDArray[np.integer]) -> DiskGeometry:
    return (
        (xs.max() + xs.min()) / 2.0,
        (ys.max() + ys.min()) / 2.0,
        ((xs.max() - xs.min()) + (ys.max() - ys.min())) / 4.0,
    )


def detect_disk_scan(mag: FloatArray, threshold: float = 1.0) -> DiskGeometry | None:
    """Disk centre/radius from the non-zero extent of the central row and column."""
    h, w = mag.shape
    xs = np.where(np.abs(mag[h // 2, :]) > threshold)[0]
    ys = np.where(np.abs(mag[:, w // 2]) > threshold)[0]
    if len(xs) == 0 or len(ys) == 0:
        return None
    return _extent_geometry(xs, ys)


def detect_disk_bbox(mag: FloatArray, threshold: float = 1.0) -> DiskGeometry | None:
    """Disk centre/radius from the bounding box of all on-disk pixels."""
    ys, xs = np.nonzero(np.abs(mag) > threshold)
    if len(xs) == 0:
        return None
    return _extent_geometry(xs, ys)


def measure_disk(
    mag: FloatArray,
    threshold: float = 1.0,
    tol: float = 5.0,
    verbose: bool = False,
    tag: str = "",
) -> tuple[float, float, float, bool]:
    """
    Measure the disk with both estimators. Returns (cx, cy, r, flagged), where
    flagged means the estimators disagree by more than `tol` pixels. The scan
    estimate is used. The Surya disk centre is ~27 px off the image centre, so
    it is measured rather than assumed.
    """
    scan = detect_disk_scan(mag, threshold)
    bbox = detect_disk_bbox(mag, threshold)
    if scan is None and bbox is None:
        raise RuntimeError(f"{tag}: could not locate the solar disk")
    if scan is None:
        return (*bbox, True)
    if bbox is None:
        return (*scan, True)

    diff = max(abs(a - b) for a, b in zip(scan, bbox))
    flagged = diff > tol
    if verbose or flagged:
        print(
            f"  geom {tag}: scan ({scan[0]:.1f}, {scan[1]:.1f}) R={scan[2]:.1f} | "
            f"bbox ({bbox[0]:.1f}, {bbox[1]:.1f}) R={bbox[2]:.1f} | "
            f"diff {diff:.1f} px{'  <-- CHECK' if flagged else ''}"
        )
    return (*scan, flagged)


def latlon_to_pixel(
    lat_deg: ArrayLike,
    lon_deg: ArrayLike,
    r_px: float,
    cx: float,
    cy: float,
    b0_deg: float = 0.0,
) -> Coordinates:
    """Heliographic lat/lon -> pixel coordinates. Returns (x, y, visible)."""
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=float))
    b0 = np.deg2rad(b0_deg)
    x = np.cos(lat) * np.sin(lon)
    y = np.sin(lat) * np.cos(b0) - np.cos(lat) * np.cos(lon) * np.sin(b0)
    z = np.sin(lat) * np.sin(b0) + np.cos(lat) * np.cos(lon) * np.cos(b0)
    return cx + r_px * x, cy + r_px * y, z > 0


def pixel_to_latlon(
    x: ArrayLike, y: ArrayLike, r_px: float, cx: float, cy: float, b0_deg: float = 0.0
) -> Coordinates:
    """Inverse of latlon_to_pixel. Returns (lat, lon, on_disk)."""
    X = (np.asarray(x, dtype=float) - cx) / r_px
    Y = (np.asarray(y, dtype=float) - cy) / r_px
    s = X * X + Y * Y
    Z = np.sqrt(np.clip(1.0 - s, 0.0, None))
    b0 = np.deg2rad(b0_deg)
    lat = np.arcsin(np.clip(Y * np.cos(b0) + Z * np.sin(b0), -1.0, 1.0))
    lon = np.arctan2(X, Z * np.cos(b0) - Y * np.sin(b0))
    return np.rad2deg(lat), np.rad2deg(lon), s <= 1.0


def great_circle_deg(
    lat1: ArrayLike, lon1: ArrayLike, lat2: ArrayLike, lon2: ArrayLike
) -> FloatArray | np.float64:
    """Angular separation on the solar surface, in degrees."""
    a1, o1 = np.deg2rad(np.asarray(lat1, float)), np.deg2rad(np.asarray(lon1, float))
    a2, o2 = np.deg2rad(np.asarray(lat2, float)), np.deg2rad(np.asarray(lon2, float))
    c = np.sin(a1) * np.sin(a2) + np.cos(a1) * np.cos(a2) * np.cos(o1 - o2)
    return np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0)))


def advance_longitudes(
    regions: Sequence[dict[str, Any]], hours: float
) -> list[dict[str, Any]]:
    """Advance SRS longitudes from 00:00 UT by `hours` of solar rotation."""
    shift = ROTATION_DEG_PER_DAY * hours / 24.0
    return [dict(r, lon=r["lon"] + shift) for r in regions]


def is_visible(
    lat: ArrayLike, lon: ArrayLike, b0_deg: float
) -> np.bool_ | NDArray[np.bool_]:
    """True if a heliographic position is on the Earth-facing hemisphere."""
    lat, lon, b0 = np.deg2rad(lat), np.deg2rad(lon), np.deg2rad(b0_deg)
    return np.sin(lat) * np.sin(b0) + np.cos(lat) * np.cos(lon) * np.cos(b0) > 0
