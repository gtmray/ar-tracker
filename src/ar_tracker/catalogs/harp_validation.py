"""Fetch and register definitive HARP bitmaps, with component audit utilities."""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlencode, urljoin
from urllib.request import urlopen

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from rasterio.features import rasterize
from rasterio.transform import Affine
from scipy.ndimage import map_coordinates
from shapely.geometry import shape

from ar_tracker.data.tracking_io import read_frame, read_metadata

if TYPE_CHECKING:
    from matplotlib.figure import Figure

SERIES = "hmi.Mharp_720s"
KEYS = "HARPNUM,T_REC,T_OBS,QUALITY,CRPIX1,CRPIX2,CRSIZE1,CRSIZE2,NOAA_ARS"


def read_bitmap(source: Path | BytesIO) -> np.ndarray:
    """Decode integer bitmaps while preserving FITS BLANK as missing pixels."""
    with fits.open(source, do_not_scale_image_data=True) as hdus:
        hdu = next(hdu for hdu in hdus if hdu.data is not None)
        raw = hdu.data
        bitmap = raw.astype(float) * hdu.header.get("BSCALE", 1) + hdu.header.get(
            "BZERO", 0
        )
        if "BLANK" in hdu.header:
            bitmap[raw == hdu.header["BLANK"]] = np.nan
    return bitmap


def fetch_reference(
    metadata: dict, cache: Path, base_url: str, *, offline: bool = False
) -> dict:
    """Cache exact source T_REC metadata and direct, online bitmap segments.

    Notes
    -----
    Direct JSOC segments lack science headers, so coordinates are queried
    separately. Offline segments require staging at JSOC; failures stop the
    audit rather than becoming unmatched detections. No NRT fallback is used.
    """
    source = json.loads(metadata["meta_0"])
    t_rec = source["t_rec"]
    if not t_rec.endswith("_TAI"):
        raise ValueError(f"Expected source T_REC in TAI: {t_rec}")
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{SERIES}:{t_rec}:{base_url}".encode()).hexdigest()[:20]
    manifest = cache / f"{key}.json"
    if manifest.exists():
        record = json.loads(manifest.read_text())
    else:
        if offline:
            raise FileNotFoundError(f"Missing cached HARP metadata: {manifest}")
        query = urlencode(
            {
                "op": "rs_list",
                "ds": f"{SERIES}[][{t_rec}]",
                "key": KEYS,
                "seg": "bitmap",
            }
        )
        url = f"{base_url.rstrip('/')}/cgi-bin/ajax/jsoc_info?{query}"
        with urlopen(url, timeout=60) as response:
            payload = json.load(response)
        if payload.get("status") != 0:
            raise RuntimeError(f"JSOC query failed: {payload}")
        columns = {item["name"]: item["values"] for item in payload["keywords"]}
        segments = next(
            item["values"] for item in payload["segments"] if item["name"] == "bitmap"
        )
        patches = []
        for index in range(payload["count"]):
            patch = {name: values[index] for name, values in columns.items()}
            if patch["T_REC"].replace(".000_TAI", "_TAI") != t_rec.replace(
                ".000_TAI", "_TAI"
            ):
                raise ValueError("Reference slot differs from source T_REC.")
            segment = segments[index]
            if not segment or segment.lower() in {"missing", "na", "none"}:
                raise RuntimeError(
                    "Bitmap is offline; stage the reference records at JSOC and retry."
                )
            patch.update(
                url=urljoin(base_url, segment), file=f"{key}_{patch['HARPNUM']}.fits"
            )
            patches.append(patch)
        record = {
            "series": SERIES,
            "t_rec": t_rec,
            "query_url": url,
            "patches": patches,
        }
        manifest.write_text(json.dumps(record, indent=2))
    for patch in record["patches"]:
        destination = cache / patch["file"]
        if destination.exists():
            continue
        if offline:
            raise FileNotFoundError(f"Missing cached HARP bitmap: {destination}")
        with urlopen(patch["url"], timeout=60) as response:
            content = response.read()
        bitmap = read_bitmap(BytesIO(content))
        expected = (int(patch["CRSIZE2"]), int(patch["CRSIZE1"]))
        if bitmap.shape != expected:
            raise ValueError(
                f"Unexpected bitmap dimensions: {bitmap.shape} != {expected}"
            )
        temporary = destination.with_suffix(".part")
        temporary.write_bytes(content)
        temporary.replace(destination)
    return record


def header_from_mapping(values: dict) -> fits.Header:
    header = fits.Header()
    for key, value in values.items():
        if len(key) <= 8 and isinstance(value, (str, int, float)):
            header[key.upper()] = value
    return header


def tai_time(value: str) -> Time:
    """Parse the explicit JSOC TAI timestamp without a UTC reinterpretation."""
    date, clock, scale = value.split("_")
    if scale != "TAI":
        raise ValueError(f"Expected TAI timestamp: {value}")
    return Time(f"{date.replace('.', '-')}T{clock}", scale="tai")


def registration(
    metadata: dict, processed_geometry: dict | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map native HMI zero-based pixel centers onto the processed disk.

    Returns
    -------
    matrix : numpy.ndarray
        Native-to-processed linear transform, including fixed-radius scaling.
    native_center, target_center : numpy.ndarray
        Zero-based tangent-point coordinates in the two image planes.

    Notes
    -----
    Both planes must have zero-centered HPLN/HPLT TAN projections. Surya's
    RSUN_FIX rescales the disk after registration without changing CDELT.
    The effective processed angular pixel scale is therefore multiplied by
    RSUN_OBS / RSUN_FIX. No empirical fitting to detector or HARP identities is
    performed. When supplied, the cached disk measurement overrides the
    processed header's center and radius, which can be stale after resizing.
    This is image registration, not differential solar rotation.
    """
    native, target = [json.loads(metadata[key]) for key in ("meta_0", "meta_1")]
    for values in (native, target):
        if [values["ctype1"], values["ctype2"]] != ["HPLN-TAN", "HPLT-TAN"]:
            raise ValueError("Registration requires helioprojective TAN planes.")
        if not np.allclose([values["crval1"], values["crval2"]], 0):
            raise ValueError("Registration requires a shared zero tangent point.")
    original = WCS(header_from_mapping(native), naxis=2)
    processed = WCS(header_from_mapping(target), naxis=2)
    ratio = float(target["rsun_obs"]) / float(target["rsun_fix"])
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("Invalid observed/fixed solar radius.")
    matrix = np.linalg.solve(
        processed.pixel_scale_matrix * ratio, original.pixel_scale_matrix
    )
    target_center = processed.wcs.crpix - 1
    if processed_geometry is not None:
        measured_radius = float(processed_geometry["radius_px"])
        nominal_radius = float(target["rsun_fix"]) / (
            3600 * np.linalg.norm(processed.pixel_scale_matrix[:, 0])
        )
        target_center = np.array(
            [processed_geometry["cx"], processed_geometry["cy"]], dtype=float
        )
        if (
            measured_radius <= 0
            or not np.isfinite([*target_center, measured_radius]).all()
        ):
            raise ValueError("Invalid measured disk center or radius.")
        matrix *= measured_radius / nominal_radius
    return matrix, original.wcs.crpix - 1, target_center


def registered_labels(
    metadata: dict,
    record: dict,
    cache: Path,
    image_shape: tuple[int, int],
    processed_geometry: dict | None = None,
) -> np.ndarray:
    """Reproject patch membership by nearest neighbor; flag conflicts as -1."""
    matrix, native_center, target_center = registration(metadata, processed_geometry)
    inverse = np.linalg.inv(matrix)
    labels = np.zeros(image_shape, dtype=np.int32)
    source = json.loads(metadata["meta_0"])
    for patch in record["patches"]:
        if int(patch["QUALITY"], 0) != 0:
            raise ValueError(f"Reference QUALITY rejected for HARP {patch['HARPNUM']}.")
        if "t_obs" in source:
            delta = abs(
                (tai_time(patch["T_OBS"]) - tai_time(source["t_obs"])).to_value("sec")
            )
            if delta > 5:
                raise ValueError(
                    f"Reference observation differs from native HMI by {delta:.1f}s."
                )
        bitmap = read_bitmap(cache / patch["file"])
        membership = np.isfinite(bitmap) & (bitmap >= 33)
        height, width = membership.shape
        # Mharp's ad-hoc origin is in zero-based CCD coordinates, unlike FITS WCS.
        origin = np.array([float(patch["CRPIX1"]), float(patch["CRPIX2"])])
        corners = np.array(
            [
                [-0.5, -0.5],
                [width - 0.5, -0.5],
                [width - 0.5, height - 0.5],
                [-0.5, height - 0.5],
            ]
        )
        projected = (corners + origin - native_center) @ matrix.T + target_center
        low = np.maximum(np.floor(projected.min(axis=0)).astype(int) - 1, 0)
        high = np.minimum(
            np.ceil(projected.max(axis=0)).astype(int) + 2, image_shape[::-1]
        )
        if np.any(high <= low):
            continue
        yy, xx = np.mgrid[low[1] : high[1], low[0] : high[0]]
        points = np.stack([xx - target_center[0], yy - target_center[1]], axis=-1)
        patch_pixels = points @ inverse.T + native_center - origin
        sampled = map_coordinates(
            membership.astype(np.uint8),
            [patch_pixels[..., 1], patch_pixels[..., 0]],
            order=0,
            mode="constant",
            cval=0,
        ).astype(bool)
        region = labels[low[1] : high[1], low[0] : high[0]]
        harp = int(patch["HARPNUM"])
        conflict = sampled & (region != 0) & (region != harp)
        region[sampled & (region == 0)] = harp
        region[conflict] = -1
    return labels


def match_components(
    frame: dict,
    nodes: pd.DataFrame,
    labels: np.ndarray,
    min_coverage: float = 0.5,
    min_margin: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign identities independently per detection using overlap and margin."""
    components = (
        rasterize(
            [(item["geometry"], item["component_id"]) for item in frame["features"]],
            out_shape=labels.shape,
            transform=Affine.translation(-0.5, -0.5),
            dtype="int32",
        )
        if frame["features"]
        else np.zeros_like(labels)
    )
    harp_ids, sizes = np.unique(labels[labels > 0], return_counts=True)
    harp_areas = dict(zip(harp_ids, sizes))
    candidates, matches = [], []
    for node in nodes.itertuples():
        mask = components == node.component_id
        area = int(mask.sum())
        if area != int(node.area_px2):
            raise ValueError(f"Stale tracking/geometry artifacts for {node.node_id}.")
        ids, intersections = np.unique(labels[mask], return_counts=True)
        overlaps = sorted(
            [
                (int(count), int(harp))
                for harp, count in zip(ids, intersections)
                if harp > 0
            ],
            reverse=True,
        )
        for count, harp in overlaps:
            candidates.append(
                {
                    "node_id": node.node_id,
                    "harpnum": harp,
                    "intersection_px": count,
                    "detection_coverage": count / area,
                    "harp_coverage": count / int(harp_areas[harp]),
                    "iou": count / (area + int(harp_areas[harp]) - count),
                }
            )
        best_count, best_harp = overlaps[0] if overlaps else (0, None)
        coverage = best_count / area
        runner_up = overlaps[1][0] / area if len(overlaps) > 1 else 0.0
        conflict = int(np.count_nonzero(labels[mask] == -1))
        status = (
            "matched"
            if coverage >= min_coverage and coverage - runner_up >= min_margin
            else "ambiguous"
            if overlaps
            else "unmatched"
        )
        if conflict:
            status = "reference_conflict"
        matches.append(
            {
                "node_id": node.node_id,
                "harpnum": best_harp if status == "matched" else None,
                "best_harpnum": best_harp,
                "match_status": status,
                "detection_coverage": coverage,
                "runner_up_coverage": runner_up,
                "margin": coverage - runner_up,
                "conflict_px": conflict,
            }
        )
    return pd.DataFrame(matches), pd.DataFrame(
        candidates,
        columns=[
            "node_id",
            "harpnum",
            "intersection_px",
            "detection_coverage",
            "harp_coverage",
            "iou",
        ],
    )


def identity_tables(
    nodes: pd.DataFrame, events: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize segment purity and audit every selected association event."""
    indexed = nodes.set_index("node_id")
    tracks = []
    for track, group in nodes.groupby("track_id", sort=True):
        group = group.sort_values("frame")
        matched = group[group.match_status == "matched"]
        counts = matched.harpnum.value_counts()
        tracks.append(
            {
                "track_id": track,
                "detections": len(group),
                "matched": len(matched),
                "match_fraction": len(matched) / len(group),
                "dominant_harpnum": int(counts.index[0]) if len(counts) else None,
                "distinct_harps": len(counts),
                "purity": float(counts.iloc[0] / len(matched))
                if len(matched)
                else None,
                "start": group.timestamp.iloc[0],
                "end": group.timestamp.iloc[-1],
            }
        )
    audits = []
    for event in events.itertuples():
        if not event.parents or not event.children:
            continue
        members = indexed.loc[event.parents + event.children]
        resolved = members.match_status.eq("matched").all()
        harps = sorted({int(value) for value in members.harpnum.dropna()})
        status = (
            "unresolved"
            if not resolved
            else "same_harp"
            if len(harps) == 1
            else "cross_harp_review"
        )
        audits.append(
            {
                "event_id": event.event_id,
                "kind": event.kind,
                "parents": event.parents,
                "children": event.children,
                "parent_harps": [
                    None
                    if pd.isna(indexed.loc[node, "harpnum"])
                    else int(indexed.loc[node, "harpnum"])
                    for node in event.parents
                ],
                "child_harps": [
                    None
                    if pd.isna(indexed.loc[node, "harpnum"])
                    else int(indexed.loc[node, "harpnum"])
                    for node in event.children
                ],
                "identity_status": status,
            }
        )
    return pd.DataFrame(tracks), pd.DataFrame(audits)


def run_validation(
    tracking: Path,
    output: Path,
    base_url: str = "http://jsoc.stanford.edu",
    min_coverage: float = 0.5,
    min_margin: float = 0.2,
) -> dict[str, pd.DataFrame]:
    """Validate existing artifacts without rerunning or altering the tracker."""
    if not 0 < min_coverage <= 1 or not 0 <= min_margin <= 1:
        raise ValueError("Invalid matching thresholds.")
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "reference"
    inventory = pd.read_csv(tracking / "inventory.csv")
    nodes = pd.read_csv(tracking / "nodes.csv")
    events = pd.read_csv(tracking / "events.csv")
    for column in ("parents", "children"):
        events[column] = events[column].map(json.loads)
    coverage, matches, candidates = [], [], []
    for row in inventory.itertuples():
        if row.status != "ok":
            coverage.append(
                {
                    "frame": row.frame,
                    "timestamp": row.timestamp,
                    "status": row.status,
                    "reference_records": 0,
                }
            )
            continue
        stamp = pd.Timestamp(row.timestamp).strftime("%Y%m%d_%H%M")
        metadata = read_metadata(tracking / "los" / f"{stamp}.npz")
        frame = read_frame(tracking, row.timestamp)
        record = fetch_reference(metadata, cache, base_url)
        labels = registered_labels(
            metadata, record, cache, tuple(frame["shape"]), frame["geometry"]
        )
        selected = nodes[nodes.frame == row.frame]
        match, candidate = match_components(
            frame, selected, labels, min_coverage, min_margin
        )
        matches.append(match)
        candidates.append(candidate)
        coverage.append(
            {
                "frame": row.frame,
                "timestamp": row.timestamp,
                "status": "available" if record["patches"] else "no_reference_records",
                "reference_records": len(record["patches"]),
                "t_rec": record["t_rec"],
                "query_url": record["query_url"],
                "frame_signature": frame["signature"],
                "metadata_sha256": hashlib.sha256(
                    json.dumps(metadata, sort_keys=True).encode()
                ).hexdigest(),
                "conflict_px": int(np.count_nonzero(labels == -1)),
            }
        )
        print(
            f"Frame {row.frame}: {len(selected)} detections, {len(record['patches'])} reference HARPs",
            flush=True,
        )
    nodes = nodes.merge(
        pd.concat(matches, ignore_index=True), on="node_id", validate="one_to_one"
    )
    for column in ("harpnum", "best_harpnum"):
        nodes[column] = nodes[column].astype("Int64")
    tracks, audit = identity_tables(nodes, events)
    if "interpretation" in events:
        audit = audit.merge(
            events[["event_id", "interpretation", "grouped_continuation"]],
            on="event_id",
            validate="one_to_one",
        )
    tables = {
        "nodes": nodes,
        "overlap_candidates": pd.concat(candidates, ignore_index=True),
        "tracks": tracks,
        "events": audit,
        "reference_coverage": pd.DataFrame(coverage),
    }
    for name, table in tables.items():
        exported = table.copy()
        for column in exported:
            if exported[column].map(lambda value: isinstance(value, list)).any():
                exported[column] = exported[column].map(json.dumps)
        exported.to_csv(output / f"{name}.csv", index=False)
    provenance = {
        "series": SERIES,
        "base_url": base_url,
        "min_coverage": min_coverage,
        "min_margin": min_margin,
        "registration": "native meta_0 -> meta_1 orientation; measured processed center/radius; nearest neighbor",
        "membership": "bitmap >= 33",
        "input_sha256": {
            name: hashlib.sha256((tracking / name).read_bytes()).hexdigest()
            for name in ("nodes.csv", "events.csv", "inventory.csv")
        },
    }
    (output / "validation_config.json").write_text(json.dumps(provenance, indent=2))
    return tables


def plot_members(
    tracking: Path,
    output: Path,
    tables: dict[str, pd.DataFrame],
    node_ids: list[str],
    title: str,
) -> Figure:
    """Overlay all selected detected components and independently registered HARPs."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    selected = tables["nodes"].set_index("node_id").loc[node_ids]
    frames = sorted(selected.frame.unique())
    bounds = []
    for row in selected.itertuples():
        frame = read_frame(tracking, row.timestamp)
        feature = next(
            item
            for item in frame["features"]
            if item["component_id"] == row.component_id
        )
        bounds.append(shape(feature["geometry"]).bounds)
    low = np.min(np.array(bounds)[:, :2], axis=0) - 100
    high = np.max(np.array(bounds)[:, 2:], axis=0) + 100
    figure, axes = plt.subplots(
        1, len(frames), figsize=(5 * len(frames), 5), squeeze=False
    )
    config = json.loads((output / "validation_config.json").read_text())
    for ax, index in zip(axes[0], frames):
        members = selected[selected.frame == index]
        timestamp = members.timestamp.iloc[0]
        stamp = pd.Timestamp(timestamp).strftime("%Y%m%d_%H%M")
        path = tracking / "los" / f"{stamp}.npz"
        metadata = read_metadata(path)
        frame = read_frame(tracking, timestamp)
        record = fetch_reference(metadata, output / "reference", config["base_url"])
        labels = registered_labels(
            metadata,
            record,
            output / "reference",
            tuple(frame["shape"]),
            frame["geometry"],
        )
        with np.load(path, allow_pickle=False) as bundle:
            field = bundle["magnetogram"]
        x0, y0 = np.maximum(np.floor(low).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(high).astype(int), labels.shape[::-1])
        ax.imshow(
            field[y0:y1, x0:x1],
            origin="lower",
            extent=(x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5),
            cmap="gray",
            vmin=-200,
            vmax=200,
        )
        crop = labels[y0:y1, x0:x1]
        for harp in np.unique(crop[crop > 0]):
            ax.contour(
                np.arange(x0, x1),
                np.arange(y0, y1),
                crop == harp,
                levels=[0.5],
                colors="cyan",
                linewidths=1,
            )
            yy, xx = np.nonzero(crop == harp)
            ax.text(
                x0 + np.median(xx),
                y0 + np.median(yy),
                f"H{harp}",
                color="cyan",
                fontsize=8,
            )
        for row in members.itertuples():
            polygon = shape(
                next(
                    item["geometry"]
                    for item in frame["features"]
                    if item["component_id"] == row.component_id
                )
            )
            parts = polygon.geoms if hasattr(polygon, "geoms") else [polygon]
            for part in parts:
                for ring in (part.exterior, *part.interiors):
                    coords = np.asarray(ring.coords)
                    ax.plot(coords[:, 0], coords[:, 1], color="orange", linewidth=1)
            identity = (
                f"H{row.harpnum}" if row.match_status == "matched" else row.match_status
            )
            track_label = f"T{row.track_id}"
            if hasattr(row, "ar_id"):
                track_label = (
                    f"A{int(row.ar_id)} ({track_label})"
                    if pd.notna(row.ar_id)
                    else f"unresolved AR blend ({track_label})"
                )
            ax.text(
                polygon.centroid.x,
                polygon.centroid.y,
                f"{track_label} / {identity}",
                color="orange",
                fontsize=8,
            )
        ax.set(
            xlim=(low[0], high[0]),
            ylim=(low[1], high[1]),
            title=pd.Timestamp(timestamp).strftime("%Y-%m-%d %H:%M (schedule)"),
            aspect="equal",
        )
    figure.suptitle(title)
    figure.legend(
        handles=[
            Line2D([], [], color="orange", label="detected component / track segment"),
            Line2D([], [], color="cyan", label="Registered definitive HARP membership"),
        ],
        loc="lower center",
        ncol=2,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.94))
    return figure
