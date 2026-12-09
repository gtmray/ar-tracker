"""Associate component footprints with NOAA SRS identities and assess branches."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from shapely.geometry import Point, Polygon

from ar_tracker.geometry.disk_grid import DiskGrid
from ar_tracker.geometry.solar_rotation import howard_rate
from ar_tracker.tracking.temporal import ARFrame

SRS_ARCHIVE = (
    "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/"
    "daily_reports/solar_region_summaries"
)


@dataclass(frozen=True)
class NOAAMatchSettings:
    """Explicit, exploratory spatial gates for daily NOAA position reports."""

    latitude_padding_deg: float = 5.0
    longitude_padding_deg: float = 3.0
    min_component_coverage: float = 0.25
    max_abs_longitude_deg: float = 85.0

    def __post_init__(self) -> None:
        for name in ("latitude_padding_deg", "longitude_padding_deg"):
            if (
                not np.isfinite(getattr(self, name))
                or not 0 < getattr(self, name) < 30
            ):
                raise ValueError(f"{name} must be between 0 and 30 degrees.")
        if not 0 < self.min_component_coverage <= 1:
            raise ValueError("min_component_coverage must be in (0, 1].")
        if not 0 < self.max_abs_longitude_deg < 90:
            raise ValueError("max_abs_longitude_deg must be in (0, 90).")


def srs_url(day: pd.Timestamp) -> str:
    """Return the official archive URL for one report's issue date."""
    return f"{SRS_ARCHIVE}/{day:%Y/%m/%Y%m%d}SRS.txt"


def parse_srs(
    text: str, *, number_offset: int = 10000, source_url: str = ""
) -> pd.DataFrame:
    """Parse reported sunspot/plage regions, excluding predicted returns.

    Parameters
    ----------
    text : str
        Original NOAA Solar Region Summary, including its issue/validity lines.
    number_offset : int, optional
        Prefix for truncated four-digit NOAA numbers. The default is appropriate
        for the 2014 experiment; use zero for reports before the 10,000 rollover.
        Already complete numbers are preserved.
    source_url : str, optional
        Archive URL retained in each parsed row.

    Returns
    -------
    pandas.DataFrame
        Catalog positions, longitudinal extents, validity, and provenance.

    Notes
    -----
    SRS positions are valid at the preceding day's 2400 UTC, not the issue
    time. Part IA includes numbered plages without spots; Part II lists
    predicted returns and is deliberately excluded. Reported longitudes may
    extend beyond the visible limb; visibility is checked after propagation
    by ``project_regions``, rather than while parsing the catalog.
    """
    issue = re.search(r":Issued:\s+(\d{4} \w{3} \d{1,2} \d{4}) UTC", text)
    if issue is None or "Joint USAF/NOAA Solar Region Summary" not in text:
        raise ValueError("Not a NOAA Solar Region Summary.")
    if (
        type(number_offset) is not int
        or number_offset < 0
        or number_offset % 10000
    ):
        raise ValueError(
            "number_offset must be a nonnegative multiple of 10000."
        )
    issued = pd.to_datetime(issue[1], format="%Y %b %d %H%M", utc=True)
    valid = issued.normalize()
    previous_day = (valid - pd.Timedelta(days=1)).day
    records = []
    section = None
    seen = set()
    for line in text.splitlines():
        header = re.match(r"(I\.|IA\.|II\.)\s", line)
        if header:
            section = header[1]
            if section == "II.":
                break
            seen.add(section)
            if not re.search(
                rf"Locations Valid at {previous_day:02d}/2400Z", line
            ):
                raise ValueError(f"Unsupported SRS location validity: {line}")
            continue
        if section not in {"I.", "IA."}:
            continue
        fields = line.split()
        if not fields or not fields[0].isdigit():
            continue
        if len(fields) < (8 if section == "I." else 3):
            raise ValueError(f"Malformed SRS region: {line}")
        location = re.fullmatch(r"([NS])(\d{2})([EW])(\d{2,3})", fields[1])
        if location is None:
            raise ValueError(f"Malformed SRS region: {line}")
        latitude = int(location[2]) * (1 if location[1] == "N" else -1)
        longitude = int(location[4]) * (1 if location[3] == "W" else -1)
        if abs(latitude) > 90 or abs(longitude) > 180:
            raise ValueError(f"Invalid SRS location: {line}")
        number = int(fields[0])
        records.append(
            {
                "noaa_id": (
                    number + number_offset if len(fields[0]) == 4 else number
                ),
                "latitude_deg": latitude,
                "stonyhurst_deg": longitude,
                "carrington_deg": int(fields[2]),
                "longitude_extent_deg": (
                    int(fields[5]) if section == "I." else 0
                ),
                "section": section,
                "issued_at": issued.isoformat(),
                "valid_at": valid.isoformat(),
                "report_url": source_url,
            }
        )
    if seen != {"I.", "IA."}:
        raise ValueError("SRS must contain both visible-region sections.")
    columns = [
        "noaa_id",
        "latitude_deg",
        "stonyhurst_deg",
        "carrington_deg",
        "longitude_extent_deg",
        "section",
        "issued_at",
        "valid_at",
        "report_url",
    ]
    table = pd.DataFrame(records, columns=columns)
    if table.noaa_id.duplicated().any():
        raise ValueError("Duplicate NOAA region numbers in one SRS report.")
    table.attrs.update(
        issued_at=issued.isoformat(), valid_at=valid.isoformat()
    )
    return table


def project_regions(
    catalog: pd.DataFrame,
    geometry: DiskGrid,
    observed_at: str,
    settings: NOAAMatchSettings,
) -> list[dict[str, Any]]:
    """Rotate same-day SRS positions and project explicit search envelopes.

    These envelopes are association gates, not NOAA masks. Latitude padding
    and half the reported longitudinal extent plus padding define each gate.
    Howard rotation and the mean synodic correction match the component tracker.
    """
    observed = pd.Timestamp(observed_at)
    if observed.tzinfo is None:
        raise ValueError("Observation timestamps must include a timezone.")
    regions = []
    for row in catalog.itertuples():
        age_hours = (
            observed - pd.Timestamp(row.valid_at)
        ).total_seconds() / 3600
        if not 0 <= age_hours < 24:
            raise ValueError(
                "SRS positions must be valid within the preceding 24 hours."
            )
        latitude = float(row.latitude_deg)
        rate = howard_rate(latitude, frame_time="synodic")
        longitude = row.stonyhurst_deg + rate * age_hours / 24
        if abs(longitude) > settings.max_abs_longitude_deg:
            continue
        half_width = (
            row.longitude_extent_deg / 2 + settings.longitude_padding_deg
        )
        lo, hi = np.clip(
            [longitude - half_width, longitude + half_width], -89.9, 89.9
        )
        bottom, top = np.clip(
            [
                latitude - settings.latitude_padding_deg,
                latitude + settings.latitude_padding_deg,
            ],
            -89.9,
            89.9,
        )
        latitudes = np.concatenate(
            [
                np.full(17, bottom),
                np.linspace(bottom, top, 17),
                np.full(17, top),
                np.linspace(top, bottom, 17),
            ]
        )
        longitudes = np.concatenate(
            [
                np.linspace(lo, hi, 17),
                np.full(17, hi),
                np.linspace(hi, lo, 17),
                np.full(17, lo),
            ]
        )
        coordinates = SkyCoord(
            np.append(longitudes, longitude) * u.deg,
            np.append(latitudes, latitude) * u.deg,
            frame=geometry.coordinate_frame,
        )
        projected_x, projected_y = geometry.world_to_pixel(coordinates)
        if not np.isfinite([projected_x, projected_y]).all():
            continue
        x, y = projected_x[:-1], projected_y[:-1]
        cx, cy = projected_x[-1], projected_y[-1]
        regions.append(
            {
                "noaa_id": int(row.noaa_id),
                "envelope": Polygon(np.column_stack([x, y])),
                "center": Point(float(cx), float(cy)),
                "age_hours": age_hours,
                "issued_at": row.issued_at,
                "valid_at": row.valid_at,
                "report_url": row.report_url,
            }
        )
    return regions


def match_frame(
    frame: ARFrame, catalog: pd.DataFrame, settings: NOAAMatchSettings
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Assign NOAA identity sets conservatively and retain every spatial candidate.

    Multiple envelopes are ambiguous unless the component covers every candidate
    catalog center. Such a detection is a blend retaining all NOAA identities.
    Matching never borrows an identity from component topology or local AR IDs.
    """
    if frame.geometry is None:
        raise ValueError("NOAA matching requires measured disk geometry.")
    regions = project_regions(
        catalog, frame.geometry, frame.observed_utc, settings
    )
    matched, evidence = [], []
    for detection in frame.detections:
        candidates = []
        for region in regions:
            coverage = (
                detection.polygon.intersection(region["envelope"]).area
                / detection.polygon.area
            )
            if coverage <= 0:
                continue
            candidate = {
                "node_id": detection.node_id,
                "noaa_id": region["noaa_id"],
                "component_coverage": coverage,
                "passes_coverage_gate": coverage
                >= settings.min_component_coverage,
                "contains_catalog_center": detection.polygon.covers(
                    region["center"]
                ),
                "catalog_x_px": region["center"].x,
                "catalog_y_px": region["center"].y,
                "report_url": region["report_url"],
                "issued_at": region["issued_at"],
                "valid_at": region["valid_at"],
                "report_age_hours": region["age_hours"],
            }
            evidence.append(candidate)
            if candidate["passes_coverage_gate"]:
                candidates.append(candidate)
        status = (
            "unmatched"
            if not candidates
            else (
                "matched"
                if len(candidates) == 1
                else (
                    "blended"
                    if all(
                        row["contains_catalog_center"] for row in candidates
                    )
                    else "ambiguous"
                )
            )
        )
        matched.append(
            {
                "node_id": detection.node_id,
                "noaa_ids": (
                    sorted(row["noaa_id"] for row in candidates)
                    if status in {"matched", "blended"}
                    else []
                ),
                "noaa_match_status": status,
            }
        )
    return matched, evidence


def branch_decision(
    component_kind: str,
    parent_ids: list[list[int]],
    child_ids: list[list[int]],
) -> str:
    """Decide a catalog split/merge using complete, conserved NOAA identity sets.

    A split separates a blend into disjoint NOAA sets; a merge blends disjoint
    sets. Same-number fragmentation/reconnection never counts as an AR branch.
    New, missing, overlapping, or conflicting identities remain unresolved.
    These decisions describe catalog identity separation/blending, not physical
    creation, destruction, or magnetic reconnection.
    """
    if component_kind not in {"split", "merge"}:
        raise ValueError("Expected a component split or merge.")
    expected = (
        len(parent_ids) == 1 and len(child_ids) >= 2
        if component_kind == "split"
        else len(parent_ids) >= 2 and len(child_ids) == 1
    )
    if not expected or not all(parent_ids + child_ids):
        return "unresolved_noaa"
    parents = set().union(*map(set, parent_ids))
    children = set().union(*map(set, child_ids))
    if parents != children:
        return "unresolved_noaa_change"
    if len(parents) == 1:
        return (
            "same_noaa_fragmentation"
            if component_kind == "split"
            else "same_noaa_reconnection"
        )
    branches = child_ids if component_kind == "split" else parent_ids
    disjoint = sum(len(set(ids)) for ids in branches) == len(parents)
    return f"noaa_{component_kind}" if disjoint else "unresolved_noaa_overlap"


def assess_events(nodes: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Make NOAA decisions authoritative while retaining raw component evidence."""
    identities = nodes.set_index("node_id").noaa_ids.to_dict()
    result = events.rename(
        columns={
            "kind": "component_kind",
            "interpretation": "component_interpretation",
        }
    ).copy()
    decisions, parent_sets, child_sets = [], [], []
    for event in result.itertuples():
        parents = [identities[node] for node in event.parents]
        children = [identities[node] for node in event.children]
        parent_union = sorted(
            {number for group in parents for number in group}
        )
        child_union = sorted(
            {number for group in children for number in group}
        )
        parent_sets.append(parent_union)
        child_sets.append(child_union)
        if event.component_kind in {"split", "merge"}:
            decision = branch_decision(event.component_kind, parents, children)
        elif not all(parents + children):
            decision = "unresolved_noaa"
        elif parents and children:
            decision = (
                "same_noaa_continuation"
                if parent_union == child_union
                else "unresolved_noaa_change"
            )
        else:
            decision = f"noaa_{event.component_kind}"
        decisions.append(decision)
    result["decision"] = decisions
    result["parent_noaa_ids"] = parent_sets
    result["child_noaa_ids"] = child_sets
    result["noaa_split"] = result.decision.eq("noaa_split")
    result["noaa_merge"] = result.decision.eq("noaa_merge")
    return result
