"""Persistent NOAA count transitions along independently tracked HARP histories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from astropy.coordinates import angular_separation

from ar_tracker.geometry.solar_rotation import howard_rate


@dataclass(frozen=True)
class TransitionSettings:
    """Evidence required on each side of a NOAA-defined split or merge."""

    min_observations: int = 3
    min_reports: int = 2
    min_duration_hours: float = 6.0
    max_gap_hours: float = 3.0
    max_position_error_deg: float = 5.0

    def __post_init__(self) -> None:
        for name in ("min_observations", "min_reports"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 2:
                raise ValueError(f"{name} must be an integer >= 2.")
        for name in ("min_duration_hours", "max_gap_hours", "max_position_error_deg"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")


def position_error(before: Any, after: Any) -> float:
    """Return centroid angular error after Howard differential rotation."""
    days = (
        pd.Timestamp(after.observed_utc) - pd.Timestamp(before.observed_utc)
    ).total_seconds() / 86400
    lat1, lat2 = np.deg2rad([before.latitude_deg, after.latitude_deg])
    lon1, lon2 = np.deg2rad([before.longitude_deg, after.longitude_deg])
    rate = howard_rate(before.latitude_deg, frame_time="synodic")
    predicted = lon1 + np.deg2rad(rate) * days
    return float(np.rad2deg(angular_separation(predicted, lat1, lon2, lat2)))


def _state(rows: list[Any], settings: TransitionSettings) -> dict[str, Any]:
    first, last = rows[0], rows[-1]
    hours = (
        pd.Timestamp(last.observed_utc) - pd.Timestamp(first.observed_utc)
    ).total_seconds() / 3600
    reports = {row.srs_valid_at for row in rows if pd.notna(row.srs_valid_at)}
    return {
        "first": first,
        "last": last,
        "ids": sorted(set(first.noaa_ids)),
        "observations": len(rows),
        "reports": len(reports),
        "duration_hours": hours,
        "supported": first.noaa_status == "resolved"
        and len(rows) >= settings.min_observations
        and len(reports) >= settings.min_reports
        and hours >= settings.min_duration_hours,
    }


def include_harp_absences(
    observations: pd.DataFrame, inventory: pd.DataFrame
) -> pd.DataFrame:
    """Make HARP absence in valid exposures explicit inside each track's span.

    Short gaps caused by missing/rejected exposures remain bounded by the gap
    gate. A HARP missing from an otherwise valid image is an unknown identity
    state and must interrupt NOAA evidence rather than silently bridge it.
    """
    added = []
    valid = inventory[inventory.status == "ok"].set_index("frame")
    for number, history in observations.groupby("harpnum", sort=True):
        inside = valid.loc[
            (valid.index >= history.frame.min()) & (valid.index <= history.frame.max())
        ]
        absent = inside.index.difference(history.frame)
        for frame in absent:
            record = {name: np.nan for name in observations.columns}
            record.update(
                frame=int(frame), timestamp=inside.loc[frame, "timestamp"],
                observed_utc=inside.loc[frame, "timestamp"], harpnum=int(number),
                noaa_ids=[], noaa_status="harp_absent", area_px2=0,
            )
            added.append(record)
    if not added:
        return observations
    return pd.concat([observations, pd.DataFrame(added)], ignore_index=True).sort_values(
        ["frame", "harpnum"], ignore_index=True
    )


def find_transitions(
    observations: pd.DataFrame, settings: TransitionSettings | None = None
) -> pd.DataFrame:
    """Decide persistent one-to-two/two-to-one NOAA transitions per HARP.

    Parameters
    ----------
    observations : pandas.DataFrame
        Per-exposure HARP identities, NOAA sets/status, actual UTC timestamps,
        SRS validity dates, and heliographic centroid coordinates.
    settings : TransitionSettings, optional
        Independent report, duration, observation, and spatial continuity gates.

    Returns
    -------
    pandas.DataFrame
        Every observed state change, evidence on both sides, bounded transition
        interval, decision, and an explicit reason for abstention.

    Notes
    -----
    An initial two-number state is not a split. Missing/ambiguous associations,
    excessive gaps, number replacement, and changes beyond one/two stay
    unresolved. No HARP identity changes or mask topology define these events.
    Confirmed labels mean NOAA-defined transitions, not physical confirmations.
    """
    settings = settings or TransitionSettings()
    required = {
        "harpnum", "frame", "observed_utc", "noaa_ids", "noaa_status",
        "srs_valid_at", "latitude_deg", "longitude_deg",
    }
    if not required.issubset(observations):
        raise ValueError(f"Missing transition inputs: {sorted(required - set(observations))}")
    records = []
    for harpnum, history in observations.groupby("harpnum", sort=True):
        history = history.sort_values("frame")
        if history.frame.duplicated().any():
            raise ValueError(f"Duplicate observations for HARP {harpnum}.")
        groups: list[list[Any]] = []
        for row in history.itertuples():
            if not groups:
                groups.append([row])
                continue
            previous = groups[-1][-1]
            gap = (
                pd.Timestamp(row.observed_utc) - pd.Timestamp(previous.observed_utc)
            ).total_seconds() / 3600
            if gap <= 0:
                raise ValueError("HARP observation timestamps must increase.")
            same_state = (
                set(row.noaa_ids) == set(previous.noaa_ids)
                and row.noaa_status == previous.noaa_status
                and gap <= settings.max_gap_hours
            )
            if same_state:
                groups[-1].append(row)
            else:
                groups.append([row])
        states = [_state(group, settings) for group in groups]
        for before, after in zip(states, states[1:]):
            old, new = before["ids"], after["ids"]
            first, last = before["last"], after["first"]
            gap = (
                pd.Timestamp(last.observed_utc) - pd.Timestamp(first.observed_utc)
            ).total_seconds() / 3600
            if old == new and (not old or first.noaa_status == last.noaa_status):
                continue
            error = position_error(first, last)
            candidate = (
                "noaa_split" if len(old) == 1 and len(new) == 2
                else "noaa_merge" if len(old) == 2 and len(new) == 1
                else "noaa_identity_change"
            )
            retains_identity = (
                set(old) < set(new) if candidate == "noaa_split"
                else set(new) < set(old) if candidate == "noaa_merge"
                else False
            )
            if first.noaa_status != "resolved" or last.noaa_status != "resolved":
                decision, reason = "unresolved", "missing_or_ambiguous_noaa"
            elif gap > settings.max_gap_hours:
                decision, reason = "unresolved", "observation_gap"
            elif not np.isfinite(error) or error > settings.max_position_error_deg:
                decision, reason = "unresolved", "spatial_discontinuity"
            elif candidate == "noaa_identity_change" or not retains_identity:
                decision, reason = "unresolved", "unsupported_count_or_identity_replacement"
            elif not before["supported"] or not after["supported"]:
                decision, reason = "pending", "insufficient_persistence"
            else:
                decision, reason = candidate, "persistent_noaa_count_transition"
            records.append({
                "event_id": len(records), "harpnum": int(harpnum),
                "candidate": candidate, "decision": decision, "reason": reason,
                "before_noaa_ids": old, "after_noaa_ids": new,
                "before_frame": int(first.frame), "after_frame": int(last.frame),
                "transition_start": first.observed_utc,
                "transition_end": last.observed_utc,
                "before_observations": before["observations"],
                "after_observations": after["observations"],
                "before_reports": before["reports"], "after_reports": after["reports"],
                "before_duration_hours": before["duration_hours"],
                "after_duration_hours": after["duration_hours"],
                "gap_hours": gap, "position_error_deg": error,
            })
    return pd.DataFrame(records, columns=[
        "event_id", "harpnum", "candidate", "decision", "reason",
        "before_noaa_ids", "after_noaa_ids", "before_frame", "after_frame",
        "transition_start", "transition_end", "before_observations", "after_observations",
        "before_reports", "after_reports", "before_duration_hours", "after_duration_hours",
        "gap_hours", "position_error_deg",
    ])
