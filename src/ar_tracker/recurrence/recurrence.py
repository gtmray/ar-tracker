"""Conservative, auditable associations between observed solar disk passages."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.signal import correlate

from ar_tracker.geometry.solar_rotation import (
    CARRINGTON_DEG_PER_DAY as CARRINGTON_DEG_PER_DAY,
    CARRINGTON_SYNODIC_DEG_PER_DAY,
    carrington_rate as carrington_rate,
)


@dataclass(frozen=True)
class RecurrenceSettings:
    """Exploratory evidence thresholds; scores are not probabilities."""

    min_observations: int = 3
    return_wait_days: float = 7.0
    reliable_longitude_deg: float = 55.0
    boundary_longitude_deg: float = 50.0
    min_gap_days: float = 8.0
    max_gap_days: float = 40.0
    max_longitude_error_deg: float = 12.0
    max_latitude_error_deg: float = 6.0
    position_floor_deg: float = 1.0
    rotation_uncertainty_deg_day: float = 0.15
    latitude_uncertainty_deg_day: float = 0.03
    max_rotation_residual_deg_day: float = 0.5
    min_rotation_fit_days: float = 5.0
    min_magnetic_similarity: float = 0.50
    min_polarity_cosine: float = 0.50
    min_score: float = 0.70
    min_margin: float = 0.10
    max_flux_growth: float = 3.0
    grid_step_deg: float = 0.5
    grid_half_width_deg: float = 20.0
    smoothing_deg: float = 1.0
    max_magnetic_shift_deg: float = 5.0
    field_threshold_gauss: float = 50.0
    min_polarity_fraction: float = 0.08

    def __post_init__(self) -> None:
        values = list(vars(self).values())
        positive = [
            value
            for name, value in vars(self).items()
            if name != "max_magnetic_shift_deg"
        ]
        if (
            not np.isfinite(values).all()
            or min(positive) <= 0
            or self.max_magnetic_shift_deg < 0
        ):
            raise ValueError("Recurrence settings must be positive and finite.")
        if (
            self.min_observations < 3
            or int(self.min_observations) != self.min_observations
        ):
            raise ValueError("At least three observations are required.")
        if not self.min_gap_days < self.max_gap_days:
            raise ValueError("Invalid recurrence time window.")
        if not 0 < self.boundary_longitude_deg <= self.reliable_longitude_deg < 80:
            raise ValueError("Invalid reliable/boundary longitude limits.")
        for value in (
            self.min_magnetic_similarity,
            self.min_polarity_cosine,
            self.min_score,
            self.min_margin,
            self.min_polarity_fraction,
        ):
            if value > 1:
                raise ValueError("Evidence thresholds must not exceed one.")
        if not np.isclose(
            2 * self.grid_half_width_deg / self.grid_step_deg,
            round(2 * self.grid_half_width_deg / self.grid_step_deg),
        ):
            raise ValueError("Grid width must contain an integer number of cells.")
        if self.min_polarity_fraction > 0.5 or self.max_flux_growth < 1:
            raise ValueError("Invalid bipolar fraction or flux-growth limit.")


@dataclass(frozen=True)
class MagneticObservation:
    """One measured AR grouping; magnetic maps use local heliographic degrees."""

    passage_id: str
    node_ids: tuple[str, ...]
    timestamp: str
    latitude_deg: float
    carrington_deg: float
    stonyhurst_deg: float
    observer_carrington_deg: float
    mu: float
    positive_flux_mx_proxy: float
    negative_flux_mx_proxy: float
    positive_centroid: tuple[float, float]
    negative_centroid: tuple[float, float]
    reliable: bool
    magnetic_map: np.ndarray


@dataclass(frozen=True)
class Passage:
    """A disk-passage hypothesis with a fitted rotation rate and observed endpoints."""

    passage_id: str
    observations: tuple[MagneticObservation, ...]
    reference_time: str
    latitude_deg: float
    carrington_deg: float
    rotation_residual_deg_day: float
    rate_uncertainty_deg_day: float
    position_scatter_deg: float
    departure_evidence: bool
    arrival_evidence: bool


def wrap_degrees(angle: np.ndarray | float) -> np.ndarray | float:
    """Return signed circular differences, including across zero longitude."""
    return (angle + 180) % 360 - 180


def elapsed_days(start: str, end: str) -> float:
    return (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 86400


def build_passages(
    observations: list[MagneticObservation], settings: RecurrenceSettings
) -> list[Passage]:
    """Fit trusted positions; preserve censoring instead of inventing limb exits."""
    grouped: dict[str, list[MagneticObservation]] = {}
    for observation in observations:
        grouped.setdefault(observation.passage_id, []).append(observation)
    passages = []
    for identifier, group in sorted(grouped.items()):
        group.sort(key=lambda item: pd.Timestamp(item.timestamp))
        if len({pd.Timestamp(item.timestamp) for item in group}) != len(group):
            raise ValueError(f"Duplicate observation times in passage {identifier}.")
        if any(pd.Timestamp(item.timestamp).tzinfo is None for item in group):
            raise ValueError("Observation timestamps must include a timezone.")
        if any(
            not np.isfinite(
                [
                    item.latitude_deg,
                    item.carrington_deg,
                    item.stonyhurst_deg,
                    item.observer_carrington_deg,
                    item.mu,
                ]
            ).all()
            for item in group
        ):
            raise ValueError("Passage positions and observer metadata must be finite.")
        for item in group:
            if abs(item.latitude_deg) > 90 or not 0 < item.mu <= 1:
                raise ValueError("Invalid heliographic latitude or viewing angle.")
            if item.reliable and (
                not np.isfinite(
                    [
                        *item.positive_centroid,
                        *item.negative_centroid,
                        item.positive_flux_mx_proxy,
                        item.negative_flux_mx_proxy,
                    ]
                ).all()
                or min(item.positive_flux_mx_proxy, item.negative_flux_mx_proxy) <= 0
                or not np.isfinite(item.magnetic_map).all()
                or np.any(item.magnetic_map < 0)
            ):
                raise ValueError(
                    "Reliable observations require finite bipolar magnetic evidence."
                )
        trusted = [item for item in group if item.reliable]
        selected = trusted or group
        reference = selected[-1].timestamp
        latitude = float(np.median([item.latitude_deg for item in selected]))
        times = np.array([elapsed_days(reference, item.timestamp) for item in selected])
        longitude = np.rad2deg(
            np.unwrap(np.deg2rad([item.carrington_deg for item in selected]))
        )
        residual = longitude - carrington_rate(latitude) * times
        rate = 0.0
        if (
            len(selected) >= settings.min_observations
            and np.ptp(times) >= settings.min_rotation_fit_days
        ):
            rate = float(
                np.clip(
                    np.polyfit(times, residual, 1)[0],
                    -settings.max_rotation_residual_deg_day,
                    settings.max_rotation_residual_deg_day,
                )
            )
        anchor = float(np.median(residual - rate * times))
        errors = wrap_degrees(
            longitude - anchor - (carrington_rate(latitude) + rate) * times
        )
        scatter = max(
            settings.position_floor_deg,
            float(1.4826 * np.median(np.abs(errors - np.median(errors)))),
        )
        rate_error = max(
            settings.rotation_uncertainty_deg_day,
            scatter / max(float(np.ptp(times)), 1),
        )
        # An observed west/east trajectory is evidence of expected departure/arrival,
        # not a claim that the actual limb crossing was observed.
        departure = (
            len(group) >= 2
            and group[-1].stonyhurst_deg >= settings.boundary_longitude_deg
            and group[-1].stonyhurst_deg > group[-2].stonyhurst_deg
        )
        arrival = (
            len(group) >= 2
            and group[0].stonyhurst_deg <= -settings.boundary_longitude_deg
            and group[1].stonyhurst_deg > group[0].stonyhurst_deg
        )
        passages.append(
            Passage(
                identifier,
                tuple(group),
                reference,
                latitude,
                anchor % 360,
                rate,
                rate_error,
                scatter,
                departure,
                arrival,
            )
        )
    return sorted(
        passages,
        key=lambda item: (
            pd.Timestamp(item.observations[0].timestamp),
            item.passage_id,
        ),
    )


def predict_position(
    passage: Passage, timestamp: str, settings: RecurrenceSettings
) -> dict[str, float]:
    """Propagate a surface position through the far side, with growing uncertainty."""
    days = elapsed_days(passage.reference_time, timestamp)
    return {
        "latitude_deg": passage.latitude_deg,
        "carrington_deg": float(
            (
                passage.carrington_deg
                + (
                    carrington_rate(passage.latitude_deg)
                    + passage.rotation_residual_deg_day
                )
                * days
            )
            % 360
        ),
        "longitude_sigma_deg": float(
            np.hypot(
                passage.position_scatter_deg,
                passage.rate_uncertainty_deg_day * abs(days),
            )
        ),
        "latitude_sigma_deg": float(
            np.hypot(
                settings.position_floor_deg,
                settings.latitude_uncertainty_deg_day * abs(days),
            )
        ),
    }


def advect_magnetic_map(
    observation: MagneticObservation, target_time: str, settings: RecurrenceSettings
) -> np.ndarray:
    """Shear signed maps by latitude-dependent rotation, retaining polarity signs."""
    data = observation.magnetic_map
    yy, xx = np.indices(data.shape[1:], dtype=float)
    shear = magnetic_shear_pixels_per_day(
        observation.latitude_deg, data.shape[1], settings
    )[:, None] * elapsed_days(observation.timestamp, target_time)
    return np.stack(
        [
            map_coordinates(plane, [yy, xx - shear], order=1, mode="constant", cval=0)
            for plane in data
        ]
    )


def magnetic_shear_pixels_per_day(
    latitude_deg: float, rows: int, settings: RecurrenceSettings
) -> np.ndarray:
    """Return each magnetic-map row's shear relative to its central latitude."""
    latitude = (
        latitude_deg
        + (np.arange(rows) + 0.5) * settings.grid_step_deg
        - settings.grid_half_width_deg
    )
    return (
        (carrington_rate(latitude) - carrington_rate(latitude_deg))
        * np.cos(np.deg2rad(latitude_deg))
        / settings.grid_step_deg
    )


def _polarity_vector(observation: MagneticObservation, target_time: str) -> np.ndarray:
    points = []
    for latitude, longitude in (
        observation.positive_centroid,
        observation.negative_centroid,
    ):
        points.append(
            (
                latitude,
                longitude
                + carrington_rate(latitude)
                * elapsed_days(observation.timestamp, target_time),
            )
        )
    return np.array(
        [
            wrap_degrees(points[0][1] - points[1][1])
            * np.cos(np.deg2rad(observation.latitude_deg)),
            points[0][0] - points[1][0],
        ]
    )


def magnetic_evidence(
    old: Passage, new: Passage, settings: RecurrenceSettings
) -> dict[str, float | int]:
    """Compare up to three central-meridian prototypes on each observed passage."""
    before = sorted(
        (o for o in old.observations if o.reliable), key=lambda o: abs(o.stonyhurst_deg)
    )[:3]
    after = sorted(
        (o for o in new.observations if o.reliable), key=lambda o: abs(o.stonyhurst_deg)
    )[:3]
    similarities, zero_shift, shifts, alignments, ratios = [], [], [], [], []
    positive_similarity, negative_similarity = [], []
    for first, second in product(before, after):
        a = advect_magnetic_map(first, second.timestamp, settings)
        b = second.magnetic_map
        sigma = settings.smoothing_deg / settings.grid_step_deg
        a = gaussian_filter(a, sigma=(0, sigma, sigma))
        b = gaussian_filter(b, sigma=(0, sigma, sigma))
        denominators = np.linalg.norm(a, axis=(1, 2)) * np.linalg.norm(b, axis=(1, 2))
        direct = float(
            np.mean(
                np.divide(
                    np.sum(a * b, axis=(1, 2)),
                    denominators,
                    out=np.zeros(2),
                    where=denominators > 0,
                )
            )
        )
        zero_shift.append(direct)
        prediction = predict_position(old, second.timestamp, settings)
        limit = settings.max_magnetic_shift_deg
        longitude_limit = min(
            limit,
            np.hypot(prediction["longitude_sigma_deg"], settings.position_floor_deg)
            * np.cos(np.deg2rad(second.latitude_deg)),
        )
        latitude_limit = min(
            limit,
            np.hypot(prediction["latitude_sigma_deg"], settings.position_floor_deg),
        )
        correlations = np.stack(
            [
                correlate(target, source, mode="full", method="fft") / norm
                if norm > 0
                else np.zeros((2 * a.shape[1] - 1, 2 * a.shape[2] - 1))
                for source, target, norm in zip(a, b, denominators, strict=True)
            ]
        )
        cross = correlations.mean(axis=0)
        yy, xx = np.indices(cross.shape)
        dx = (xx - a.shape[2] + 1) * settings.grid_step_deg
        dy = (yy - a.shape[1] + 1) * settings.grid_step_deg
        admissible = (
            (dx**2 + dy**2 <= limit**2)
            & (np.abs(dx) <= longitude_limit)
            & (np.abs(dy) <= latitude_limit)
        )
        cross = np.where(admissible, cross, -np.inf)
        best = np.unravel_index(np.argmax(cross), cross.shape)
        similarities.append(float(np.clip(cross[best], 0, 1)))
        positive_similarity.append(float(np.clip(correlations[0][best], 0, 1)))
        negative_similarity.append(float(np.clip(correlations[1][best], 0, 1)))
        shifts.append((float(dx[best]), float(dy[best])))
        v, w = (
            _polarity_vector(first, second.timestamp),
            _polarity_vector(second, second.timestamp),
        )
        norm = np.linalg.norm(v) * np.linalg.norm(w)
        alignments.append(float(np.clip(np.dot(v, w) / norm, -1, 1)) if norm else -1.0)
        ratios.append(
            (second.positive_flux_mx_proxy + second.negative_flux_mx_proxy)
            / (first.positive_flux_mx_proxy + first.negative_flux_mx_proxy)
        )
    return {
        "magnetic_similarity": float(np.median(similarities)) if similarities else 0.0,
        "positive_similarity": float(np.median(positive_similarity))
        if positive_similarity
        else 0.0,
        "negative_similarity": float(np.median(negative_similarity))
        if negative_similarity
        else 0.0,
        "magnetic_zero_shift_similarity": float(np.median(zero_shift))
        if zero_shift
        else 0.0,
        "magnetic_shift_longitude_deg": float(np.median([shift[0] for shift in shifts]))
        if shifts
        else np.nan,
        "magnetic_shift_latitude_deg": float(np.median([shift[1] for shift in shifts]))
        if shifts
        else np.nan,
        "polarity_cosine": float(np.median(alignments)) if alignments else -1.0,
        "flux_ratio": float(np.median(ratios)) if ratios else np.nan,
        "magnetic_comparisons": len(similarities),
    }


def candidate_evidence(
    old: Passage, new: Passage, settings: RecurrenceSettings
) -> dict:
    """Evaluate a possible return without requiring survival or matching catalog IDs."""
    last, first = old.observations[-1], new.observations[0]
    gap = elapsed_days(last.timestamp, first.timestamp)
    result = {
        "source_passage": old.passage_id,
        "target_passage": new.passage_id,
        "evidence_available_after": new.observations[-1].timestamp,
        "gap_days": gap,
        "score": 0.0,
        "eligible": False,
        "status": "rejected_time",
        "reason": "outside next-passage time window",
    }
    if not settings.min_gap_days <= gap <= settings.max_gap_days:
        return result
    target_observations = [o for o in new.observations if o.reliable]
    comparisons = target_observations or [first]
    residuals, scores = [], []
    for observation in comparisons:
        prediction = predict_position(old, observation.timestamp, settings)
        dlon = abs(
            float(
                wrap_degrees(observation.carrington_deg - prediction["carrington_deg"])
            )
        )
        dlat = abs(observation.latitude_deg - prediction["latitude_deg"])
        residuals.append((dlon, dlat))
        longitude_scale = np.hypot(
            prediction["longitude_sigma_deg"], settings.position_floor_deg
        )
        latitude_scale = np.hypot(
            prediction["latitude_sigma_deg"], settings.position_floor_deg
        )
        scores.append(
            np.exp(
                -0.5 * ((dlon / longitude_scale) ** 2 + (dlat / latitude_scale) ** 2)
            )
        )
    residuals = np.array(residuals)
    result.update(
        longitude_error_deg=float(np.max(residuals[:, 0])),
        latitude_error_deg=float(np.max(residuals[:, 1])),
        position_score=float(np.mean(scores)),
        support_observations=len(target_observations),
    )
    if (
        result["longitude_error_deg"] > settings.max_longitude_error_deg
        or result["latitude_error_deg"] > settings.max_latitude_error_deg
    ):
        result.update(
            status="rejected_geometry",
            reason="position incompatible with predicted return",
        )
        return result
    observer_delta = float(
        wrap_degrees(first.observer_carrington_deg - last.observer_carrington_deg)
    )
    expected_delta = -CARRINGTON_SYNODIC_DEG_PER_DAY * gap
    observer_delta += 360 * round((expected_delta - observer_delta) / 360)
    progress = (
        carrington_rate(last.latitude_deg) + old.rotation_residual_deg_day
    ) * gap - observer_delta
    return_longitude = last.stonyhurst_deg + progress
    result["predicted_return_stonyhurst_deg"] = float(wrap_degrees(return_longitude))
    result["invisible_path_expected"] = bool(
        120 < progress < 360
        and 270 - settings.max_longitude_error_deg <= return_longitude <= 360
    )
    if not result["invisible_path_expected"]:
        result.update(
            status="rejected_visibility",
            reason="no compatible single far-side passage between observations",
        )
        return result
    evidence = magnetic_evidence(old, new, settings)
    result.update(evidence)
    flux_ratio = evidence["flux_ratio"]
    flux_score = (
        float(np.exp(-abs(np.log(flux_ratio)) / 2))
        if np.isfinite(flux_ratio) and flux_ratio > 0
        else 0.0
    )
    result["score"] = float(
        0.35 * result["position_score"]
        + 0.40 * evidence["magnetic_similarity"]
        + 0.20 * max(0, evidence["polarity_cosine"])
        + 0.05 * flux_score
    )
    if (
        len([o for o in old.observations if o.reliable]) < settings.min_observations
        or len(target_observations) < settings.min_observations
    ):
        result.update(
            status="insufficient_evidence",
            reason="fewer than three reliable observations on a passage",
        )
    elif not old.departure_evidence or not new.arrival_evidence:
        result.update(
            status="insufficient_coverage",
            reason="western departure/eastern arrival trajectory not established",
        )
    elif (
        min(evidence["positive_similarity"], evidence["negative_similarity"])
        < settings.min_magnetic_similarity
        or evidence["polarity_cosine"] < settings.min_polarity_cosine
        or flux_ratio > settings.max_flux_growth
    ):
        failures = []
        if (
            min(evidence["positive_similarity"], evidence["negative_similarity"])
            < settings.min_magnetic_similarity
        ):
            failures.append("at least one polarity's magnetic footprint differs")
        if evidence["polarity_cosine"] < settings.min_polarity_cosine:
            failures.append("polarity arrangement differs")
        if flux_ratio > settings.max_flux_growth:
            failures.append("large flux increase; new emergence possible")
        result.update(status="related_activity_candidate", reason="; ".join(failures))
    elif result["score"] < settings.min_score:
        result.update(
            status="ambiguous", reason="combined evidence below acceptance threshold"
        )
    else:
        result.update(
            status="eligible",
            reason="position and magnetic structure support recurrence",
            eligible=True,
        )
    return result


def associate_recurrences(
    passages: list[Passage], settings: RecurrenceSettings | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve one-to-one links with unmatched options and two-sided ambiguity margins.

    Returns
    -------
    candidates : pandas.DataFrame
        Every time-ordered alternative, including rejection reasons and margins.
    families : pandas.DataFrame
        Passage IDs and accepted recurrence families. Related activity never
        combines identities. Branching recurrence remains unresolved in v1.
    """
    settings = settings or RecurrenceSettings()
    identifiers = [p.passage_id for p in passages]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Passage IDs must be unique across tracking runs.")
    rows = [
        candidate_evidence(a, b, settings)
        for a, b in product(passages, repeat=2)
        if elapsed_days(a.observations[-1].timestamp, b.observations[0].timestamp) > 0
    ]
    return resolve_recurrences(identifiers, rows, settings)


def resolve_recurrences(
    identifiers: list[str], rows: list[dict], settings: RecurrenceSettings
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply ambiguity gates and global assignment to evaluated passage pairs."""
    columns = [
        "source_passage",
        "target_passage",
        "evidence_available_after",
        "gap_days",
        "score",
        "eligible",
        "status",
        "reason",
        "longitude_error_deg",
        "latitude_error_deg",
        "position_score",
        "support_observations",
        "predicted_return_stonyhurst_deg",
        "invisible_path_expected",
        "magnetic_similarity",
        "positive_similarity",
        "negative_similarity",
        "magnetic_zero_shift_similarity",
        "magnetic_shift_longitude_deg",
        "magnetic_shift_latitude_deg",
        "polarity_cosine",
        "flux_ratio",
        "magnetic_comparisons",
    ]
    candidates = pd.DataFrame(rows, columns=columns)
    candidates["eligible"] = candidates.eligible.astype(bool)
    candidates["incoming_margin"] = np.nan
    candidates["outgoing_margin"] = np.nan
    plausible = ~candidates.status.str.startswith("rejected_") & candidates.status.ne(
        "related_activity_candidate"
    )
    for index, row in candidates[candidates.eligible].iterrows():
        others = candidates[plausible & (candidates.index != index)]
        incoming = others.loc[
            others.target_passage == row.target_passage, "score"
        ].max()
        outgoing = others.loc[
            others.source_passage == row.source_passage, "score"
        ].max()
        incoming_margin = row.score - incoming if pd.notna(incoming) else row.score
        outgoing_margin = row.score - outgoing if pd.notna(outgoing) else row.score
        candidates.loc[index, ["incoming_margin", "outgoing_margin"]] = [
            incoming_margin,
            outgoing_margin,
        ]
        if min(incoming_margin, outgoing_margin) < settings.min_margin:
            candidates.loc[index, ["eligible", "status", "reason"]] = [
                False,
                "ambiguous",
                "competing predecessor or return has similar evidence",
            ]
    size = len(identifiers)
    cost = np.zeros((size, 2 * size))
    cost[:, :size] = 1e6
    positions = {name: index for index, name in enumerate(identifiers)}
    for row in candidates[candidates.eligible].itertuples():
        cost[positions[row.source_passage], positions[row.target_passage]] = (
            settings.min_score - row.score - 1e-9
        )
    links = {}
    if size:
        for source, target in zip(*linear_sum_assignment(cost), strict=True):
            if target < size and cost[source, target] < 0:
                links[identifiers[target]] = identifiers[source]
    for index, row in candidates[candidates.eligible].iterrows():
        accepted = links.get(row.target_passage) == row.source_passage
        candidates.loc[index, "status"] = (
            "supported_recurrence" if accepted else "unmatched_alternative"
        )

    def root(identifier: str) -> str:
        visited = set()
        while identifier in links:
            if identifier in visited:
                raise RuntimeError("Recurrence links must form a forward-time DAG.")
            visited.add(identifier)
            identifier = links[identifier]
        return identifier

    families = pd.DataFrame(
        [
            {
                "passage_id": identifier,
                "recurrent_family_id": f"RF:{root(identifier)}",
                "predecessor_passage": links.get(identifier),
                "recurrence_status": "supported_recurrence"
                if identifier in links
                else "unmatched_passage",
            }
            for identifier in identifiers
        ],
        columns=[
            "passage_id",
            "recurrent_family_id",
            "predecessor_passage",
            "recurrence_status",
        ],
    )
    return candidates, families
