"""Offline component association with persistent active-region identities."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from time import perf_counter
from typing import Literal

import astropy.units as u
import numpy as np
import pandas as pd
import shapely
from astropy.coordinates import SkyCoord
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from shapely.affinity import translate

from ar_tracker.geometry.disk_grid import DiskGrid
from ar_tracker.geometry.solar_rotation import howard_rate


@dataclass(frozen=True)
class TemporalSettings:
    """Candidate gates and event costs, in image pixels and nominal frames."""

    search_px: float = 100.0
    max_missing_frames: int = 2
    max_event_members: int = 3
    min_score: float = 0.25
    birth_death_cost: float = 0.55
    branch_penalty: float = 0.20
    gap_penalty: float = 0.20
    max_association_hours: float = 12.0
    fragmentation_max_frames: int = 2
    fragmentation_distance_px: float = 30.0
    fragmentation_penalty: float = 0.05
    branch_min_area_fraction: float = 0.10
    branch_persistence_frames: int = 3
    branch_separation_px: float = 20.0
    branch_divergence_px: float = 5.0
    solver_time_limit_seconds: float = 120.0

    def __post_init__(self) -> None:
        values = [
            self.search_px,
            self.min_score,
            self.birth_death_cost,
            self.branch_penalty,
            self.gap_penalty,
            self.fragmentation_distance_px,
            self.fragmentation_penalty,
            self.branch_min_area_fraction,
            self.branch_separation_px,
            self.branch_divergence_px,
        ]
        if not np.isfinite(values).all() or self.search_px <= 0:
            raise ValueError("Settings must be finite and search_px positive.")
        if not 0 <= self.min_score <= 1 or min(values[2:]) < 0:
            raise ValueError("Invalid score threshold or negative event cost.")
        if self.max_missing_frames < 0 or self.max_event_members < 2:
            raise ValueError("Invalid missing-frame or branch-size limit.")
        if self.fragmentation_max_frames < 0 or self.branch_persistence_frames < 2:
            raise ValueError("Invalid fragmentation or persistence window.")
        if not 0 < self.branch_min_area_fraction <= 0.5:
            raise ValueError("Branch area fraction must be in (0, 0.5].")
        if (
            not np.isfinite(self.max_association_hours)
            or self.max_association_hours <= 0
        ):
            raise ValueError(
                "Maximum association duration must be positive and finite."
            )
        if (
            not np.isfinite(self.solver_time_limit_seconds)
            or self.solver_time_limit_seconds <= 0
        ):
            raise ValueError("Solver time limit must be positive and finite.")


@dataclass(frozen=True)
class ARDetection:
    """One local detected component, with a pixel-footprint polygon."""

    node_id: str
    frame: int
    timestamp: str
    component_id: int
    polygon: shapely.Geometry


@dataclass(frozen=True)
class ARFrame:
    """One scheduled observation, including failed/empty observations."""

    index: int
    timestamp: str
    observed_utc: str
    geometry: DiskGrid | None
    detections: tuple[ARDetection, ...]
    status: str = "ok"


@dataclass(frozen=True)
class Event:
    """A single binary hypothesis consuming parent exits and child entries."""

    kind: str
    parents: tuple[str, ...]
    children: tuple[str, ...]
    cost: float
    score: float = 0.0
    missing_frames: int = 0
    component_events: tuple[Event, ...] = ()


def rotate_polygon(
    polygon: shapely.Geometry,
    old: DiskGrid,
    new: DiskGrid,
    elapsed_days: float,
) -> shapely.Geometry:
    """Project an AR boundary with Howard differential rotation.

    Notes
    -----
    Uses SunPy's Howard rate and mean Earth synodic correction with the
    orthographic disk model.
    Source/target B0 and processed-grid orientation are used.
    This approximation neglects finite observer distance and varying orbital
    speed; limb-crossing components are excluded rather than extrapolated.
    https://docs.sunpy.org/en/stable/generated/api/sunpy.sun.models.differential_rotation.html
    """
    coordinates = shapely.get_coordinates(polygon)
    surface = old.pixel_to_world(coordinates[:, 0], coordinates[:, 1])
    initial_lon = surface.lon.to_value(u.deg)
    motion = (
        howard_rate(surface.lat.to_value(u.deg), frame_time="synodic") * elapsed_days
    )

    # A complete far-side passage must not wrap back into a visible match.
    fractions = (
        np.linspace(0, 1, int(abs(elapsed_days) * 4) + 2)
        if abs(elapsed_days) > 0.25
        else np.ones(1)
    )
    rotated = SkyCoord(
        (initial_lon + motion * fractions[:, None]) * u.deg,
        surface.lat,
        frame=surface.frame,
    )
    x, y = new.world_to_pixel(rotated)
    if not np.isfinite([x, y]).all():
        return shapely.Polygon()
    result = shapely.set_coordinates(polygon, np.column_stack((x[-1], y[-1])))
    return shapely.make_valid(result) if not result.is_valid else result


def similarity(
    predicted: shapely.Geometry, observed: shapely.Geometry, search_px: float
) -> dict[str, float]:
    """Combine IoU, gated centroid proximity, and translation-aligned shape."""
    intersection = predicted.intersection(observed).area
    union = predicted.area + observed.area - intersection
    distance = predicted.centroid.distance(observed.centroid)
    aligned = translate(
        predicted,
        observed.centroid.x - predicted.centroid.x,
        observed.centroid.y - predicted.centroid.y,
    )
    aligned_intersection = aligned.intersection(observed).area
    shape_union = aligned.area + observed.area - aligned_intersection
    iou = intersection / union if union else 0.0
    shape_score = aligned_intersection / shape_union if shape_union else 0.0
    proximity = max(0.0, 1 - distance / search_px)
    return dict(
        iou=iou,
        centroid_distance_px=distance,
        shape_score=shape_score,
        score=0.55 * iou + 0.25 * proximity + 0.20 * shape_score,
    )


def build_hypotheses(
    frames: list[ARFrame], settings: TemporalSettings, *, predict_rotation: bool = True
) -> tuple[list[Event], pd.DataFrame]:
    """Create continuation/gap edges and bounded split/merge hyperedges.

    Gap hypotheses may skip an observed frame with an undetected component,
    or a failed frame. Failed frames remain in the schedule. Split and merge
    hypotheses are adjacent-frame only and require overlap with each member.
    """
    indices = [frame.index for frame in frames]
    if indices != list(range(len(frames))):
        raise ValueError("Frames must retain consecutive schedule indices.")
    if any(
        pd.Timestamp(b.timestamp) <= pd.Timestamp(a.timestamp)
        for a, b in zip(frames[:-1], frames[1:], strict=True)
    ):
        raise ValueError("Frame timestamps must be strictly increasing.")
    nodes = [d for f in frames for d in f.detections]
    if len({d.node_id for d in nodes}) != len(nodes):
        raise ValueError("Detection node IDs must be unique.")
    events = []
    for node in nodes:
        events.extend(
            [
                Event(
                    "appearance",
                    (),
                    (node.node_id,),
                    settings.birth_death_cost,
                ),
                Event(
                    "disappearance",
                    (node.node_id,),
                    (),
                    settings.birth_death_cost,
                ),
            ]
        )
    candidates = []
    nominal_hours = (
        float(
            np.median(
                [
                    (
                        pd.Timestamp(b.timestamp) - pd.Timestamp(a.timestamp)
                    ).total_seconds()
                    / 3600
                    for a, b in zip(frames[:-1], frames[1:])
                ]
            )
        )
        if len(frames) > 1
        else 1.0
    )
    for old in frames:
        if old.geometry is None or old.status != "ok":
            continue
        for new in frames[old.index + 1 : old.index + settings.max_missing_frames + 2]:
            if new.geometry is None or new.status != "ok":
                continue
            days = (
                pd.Timestamp(new.observed_utc) - pd.Timestamp(old.observed_utc)
            ).total_seconds() / 86400
            if days <= 0:
                raise ValueError("Physical observation times must increase.")
            if days * 24 > settings.max_association_hours:
                continue
            missing = new.index - old.index - 1
            projected = {
                d.node_id: rotate_polygon(
                    d.polygon,
                    old.geometry,
                    new.geometry,
                    days if predict_rotation else 0.0,
                )
                for d in old.detections
            }
            pairs = []
            for parent in old.detections:
                predicted = projected[parent.node_id]
                if predicted.is_empty:
                    continue
                for child in new.detections:
                    gate = settings.search_px * days * 24 / nominal_hours
                    if predicted.centroid.distance(child.polygon.centroid) > gate:
                        continue
                    metrics = similarity(predicted, child.polygon, gate)
                    candidates.append(
                        dict(
                            parent=parent.node_id,
                            child=child.node_id,
                            missing_frames=missing,
                            **metrics,
                        )
                    )
                    if metrics["score"] < settings.min_score:
                        continue
                    pairs.append((parent, child, metrics))
                    events.append(
                        Event(
                            "gap" if missing else "continuation",
                            (parent.node_id,),
                            (child.node_id,),
                            1 - metrics["score"] + settings.gap_penalty * missing,
                            metrics["score"],
                            missing,
                        )
                    )
            if missing:
                continue
            for split in (True, False):
                anchors = old.detections if split else new.detections
                for anchor in anchors:
                    members = []
                    for parent, child, metrics in pairs:
                        if (
                            parent if split else child
                        ).node_id == anchor.node_id and metrics["iou"] > 0:
                            members.append(
                                (child if split else parent, metrics["score"])
                            )
                    # Bound combinatorics; the full 1:1 candidate table is retained.
                    members = sorted(
                        members, key=lambda item: (-item[1], item[0].node_id)
                    )[:6]
                    for size in range(
                        2, min(settings.max_event_members, len(members)) + 1
                    ):
                        for group in combinations(members, size):
                            others = tuple(item[0] for item in group)
                            parents = (anchor,) if split else others
                            children = others if split else (anchor,)
                            predicted = shapely.union_all(
                                [projected[p.node_id] for p in parents]
                            )
                            observed = shapely.union_all([c.polygon for c in children])
                            metrics = similarity(
                                predicted, observed, settings.search_px
                            )
                            area_ratio = predicted.area / observed.area
                            member_areas = (
                                [projected[p.node_id].area for p in parents]
                                if not split
                                else [c.polygon.area for c in children]
                            )
                            if (
                                min(member_areas) / sum(member_areas)
                                < settings.branch_min_area_fraction
                            ):
                                continue
                            if (
                                metrics["score"] < settings.min_score
                                or not 0.4 <= area_ratio <= 2.5
                            ):
                                continue
                            events.append(
                                Event(
                                    "split" if split else "merge",
                                    tuple(p.node_id for p in parents),
                                    tuple(c.node_id for c in children),
                                    1
                                    - metrics["score"]
                                    + settings.branch_penalty * (size - 1),
                                    metrics["score"],
                                )
                            )
    columns = [
        "parent",
        "child",
        "missing_frames",
        "iou",
        "centroid_distance_px",
        "shape_score",
        "score",
    ]
    from ar_tracker.tracking.temporal_identity import fragmentation_hypotheses

    events.extend(fragmentation_hypotheses(events, frames, settings))
    return events, pd.DataFrame(candidates, columns=columns)


def event_slots(event: Event) -> frozenset[tuple[str, str]]:
    """Return every incoming/outgoing slot consumed by an atomic event."""
    slots = {(node, "out") for node in event.parents}
    slots.update((node, "in") for node in event.children)
    if event.component_events:
        internal = (
            {
                node
                for part in event.component_events
                for node in (*part.parents, *part.children)
            }
            - set(event.parents)
            - set(event.children)
        )
        slots.update(
            (node, direction) for node in internal for direction in ("in", "out")
        )
    return frozenset(slots)


def greedy_events(hypotheses: list[Event]) -> np.ndarray:
    """Select feasible events by descending savings over unmatched endpoints.

    Notes
    -----
    The baseline uses the same event costs and slot constraints as the ILP.
    Each candidate's savings are the costs of the singleton appearance and
    disappearance alternatives it replaces, minus its own cost. Positive
    savings are considered in descending order, with generation order breaking
    ties. Remaining slots receive their singleton alternatives. Grouped events
    reserve both slots of their internal detections.
    """
    slots = [event_slots(event) for event in hypotheses]
    defaults: dict[tuple[str, str], int] = {}
    for index, (event, used) in enumerate(zip(hypotheses, slots, strict=True)):
        if event.kind in {"appearance", "disappearance"} and len(used) == 1:
            slot = next(iter(used))
            if slot in defaults:
                raise ValueError(
                    "Each detection slot needs exactly one singleton alternative."
                )
            defaults[slot] = index
    if any(slot not in defaults for used in slots for slot in used):
        raise ValueError("Every event slot needs a singleton alternative.")
    ranked = []
    for index, (event, used) in enumerate(zip(hypotheses, slots, strict=True)):
        if len(used) > 1:
            saving = (
                sum(hypotheses[defaults[slot]].cost for slot in sorted(used))
                - event.cost
            )
            if saving > 0:
                ranked.append((-saving, index))
    occupied: set[tuple[str, str]] = set()
    chosen = np.zeros(len(hypotheses), dtype=int)
    for _, index in sorted(ranked):
        if not occupied.intersection(slots[index]):
            chosen[index] = 1
            occupied.update(slots[index])
    for slot, index in defaults.items():
        if slot not in occupied:
            chosen[index] = 1
    return chosen


def solve_events(
    frames: list[ARFrame],
    settings: TemporalSettings | None = None,
    *,
    selection: Literal["ilp", "greedy"] = "ilp",
    predict_rotation: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Solve all frames jointly and build a temporal DAG with track segments.

    Each detection has exactly one selected incoming and one outgoing event.
    Binary split/merge variables consume all their endpoints atomically. Gap
    links compete with adjacent links in the same optimization. Continuations
    and gaps retain track IDs; splits and merges create new child tracks.
    Grouped continuation variables can cover whole split/rejoin episodes.
    The additional ar_id/ar_ids columns preserve persistent AR hypotheses;
    interpretation and evidence columns distinguish component events from
    supported branch candidates. No branch is a physical confirmation.
    First/last schedule detections are marked as censored coverage boundaries.

    Returns
    -------
    nodes, events, candidates : pandas.DataFrame
        Detection lineage, selected events, and all spatially gated pairs.
    audit : dict
        Solver certificate and settings-independent objective diagnostics.
    """
    settings = settings or TemporalSettings()
    if selection not in {"ilp", "greedy"}:
        raise ValueError("Selection must be ilp or greedy.")
    started = perf_counter()
    hypotheses, candidates = build_hypotheses(
        frames, settings, predict_rotation=predict_rotation
    )
    generated = perf_counter()
    detections = [d for f in frames for d in f.detections]
    if not detections:
        raise ValueError("No active-region detections in the requested window.")
    lookup = {d.node_id: i for i, d in enumerate(detections)}
    rows, cols = [], []
    count = len(detections)
    for col, event in enumerate(hypotheses):
        for node, direction in sorted(event_slots(event)):
            rows.append(lookup[node] + (count if direction == "out" else 0))
            cols.append(col)
    matrix = coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(2 * count, len(hypotheses))
    ).tocsc()
    constructed = perf_counter()
    costs = np.array([event.cost for event in hypotheses])
    if selection == "ilp":
        result = milp(
            c=costs,
            integrality=np.ones(len(hypotheses)),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(matrix, 1, 1),
            options={
                "time_limit": settings.solver_time_limit_seconds,
                "mip_rel_gap": 0.0,
            },
        )
        if not result.success or result.x is None:
            raise RuntimeError(
                f"Global tracking did not reach optimality: {result.message}"
            )
        chosen = np.rint(result.x).astype(int)
        status, mip_gap = str(result.message), float(result.mip_gap)
    else:
        chosen = greedy_events(hypotheses)
        status, mip_gap = "Feasible greedy selection; no optimality certificate", None
    optimized = perf_counter()
    if not np.array_equal(matrix @ chosen, np.ones(2 * count)):
        raise RuntimeError("Selected events violate detection entry/exit conservation.")
    chosen_events = [e for e, take in zip(hypotheses, chosen, strict=True) if take]
    grouped = {
        component: index
        for index, event in enumerate(chosen_events)
        for component in event.component_events
    }
    selected = [
        component
        for event in chosen_events
        for component in (event.component_events or (event,))
    ]
    incoming = {node: e for e in selected for node in e.children}
    outgoing = {node: e for e in selected for node in e.parents}
    tracks: dict[str, int] = {}
    records = []
    next_track = 1
    for detection in detections:
        event = incoming[detection.node_id]
        if event.kind in ("continuation", "gap"):
            track = tracks[event.parents[0]]
        else:
            track, next_track = next_track, next_track + 1
        tracks[detection.node_id] = track
        records.append(
            dict(
                node_id=detection.node_id,
                frame=detection.frame,
                timestamp=detection.timestamp,
                component_id=detection.component_id,
                track_id=track,
                parent_ids=list(event.parents),
                parent_track_ids=sorted({tracks[p] for p in event.parents}),
                incoming_event=(
                    "coverage_start" if detection.frame == 0 else event.kind
                ),
                outgoing_event=(
                    "coverage_end"
                    if detection.frame == len(frames) - 1
                    else outgoing[detection.node_id].kind
                ),
                area_px2=detection.polygon.area,
                centroid_x_px=detection.polygon.centroid.x,
                centroid_y_px=detection.polygon.centroid.y,
            )
        )
    event_records = []
    for index, event in enumerate(selected):
        kind = event.kind
        if kind == "appearance" and all(
            detections[lookup[n]].frame == 0 for n in event.children
        ):
            kind = "coverage_start"
        if kind == "disappearance" and all(
            detections[lookup[n]].frame == len(frames) - 1 for n in event.parents
        ):
            kind = "coverage_end"
        for p in event.parents:
            for c in event.children:
                if detections[lookup[p]].frame >= detections[lookup[c]].frame:
                    raise RuntimeError("Lineage must advance strictly in time.")
        group_index = grouped.get(event)
        objective_cost = event.cost
        if group_index is not None:
            association = chosen_events[group_index]
            objective_cost = (
                association.cost if event == association.component_events[0] else 0.0
            )
        event_records.append(
            dict(
                event_id=index,
                kind=kind,
                parents=list(event.parents),
                children=list(event.children),
                score=event.score,
                cost=event.cost,
                objective_cost=objective_cost,
                missing_frames=event.missing_frames,
                grouped_continuation=grouped.get(event),
            )
        )
    audit = dict(
        status=status,
        objective=float(costs @ chosen),
        mip_gap=mip_gap,
        selection=selection,
        predict_rotation=predict_rotation,
        hypotheses=len(hypotheses),
        selected_events=len(selected),
        selected_associations=len(chosen_events),
        detections=count,
        entry_exit_constraints_verified=True,
        dag_verified=True,
        grouped_continuations=sum(bool(e.component_events) for e in chosen_events),
        association_scope="visible disk only; short gaps; no far-side recurrent-region identification",
    )
    from ar_tracker.tracking.temporal_identity import annotate_identities

    node_table, event_table = annotate_identities(
        pd.DataFrame(records), pd.DataFrame(event_records), frames, settings
    )
    audit["timing_seconds"] = {
        "candidate_generation": generated - started,
        "constraint_construction": constructed - generated,
        "event_selection": optimized - constructed,
        "lineage_and_identity": perf_counter() - optimized,
        "tracking_total": perf_counter() - started,
    }
    return (
        node_table,
        event_table,
        candidates,
        audit,
    )
