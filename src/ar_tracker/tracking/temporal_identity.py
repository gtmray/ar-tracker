"""Grouped component continuations and conservative AR branch evidence."""

from __future__ import annotations

from itertools import combinations, product
from typing import Any

import numpy as np
import pandas as pd

from ar_tracker.tracking.temporal import (
    ARFrame,
    Event,
    TemporalSettings,
    rotate_polygon,
)


def _nearby_members(members: tuple[str, ...], detections: dict, limit: float) -> bool:
    """Require a connected proximity graph, rather than a filled-in mask."""
    reached = {members[0]}
    while True:
        updated = reached | {
            node
            for node in members
            if any(
                detections[node].polygon.distance(detections[old].polygon) <= limit
                for old in reached
            )
        }
        if updated == reached:
            return len(reached) == len(members)
        reached = updated


def fragmentation_hypotheses(
    events: list[Event], frames: list[ARFrame], settings: TemporalSettings
) -> list[Event]:
    """Offer atomic one-AR continuations through brief disconnected masks.

    Notes
    -----
    A hypothesis contains a split, zero or more synchronous component
    continuations/gaps, and an exact reconnection. It consumes both entry and
    exit of every intermediate detection, so its components cannot also be
    claimed by another association. Original polygons are never modified.
    Exploration is bounded to the best two links per member and 32 states
    per frame. This handles bounded split/rejoin episodes, not arbitrary
    nested branches or physical event confirmation.
    """
    if not settings.fragmentation_max_frames:
        return []
    detections = {d.node_id: d for frame in frames for d in frame.detections}
    links: dict[tuple[str, int], list[Event]] = {}
    mergers: dict[tuple[str, ...], list[Event]] = {}
    for event in events:
        if event.kind in {"continuation", "gap"}:
            frame = detections[event.children[0]].frame
            links.setdefault((event.parents[0], frame), []).append(event)
        elif event.kind == "merge":
            mergers.setdefault(tuple(sorted(event.parents)), []).append(event)
    for values in links.values():
        values.sort(key=lambda e: (e.cost, e.children))
    grouped = []
    for split in (event for event in events if event.kind == "split"):
        start = detections[split.children[0]].frame
        states = [(tuple(sorted(split.children)), (split,))]
        visited = set()
        for _ in range(settings.fragmentation_max_frames):
            following = []
            for members, history in states:
                if not _nearby_members(
                    members, detections, settings.fragmentation_distance_px
                ):
                    continue
                current = detections[members[0]].frame
                for merge in mergers.get(members, []):
                    end = detections[merge.children[0]].frame
                    if end - start > settings.fragmentation_max_frames:
                        continue
                    components = (*history, merge)
                    cost = sum(
                        e.cost for e in components
                    ) - 2 * settings.branch_penalty * (len(members) - 1)
                    cost += settings.fragmentation_penalty * (end - start)
                    grouped.append(
                        Event(
                            "grouped_continuation",
                            split.parents,
                            merge.children,
                            cost,
                            float(np.mean([e.score for e in components])),
                            component_events=components,
                        )
                    )
                for target in range(
                    current + 1,
                    min(start + settings.fragmentation_max_frames, len(frames)),
                ):
                    options = [links.get((node, target), [])[:2] for node in members]
                    if not all(options):
                        continue
                    for extension in product(*options):
                        children = tuple(sorted(e.children[0] for e in extension))
                        if len(set(children)) != len(members) or children in visited:
                            continue
                        visited.add(children)
                        following.append((children, (*history, *extension)))
            states = sorted(following, key=lambda state: sum(e.cost for e in state[1]))[
                :32
            ]
            if not states:
                break
    return grouped


def _branch_evidence(
    event: Any,
    nodes: dict,
    frame_by_node: dict,
    incoming: dict,
    outgoing: dict,
    settings: TemporalSettings,
) -> dict:
    """Measure selected component histories; missing observations add no support."""
    split = event.kind == "split"
    members = event.children if split else event.parents
    paths = [[member] for member in members]
    for path in paths:
        for _ in range(settings.branch_persistence_frames - 1):
            link = (outgoing if split else incoming).get(path[-1])
            if link is None or link.kind not in {"continuation", "gap"}:
                break
            path.append((link.children if split else link.parents)[0])
    support = min(map(len, paths))
    initial = [nodes[path[0]].polygon for path in paths]
    initial_separation = min(a.distance(b) for a, b in combinations(initial, 2))
    common_frames = set.intersection(
        *[{nodes[node].frame for node in path} for path in paths]
    )
    if not common_frames:
        return {
            "support_observations": support,
            "separation_px": initial_separation,
            "residual_divergence_px": None,
            "persistent_branch": False,
        }
    target = max(common_frames) if split else min(common_frames)
    terminal = [
        nodes[next(node for node in path if nodes[node].frame == target)]
        for path in paths
    ]
    separation = min(
        a.polygon.distance(b.polygon)
        for frame in common_frames
        for a, b in combinations(
            [
                nodes[next(node for node in path if nodes[node].frame == frame)]
                for path in paths
            ],
            2,
        )
    )
    predicted = []
    for member, end in zip(members, terminal, strict=True):
        first = nodes[member]
        source_frame, target_frame = frame_by_node[member], frame_by_node[end.node_id]
        days = (
            pd.Timestamp(target_frame.observed_utc)
            - pd.Timestamp(source_frame.observed_utc)
        ).total_seconds() / 86400
        predicted.append(
            rotate_polygon(
                first.polygon, source_frame.geometry, target_frame.geometry, days
            )
        )
    gain = None
    if all(not polygon.is_empty for polygon in predicted):
        # Going backward for mergers measures separation before convergence.
        gain = min(
            a.polygon.centroid.distance(b.polygon.centroid)
            - p.centroid.distance(q.centroid)
            for (a, b), (p, q) in zip(
                combinations(terminal, 2), combinations(predicted, 2), strict=True
            )
        )
    common_support = len(common_frames)
    return {
        "support_observations": common_support,
        "separation_px": separation,
        "residual_divergence_px": gain,
        "persistent_branch": common_support >= settings.branch_persistence_frames
        and separation >= settings.branch_separation_px
        and gain is not None
        and gain >= settings.branch_divergence_px,
    }


def annotate_identities(
    nodes: pd.DataFrame,
    events: pd.DataFrame,
    frames: list[ARFrame],
    settings: TemporalSettings,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add persistent AR grouping without erasing raw component segments.

    Disconnected children retain their parent's AR ID unless persistent
    separation and residual divergence support a split candidate. Rejoining
    components of that AR retain its identity. A blend of distinct AR IDs
    carries all IDs and stays unresolved; it never silently fuses identities.
    Candidate AR splits are operational hypotheses, not physical ground truth.
    """
    detections = {d.node_id: d for frame in frames for d in frame.detections}
    frame_by_node = {d.node_id: frame for frame in frames for d in frame.detections}
    incoming = {node: event for event in events.itertuples() for node in event.children}
    outgoing = {node: event for event in events.itertuples() for node in event.parents}
    evidence = {}
    interpretations = {}
    for event in events.itertuples():
        if event.kind not in {"split", "merge"}:
            interpretations[event.event_id] = event.kind
            continue
        measured = _branch_evidence(
            event, detections, frame_by_node, incoming, outgoing, settings
        )
        evidence[event.event_id] = measured
        if pd.notna(event.grouped_continuation):
            interpretation = (
                "temporary_fragmentation"
                if event.kind == "split"
                else "temporary_reconnection"
            )
        else:
            interpretation = (
                f"{event.kind}_candidate"
                if measured["persistent_branch"]
                else f"unconfirmed_component_{event.kind}"
            )
        interpretations[event.event_id] = interpretation
    identities = {}
    next_ar = 1
    ar_ids, parent_ar_ids = [], []
    for node in nodes.sort_values(["frame", "node_id"]).itertuples():
        event = incoming[node.node_id]
        parents = sorted(
            {identity for parent in event.parents for identity in identities[parent]}
        )
        if event.kind == "split" and len(parents) > 1:
            interpretations[event.event_id] = "unresolved_blend_split"
        if (
            event.kind == "merge"
            and len(parents) == 1
            and interpretations[event.event_id] == "merge_candidate"
        ):
            interpretations[event.event_id] = "component_reconnection"
        if not parents or interpretations[event.event_id] == "split_candidate":
            assigned = [next_ar]
            next_ar += 1
        else:
            assigned = parents
        identities[node.node_id] = assigned
    nodes = nodes.copy()
    for node in nodes.itertuples():
        ar_ids.append(identities[node.node_id])
        parent_ar_ids.append(
            sorted(
                {
                    identity
                    for parent in node.parent_ids
                    for identity in identities[parent]
                }
            )
        )
    nodes["ar_ids"] = ar_ids
    nodes["ar_id"] = pd.array(
        [ids[0] if len(ids) == 1 else None for ids in ar_ids], dtype="Int64"
    )
    nodes["parent_ar_ids"] = parent_ar_ids
    events = events.copy()
    events["interpretation"] = events.event_id.map(interpretations)
    for key in (
        "support_observations",
        "separation_px",
        "residual_divergence_px",
        "persistent_branch",
    ):
        events[key] = [
            evidence.get(event_id, {}).get(key) for event_id in events.event_id
        ]
    events["parent_ar_ids"] = [
        sorted({identity for node in event.parents for identity in identities[node]})
        for event in events.itertuples()
    ]
    events["child_ar_ids"] = [
        sorted({identity for node in event.children for identity in identities[node]})
        for event in events.itertuples()
    ]
    nodes["incoming_interpretation"] = [
        interpretations[incoming[node].event_id] for node in nodes.node_id
    ]
    nodes["outgoing_interpretation"] = [
        interpretations[outgoing[node].event_id] for node in nodes.node_id
    ]
    return nodes, events
