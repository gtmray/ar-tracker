"""Reference-only identity audits and morphology-selected review examples."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.error import URLError

import pandas as pd

from ar_tracker.catalogs.harp_validation import (
    fetch_reference,
    match_components,
    registered_labels,
)
from ar_tracker.catalogs.noaa import NOAAMatchSettings, match_frame
from ar_tracker.catalogs.noaa_review import load_srs
from ar_tracker.tracking.temporal_tracking import load_frame
from ar_tracker.data.tracking_io import read_frame, read_metadata


def read_table(path: Path) -> pd.DataFrame:
    """Read tracking tables with their JSON list columns restored."""
    review_fields = ("reviewer", "reviewed_at", "assessment", "notes")
    table = pd.read_csv(path, dtype={column: "string" for column in review_fields})
    for column in table:
        if column in review_fields:
            table[column] = table[column].fillna("")
        elif column in {
            "parents",
            "children",
            "harpnums",
            "parent_harps",
            "child_harps",
        } or column.endswith("_ids"):
            table[column] = table[column].map(json.loads)
    return table


def write_table(table: pd.DataFrame, path: Path) -> None:
    """Serialize list columns without changing the in-memory table."""
    exported = table.copy()
    for column in exported:
        if exported[column].map(lambda value: isinstance(value, list)).any():
            exported[column] = exported[column].map(json.dumps)
    exported.to_csv(path, index=False)


def fingerprints(tracking: Path) -> dict[str, str]:
    """Fingerprint the immutable solver outputs used by a reference audit."""
    return {
        name: hashlib.sha256((tracking / name).read_bytes()).hexdigest()
        for name in ("nodes.csv", "events.csv", "lineage.json", "tracking_summary.json")
    }


def example_frames(first: int, last: int, maximum: int) -> list[int]:
    """Include immediate event endpoints and scheduled context on both sides."""
    after = max(last, first + 1)
    return sorted(
        {max(0, first - 1), first, min(maximum, after), min(maximum, after + 1)}
    )


def select_examples(tracking: Path, per_kind: int = 3) -> pd.DataFrame:
    """Select distinct morphology examples without consulting reference labels.

    Continuations favor different AR hypotheses and large, high-score matches.
    Branches favor persistent evidence, then unconfirmed changes and area.
    Disappearances require three subsequent valid exposures beyond the gap
    allowance; these are detection losses, not established physical decay.
    An availability table records any shortfall instead of fabricating events.
    """
    if per_kind < 3:
        raise ValueError(
            "At least three examples per available event kind are required."
        )
    nodes = read_table(tracking / "nodes.csv").set_index("node_id")
    events = read_table(tracking / "events.csv")
    inventory = pd.read_csv(tracking / "inventory.csv")
    settings = json.loads((tracking / "tracking_summary.json").read_text())["settings"]
    rows = []
    for event in events.itertuples():
        if event.kind not in {"continuation", "split", "merge", "disappearance"}:
            continue
        members = nodes.loc[event.parents + event.children]
        first, last = int(members.frame.min()), int(members.frame.max())
        followup = inventory[(inventory.frame > last) & inventory.status.eq("ok")]
        if event.kind == "disappearance" and (
            len(followup) < 3
            or followup.iloc[2].frame - last <= settings["max_missing_frames"]
        ):
            continue
        ids = sorted({identity for group in members.ar_ids for identity in group})
        rows.append(
            {
                "event_id": event.event_id,
                "kind": event.kind,
                "interpretation": event.interpretation,
                "first_frame": first,
                "last_frame": last,
                "area_px2": float(members.area_px2.sum()),
                "score": event.score,
                "ar_ids": ids,
                "support_rank": 2
                if event.interpretation.endswith("_candidate")
                else 1
                if event.interpretation.startswith("unconfirmed")
                else 0,
                "followup_valid_frames": len(followup),
            }
        )
    candidates = pd.DataFrame(
        rows,
        columns=[
            "event_id",
            "kind",
            "interpretation",
            "first_frame",
            "last_frame",
            "area_px2",
            "score",
            "ar_ids",
            "support_rank",
            "followup_valid_frames",
        ],
    )
    chosen, availability = [], []
    for kind in ("continuation", "split", "merge", "disappearance"):
        group = candidates[candidates.kind == kind].sort_values(
            ["support_rank", "area_px2", "score", "event_id"],
            ascending=[False, False, False, True],
        )
        selected, seen = [], set()
        for row in group.to_dict("records"):
            if set(row["ar_ids"]) & seen:
                continue
            selected.append(row)
            seen.update(row["ar_ids"])
            if len(selected) == per_kind:
                break
        if len(selected) < per_kind:
            taken = {row["event_id"] for row in selected}
            selected.extend(
                row for row in group.to_dict("records") if row["event_id"] not in taken
            )
            selected = selected[:per_kind]
        chosen.extend(selected)
        availability.append(
            {
                "kind": kind,
                "eligible": len(group),
                "selected": len(selected),
                "requested": per_kind,
                "shortfall": max(0, per_kind - len(selected)),
            }
        )
    output = tracking / "review"
    output.mkdir(exist_ok=True)
    pd.DataFrame(availability).to_csv(output / "example_availability.csv", index=False)
    examples = pd.DataFrame(chosen, columns=candidates.columns)
    write_table(examples, output / "examples.csv")
    return examples


def validate_references(
    tracking: Path,
    harp_cache: Path,
    srs_cache: Path,
    *,
    offline: bool = True,
    base_url: str = "http://jsoc.stanford.edu",
) -> dict[str, pd.DataFrame]:
    """Audit identities after solving; never revise tracks or event decisions.

    Missing reference records are explicit coverage failures, not unmatched
    detections. Equal catalog labels support identity consistency only; they
    neither confirm nor veto a morphology split or merge. Manual assessments
    live in a separate queue and survive rerunning the audit.
    """
    output = tracking / "review"
    output.mkdir(exist_ok=True)
    before = fingerprints(tracking)
    nodes = read_table(tracking / "nodes.csv")
    events = read_table(tracking / "events.csv")
    inventory = pd.read_csv(tracking / "inventory.csv")
    harp_matches, noaa_matches, coverage, overlaps, noaa_evidence, reports = (
        [],
        [],
        [],
        [],
        [],
        {},
    )
    for row in inventory.itertuples():
        if row.status != "ok":
            coverage.append(
                {
                    "frame": row.frame,
                    "source_status": row.status,
                    "harp_status": "not_observed",
                    "noaa_status": "not_observed",
                }
            )
            continue
        stamp = pd.Timestamp(row.timestamp).strftime("%Y%m%d_%H%M")
        path = tracking / "frames" / f"{stamp}.json.gz"
        frame = load_frame(path, row.frame)
        raw = read_frame(tracking, row.timestamp)
        selected = nodes[nodes.frame == row.frame]
        record: dict[str, Any] = {
            "frame": row.frame,
            "source_status": "ok",
            "frame_signature": raw["signature"],
        }
        try:
            metadata = read_metadata(tracking / "los" / f"{stamp}.npz")
            reference = fetch_reference(metadata, harp_cache, base_url, offline=offline)
            labels = registered_labels(
                metadata, reference, harp_cache, tuple(raw["shape"]), raw["geometry"]
            )
            matches, candidates = match_components(raw, selected, labels)
            harp_matches.extend(matches.to_dict("records"))
            overlaps.extend(candidates.to_dict("records"))
            record.update(
                harp_status="available",
                harp_t_rec=reference["t_rec"],
                harp_query_url=reference["query_url"],
                harp_bitmap_sha256=json.dumps(
                    {
                        p["file"]: hashlib.sha256(
                            (harp_cache / p["file"]).read_bytes()
                        ).hexdigest()
                        for p in reference["patches"]
                    }
                ),
            )
        except (OSError, URLError, ValueError, RuntimeError) as error:
            record.update(harp_status="reference_unavailable", harp_error=str(error))
            harp_matches.extend(
                {"node_id": n, "harpnum": None, "match_status": "reference_unavailable"}
                for n in selected.node_id
            )
        try:
            day = pd.Timestamp(frame.observed_utc).tz_convert("UTC").normalize()
            catalog, report = load_srs(
                day, srs_cache, offline=offline, number_offset=10000
            )
            reports[str(day)] = report
            matches, candidates = match_frame(frame, catalog, NOAAMatchSettings())
            noaa_matches.extend(matches)
            noaa_evidence.extend(candidates)
            record.update(noaa_status="available", srs_valid_at=report["valid_at"])
        except (OSError, URLError, ValueError) as error:
            record.update(noaa_status="reference_unavailable", noaa_error=str(error))
            noaa_matches.extend(
                {
                    "node_id": n,
                    "noaa_ids": [],
                    "noaa_match_status": "reference_unavailable",
                }
                for n in selected.node_id
            )
        coverage.append(record)
    validated = nodes.merge(
        pd.DataFrame(harp_matches), on="node_id", validate="one_to_one"
    ).merge(pd.DataFrame(noaa_matches), on="node_id", validate="one_to_one")
    lookup = validated.set_index("node_id")
    audits = []
    for event in events.itertuples():
        members = lookup.loc[event.parents + event.children]
        harps = sorted({int(h) for h in members.harpnum.dropna()})
        noaa = sorted({n for group in members.noaa_ids for n in group})
        harp_status = (
            "unresolved"
            if not members.match_status.eq("matched").all()
            else ("same_harp" if len(harps) == 1 else "cross_harp_review")
        )
        noaa_sets = members.noaa_ids.map(tuple)
        noaa_status = (
            "unresolved"
            if not members.noaa_match_status.eq("matched").all()
            else ("same_noaa" if noaa_sets.nunique() == 1 else "different_noaa_review")
        )
        audits.append(
            {
                "event_id": event.event_id,
                "kind": event.kind,
                "interpretation": event.interpretation,
                "harp_status": harp_status,
                "harpnums": harps,
                "noaa_status": noaa_status,
                "noaa_ids": noaa,
                "manual_review_required": event.kind in {"split", "merge"},
                "physical_confirmation": "not_assessed",
            }
        )
    audit = pd.DataFrame(audits)
    queue = audit[audit.manual_review_required].copy()
    for column in ("reviewer", "reviewed_at", "assessment", "notes"):
        queue[column] = "unreviewed" if column == "assessment" else ""
    queue_path = output / "manual_review.csv"
    manifest_path = output / "validation_manifest.json"
    if queue_path.exists() and manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["tracking_sha256"] != before:
            raise ValueError(
                "Existing manual review belongs to different tracking results; use a new output."
            )
        previous_queue = read_table(queue_path).set_index("event_id")
        for column in ("reviewer", "reviewed_at", "assessment", "notes"):
            queue[column] = queue.event_id.map(previous_queue[column]).fillna(
                queue[column]
            )
    tables = {
        "validated_nodes": validated,
        "event_validation": audit,
        "reference_coverage": pd.DataFrame(coverage),
        "harp_overlaps": pd.DataFrame(overlaps),
        "noaa_candidates": pd.DataFrame(noaa_evidence),
        "manual_review": queue,
    }
    for name, table in tables.items():
        write_table(table, output / f"{name}.csv")
    if before != fingerprints(tracking):
        raise RuntimeError("Reference validation changed solver outputs.")
    manifest = {
        "tracking_sha256": before,
        "offline": offline,
        "reports": list(reports.values()),
        "noaa_settings": asdict(NOAAMatchSettings()),
        "harp_settings": {
            "min_coverage": 0.5,
            "min_margin": 0.2,
            "membership": "bitmap >= 33",
        },
        "code_sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in ("independent_review.py", "harp_validation.py", "noaa.py")
        },
        "harp_status_counts": validated.match_status.value_counts().to_dict(),
        "noaa_status_counts": validated.noaa_match_status.value_counts().to_dict(),
        "policy": "Catalogs are identity references only. No catalog feedback into tracking or morphology events. Manual review remains pending until a human records it.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return tables
