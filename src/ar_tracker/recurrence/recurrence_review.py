"""Self-contained notebook galleries for every passage pair, frame, and branch."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import textwrap
import zlib
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import shape

from ar_tracker.data.tracking_io import read_frame, read_metadata
from ar_tracker.recurrence.recurrence import (
    MagneticObservation,
    RecurrenceSettings,
    build_passages,
    magnetic_shear_pixels_per_day,
    predict_position,
    wrap_degrees,
)
from ar_tracker.geometry.solar_rotation import (
    CARRINGTON_SYNODIC_DEG_PER_DAY,
    carrington_rate,
)


def score_state(row: dict | None) -> str:
    """Distinguish an uncomputed score from a measured low similarity."""
    if row is None:
        return "not_eligible"
    if str(row["status"]).startswith("rejected_"):
        return "not_computed"
    comparisons = row.get("magnetic_comparisons")
    return "complete" if pd.notna(comparisons) and comparisons > 0 else "partial"


def _png(image: Image.Image) -> str:
    buffer = BytesIO()
    image.quantize(
        colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE
    ).save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode()


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def embed_review(path: Path, height: int = 1150) -> str:
    """Embed a standalone gallery, including its data, without a running kernel."""
    return f'<iframe title="Recurrence visual review" style="width:100%;height:{height}px;border:1px solid #ccc" srcdoc="{html.escape(path.read_text(), quote=True)}"></iframe>'


def _write_review(payload: dict, destination: Path) -> Path:
    template = Path(__file__).with_name("recurrence_review.html").read_text()
    packed = base64.b64encode(
        zlib.compress(
            json.dumps(
                _clean(payload), separators=(",", ":"), allow_nan=False
            ).encode(),
            level=6,
        )
    ).decode()
    destination.write_text(template.replace("__PACKED_DATA__", packed))
    return destination


def _thumbnail(
    field: np.ndarray,
    features: list[dict],
    members: pd.DataFrame,
    full_disk: bool = False,
) -> tuple[str, list[int]]:
    polygons = [shape(item["geometry"]) for item in features]
    if full_disk:
        low, high, size = np.array([0, 0]), np.array(field.shape[::-1]), 512
    else:
        bounds = np.array([polygon.bounds for polygon in polygons])
        low = np.maximum(np.floor(bounds[:, :2].min(axis=0)).astype(int) - 60, 0)
        high = np.minimum(
            np.ceil(bounds[:, 2:].max(axis=0)).astype(int) + 60, field.shape[::-1]
        )
        size = 300
    gray = np.uint8(
        np.clip(
            (np.nan_to_num(field[low[1] : high[1], low[0] : high[0]], nan=0) + 300)
            / 600,
            0,
            1,
        )
        * 255
    )
    picture = Image.fromarray(gray[::-1]).convert("RGB")
    ratio = size / max(picture.size)
    picture = picture.resize(
        (max(1, round(picture.width * ratio)), max(1, round(picture.height * ratio))),
        Image.Resampling.LANCZOS,
    )
    draw = ImageDraw.Draw(picture)
    by_component = {row.component_id: row for row in members.itertuples()}
    for feature, polygon in zip(features, polygons, strict=True):
        parts = polygon.geoms if hasattr(polygon, "geoms") else [polygon]
        for part in parts:
            for ring in (part.exterior, *part.interiors):
                coordinates = (np.asarray(ring.coords) - low) * ratio
                coordinates[:, 1] = picture.height - 1 - coordinates[:, 1]
                draw.line(
                    [tuple(point) for point in coordinates], fill=(255, 170, 0), width=1
                )
        node = by_component.get(feature["component_id"])
        if node is not None:
            identity = f"A{int(node.ar_id)}" if pd.notna(node.ar_id) else "blend"
            label = identity if full_disk else f"{identity}/T{node.track_id}"
            position = (
                (polygon.centroid.x - low[0]) * ratio,
                picture.height - 1 - (polygon.centroid.y - low[1]) * ratio,
            )
            draw.text(
                position, label, fill="yellow", stroke_width=1, stroke_fill="black"
            )
    return _png(picture), [int(low[0]), int(low[1]), int(high[0]), int(high[1])]


def _load_evidence(output: Path) -> tuple[dict, list[dict]]:
    config = json.loads((output / "recurrence_config.json").read_text())
    for filename, expected in config["code_sha256"].items():
        if (
            hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError(
                "Recurrence code changed; rerun association before reviewing."
            )
    for filename, expected in config["input_sha256"].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
            raise ValueError(
                "Tracking tables changed; rerun association before reviewing."
            )
    observations = []
    for source in config["source_runs"]:
        run = Path(source).name
        cache = output / "evidence" / run
        payload = json.loads((cache / "observations.json").read_text())
        for row in payload["observations"]:
            record = dict(row)
            with np.load(cache / record.pop("map_file"), allow_pickle=False) as data:
                record["magnetic_map"] = data["magnetic_map"]
            observations.append(record)
    return config, observations


def _static_review_images(
    passages: list[dict], events: list[dict], directory: Path
) -> tuple[list[Path], list[Path]]:
    """Provide complete image sheets when notebook script execution is blocked."""
    font = ImageFont.load_default(size=13)
    sheets, branches = [], []
    for start in range(0, len(passages), 24):
        selected = passages[start : start + 24]
        columns, rows = 6, (len(selected) + 5) // 6
        sheet = Image.new("RGB", (columns * 230, 35 + rows * 235), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text(
            (12, 8),
            f"All passage prototypes — {start + 1}–{start + len(selected)} / {len(passages)}; field scale ±300 G",
            fill="black",
            font=font,
        )
        for index, record in enumerate(selected):
            x, y = (index % columns) * 230, 35 + (index // columns) * 235
            draw.text((x + 5, y + 2), record["id"], fill="black", font=font)
            if record.get("image"):
                picture = Image.open(
                    BytesIO(base64.b64decode(record["image"]))
                ).convert("RGB")
                picture.thumbnail((220, 175))
                sheet.paste(picture, (x + (230 - picture.width) // 2, y + 23))
            draw.text(
                (x + 5, y + 202),
                record["representative_time"][:16].replace("T", " "),
                fill="black",
                font=font,
            )
            draw.text(
                (x + 5, y + 218),
                "Reliable prototype"
                if record["representative_reliable"]
                else "Unreliable fallback",
                fill="black",
                font=font,
            )
        path = directory / f"passages_{start // 24 + 1:03d}.png"
        sheet.quantize(colors=128).save(path, optimize=True)
        sheets.append(path)
    for event in events:
        panels = event["panels"]
        columns = min(4, len(panels))
        rows = (len(panels) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * 270, 110 + rows * 350), "white")
        draw = ImageDraw.Draw(sheet)
        heading = f"{event['id']} · component {event['kind']} · {event['interpretation']}\nAssociation score {event['score']:.3f}; observed context only; no physical event confirmation"
        heading_lines = [
            line
            for part in heading.splitlines()
            for line in textwrap.wrap(part, sheet.width // 8)
        ]
        for line, part in enumerate(heading_lines):
            draw.text((8, 8 + line * 17), part, fill="black", font=font)
        for index, panel in enumerate(panels):
            x, y = (index % columns) * 270, 110 + (index // columns) * 350
            draw.text(
                (x + 5, y + 2),
                f"Frame {panel['frame']} · {panel['timestamp'][:16].replace('T', ' ')}",
                fill="black",
                font=font,
            )
            draw.text((x + 5, y + 20), panel["status"], fill="black", font=font)
            if panel.get("image"):
                picture = Image.open(BytesIO(base64.b64decode(panel["image"]))).convert(
                    "RGB"
                )
                picture.thumbnail((255, 180))
                sheet.paste(picture, (x + (270 - picture.width) // 2, y + 43))
            else:
                draw.text(
                    (x + 6, y + 100),
                    "No valid measured image",
                    fill="#aa3333",
                    font=font,
                )
            text = (
                "Valid image; selected AR undetected."
                if panel.get("no_selected_component")
                else ""
            )
            for member in panel["members"]:
                identity = (
                    int(member["ar_id"]) if pd.notna(member["ar_id"]) else "blend"
                )
                text += f"\n{member['role']}: {member['node_id']} A{identity}/T{member['track_id']}"
            line = 0
            for item in text.splitlines():
                for wrapped in textwrap.wrap(item, 36):
                    draw.text(
                        (x + 5, y + 235 + line * 15), wrapped, fill="black", font=font
                    )
                    line += 1
        path = directory / f"branch_{event['id'].replace(':', '_')}.png"
        sheet.quantize(colors=128).save(path, optimize=True)
        branches.append(path)
    return sheets, branches


def _event_records(
    run: str, nodes: pd.DataFrame, events: pd.DataFrame, inventory: pd.DataFrame
) -> tuple[list[dict], dict]:
    """Preserve every branch and include its observed predecessor/successor context."""
    lookup = nodes.set_index("node_id")
    schedule = inventory.set_index("frame")
    incoming = {node: event for event in events.itertuples() for node in event.children}
    outgoing = {node: event for event in events.itertuples() for node in event.parents}
    recipes = defaultdict(list)
    records = []
    for event in events[events.kind.isin(["split", "merge"])].itertuples():
        original = set(event.parents + event.children)
        context = set(original)
        for node in event.parents:
            context.update(incoming[node].parents)
        for node in event.children:
            context.update(outgoing[node].children)
        selected = lookup.loc[sorted(context)]
        record = {
            "id": f"{run}:E{event.event_id}",
            "timestamp": schedule.loc[
                int(lookup.loc[event.children[0], "frame"]), "timestamp"
            ],
            "kind": event.kind,
            "interpretation": event.interpretation,
            "score": event.score,
            "parents": event.parents,
            "children": event.children,
            "support_observations": event.support_observations,
            "separation_px": event.separation_px,
            "residual_divergence_px": event.residual_divergence_px,
            "panels": [],
        }
        for frame in range(int(selected.frame.min()), int(selected.frame.max()) + 1):
            scheduled = schedule.loc[frame]
            members = selected[selected.frame == frame].reset_index()
            panel = {
                "timestamp": scheduled.timestamp,
                "frame": frame,
                "status": scheduled.status,
                "members": [
                    {
                        "node_id": row.node_id,
                        "ar_id": row.ar_id,
                        "ar_ids": getattr(row, "ar_ids", None),
                        "track_id": row.track_id,
                        "role": "parent"
                        if row.node_id in event.parents
                        else "child"
                        if row.node_id in event.children
                        else "context",
                    }
                    for row in members.itertuples()
                ],
            }
            record["panels"].append(panel)
            if scheduled.status == "ok":
                recipes[frame].append((panel, members))
        records.append(record)
    return records, recipes


def build_review_galleries(
    output: Path, *, static_images: bool = False
) -> dict[str, Path]:
    """Create exhaustive pair, frame, and branch galleries as portable HTML files.

    Parameters
    ----------
    output : Path
        Directory containing the recurrence association tables and evidence.
    static_images : bool, optional
        Also export passage contact sheets and branch PNG panels. Interactive
        notebook review does not need these large image collections.

    Notes
    -----
    Passage thumbnails are deduplicated. All ordered source/target selections
    are available, including pairs excluded by time or geometry and pairs that
    cannot be recurrence candidates. Uncomputed scores are not displayed as
    measured zero similarity. The browser recomputes representative map
    previews, never the saved association score over multiple prototypes.
    """
    config, observations = _load_evidence(output)
    settings = config["settings"]
    rotation_settings = RecurrenceSettings(**settings)
    passage_table = pd.read_csv(output / "passages.csv")
    candidates = pd.read_csv(output / "candidates.csv")
    review = output / "review"
    review.mkdir(exist_ok=True)
    by_id = defaultdict(list)
    for observation in observations:
        by_id[observation["passage_id"]].append(observation)
    passages, recipes = [], defaultdict(list)
    for row in passage_table.itertuples():
        measured = by_id[row.passage_id]
        trusted = [o for o in measured if o["reliable"]]
        representative = min(
            trusted or measured, key=lambda o: abs(o["stonyhurst_deg"])
        )
        magnetic_map = representative["magnetic_map"]
        record = {
            "id": row.passage_id,
            "family": row.recurrent_family_id,
            "first_seen": row.first_seen,
            "last_seen": row.last_seen,
            "reference_time": row.reference_time,
            "latitude": row.latitude_deg,
            "longitude": row.carrington_deg,
            "residual_rate": row.rotation_residual_deg_day,
            "rotation_rate_deg_day": float(carrington_rate(row.latitude_deg)),
            "reliable_observations": row.reliable_observations,
            "representative_time": representative["timestamp"],
            "representative_latitude": representative["latitude_deg"],
            "representative_reliable": representative["reliable"],
            "map": base64.b64encode(
                zlib.compress(magnetic_map.astype("<f4").tobytes())
            ).decode(),
            "map_size": magnetic_map.shape[1],
            "shear_pixels_per_day": magnetic_shear_pixels_per_day(
                representative["latitude_deg"], magnetic_map.shape[1], rotation_settings
            ).tolist(),
            "history": [
                {
                    key: o[key]
                    for key in (
                        "timestamp",
                        "latitude_deg",
                        "carrington_deg",
                        "stonyhurst_deg",
                        "mu",
                        "reliable",
                    )
                }
                for o in measured
            ],
        }
        passages.append(record)
        recipes[row.passage_id.rsplit(":A", 1)[0]].append(
            (record, representative["node_ids"])
        )
    frames, branch_events = [], []
    enriched = pd.read_csv(output / "nodes.csv")
    family_by_node = {
        (row.tracking_run, row.node_id): (row.passage_id, row.recurrent_family_id)
        for row in enriched.itertuples()
    }
    for source_name in config["source_runs"]:
        source = Path(source_name)
        run = source.name
        nodes = pd.read_csv(source / "nodes.csv")
        events = pd.read_csv(source / "events.csv")
        for column in ("parents", "children"):
            events[column] = events[column].map(json.loads)
        inventory = pd.read_csv(source / "inventory.csv")
        frame_by_node = nodes.set_index("node_id").frame.to_dict()
        events_by_frame = defaultdict(list)
        for event in events[
            ["event_id", "kind", "interpretation", "parents", "children", "score"]
        ].to_dict("records"):
            for frame_index in {
                frame_by_node[node] for node in event["parents"] + event["children"]
            }:
                events_by_frame[frame_index].append(event)
        branch, event_recipes = _event_records(run, nodes, events, inventory)
        branch_events.extend(branch)
        node_lookup = nodes.set_index("node_id")
        passage_recipes = defaultdict(list)
        for record, identifiers in recipes[run]:
            members = node_lookup.loc[identifiers].reset_index()
            passage_recipes[int(members.frame.iloc[0])].append((record, members))
        checksums = json.loads(
            (output / "evidence" / run / "observations.json").read_text()
        )["input_sha256"]
        for scheduled in inventory.itertuples():
            stamp = pd.Timestamp(scheduled.timestamp).strftime("%Y%m%d_%H%M")
            entry = {
                "run": run,
                "frame": scheduled.frame,
                "timestamp": scheduled.timestamp,
                "status": scheduled.status,
                "events": [],
                "nodes": [],
            }
            entry["events"] = events_by_frame[scheduled.frame]
            entry["nodes"] = nodes[nodes.frame == scheduled.frame][
                [
                    "node_id",
                    "ar_id",
                    "ar_ids",
                    "track_id",
                    "centroid_x_px",
                    "centroid_y_px",
                ]
            ].to_dict("records")
            for node in entry["nodes"]:
                node["passage"], node["family"] = family_by_node.get(
                    (run, node["node_id"]), (None, None)
                )
            cache = source / "los" / f"{stamp}.npz"
            if cache.is_file():
                metadata = read_metadata(cache)
                native = json.loads(metadata["meta_0"])
                entry["observer_longitude"] = float(native["crln_obs"])
                entry["observer_latitude"] = float(native["crlt_obs"])
                entry["observer_radius_ratio"] = float(native["rsun_ref"]) / float(
                    native["dsun_obs"]
                )
            if scheduled.status == "ok":
                with cache.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if checksums[f"los/{stamp}.npz"] != digest:
                    raise ValueError(
                        "LOS cache changed; rerun association before reviewing."
                    )
                frame = read_frame(source, scheduled.timestamp)
                with np.load(cache, allow_pickle=False) as data:
                    field = data["magnetogram"]
                members = nodes[nodes.frame == scheduled.frame]
                entry["image"], _ = _thumbnail(
                    field, frame["features"], members, full_disk=True
                )
                for record, selected in [
                    *passage_recipes[scheduled.frame],
                    *event_recipes[scheduled.frame],
                ]:
                    features = [
                        f
                        for f in frame["features"]
                        if f["component_id"] in set(selected.component_id)
                    ]
                    record["image"], record["pixel_bounds"] = _thumbnail(
                        field, features, selected, full_disk=selected.empty
                    )
                    if selected.empty:
                        record["no_selected_component"] = True
            frames.append(entry)
            if scheduled.frame % 25 == 0:
                print(f"Review images: {run} frame {scheduled.frame}", flush=True)
    frames.sort(key=lambda row: pd.Timestamp(row["timestamp"]))
    branch_events.sort(key=lambda row: pd.Timestamp(row["timestamp"]))
    index = {record["id"]: i for i, record in enumerate(passages)}
    candidate_review = candidates.copy()
    candidate_review["score_state"] = [
        score_state(row) for row in candidates.to_dict("records")
    ]
    candidate_review["display_score"] = candidate_review.score.where(
        candidate_review.score_state.isin(["complete", "partial"])
    )
    candidate_review.to_csv(review / "candidate_review.csv", index=False)
    matrix = candidate_review.pivot(
        index="source_passage", columns="target_passage", values="display_score"
    ).reindex(index=index, columns=index)
    matrix.to_csv(review / "all_pair_scores.csv")
    rows = []
    for row in candidates.to_dict("records"):
        row["source"] = index[row.pop("source_passage")]
        row["target"] = index[row.pop("target_passage")]
        row["score_state"] = score_state(row)
        rows.append(row)
    shared = {"settings": settings, "passages": passages}
    frame_passages = [
        {
            key: record[key]
            for key in (
                "id",
                "family",
                "first_seen",
                "reference_time",
                "latitude",
                "longitude",
                "residual_rate",
                "rotation_rate_deg_day",
            )
        }
        for record in passages
    ]
    paths = {
        "pairs": _write_review(
            {**shared, "mode": "pairs", "candidates": rows},
            review / "all_passage_pairs.html",
        ),
        "frames": _write_review(
            {
                "settings": settings,
                "passages": frame_passages,
                "mode": "frames",
                "observer_rotation_deg_day": float(CARRINGTON_SYNODIC_DEG_PER_DAY),
                "frames": frames,
            },
            review / "all_observations.html",
        ),
        "events": _write_review(
            {"mode": "events", "events": branch_events},
            review / "all_split_merge_events.html",
        ),
    }
    passage_sheets, branch_images = (
        _static_review_images(passages, branch_events, review)
        if static_images
        else ([], [])
    )
    (review / "manifest.json").write_text(
        json.dumps(
            {
                "passages": len(passages),
                "cartesian_combinations": len(passages) ** 2,
                "evaluated_pairs": len(rows),
                "scheduled_frames": len(frames),
                "branch_events": len(branch_events),
                "passage_sheets": [path.name for path in passage_sheets],
                "branch_images": [path.name for path in branch_images],
                "files": {key: path.name for key, path in paths.items()},
            },
            indent=2,
        )
    )
    return paths


def render_sequence_diagnostics(output: Path, *, cadence_minutes: int = 180) -> list[Path]:
    """Plot complete coverage, branch counts, and one family's modeled visibility."""
    config, records = _load_evidence(output)
    inventories, branches = [], []
    for source_name in config["source_runs"]:
        source = Path(source_name)
        inventory = pd.read_csv(source / "inventory.csv").assign(
            tracking_run=source.name
        )
        nodes = pd.read_csv(source / "nodes.csv")
        inventory["detections"] = inventory.frame.map(
            nodes.groupby("frame").size()
        ).fillna(0)
        inventories.append(inventory)
        events = pd.read_csv(source / "events.csv")
        for event in events[events.kind.isin(["split", "merge"])].itertuples():
            child = json.loads(event.children)[0]
            branches.append(
                {
                    "tracking_run": source.name,
                    "event_id": event.event_id,
                    "kind": event.kind,
                    "interpretation": event.interpretation,
                    "timestamp": nodes.set_index("node_id").loc[child, "timestamp"],
                }
            )
    coverage = pd.concat(inventories, ignore_index=True).sort_values("timestamp")
    branch_table = pd.DataFrame(
        branches,
        columns=["tracking_run", "event_id", "kind", "interpretation", "timestamp"],
    ).sort_values("timestamp")
    review = output / "review"
    review.mkdir(exist_ok=True)
    branch_table.to_csv(review / "all_branch_events.csv", index=False)
    paths = []
    figure, axes = plt.subplots(
        2, 1, figsize=(14, 6), sharex=True, layout="constrained"
    )
    for index, status in enumerate(("ok", "quality_rejected", "missing")):
        selected = coverage[coverage.status == status]
        axes[0].scatter(
            pd.to_datetime(selected.timestamp),
            [index] * len(selected),
            label=f"{status}: {len(selected)}",
            s=10,
        )
    axes[0].set(
        yticks=[0, 1, 2],
        yticklabels=["Measured", "Quality rejected", "Missing source"],
        title=f"Every scheduled timestamp ({len(coverage)}); failures do not disappear from the timeline",
    )
    axes[0].legend(loc="best")
    measured = coverage[coverage.status == "ok"]
    axes[1].scatter(
        pd.to_datetime(measured.timestamp),
        measured.detections,
        s=12,
        color="#477aab",
        label="Measured components",
    )
    for kind, marker in (("split", "^"), ("merge", "v")):
        selected = branch_table[branch_table.kind == kind]
        axes[1].scatter(
            pd.to_datetime(selected.timestamp),
            [-1 if kind == "split" else -2] * len(selected),
            marker=marker,
            label=f"Component {kind}: {len(selected)}",
            s=30,
        )
    axes[1].set(
        ylabel="Measured component count",
        xlabel="UTC",
        title="All selected component splits/merges; interpretation and context are in the event gallery",
    )
    axes[1].legend(loc="best")
    path = review / "coverage_and_events.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    paths.append(path)
    figure, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    counts = branch_table.interpretation.value_counts()
    if len(counts):
        ax.barh(counts.index, counts.values)
    else:
        ax.text(
            0.5,
            0.5,
            "No selected component branches",
            ha="center",
            transform=ax.transAxes,
        )
    ax.set(
        xlabel="Selected component events",
        title="Every branch interpretation; these are not confirmed physical events",
    )
    path = review / "branch_interpretations.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    paths.append(path)

    settings = RecurrenceSettings(**config["settings"])
    passages = {
        p.passage_id: p
        for p in build_passages(
            [MagneticObservation(**row) for row in records], settings
        )
    }
    passage_table = pd.read_csv(output / "passages.csv").set_index("passage_id")
    candidates = pd.read_csv(output / "candidates.csv")
    supported = candidates[candidates.status == "supported_recurrence"]
    source_id = (
        supported.sort_values("score", ascending=False).source_passage.iloc[0]
        if len(supported)
        else passage_table.reliable_observations.idxmax()
    )
    source_passage = passages[source_id]
    family = passage_table.loc[source_id, "recurrent_family_id"]
    family_ids = set(passage_table[passage_table.recurrent_family_id == family].index)
    observer_rows = []
    for source_name in config["source_runs"]:
        source = Path(source_name)
        for scheduled in pd.read_csv(source / "inventory.csv").itertuples():
            stamp = pd.Timestamp(scheduled.timestamp).strftime("%Y%m%d_%H%M")
            cache = source / "los" / f"{stamp}.npz"
            if cache.is_file():
                native = json.loads(read_metadata(cache)["meta_0"])
                observer_rows.append(
                    (
                        pd.Timestamp(scheduled.timestamp).timestamp(),
                        float(native["crln_obs"]),
                        float(native["crlt_obs"]),
                        float(native["rsun_ref"]) / float(native["dsun_obs"]),
                    )
                )
    observer_rows.sort()
    unwrapped = []
    for index, (time, angle, _, _) in enumerate(observer_rows):
        if not index:
            unwrapped.append(angle)
        else:
            raw = float(wrap_degrees(angle - observer_rows[index - 1][1]))
            expected = (
                -CARRINGTON_SYNODIC_DEG_PER_DAY
                * (time - observer_rows[index - 1][0])
                / 86400
            )
            unwrapped.append(unwrapped[-1] + raw + 360 * round((expected - raw) / 360))
    audit = []
    coverage_status = {
        pd.Timestamp(row.timestamp): row.status for row in coverage.itertuples()
    }
    model_frequency = f"{cadence_minutes}min"
    model_times = pd.date_range(
        pd.Timestamp(source_passage.observations[0].timestamp).ceil(model_frequency),
        pd.Timestamp(coverage.timestamp.iloc[-1]),
        freq=model_frequency,
    )
    for timestamp in model_times:
        time = timestamp.timestamp()
        observer = float(np.interp(time, [row[0] for row in observer_rows], unwrapped))
        prediction = predict_position(source_passage, timestamp.isoformat(), settings)
        longitude = float(wrap_degrees(prediction["carrington_deg"] - observer))
        b0 = np.deg2rad(
            np.interp(
                time,
                [row[0] for row in observer_rows],
                [row[2] for row in observer_rows],
            )
        )
        ratio = np.interp(
            time, [row[0] for row in observer_rows], [row[3] for row in observer_rows]
        )
        latitude = np.deg2rad(prediction["latitude_deg"])
        z = np.sin(latitude) * np.sin(b0) + np.cos(latitude) * np.cos(
            np.deg2rad(longitude)
        ) * np.cos(b0)
        audit.append(
            {
                "timestamp": timestamp.isoformat(),
                "source_passage": source_id,
                "predicted_stonyhurst_deg": longitude,
                "predicted_visible": bool(z > ratio),
                "observer_metadata_interpolated": time
                not in {row[0] for row in observer_rows},
                "coverage_status": coverage_status.get(timestamp, "not_scheduled"),
                "observation_kind": "prediction_only",
            }
        )
    audit = pd.DataFrame(audit)
    audit.to_csv(review / "visibility_prediction.csv", index=False)
    figure, ax = plt.subplots(figsize=(14, 5), layout="constrained")
    ax.fill_between(
        pd.to_datetime(audit.timestamp),
        -180,
        180,
        where=~audit.predicted_visible,
        color="#ddd",
        alpha=0.6,
        step="mid",
        label="Modeled invisibility of this source; no physical branch observations",
    )
    ax.axhline(90, linestyle=":", color="#aaa")
    ax.axhline(-90, linestyle=":", color="#aaa")
    trajectory = audit.predicted_stonyhurst_deg.to_numpy().copy()
    trajectory[np.r_[False, np.abs(np.diff(trajectory)) > 180]] = np.nan
    ax.plot(
        pd.to_datetime(audit.timestamp),
        trajectory,
        "--",
        color="#555",
        label=f"Surface prediction from {source_id}",
    )
    for identifier in sorted(family_ids):
        measured = passages[identifier].observations
        ax.scatter(
            pd.to_datetime([o.timestamp for o in measured]),
            [o.stonyhurst_deg for o in measured],
            s=18,
            label=f"Observed {identifier}",
        )
    ax.set(
        ylim=(-180, 180),
        ylabel="Observer-relative longitude [degree]",
        xlabel="UTC",
        title="Observed family versus unobserved surface prediction; the full-disk viewer shows all other regions",
    )
    ax.legend(loc="best", fontsize=8)
    path = review / "rotation_visibility.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    paths.append(path)
    return paths
