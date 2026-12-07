"""Prepare prediction-blind observation windows for human temporal annotation."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ar_tracker.evaluation.fragmentation import checksum, read_inventory, read_table


def sample_windows(
    inventory: pd.DataFrame, count: int, *, span: int = 12, seed: int = 42
) -> pd.DataFrame:
    """Sample disjoint blocks before inspecting predictions or catalog agreement.

    Notes
    -----
    Development blocks use the first 40% of the schedule; held-out blocks use
    the final 40%. The intervening 20% is excluded. Reviewers must additionally
    check that physical histories do not cross the development/test boundary.
    This is a pilot sample, not a claim of population-wide accuracy.
    """
    rng = np.random.default_rng(seed)
    length = len(inventory)
    rows = []
    for partition, start, end, requested in (
        ("development", 0, int(0.4 * length), (count + 1) // 2),
        ("held_out", int(0.6 * length), length, count // 2),
    ):
        candidates = [
            first
            for first in range(start, end - span + 1, span)
            if inventory.loc[inventory.frame.between(first, first + span - 1), "status"]
            .eq("ok")
            .sum()
            >= 3
        ]
        if len(candidates) < requested:
            raise ValueError(
                f"Only {len(candidates)} eligible {span}-slot blocks in {partition}; reduce --review-windows."
            )
        for first in sorted(
            rng.choice(candidates, size=requested, replace=False).tolist()
        ):
            rows.append(
                {
                    "window_id": f"{partition}_{first:05d}",
                    "partition": partition,
                    "first_frame": first,
                    "last_frame": first + span - 1,
                    "sampling": "uniform disjoint schedule blocks, independent of tracking predictions",
                }
            )
    return pd.DataFrame(rows)


def draw_observation(tracking: Path, row: Any, destination: Path) -> None:
    """Render component polygons and local IDs without predicted tracks or AR IDs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ar_tracker.tracking.temporal_tracking import load_frame
    from ar_tracker.visualization.method_walkthrough import draw_polygon

    stamp = row.timestamp.strftime("%Y%m%d_%H%M")
    path = tracking / "frames" / f"{stamp}.npz"
    if not path.exists():
        path = tracking / "frames" / f"{stamp}.json.gz"
    frame = load_frame(path, int(row.frame))
    with np.load(tracking / "los" / f"{stamp}.npz", allow_pickle=False) as bundle:
        field = bundle["magnetogram"]
    figure, axis = plt.subplots(figsize=(9, 9), layout="constrained")
    axis.imshow(
        field[::4, ::4],
        origin="lower",
        cmap="gray",
        vmin=-300,
        vmax=300,
        extent=(-0.5, field.shape[1] - 0.5, -0.5, field.shape[0] - 0.5),
    )
    for detection in frame.detections:
        draw_polygon(axis, detection.polygon, color="#e69500", linewidth=0.8)
        point = detection.polygon.representative_point()
        axis.text(
            point.x,
            point.y,
            str(detection.component_id),
            color="white",
            fontsize=8,
            bbox={"facecolor": "black", "alpha": 0.75, "pad": 1},
        )
    axis.set(
        xlabel="Native x (pixel)",
        ylabel="Native y (pixel)",
        title=f"Frame {row.frame} | scheduled {row.timestamp.isoformat()}\nAcquired {row.observed_utc.isoformat()}",
    )
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def prepare_review(
    tracking: Path, output: Path, frame_count: int, count: int, *, images: bool = True
) -> None:
    """Write sampled windows, blank labels, and available observation panels."""
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Review output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    inventory = read_inventory(tracking)
    inventory = inventory[inventory.frame.lt(frame_count)].copy()
    windows = sample_windows(inventory, count)
    windows.to_csv(output / "windows.csv", index=False)
    nodes = read_table(tracking / "nodes.csv")
    rows, cards, assets = [], [], []
    for window in windows.itertuples():
        members = nodes[nodes.frame.between(window.first_frame, window.last_frame)]
        for node in members.itertuples():
            rows.append(
                {
                    "window_id": window.window_id,
                    "partition": window.partition,
                    "node_id": node.node_id,
                    "frame": node.frame,
                    "component_id": node.component_id,
                    "timestamp": node.timestamp.isoformat(),
                    "area_px2": node.area_px2,
                    "truth_parent_ids": "",
                    "truth_identity_labels": "",
                    "review_status": "unreviewed",
                    "reviewer": "",
                    "notes": "",
                }
            )
        cards.append(f"<h2>{html.escape(window.window_id)}</h2>")
        schedule = inventory[
            inventory.frame.between(window.first_frame, window.last_frame)
        ]
        for slot in schedule.itertuples():
            stamp = slot.timestamp.strftime("%Y%m%d_%H%M")
            raw = tracking / "los" / f"{stamp}.npz"
            destination = output / f"frame_{slot.frame:05d}.png"
            if images and slot.status == "ok" and raw.is_file():
                draw_observation(tracking, slot, destination)
                assets.append(
                    {
                        "frame": int(slot.frame),
                        "status": "rendered",
                        "source": str(raw.resolve()),
                        "source_sha256": checksum(raw),
                    }
                )
                cards.append(
                    f'<figure><a href="{destination.name}"><img loading="lazy" src="{destination.name}" alt="Frame {slot.frame}"></a><figcaption>Frame {slot.frame}; click for full size</figcaption></figure>'
                )
            else:
                status = (
                    str(slot.status)
                    if slot.status != "ok"
                    else "image_not_exported"
                    if not images
                    else "local_image_unavailable"
                )
                assets.append({"frame": int(slot.frame), "status": status})
                cards.append(f"<p>Frame {slot.frame}: {html.escape(status)}</p>")
    pd.DataFrame(rows).to_csv(output / "annotation_template.csv", index=False)
    instructions = """<h1>Temporal association review</h1>
<p>These windows were sampled independently of tracking predictions and NOAA matches. Images show local component IDs only. The CSV contains no predicted links or inferred AR identities.</p>
<p>For each reviewed detection, enter all expected predecessor node IDs in truth_parent_ids as a JSON list, for example [\"012:0001\"]. Use [] only after confirming there is no predecessor inside the window. Mark a window's first detections as boundary or uncertain when earlier context is needed. Identify missing successors and branch events by reviewing the complete sequence, not only proposed algorithm links.</p>
<p>truth_identity_labels may contain reviewer-defined labels in a JSON list. Reuse labels across components only when justified. Use review_status reviewed, uncertain, boundary, or unreviewed; record reviewer and notes. Blank fields are not negative ground truth. These labels have not been completed or scored automatically.</p>
<p>Development and held-out periods are separated in time. Before scoring, verify that the same physical history does not appear in both, have a second reviewer assess a subset, and resolve or retain disagreements explicitly. Full-disk views are preparation aids; inspect native crops and additional context when the images do not resolve an association. Detection recall requires separately annotating missed regions.</p>"""
    document = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Prediction-blind temporal review</title><style>body{font:16px system-ui;max-width:1100px;margin:30px auto}img{width:100%;max-width:850px}figure{margin:20px 0}</style>'
        + instructions
        + "".join(cards)
        + "</html>"
    )
    (output / "review.html").write_text(document)
    manifest = {
        "seed": 42,
        "window_slots": 12,
        "windows": windows.to_dict("records"),
        "annotated_detections": 0,
        "template_detections": len(rows),
        "scope": "Pilot observation windows; no temporal ground truth supplied.",
        "source_sha256": {
            str((tracking / name).resolve()): checksum(tracking / name)
            for name in ("nodes.csv", "inventory.csv")
        },
        "code_sha256": checksum(Path(__file__)),
        "assets": assets,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
