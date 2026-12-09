"""Independent NOAA association, archive publication, and research reports."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ar_tracker.catalogs.independent_review import fingerprints, read_table, write_table
from ar_tracker.catalogs.noaa_review import review_noaa
from ar_tracker.pipeline.server_config import ServerConfig


def associate_sequence(
    config: ServerConfig,
    *,
    allow_invalid_reports: bool = False,
    allow_missing_reports: bool = False,
) -> list[Path]:
    """Save independent NOAA evidence and a labeled visible-disk overview."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ar_tracker.pipeline.server_pipeline import write_json
    from ar_tracker.visualization.temporal_figures import draw_frame

    root = config.storage.output
    tracking = root / "visible_tracking"
    output = root / "noaa_association"
    before = fingerprints(tracking)
    tables = review_noaa(
        tracking,
        output,
        root / "reference_cache" / "srs",
        offline=config.execution.offline,
        number_offset=config.association.number_offset,
        allow_invalid_reports=allow_invalid_reports,
        allow_missing_reports=allow_missing_reports,
    )
    manifest = json.loads((output / "noaa_review.json").read_text())
    nodes = read_table(tracking / "nodes.csv").merge(
        tables["nodes"][["node_id", "noaa_ids", "noaa_match_status"]],
        on="node_id",
        validate="one_to_one",
    )
    write_table(nodes, output / "validated_nodes.csv")
    write_json(
        output / "validation_manifest.json",
        {
            "tracking_sha256": before,
            "noaa_status_counts": nodes.noaa_match_status.value_counts().to_dict(),
            "scope": "Independent NOAA SRS associations; HARP is not assessed.",
            "noaa_review": manifest,
        },
    )
    lookup = {node["node_id"]: node for node in nodes.to_dict("records")}
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    figure, axes = plt.subplots(2, 3, figsize=(18, 11), layout="constrained")
    try:
        for axis, index in zip(
            axes.flat,
            np.linspace(0, config.sequence.count - 1, 6).astype(int),
            strict=True,
        ):
            draw_frame(axis, tracking, int(index), lookup)
        figure.suptitle(
            "Independent NOAA SRS associations\n"
            "A: tracked AR hypothesis; T: component segment; NOAA: catalog association"
        )
        for suffix in ("png", "pdf", "svg"):
            figure.savefig(figures / f"noaa_overview.{suffix}", dpi=config.analysis.dpi)
    finally:
        plt.close(figure)
    if fingerprints(tracking) != before:
        raise RuntimeError("NOAA association changed tracking results.")
    return [
        *sorted(path for path in output.rglob("*") if path.is_file()),
        *(Path(report["path"]) for report in manifest["reports"] if report["path"]),
    ]


def archive_sequence(config: ServerConfig, key: str) -> list[Path]:
    """Publish an immutable Parquet snapshot including separate NOAA tables."""
    from ar_tracker.pipeline.server_pipeline import write_json
    from ar_tracker.storage.archive import export_archive

    root = config.storage.output
    destination = export_archive(
        [root / "visible_tracking"],
        root / "archive",
        f"run-{key[:16]}-{time.time_ns()}",
        association=root / "noaa_association",
    )
    pointer = root / "archive_manifest.json"
    write_json(pointer, {"snapshot": str(destination), "input_key": key})
    return [pointer, *sorted(path for path in destination.rglob("*") if path.is_file())]


def analyze_sequence(config: ServerConfig, key: str) -> list[Path]:
    """Publish a separate PDF/SVG/PNG research bundle with NOAA audit coverage."""
    from ar_tracker.pipeline.server_pipeline import write_json
    from ar_tracker.visualization.research_export import export_results

    root = config.storage.output
    destination = (
        root.with_name(f"{root.name}_analysis") / f"run-{key[:16]}-{time.time_ns()}"
    )
    export_results(
        root,
        destination,
        dpi=config.analysis.dpi,
        examples_per_kind=config.analysis.examples_per_kind,
        validation_dir=root / "noaa_association",
    )
    pointer = root / "analysis_manifest.json"
    write_json(pointer, {"report": str(destination), "input_key": key})
    return [pointer, *sorted(path for path in destination.rglob("*") if path.is_file())]
