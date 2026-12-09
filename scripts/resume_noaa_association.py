"""Resume only NOAA association using a completed run's saved configuration."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import click

from ar_tracker.catalogs.independent_review import fingerprints
from ar_tracker.pipeline.server_config import (
    AnalysisConfig,
    AssociationConfig,
    ExecutionConfig,
    SequenceConfig,
    ServerConfig,
    StorageConfig,
    VisualConfig,
)
from ar_tracker.pipeline.server_pipeline import (
    output_lock,
    pipeline_logging,
    write_json,
)
from ar_tracker.pipeline.server_postprocessing import associate_sequence
from ar_tracker.tracking.temporal import TemporalSettings


@click.command()
@click.option(
    "--run",
    "root",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option(
    "--allow-invalid-reports",
    is_flag=True,
    help="Preserve malformed reports and mark affected detections reference_unavailable.",
)
@click.option(
    "--allow-missing-reports",
    is_flag=True,
    help="Continue on SRS HTTP 404; mark affected detections reference_unavailable.",
)
def main(
    root: Path, allow_invalid_reports: bool, allow_missing_reports: bool
) -> None:
    """Reuse saved tracking results without preparation, optimization, or animation."""
    root = root.resolve()
    try:
        with output_lock(root), pipeline_logging(root):
            saved = json.loads((root / "resolved_config.json").read_text())
            storage = saved["storage"]
            config = ServerConfig(
                sequence=SequenceConfig(**saved["sequence"]),
                storage=StorageConfig(
                    output=root,
                    detector_root=Path(storage["detector_root"]),
                    cache_roots=tuple(
                        Path(path) for path in storage.get("cache_roots", [])
                    ),
                ),
                execution=ExecutionConfig(**saved["execution"]),
                tracking=TemporalSettings(**saved["tracking"]),
                visuals=VisualConfig(**saved["visuals"]),
                association=AssociationConfig(**saved["association"]),
                analysis=AnalysisConfig(**saved["analysis"]),
            )
            before = fingerprints(root / "visible_tracking")
            started = datetime.now(UTC).isoformat()
            click.echo(
                "Resuming NOAA association from saved results; all earlier stages are bypassed."
            )
            outputs = associate_sequence(
                config,
                allow_invalid_reports=allow_invalid_reports,
                allow_missing_reports=allow_missing_reports,
            )
            if before != fingerprints(root / "visible_tracking"):
                raise RuntimeError(
                    "NOAA association changed the saved tracking results."
                )
            review = json.loads(
                (root / "noaa_association/noaa_review.json").read_text()
            )
            write_json(
                root / "association_resume.json",
                {
                    "status": "complete",
                    "started_utc": started,
                    "finished_utc": datetime.now(UTC).isoformat(),
                    "tracking_sha256": before,
                    "allow_invalid_reports": allow_invalid_reports,
                    "allow_missing_reports": allow_missing_reports,
                    "unavailable_reports": review["unavailable_reports"],
                    "reference_unavailable_detections": review[
                        "reference_unavailable_detections"
                    ],
                    "outputs": [str(path) for path in outputs],
                },
            )
            click.echo(
                f"Complete: {root / 'noaa_association'}; unavailable reports: {review['unavailable_reports']}; affected detections: {review['reference_unavailable_detections']}."
            )
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()
