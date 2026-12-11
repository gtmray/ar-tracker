"""Resume NOAA association or final exports using a run's saved configuration."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
    _code_fingerprint,
    file_stats,
    fingerprint,
    output_lock,
    pipeline_logging,
    write_json,
)
from ar_tracker.pipeline.server_postprocessing import (
    analyze_sequence,
    archive_sequence,
    associate_sequence,
)
from ar_tracker.tracking.temporal import TemporalSettings


def resume_exports(config: ServerConfig) -> None:
    """Export completed tracking and NOAA results, checkpointing each stage.

    Notes
    -----
    Reference provenance must match the saved tracking inputs. These checkpoints
    are separate from the main pipeline, whose earlier failed manifest remains
    intact. No preparation, tracking, visualization, or association is invoked.
    """
    root = config.storage.output
    tracking = root / "visible_tracking"
    association = root / "noaa_association"
    before = fingerprints(tracking)
    validation = json.loads((association / "validation_manifest.json").read_text())
    if validation["tracking_sha256"] != before:
        raise ValueError("NOAA association belongs to a different tracking run.")
    review = json.loads((association / "noaa_review.json").read_text())
    for name, expected in review["input_sha256"].items():
        if hashlib.sha256((tracking / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"NOAA association input has changed: {name}")
    inputs = [
        root / "resolved_config.json",
        root / "state/track.json",
        tracking / "inventory.csv",
        *(tracking / name for name in before),
        *(
            association / name
            for name in (
                "validation_manifest.json",
                "noaa_review.json",
                "validated_nodes.csv",
                "noaa_nodes.csv",
                "noaa_events.csv",
                "noaa_candidates.csv",
            )
        ),
    ]
    key = fingerprint(
        {
            "config": config.as_dict(),
            "inputs": file_stats(inputs),
            "code": _code_fingerprint(),
        }
    )
    marker = root / "postprocessing_resume.json"
    state: dict[str, Any] = {
        "status": "running",
        "started_utc": datetime.now(UTC).isoformat(),
        "input_key": key,
        "tracking_sha256": before,
        "stages": {},
    }
    write_json(marker, state)
    try:
        actions = (("archive", archive_sequence), ("analyze", analyze_sequence))
        for name, action in actions:
            checkpoint = root / "state" / f"resume_{name}.json"
            saved = json.loads(checkpoint.read_text()) if checkpoint.is_file() else {}
            outputs = saved.get("outputs", {})
            if (
                saved.get("key") == key
                and outputs
                and all(Path(path).is_file() for path in outputs)
                and file_stats([Path(path) for path in outputs]) == outputs
            ):
                click.echo(f"Stage {name}: checkpoint current; skipping")
            else:
                click.echo(f"Stage {name}: starting")
                checkpoint.unlink(missing_ok=True)
                started = time.monotonic()
                artifacts = action(config, key)
                if not artifacts:
                    raise RuntimeError(f"Stage {name} did not produce any artifacts.")
                if fingerprints(tracking) != before:
                    raise RuntimeError(f"Stage {name} changed the saved tracking results.")
                saved = {
                    "key": key,
                    "outputs": file_stats(artifacts),
                    "elapsed_seconds": time.monotonic() - started,
                    "completed_utc": datetime.now(UTC).isoformat(),
                }
                write_json(checkpoint, saved)
                click.echo(f"Stage {name}: completed ({len(artifacts)} files)")
            state["stages"][name] = saved
            write_json(marker, state)
        state["status"] = "complete"
    except Exception as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        state["finished_utc"] = datetime.now(UTC).isoformat()
        write_json(marker, state)
    click.echo(f"Complete: archive and research exports; status: {marker}")
    archive = json.loads((root / "archive_manifest.json").read_text())
    analysis = json.loads((root / "analysis_manifest.json").read_text())
    click.echo(f"Archive: {archive['snapshot']}")
    click.echo(f"Reports: {analysis['report']}")


@click.command()
@click.option(
    "--run",
    "root",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option(
    "--exports-only",
    is_flag=True,
    help="Reuse completed NOAA association; run only archive and research exports.",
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
    root: Path,
    exports_only: bool,
    allow_invalid_reports: bool,
    allow_missing_reports: bool,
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
            if exports_only:
                click.echo(
                    "Reusing saved tracking and NOAA association; running only archive and research exports."
                )
                resume_exports(config)
                return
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
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()
