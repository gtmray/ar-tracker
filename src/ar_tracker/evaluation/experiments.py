"""Run isolated baseline, ablation, and profiling jobs on prepared observations."""

from __future__ import annotations

import json
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import asdict, fields, replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import click
import numpy as np
import pandas as pd

from ar_tracker.evaluation.fragmentation import (
    AuditData,
    checksum,
    load_audit_data,
    validate_data,
    write_audit,
)

VARIANTS = ("full_ilp", "greedy", "no_group", "no_rotation")
SENSITIVITY = {
    "birth_low": {"birth_death_cost": 0.40},
    "birth_high": {"birth_death_cost": 0.70},
    "gap_low": {"gap_penalty": 0.10},
    "gap_high": {"gap_penalty": 0.30},
    "branch_low": {"branch_penalty": 0.10},
    "branch_high": {"branch_penalty": 0.30},
    "fragmentation_short": {"fragmentation_max_frames": 1},
    "fragmentation_long": {"fragmentation_max_frames": 3},
}


def write_json(path: Path, value: Any) -> None:
    """Atomically update experiment state."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, default=str, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def preserve_incomplete(path: Path) -> None:
    """Keep interrupted outputs while allowing a clean retry."""
    if path.exists() and any(path.iterdir()):
        attempt = 1
        while path.with_name(f"{path.name}.incomplete-{attempt}").exists():
            attempt += 1
        path.rename(path.with_name(f"{path.name}.incomplete-{attempt}"))


def parse_sizes(value: str) -> list[int]:
    """Parse positive comma-separated profiling window sizes."""
    try:
        values = sorted({int(item) for item in value.split(",") if item.strip()})
    except ValueError as error:
        raise click.BadParameter(
            "Use comma-separated positive frame counts."
        ) from error
    if any(item <= 0 for item in values):
        raise click.BadParameter("Window sizes must be positive.")
    return values


def frame_path(tracking: Path, timestamp: pd.Timestamp) -> Path:
    """Locate either supported polygon representation without loading an image."""
    stamp = timestamp.strftime("%Y%m%d_%H%M")
    path = tracking / "frames" / f"{stamp}.npz"
    return path if path.is_file() else path.with_name(f"{stamp}.json.gz")


def input_fingerprints(tracking: Path, noaa: Path | None) -> dict[str, str]:
    """Identify source runs and the implementation used by every experiment."""
    inputs = {}
    for name in ("nodes.csv", "events.csv", "inventory.csv", "tracking_summary.json"):
        path = tracking / name
        inputs[str(path.resolve())] = checksum(path)
    if noaa:
        path = noaa / "noaa_nodes.csv"
        if not path.exists():
            path = noaa / "validated_nodes.csv"
        inputs[str(path.resolve())] = checksum(path)
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "evaluation/experiments.py",
        "evaluation/fragmentation.py",
        "evaluation/review.py",
        "tracking/temporal.py",
        "tracking/temporal_identity.py",
        "tracking/temporal_tracking.py",
        "geometry/disk_grid.py",
        "geometry/solar_rotation.py",
    ):
        path = root / relative
        inputs[str(path)] = checksum(path)
    return inputs


def load_frames(tracking: Path, inventory: pd.DataFrame) -> tuple[list, dict[str, str]]:
    """Load the original polygons and measured times, retaining missing slots."""
    from ar_tracker.tracking.temporal import ARFrame
    from ar_tracker.tracking.temporal_tracking import load_frame

    frames, inputs = [], {}
    for row in inventory.itertuples():
        if row.status == "ok":
            path = frame_path(tracking, row.timestamp)
            frame = load_frame(path, int(row.frame))
            if (
                pd.Timestamp(frame.timestamp) != row.timestamp
                or pd.Timestamp(frame.observed_utc) != row.observed_utc
            ):
                raise ValueError(
                    f"Prepared frame timestamps differ from inventory: {path}"
                )
            inputs[str(path.resolve())] = checksum(path)
        else:
            frame = ARFrame(
                int(row.frame),
                row.timestamp.isoformat(),
                row.timestamp.isoformat(),
                None,
                (),
                str(row.status),
            )
        frames.append(frame)
    return frames, inputs


def check_detections(frames: list, expected: pd.DataFrame) -> None:
    """Reject an ablation if its prepared detections differ from the source run."""
    rows = [
        {
            "node_id": detection.node_id,
            "frame": detection.frame,
            "area_px2": detection.polygon.area,
            "centroid_x_px": detection.polygon.centroid.x,
            "centroid_y_px": detection.polygon.centroid.y,
        }
        for frame in frames
        for detection in frame.detections
    ]
    actual = pd.DataFrame(rows).set_index("node_id").sort_index()
    source = expected.set_index("node_id").sort_index()
    if not actual.index.equals(source.index) or any(
        not np.allclose(actual[name], source[name], atol=1e-8, rtol=1e-12)
        for name in actual.columns
    ):
        raise ValueError(
            "Prepared polygons differ from the detections used in the original run."
        )


def run_experiment(
    tracking: Path,
    noaa: Path | None,
    output: Path,
    spec: dict[str, Any],
    expected_inputs: dict[str, str],
    time_limit: float,
) -> dict[str, Any]:
    """Execute one comparison in a fresh process and save full result tables."""
    from ar_tracker.tracking.temporal import TemporalSettings, solve_events

    started = time.perf_counter()
    source = load_audit_data(tracking, noaa)
    inventory = source.inventory[source.inventory.frame.lt(spec["frames"])].copy()
    frames, frame_inputs = load_frames(tracking, inventory)
    expected_nodes = source.nodes[source.nodes.frame.lt(spec["frames"])]
    check_detections(frames, expected_nodes)
    loaded = time.perf_counter()
    settings = TemporalSettings(
        **{
            name: value
            for name, value in source.settings.items()
            if name in {item.name for item in fields(TemporalSettings)}
        }
    )
    changes = {"solver_time_limit_seconds": time_limit, **spec.get("changes", {})}
    if spec["variant"] == "no_group":
        changes["fragmentation_max_frames"] = 0
    settings = replace(settings, **changes)
    click.echo(
        f"[{datetime.now(UTC).isoformat()}] {spec['name']}: {len(frames)} slots, generating and selecting events",
    )
    nodes, events, candidates, audit = solve_events(
        frames,
        settings,
        selection="greedy" if spec["variant"] == "greedy" else "ilp",
        predict_rotation=spec["variant"] != "no_rotation",
    )
    reproduction = None
    if (
        spec["variant"] == "full_ilp"
        and not spec.get("changes")
        and spec["frames"] == len(source.inventory)
    ):
        original = json.loads((tracking / "tracking_summary.json").read_text())
        reproduction = {
            "original_objective": original["objective"],
            "objective_matches": bool(
                np.isclose(
                    audit["objective"], original["objective"], atol=1e-6, rtol=1e-10
                )
            ),
            "original_hypotheses": original["hypotheses"],
            "hypothesis_count_matches": audit["hypotheses"] == original["hypotheses"],
        }
    for name, table in (
        ("nodes", nodes),
        ("events", events),
        ("candidates", candidates),
    ):
        serialized = table.copy()
        for column in serialized:
            if serialized[column].map(lambda item: isinstance(item, list)).any():
                serialized[column] = serialized[column].map(json.dumps)
        serialized.to_csv(output / f"{name}.csv", index=False)
    inventory.to_csv(output / "inventory.csv", index=False)
    audit["settings"] = asdict(settings)
    write_json(output / "tracking_summary.json", audit)
    catalog = None
    if source.noaa is not None:
        catalog = nodes.merge(
            source.noaa[["node_id", "noaa_ids", "noaa_match_status"]],
            on="node_id",
            validate="one_to_one",
        )
    data = AuditData(
        nodes,
        events,
        inventory,
        candidates,
        asdict(settings),
        catalog,
        {**expected_inputs, **frame_inputs},
    )
    validate_data(data)
    metrics = write_audit(data, output / "audit", tracking / "frames")
    for path, digest in {**expected_inputs, **frame_inputs}.items():
        if checksum(Path(path)) != digest:
            raise ValueError(f"An input changed during the experiment: {path}")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "spec": spec,
        "status": "complete",
        "audit": audit,
        "metrics": metrics,
        "timing_seconds": {
            "source_loading_and_validation": loaded - started,
            **audit["timing_seconds"],
            "worker_total_including_exports": time.perf_counter() - started,
        },
        "peak_process_rss_mib": peak / (1024**2 if sys.platform == "darwin" else 1024),
        "machine": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
            "cpu_description": Path("/proc/cpuinfo")
            .read_text()
            .split("model name", 1)[-1]
            .split("\n", 1)[0]
            .strip()
            if Path("/proc/cpuinfo").exists()
            else platform.processor(),
        },
        "versions": {
            name: version(name)
            for name in ("numpy", "pandas", "scipy", "sunpy", "shapely", "duckdb")
        },
        "solver": "scipy.optimize.milp / HiGHS"
        if spec["variant"] != "greedy"
        else "deterministic event-savings greedy",
        "ground_truth_accuracy_available": False,
        "original_run_reproduction": reproduction,
        "timing_scope": "Prepared polygons reused; tracking timings exclude magnetogram transfer and detector execution. Peak RSS includes source loading and report export in this fresh process.",
    }
    if spec["variant"] != "greedy":
        try:
            from scipy.optimize._highspy import _core

            result["highs_version"] = _core._Highs().version()
        except (ImportError, AttributeError):
            result["highs_version"] = (
                "unavailable through this SciPy build; see SciPy version"
            )
    write_json(output / "result.json", result)
    click.echo(f"[{datetime.now(UTC).isoformat()}] {spec['name']}: complete")
    return result


def comparison_table(output: Path, specs: list[dict[str, Any]]) -> pd.DataFrame:
    """Collect descriptive metrics without labeling agreement as accuracy."""
    rows = []
    for spec in specs:
        path = output / spec["name"] / "result.json"
        if not path.exists():
            rows.append({"experiment": spec["name"], "status": "incomplete"})
            continue
        result = json.loads(path.read_text())
        metrics, audit = result["metrics"], result["audit"]
        region_count = metrics["distinct_uniquely_matched_noaa_numbers"]
        regions = (
            pd.read_csv(output / spec["name"] / "audit/noaa_region_fragmentation.csv")
            if region_count
            else None
        )
        reproduction = result.get("original_run_reproduction")
        consistency = metrics["noaa_link_consistency"]
        eligible = sum(row["unique_endpoint_links"] for row in consistency)
        different = sum(row["different_noaa_links"] for row in consistency)
        rows.append(
            {
                "experiment": spec["name"],
                "status": "complete",
                "scheduled_frames": spec["frames"],
                "detections": metrics["detections"],
                "component_tracks": metrics["component_tracks"],
                "singleton_tracks": metrics["singleton_tracks"],
                "ar_hypotheses": metrics["ar_hypotheses"],
                "single_frame_ar_hypotheses": metrics["single_frame_ar_hypotheses"],
                "uniquely_matched_noaa_regions": region_count,
                "median_identities_per_noaa": float(regions.ar_hypotheses.median())
                if regions is not None
                else None,
                "median_dominant_frame_coverage_percent": 100
                * float(regions.dominant_identity_frame_fraction.median())
                if regions is not None
                else None,
                "grouped_continuations": audit["grouped_continuations"],
                "candidate_events": audit["hypotheses"],
                "objective": audit["objective"],
                "mip_gap": audit["mip_gap"],
                "reproduces_original_objective_and_hypotheses": all(
                    reproduction[key]
                    for key in ("objective_matches", "hypothesis_count_matches")
                )
                if reproduction
                else None,
                "unique_noaa_endpoint_links": eligible,
                "different_noaa_links": different,
                "different_noaa_percent": 100 * different / eligible
                if eligible
                else None,
                "candidate_seconds": audit["timing_seconds"]["candidate_generation"],
                "selection_seconds": audit["timing_seconds"]["event_selection"],
                "tracking_seconds": audit["timing_seconds"]["tracking_total"],
                "peak_process_rss_mib": result["peak_process_rss_mib"],
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(output / "comparison.csv", index=False)
    return table


@click.command()
@click.option(
    "--tracking",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option(
    "--noaa",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Original run's NOAA association directory.",
)
@click.option(
    "--output", required=True, type=click.Path(file_okay=False, path_type=Path)
)
@click.option(
    "--frames", "frame_count", default=5000, show_default=True, type=click.IntRange(2)
)
@click.option(
    "--profile-window-sizes",
    default="1000,2500",
    show_default=True,
    help="Additional prefix sizes for full ILP only; use an empty string to disable.",
)
@click.option(
    "--sensitivity/--no-sensitivity",
    default=False,
    show_default=True,
    help="Eight one-factor experiments on the development prefix.",
)
@click.option(
    "--sensitivity-frames", default=1000, show_default=True, type=click.IntRange(2)
)
@click.option(
    "--solver-time-limit",
    default=7200.0,
    show_default=True,
    type=click.FloatRange(min=1),
)
@click.option("--review-windows", default=8, show_default=True, type=click.IntRange(0))
@click.option("--review-images/--no-review-images", default=True, show_default=True)
@click.option(
    "--audit-only",
    is_flag=True,
    help="Audit existing outputs and prepare review files without rerunning tracking.",
)
@click.option(
    "--resume",
    is_flag=True,
    help="Continue a suite only when its protocol and source fingerprints match.",
)
@click.option(
    "--worker-spec",
    hidden=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
def main(
    tracking: Path,
    noaa: Path | None,
    output: Path,
    frame_count: int,
    profile_window_sizes: str,
    sensitivity: bool,
    sensitivity_frames: int,
    solver_time_limit: float,
    review_windows: int,
    review_images: bool,
    audit_only: bool,
    resume: bool,
    worker_spec: Path | None,
) -> None:
    """Evaluate existing polygons without rerunning detection or downloading data."""
    tracking, output = tracking.resolve(), output.resolve()
    if (
        output == tracking
        or output.is_relative_to(tracking)
        or tracking.is_relative_to(output)
    ):
        raise click.ClickException(
            "Output must be separate from and not contain the tracking directory."
        )
    if noaa is None and (tracking.parent / "noaa_association").is_dir():
        noaa = tracking.parent / "noaa_association"
    if noaa is not None:
        noaa = noaa.resolve()
        if output == noaa or output.is_relative_to(noaa) or noaa.is_relative_to(output):
            raise click.ClickException(
                "Output must be separate from the NOAA evidence directory."
            )
    inputs = input_fingerprints(tracking, noaa)
    if worker_spec:
        job = json.loads(worker_spec.read_text())
        if inputs != job["inputs"]:
            raise click.ClickException(
                "Experiment source files or implementation changed."
            )
        run_experiment(
            tracking, noaa, output, job["spec"], inputs, job["solver_time_limit"]
        )
        return
    source = load_audit_data(tracking, noaa)
    if frame_count > len(source.inventory):
        raise click.ClickException(
            f"Requested {frame_count} frames, but the run contains {len(source.inventory)}."
        )
    sizes = parse_sizes(profile_window_sizes)
    if any(size > frame_count for size in sizes):
        raise click.ClickException("Profiling windows cannot exceed --frames.")
    specs = [
        {"name": f"{variant}_{frame_count}", "variant": variant, "frames": frame_count}
        for variant in VARIANTS
    ]
    specs += [
        {"name": f"full_ilp_{count}", "variant": "full_ilp", "frames": count}
        for count in sizes
        if count != frame_count
    ]
    if sensitivity:
        if sensitivity_frames > frame_count * 0.4:
            raise click.ClickException(
                "Sensitivity frames must fit within the first 40% development interval."
            )
        if not any(
            spec["variant"] == "full_ilp" and spec["frames"] == sensitivity_frames
            for spec in specs
        ):
            specs.append(
                {
                    "name": f"full_ilp_{sensitivity_frames}",
                    "variant": "full_ilp",
                    "frames": sensitivity_frames,
                }
            )
        specs += [
            {
                "name": f"{name}_{sensitivity_frames}",
                "variant": "full_ilp",
                "frames": sensitivity_frames,
                "changes": changes,
            }
            for name, changes in SENSITIVITY.items()
        ]
    protocol = {
        "inputs": inputs,
        "versions": {
            name: version(name)
            for name in ("numpy", "pandas", "scipy", "sunpy", "shapely", "duckdb")
        },
        "experiments": [] if audit_only else specs,
        "frames": frame_count,
        "solver_time_limit": solver_time_limit,
        "review_windows": review_windows,
        "review_images": review_images,
        "audit_only": audit_only,
        "comparison_scope": "Fixed detections and original score weights; NOAA evidence unchanged across methods.",
        "greedy_rule": "Descending positive savings over singleton endpoints; identical hypotheses and slot constraints; ties by hypothesis index.",
        "no_rotation_definition": "Zero solar-rotation advance during candidate generation; measured image geometries and the common identity interpretation are retained.",
        "accuracy_status": "Human temporal labels required; NOAA consistency and fragmentation are descriptive proxies.",
        "sensitivity_scope": "Development prefix only, one factor at a time. No automatic selection of tuned settings.",
    }
    plan = output / "protocol.json"
    if output.exists() and any(output.iterdir()):
        if not resume or not plan.exists() or json.loads(plan.read_text()) != protocol:
            raise click.ClickException(
                "Use a new output directory, or --resume with the exact same protocol and inputs."
            )
    output.mkdir(parents=True, exist_ok=True)
    write_json(plan, protocol)
    original_provenance = output / "original_audit/provenance.json"
    if resume and original_provenance.exists():
        for path, digest in json.loads(original_provenance.read_text())[
            "inputs"
        ].items():
            if checksum(Path(path)) != digest:
                raise click.ClickException(f"Previously audited input changed: {path}")
    if not (output / "original_audit/provenance.json").exists():
        click.echo("Auditing the original run, including measured disk geometry...")
        preserve_incomplete(output / "original_audit")
        write_audit(source, output / "original_audit", tracking / "frames")
    if review_windows and not (output / "review/manifest.json").exists():
        from ar_tracker.evaluation.review import prepare_review

        preserve_incomplete(output / "review")
        prepare_review(
            tracking,
            output / "review",
            frame_count,
            review_windows,
            images=review_images,
        )
    if audit_only:
        click.echo(f"Audit and review files: {output}")
        return
    failures = []
    for spec in specs:
        destination = output / spec["name"]
        if (destination / "result.json").exists():
            click.echo(f"Already complete: {spec['name']}")
            continue
        preserve_incomplete(destination)
        destination.mkdir(exist_ok=True)
        job = output / f"{spec['name']}.json"
        write_json(
            job,
            {"spec": spec, "inputs": inputs, "solver_time_limit": solver_time_limit},
        )
        command = [
            sys.executable,
            "-u",
            "-m",
            "ar_tracker.evaluation.experiments",
            "--tracking",
            str(tracking),
            "--output",
            str(destination),
            "--worker-spec",
            str(job),
        ]
        if noaa:
            command += ["--noaa", str(noaa)]
        click.echo(f"Running {spec['name']}; log: {destination / 'run.log'}")
        with (destination / "run.log").open("w") as log:
            result = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        if result.returncode:
            failures.append(spec["name"])
            click.echo(
                f"FAILED {spec['name']}; other experiments will continue.", err=True
            )
        comparison_table(output, specs)
    changed = [
        path for path, digest in inputs.items() if checksum(Path(path)) != digest
    ]
    write_json(
        output / "suite_result.json",
        {
            "failed_experiments": failures,
            "changed_inputs": changed,
            "ground_truth_accuracy_available": False,
        },
    )
    if failures or changed:
        raise click.ClickException(
            f"Incomplete suite. Failed experiments: {failures}; changed inputs: {changed}."
        )
    click.echo(f"Complete: {output / 'comparison.csv'}")


if __name__ == "__main__":
    main()
