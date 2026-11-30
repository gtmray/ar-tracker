"""Resumable, bounded-concurrency execution of the recurrence notebook pipeline."""

from __future__ import annotations

import fcntl
import hashlib
import json
import multiprocessing
import os
import platform
import shutil
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import click
import pandas as pd
from loguru import logger as LOGGER

from ar_tracker.data.fdarp import validate_fdarp_installation
from ar_tracker.pipeline.server_config import ServerConfig, load_config
from ar_tracker.tracking.temporal import ARFrame
from ar_tracker.tracking.temporal_tracking import (
    export_tracking,
    fetch_los,
    load_frame,
    prepare_frame,
)


@contextmanager
def pipeline_logging(output: Path) -> Iterator[None]:
    """Write synchronous, flushed logs to stdout and a persistent log file.

    Parameters
    ----------
    output : pathlib.Path
        Run directory containing ``logs/pipeline.log``. Worker results are
        logged by the parent process, so no multiprocessing queue is needed.
    """
    directory = output / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    LOGGER.remove()
    formatting = (
        "{time:YYYY-MM-DD HH:mm:ss.SSS ZZ} | {level: <8} | pid={process.id} | {message}"
    )
    options = {
        "format": formatting,
        "level": "INFO",
        "colorize": False,
        "backtrace": False,
        "diagnose": False,
    }
    sinks = []
    try:
        sinks.append(LOGGER.add(sys.stdout, **options))
        sinks.append(LOGGER.add(directory / "pipeline.log", buffering=1, **options))
        yield
    finally:
        for sink in sinks:
            LOGGER.remove(sink)


STAGES = ("prepare", "track", "recurrence", "analysis", "visualize")


def write_json(path: Path, value: Any) -> None:
    """Atomically replace a JSON document on the destination filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part.json")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def fingerprint(value: Any) -> str:
    """Hash a JSON-compatible configuration or input manifest."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_stats(paths: list[Path]) -> dict[str, dict[str, int]]:
    """Record size and mtime without rereading large magnetogram archives."""
    result = {}
    for path in sorted(set(paths)):
        stat = path.stat()
        result[str(path)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return result


@contextmanager
def output_lock(output: Path) -> Iterator[None]:
    """Prevent concurrent jobs from writing to the same run directory."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another job is using {output}.") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _prepare_one(
    index: int, timestamp: str, config: ServerConfig, known_missing: bool
) -> dict[str, Any]:
    """Fetch and detect one frame; only HTTP 404 is a missing observation."""
    from urllib.error import HTTPError

    tracking = config.storage.output / "visible_tracking"
    stamp = pd.Timestamp(timestamp).strftime("%Y%m%d_%H%M")
    cache = tracking / "los" / f"{stamp}.npz"
    for directory, suffix in (("los", ".npz"), ("frames", ".json.gz")):
        target = tracking / directory / f"{stamp}{suffix}"
        if target.exists():
            continue
        for root in config.storage.cache_roots:
            source = root / directory / target.name
            if source.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                if directory == "los":
                    target.symlink_to(source.resolve())
                else:
                    shutil.copyfile(source, target)
                break
    try:
        if config.execution.offline and not cache.exists():
            if known_missing:
                return {
                    "frame": index,
                    "timestamp": timestamp,
                    "observed_utc": timestamp,
                    "status": "missing",
                    "regions": 0,
                    "error": "Previously recorded HTTP 404",
                }
            raise FileNotFoundError(
                f"Offline mode requires an existing LOS cache: {cache}"
            )
        fetch_los(stamp, cache, None)
        frame = prepare_frame(
            cache, tracking, config.storage.fdarp_root, index, timestamp
        )
        return {
            "frame": index,
            "timestamp": timestamp,
            "observed_utc": frame.observed_utc,
            "status": frame.status,
            "regions": len(frame.detections),
            "error": "Nonzero hmi_m qflag"
            if frame.status == "quality_rejected"
            else "",
        }
    except HTTPError as error:
        if error.code != 404:
            raise
        return {
            "frame": index,
            "timestamp": timestamp,
            "observed_utc": timestamp,
            "status": "missing",
            "regions": 0,
            "error": str(error),
        }


def _write_inventory(path: Path, rows: dict[int, dict[str, Any]]) -> None:
    temporary = path.with_suffix(".part.csv")
    pd.DataFrame([rows[index] for index in sorted(rows)]).to_csv(temporary, index=False)
    temporary.replace(path)


def prepare_sequence(config: ServerConfig) -> list[Path]:
    """Prepare native images and vector masks with a bounded process queue."""
    validate_fdarp_installation(config.storage.fdarp_root)
    tracking = config.storage.output / "visible_tracking"
    tracking.mkdir(parents=True, exist_ok=True)
    sequence = asdict(config.sequence)
    sequence_path = tracking / "sequence_config.json"
    if sequence_path.exists() and json.loads(sequence_path.read_text()) != sequence:
        raise ValueError(
            "Output belongs to a different schedule; choose a new storage.output."
        )
    write_json(sequence_path, sequence)
    inventory_path = tracking / "inventory.csv"
    known_missing = set()
    rows: dict[int, dict[str, Any]] = {}
    if inventory_path.exists():
        previous = pd.read_csv(inventory_path)
        known_missing = set(previous.loc[previous.status.eq("missing"), "frame"])
        rows = {
            int(row["frame"]): row for row in previous.fillna("").to_dict("records")
        }
    schedule = pd.date_range(
        config.sequence.start,
        periods=config.sequence.count,
        freq=f"{config.sequence.cadence_minutes}min",
    )
    tasks = iter(enumerate(schedule))
    completed = 0
    limit = config.execution.workers + config.execution.prefetch
    with ProcessPoolExecutor(
        max_workers=config.execution.workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        pending = {}

        def submit_next() -> bool:
            item = next(tasks, None)
            if item is None:
                return False
            index, timestamp = item
            future = pool.submit(
                _prepare_one,
                index,
                timestamp.isoformat(),
                config,
                index in known_missing,
            )
            pending[future] = (index, timestamp)
            return True

        for _ in range(min(limit, len(schedule))):
            submit_next()
        try:
            while pending:
                done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                if not done:
                    LOGGER.info(
                        "Preparing frames: {}/{} complete; {} queued/running",
                        completed,
                        len(schedule),
                        len(pending),
                    )
                for future in done:
                    index, timestamp = pending.pop(future)
                    try:
                        rows[index] = future.result()
                    except Exception as error:
                        LOGGER.error(
                            "Frame {} ({}) failed: {}", index, timestamp, error
                        )
                        raise
                    completed += 1
                    LOGGER.info(
                        "Prepared {}/{}: {} {} ({} regions)",
                        completed,
                        len(schedule),
                        timestamp,
                        rows[index]["status"],
                        rows[index]["regions"],
                    )
                    if completed % config.execution.checkpoint_every == 0:
                        _write_inventory(inventory_path, rows)
                    submit_next()
        finally:
            for future in pending:
                future.cancel()
            if rows:
                _write_inventory(inventory_path, rows)
    return prepared_files(config)


def prepared_files(config: ServerConfig) -> list[Path]:
    """List required caches, checking that the full schedule has completed."""
    tracking = config.storage.output / "visible_tracking"
    inventory = pd.read_csv(tracking / "inventory.csv")
    schedule = pd.date_range(
        config.sequence.start,
        periods=config.sequence.count,
        freq=f"{config.sequence.cadence_minutes}min",
    )
    if (
        inventory.frame.tolist() != list(range(config.sequence.count))
        or pd.to_datetime(inventory.timestamp, utc=True).tolist() != schedule.tolist()
        or not inventory.status.isin(["ok", "missing", "quality_rejected"]).all()
    ):
        raise ValueError(
            "Preparation is incomplete or uses a different schedule; run --stage prepare."
        )
    paths = [tracking / "inventory.csv", tracking / "sequence_config.json"]
    for row in inventory.itertuples():
        stamp = pd.Timestamp(row.timestamp).strftime("%Y%m%d_%H%M")
        if row.status != "missing":
            paths.append(tracking / "los" / f"{stamp}.npz")
        if row.status == "ok":
            paths.extend(
                tracking / "frames" / f"{stamp}{suffix}"
                for suffix in (".json.gz", ".npz")
            )
    return paths


def track_sequence(config: ServerConfig) -> list[Path]:
    """Solve the complete sequence globally, retaining notebook event semantics."""
    tracking = config.storage.output / "visible_tracking"
    frames = []
    for row in pd.read_csv(tracking / "inventory.csv").itertuples():
        stamp = pd.Timestamp(row.timestamp).strftime("%Y%m%d_%H%M")
        frames.append(
            load_frame(tracking / "frames" / f"{stamp}.npz", row.frame)
            if row.status == "ok"
            else ARFrame(
                row.frame, row.timestamp, row.observed_utc, None, (), row.status
            )
        )
    export_tracking(frames, tracking, config.tracking)
    return [
        tracking / name
        for name in (
            "nodes.csv",
            "events.csv",
            "candidates.csv",
            "lineage.json",
            "tracking_summary.json",
        )
    ]


def associate_sequence(config: ServerConfig) -> list[Path]:
    """Build recurrence evidence, alternatives, and persistent families."""
    from ar_tracker.recurrence.recurrence_workflow import run_recurrence

    output = config.storage.output / "association"
    run_recurrence(
        [config.storage.output / "visible_tracking"], output, config.recurrence
    )
    return sorted(
        path
        for path in output.rglob("*")
        if path.is_file()
        and not {"review", "figures", "catalog_reference", "sensitivity"}.intersection(
            path.relative_to(output).parts
        )
        and path.name != "catalog_validation.csv"
    )


def _code_fingerprint() -> str:
    directory = Path(__file__).resolve().parents[1]
    files = [*directory.rglob("*.py"), *directory.rglob("*.html")]
    hashes = {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(files)
    }
    lock = directory.parents[1] / "uv.lock"
    if lock.is_file():
        hashes["uv.lock"] = hashlib.sha256(lock.read_bytes()).hexdigest()
    return fingerprint(hashes)


def run_pipeline(
    config: ServerConfig, stage: str = "all", force_stages: tuple[str, ...] = ()
) -> None:
    """Run selected stages, validating checkpoints against config and file stats.

    Parameters
    ----------
    config : ServerConfig
        Resolved configuration. Storage must be durable across batch jobs.
    stage : str
        ``all`` or the last stage to run, including its prerequisites.
    force_stages : tuple of str
        Stages to recompute even when their checkpoints are current.
    """
    root = config.storage.output
    resolved = config.as_dict()
    code = _code_fingerprint()
    manifest = {
        "status": "running",
        "started_utc": datetime.now(UTC).isoformat(),
        "config": resolved,
        "code_sha256": code,
        "python": platform.python_version(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "requested_stage": stage,
    }
    write_json(root / "resolved_config.json", resolved)
    write_json(root / "run_manifest.json", manifest)
    tracking = root / "visible_tracking"
    association = root / "association"
    tracked = [
        tracking / name
        for name in (
            "nodes.csv",
            "events.csv",
            "candidates.csv",
            "lineage.json",
            "tracking_summary.json",
        )
    ]

    def execute(
        name: str,
        settings: Any,
        inputs: list[Path],
        action: Callable[[str], list[Path]],
    ) -> None:
        key = fingerprint(
            {"settings": settings, "inputs": file_stats(inputs), "code": code}
        )
        checkpoint = root / "state" / f"{name}.json"
        regenerate_visuals = name == "visualize" and name in force_stages
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            current = file_stats(
                [Path(value) for value in saved["outputs"] if Path(value).is_file()]
            )
            if name == "visualize" and any(
                current[value] != saved["outputs"][value] for value in current
            ):
                regenerate_visuals = True
            if (
                name not in force_stages
                and saved["key"] == key
                and current == saved["outputs"]
            ):
                LOGGER.info("Stage {}: checkpoint current; skipping", name)
                return
        LOGGER.info("Stage {}: starting", name)
        checkpoint.unlink(missing_ok=True)
        started = time.monotonic()
        action_key = (
            fingerprint({"inputs": key, "regenerated_at": time.time_ns()})
            if regenerate_visuals
            else key
        )
        outputs = action(action_key)
        if not outputs:
            raise RuntimeError(f"Stage {name} did not produce any artifacts.")
        write_json(
            checkpoint,
            {
                "key": key,
                "outputs": file_stats(outputs),
                "elapsed_seconds": time.monotonic() - started,
                "completed_utc": datetime.now(UTC).isoformat(),
            },
        )
        LOGGER.info("Stage {}: completed ({} files)", name, len(outputs))

    selected = STAGES if stage == "all" else STAGES[: STAGES.index(stage) + 1]
    try:
        for name in selected:
            if name == "prepare":
                detector = config.storage.fdarp_root / "detection"
                execute(
                    name,
                    {"sequence": resolved["sequence"], "storage": resolved["storage"]},
                    [detector / "config.yaml", detector / "build/fdarp_detect"],
                    lambda _: prepare_sequence(config),
                )
            elif name == "track":
                execute(
                    name,
                    resolved["tracking"],
                    prepared_files(config),
                    lambda _: track_sequence(config),
                )
            elif name == "recurrence":
                if name in force_stages:
                    (association / "replay_checkpoint.pkl").unlink(missing_ok=True)
                execute(
                    name,
                    resolved["recurrence"],
                    [*prepared_files(config), *tracked],
                    lambda _: associate_sequence(config),
                )
            elif name == "analysis" and config.sensitivity.enabled:
                from ar_tracker.pipeline.server_analysis import run_sensitivity

                execute(
                    name,
                    {
                        "sensitivity": resolved["sensitivity"],
                        "recurrence": resolved["recurrence"],
                    },
                    [
                        *prepared_files(config),
                        *tracked,
                        association / "recurrence_config.json",
                    ],
                    lambda _: run_sensitivity(config),
                )
            elif name == "visualize":
                from ar_tracker.pipeline.server_visuals import render_outputs

                evidence = sorted((association / "evidence").rglob("*"))
                inputs = [
                    *prepared_files(config),
                    *tracked,
                    *(
                        association / filename
                        for filename in (
                            "passages.csv",
                            "candidates.csv",
                            "families.csv",
                            "observations.csv",
                            "nodes.csv",
                        )
                    ),
                    association / "recurrence_config.json",
                    *(path for path in evidence if path.is_file()),
                ]
                if any(
                    (
                        config.visuals.static_figures,
                        config.visuals.review_html,
                        config.visuals.animation,
                    )
                ):
                    execute(
                        name,
                        resolved["visuals"],
                        inputs,
                        lambda key: render_outputs(config, key),
                    )
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["finished_utc"] = datetime.now(UTC).isoformat()
        write_json(root / "run_manifest.json", manifest)


@click.command()
@click.option(
    "--config",
    "config_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--stage", type=click.Choice(["all", *STAGES]), default="all", show_default=True
)
@click.option("--workers", type=click.IntRange(1), help="Override execution.workers.")
@click.option(
    "--prefetch",
    type=click.IntRange(1),
    help="Override queued tasks beyond active workers.",
)
@click.option(
    "--output", type=click.Path(path_type=Path), help="Override storage.output."
)
@click.option(
    "--offline",
    is_flag=True,
    help="Require local LOS caches; never download observations.",
)
@click.option(
    "--force-stage",
    multiple=True,
    type=click.Choice(STAGES),
    help="Recompute a stage; repeat for multiple stages.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Validate and print resolved settings without creating a run.",
)
def main(
    config_path: Path,
    stage: str,
    workers: int | None,
    prefetch: int | None,
    output: Path | None,
    offline: bool,
    force_stage: tuple[str, ...],
    dry_run: bool,
) -> None:
    """Run hourly FDARP tracking, recurrence, and saved notebook visuals."""
    try:
        config = load_config(config_path)
        execution = replace(
            config.execution,
            **{
                name: value
                for name, value in (("workers", workers), ("prefetch", prefetch))
                if value is not None
            },
        )
        if offline:
            execution = replace(execution, offline=True)
        config = replace(config, execution=execution)
        if output is not None:
            config = replace(
                config,
                storage=replace(config.storage, output=output.expanduser().resolve()),
            )
        allocated = os.environ.get("SLURM_CPUS_PER_TASK")
        if allocated and execution.workers * execution.threads_per_worker > int(
            allocated
        ):
            raise ValueError(
                "workers × threads_per_worker exceeds SLURM_CPUS_PER_TASK."
            )
        if dry_run:
            click.echo(json.dumps(config.as_dict(), indent=2))
            return
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "OPENCV_FOR_THREADS_NUM",
        ):
            os.environ[name] = str(execution.threads_per_worker)
        with (
            output_lock(config.storage.output),
            pipeline_logging(config.storage.output),
        ):
            try:
                LOGGER.info(
                    "Starting tracking run: Slurm job {}; output {}",
                    os.environ.get("SLURM_JOB_ID", "local"),
                    config.storage.output,
                )
                run_pipeline(config, stage, force_stage)
                LOGGER.info("Tracking run complete: {}", config.storage.output)
            except Exception:
                LOGGER.exception("Tracking run failed")
                raise
        click.echo(f"Saved run: {config.storage.output}")
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()
