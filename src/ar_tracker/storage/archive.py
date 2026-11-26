"""Export completed tracking runs to immutable, queryable Parquet snapshots."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from typing import Any
from urllib.parse import unquote, urlparse

import duckdb
import pandas as pd

SCHEMA_VERSION = 1
TRACKING_TABLES = ("inventory", "candidates")
RECURRENCE_TABLES = (
    "passages",
    "candidates",
    "families",
    "observations",
    "nodes",
    "decision_history",
    "returning_fragments",
)


def _checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        table = pd.read_csv(
            path, dtype={"node_id": str, "source": str, "target": str}
        )
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    for column in table.select_dtypes(include=["object", "str"]):
        table[column] = table[column].map(
            lambda value: (
                json.loads(value)
                if isinstance(value, str) and value.startswith("[")
                else value
            )
        )
    return table


def _validate_lineage(lineage: dict[str, Any]) -> None:
    nodes = lineage["nodes"]
    lookup = {node["node_id"]: node for node in nodes}
    if not nodes or len(lookup) != len(nodes):
        raise ValueError("Lineage requires nonempty, unique detection IDs.")
    timestamps = {
        node_id: pd.to_datetime(node["timestamp"], utc=True)
        for node_id, node in lookup.items()
    }
    if any(pd.isna(timestamp) for timestamp in timestamps.values()):
        raise ValueError("Every detection requires an observation timestamp.")
    incoming = dict.fromkeys(lookup, 0)
    outgoing = dict.fromkeys(lookup, 0)
    event_ids = set()
    for event in lineage["events"]:
        if event["event_id"] in event_ids:
            raise ValueError("Duplicate event ID.")
        event_ids.add(event["event_id"])
        for role, counts in (("parents", outgoing), ("children", incoming)):
            members = event[role]
            if len(set(members)) != len(members):
                raise ValueError("Duplicate event participant.")
            for member in members:
                if member not in lookup:
                    raise ValueError(f"Unknown event participant: {member}")
                counts[member] += 1
        for parent in event["parents"]:
            for child in event["children"]:
                if (
                    lookup[parent]["frame"] >= lookup[child]["frame"]
                    or timestamps[parent] >= timestamps[child]
                ):
                    raise ValueError("Lineage must advance strictly in time.")
    if any(value != 1 for value in (*incoming.values(), *outgoing.values())):
        raise ValueError(
            "Each detection requires one incoming and outgoing event."
        )


def export_archive(
    tracking_paths: list[Path],
    archive: Path,
    run_id: str,
    recurrence: Path | None = None,
) -> Path:
    """Publish a new snapshot without changing source runs or prior snapshots.

    Parameters
    ----------
    tracking_paths : list[pathlib.Path]
        Completed tracking directories with unique names and lineage.json.
    archive : pathlib.Path
        Destination root, independent of source directories.
    run_id : str
        Unique snapshot name. Existing snapshots cannot be overwritten.
    recurrence : pathlib.Path, optional
        Recurrence output whose configured source runs match tracking_paths.

    Returns
    -------
    pathlib.Path
        Published snapshot directory, containing a manifest and Parquet tables.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError(
            "Run ID must start with a letter or digit and use "
            "letters, digits, _, . or -."
        )
    sources = [path.resolve() for path in tracking_paths]
    if not sources or len({path.name for path in sources}) != len(sources):
        raise ValueError("Provide tracking directories with unique names.")
    archive = archive.resolve()
    destination = archive / run_id
    if destination.exists():
        raise FileExistsError(f"Snapshot already exists: {destination}")
    recurrence = recurrence.resolve() if recurrence is not None else None
    for source in [
        *sources,
        *([recurrence] if recurrence is not None else []),
    ]:
        if archive.is_relative_to(source) or source.is_relative_to(archive):
            raise ValueError(
                "Archive and source directories must be separate."
            )

    tables: dict[str, list[pd.DataFrame]] = {}
    inputs: dict[str, str] = {}
    metadata: dict[str, Any] = {}

    def record(path: Path) -> None:
        inputs[path.as_uri()] = _checksum(path)

    def add(
        name: str, table: pd.DataFrame, tracking_run: str | None = None
    ) -> None:
        table = table.copy()
        for column in (
            "timestamp",
            "observed_utc",
            "first_seen",
            "last_seen",
            "reference_time",
        ):
            if column in table:
                table[column] = pd.to_datetime(
                    table[column], utc=True, format="mixed"
                )
        for column in (
            "frame",
            "component_id",
            "track_id",
            "ar_id",
            "event_id",
        ):
            if column in table:
                table[column] = pd.array(table[column], dtype="Int64")
        table["run_id"] = pd.Series([run_id] * len(table), dtype="string")
        if tracking_run is not None:
            table["tracking_run"] = pd.Series(
                [tracking_run] * len(table), dtype="string"
            )
        tables.setdefault(name, []).append(table)

    for source in sources:
        path = source / "lineage.json"
        record(path)
        lineage = json.loads(path.read_text())
        _validate_lineage(lineage)
        for name in ("nodes", "events"):
            add(name, pd.DataFrame(lineage[name]), source.name)
        participants = [
            {"event_id": event["event_id"], "node_id": member, "role": role}
            for event in lineage["events"]
            for role in ("parents", "children")
            for member in event[role]
        ]
        add("event_participants", pd.DataFrame(participants), source.name)
        edges = [
            {"source": parent, "target": child, "event_id": event["event_id"]}
            for event in lineage["events"]
            for parent in event["parents"]
            for child in event["children"]
        ]
        add(
            "edges",
            pd.DataFrame(edges, columns=["source", "target", "event_id"]),
            source.name,
        )
        memberships = [
            {"node_id": node["node_id"], "ar_id": identity}
            for node in lineage["nodes"]
            for identity in node.get("ar_ids", [])
        ]
        add(
            "ar_memberships",
            pd.DataFrame(memberships, columns=["node_id", "ar_id"]),
            source.name,
        )
        for name in TRACKING_TABLES:
            path = source / f"{name}.csv"
            if path.exists():
                record(path)
                add(name, _read_csv(path), source.name)
        path = source / "tracking_summary.json"
        if path.exists():
            record(path)
            metadata[source.name] = json.loads(path.read_text())
        path = source.parent / "run_manifest.json"
        if path.exists():
            record(path)
            metadata[f"{source.name}_pipeline"] = json.loads(path.read_text())

    if recurrence is not None:
        config_path = recurrence / "recurrence_config.json"
        record(config_path)
        config = json.loads(config_path.read_text())
        if {Path(path).resolve() for path in config["source_runs"]} != set(
            sources
        ):
            raise ValueError(
                "Recurrence source runs must match the imported tracking runs."
            )
        for uri, checksum in config.get("input_sha256", {}).items():
            input_path = Path(uri).resolve()
            record(input_path)
            if inputs[input_path.as_uri()] != checksum:
                raise ValueError(f"Recurrence input has changed: {uri}")
        metadata["recurrence"] = config
        for name in RECURRENCE_TABLES:
            path = recurrence / f"{name}.csv"
            if path.exists():
                record(path)
                add(f"recurrence_{name}", _read_csv(path))

    archive.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=".staging-", dir=archive))
    try:
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "created_utc": datetime.now(UTC).isoformat(),
            "tracking_sources": {
                source.name: source.as_uri() for source in sources
            },
            "recurrence_source": (
                recurrence.as_uri() if recurrence is not None else None
            ),
            "inputs": inputs,
            "metadata": metadata,
            "tables": {},
            "assets_copied": False,
            "exporter_sha256": _checksum(Path(__file__)),
        }
        with duckdb.connect() as connection:
            for name, chunks in tables.items():
                table = pd.concat(chunks, ignore_index=True)
                connection.register("export_table", table)
                path = staging / f"{name}.parquet"
                connection.execute(
                    "COPY export_table TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
                    [str(path)],
                )
                manifest["tables"][name] = {
                    "file": path.name,
                    "rows": len(table),
                    "sha256": _checksum(path),
                }
        for uri, checksum in inputs.items():
            if _checksum(Path(unquote(urlparse(uri).path))) != checksum:
                raise ValueError(
                    "Source changed during export; retry after the run finishes."
                )
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def connect_archive(archive: Path) -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB connection with views over published snapshots.

    Only snapshots with a supported manifest are included. Callers own and must
    close the returned connection. Original local IDs are scoped by run_id and
    tracking_run; run_id identifies an archive snapshot, not a physical AR.
    """
    files: dict[str, list[str]] = {}
    for path in sorted(archive.glob("*/manifest.json")):
        if path.parent.name.startswith("."):
            continue
        manifest = json.loads(path.read_text())
        if manifest["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"Unsupported archive schema: {path}")
        for name, table in manifest["tables"].items():
            if (
                not re.fullmatch(r"[a-z_]+", name)
                or Path(table["file"]).name != table["file"]
            ):
                raise ValueError(f"Invalid table entry: {path}")
            files.setdefault(name, []).append(
                str((path.parent / table["file"]).resolve())
            )
    if not files:
        raise ValueError(f"No published snapshots in {archive}")
    connection = duckdb.connect()
    try:
        for name, paths in files.items():
            connection.read_parquet(
                paths, union_by_name=True, hive_partitioning=False
            ).create_view(name)
    except Exception:
        connection.close()
        raise
    return connection
