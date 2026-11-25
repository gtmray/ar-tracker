"""Validated TOML configuration for reproducible server tracking runs."""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import pandas as pd

from ar_tracker.recurrence.recurrence import RecurrenceSettings
from ar_tracker.tracking.temporal import TemporalSettings


def _positive_integer(name: str, value: int, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


@dataclass(frozen=True)
class SequenceConfig:
    """Nominal UTC observation schedule."""

    start: str = "2014-09-25T00:00:00Z"
    count: int = 2000
    cadence_minutes: int = 60

    def __post_init__(self) -> None:
        _positive_integer("sequence.count", self.count, 2)
        _positive_integer("sequence.cadence_minutes", self.cadence_minutes)
        start = pd.Timestamp(self.start)
        if pd.isna(start) or start.tzinfo is None:
            raise ValueError("sequence.start must include a timezone, preferably Z.")
        if start.second or start.microsecond or start.nanosecond:
            raise ValueError("sequence.start must be on a whole minute.")
        object.__setattr__(self, "start", start.tz_convert("UTC").isoformat())


@dataclass(frozen=True)
class StorageConfig:
    """Durable output, FDARP installation, and optional cache donors."""

    output: Path = Path("artifacts/server_hourly")
    fdarp_root: Path = Path("FDARP")
    cache_roots: tuple[Path, ...] = ()


@dataclass(frozen=True)
class ExecutionConfig:
    """Bounded process concurrency and progress checkpoint interval."""

    workers: int = 16
    prefetch: int = 16
    threads_per_worker: int = 1
    checkpoint_every: int = 10
    offline: bool = False

    def __post_init__(self) -> None:
        for name in ("workers", "prefetch", "threads_per_worker", "checkpoint_every"):
            _positive_integer(f"execution.{name}", getattr(self, name))
        if type(self.offline) is not bool:
            raise ValueError("execution.offline must be a boolean.")


@dataclass(frozen=True)
class VisualConfig:
    """Saved static diagnostics, HTML reviews, PNG previews, and bounded GIFs."""

    static_figures: bool = True
    review_html: bool = True
    review_static_images: bool = False
    animation: bool = True
    frame_stride: int = 1
    gif_chunk_frames: int = 120
    image_size_px: int = 640
    duration_ms: int = 150

    def __post_init__(self) -> None:
        for name in (
            "static_figures",
            "review_html",
            "review_static_images",
            "animation",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"visuals.{name} must be a boolean.")
        for name in ("frame_stride", "gif_chunk_frames", "duration_ms"):
            _positive_integer(f"visuals.{name}", getattr(self, name))
        _positive_integer("visuals.image_size_px", self.image_size_px, 128)


@dataclass(frozen=True)
class SensitivityConfig:
    """Optional notebook-style threshold sweeps and magnetic-alignment ablation."""

    enabled: bool = False
    compare_unaligned: bool = True
    score_thresholds: tuple[float, ...] = (0.55, 0.65, 0.70, 0.80)
    magnetic_thresholds: tuple[float, ...] = (0.40, 0.50, 0.60)

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool or type(self.compare_unaligned) is not bool:
            raise TypeError("Sensitivity enabled/compare_unaligned must be booleans.")
        for name in ("score_thresholds", "magnetic_thresholds"):
            values = getattr(self, name)
            if not isinstance(values, (list, tuple)) or not values:
                raise ValueError(f"sensitivity.{name} must be a nonempty array.")
            if any(
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 < value <= 1
                for value in values
            ):
                raise ValueError(f"sensitivity.{name} values must be in (0, 1].")
            object.__setattr__(self, name, tuple(dict.fromkeys(values)))


@dataclass(frozen=True)
class ServerConfig:
    """Complete resolved configuration; settings retain notebook defaults."""

    sequence: SequenceConfig = field(default_factory=SequenceConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    tracking: TemporalSettings = field(default_factory=TemporalSettings)
    recurrence: RecurrenceSettings = field(default_factory=RecurrenceSettings)
    visuals: VisualConfig = field(default_factory=VisualConfig)
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible snapshot of all resolved defaults."""
        result = asdict(self)
        result["storage"] = {
            "output": str(self.storage.output),
            "fdarp_root": str(self.storage.fdarp_root),
            "cache_roots": [str(path) for path in self.storage.cache_roots],
        }
        return result


def _section[T](cls: type[T], values: dict[str, Any]) -> T:
    if not isinstance(values, dict):
        raise TypeError(f"{cls.__name__} must be a TOML table.")
    unknown = set(values) - {item.name for item in fields(cls)}
    if unknown:
        raise ValueError(
            f"Unknown {cls.__name__} settings: {', '.join(sorted(unknown))}"
        )
    defaults = cls()
    for name, value in values.items():
        default = getattr(defaults, name)
        if isinstance(default, bool):
            valid = type(value) is bool
        elif isinstance(default, int):
            valid = type(value) is int
        elif isinstance(default, float):
            valid = type(value) in (int, float) and math.isfinite(value)
        elif isinstance(default, str):
            valid = isinstance(value, str)
        else:
            valid = True
        if not valid:
            raise ValueError(f"Invalid type or value for {cls.__name__}.{name}.")
    return cls(**values)


def load_config(path: Path) -> ServerConfig:
    """Load TOML, reject misspellings, and resolve paths relative to the file.

    Parameters
    ----------
    path : pathlib.Path
        Configuration file. Paths support environment variables and ``~``.

    Returns
    -------
    ServerConfig
        Validated settings with absolute storage paths and a UTC start time.
    """
    path = path.resolve()
    with path.open("rb") as stream:
        values = tomllib.load(stream)
    unknown = set(values) - {item.name for item in fields(ServerConfig)}
    if unknown:
        raise ValueError(
            f"Unknown configuration sections: {', '.join(sorted(unknown))}"
        )

    def resolve(value: str) -> Path:
        if not isinstance(value, str):
            raise TypeError("Storage paths must be strings.")
        expanded = os.path.expandvars(value)
        if "$" in expanded:
            raise ValueError(
                f"Unresolved environment variable in storage path: {value}"
            )
        candidate = Path(expanded).expanduser()
        return (path.parent / candidate).resolve()

    storage = values.get("storage", {})
    _section(StorageConfig, storage)
    roots = storage.get("cache_roots", [])
    if not isinstance(roots, list):
        raise TypeError("storage.cache_roots must be an array of paths.")
    return ServerConfig(
        sequence=_section(SequenceConfig, values.get("sequence", {})),
        storage=StorageConfig(
            output=resolve(storage.get("output", "../artifacts/server_hourly")),
            fdarp_root=resolve(storage.get("fdarp_root", "../FDARP")),
            cache_roots=tuple(resolve(value) for value in roots),
        ),
        execution=_section(ExecutionConfig, values.get("execution", {})),
        tracking=_section(TemporalSettings, values.get("tracking", {})),
        recurrence=_section(RecurrenceSettings, values.get("recurrence", {})),
        visuals=_section(VisualConfig, values.get("visuals", {})),
        sensitivity=_section(SensitivityConfig, values.get("sensitivity", {})),
    )
