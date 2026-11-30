"""Recheck returning passages using only observations available at each update."""

from __future__ import annotations

import hashlib
import os
import pickle
import sys
import time
from importlib.metadata import version
from itertools import chain, groupby, product
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from loguru import logger

from ar_tracker.recurrence.recurrence import (
    MagneticObservation,
    Passage,
    RecurrenceSettings,
    build_passages,
    candidate_evidence,
    elapsed_days,
    predict_position,
    resolve_recurrences,
    wrap_degrees,
)


class RecurrenceUpdater:
    """Maintain revisable recurrence decisions as new exposures arrive.

    Notes
    -----
    Passage membership is supplied by the visible tracker. Updates do not stitch
    passage IDs. Unchanged pair evidence is cached, but global assignment is
    repeated so newly observed competitors can revoke an earlier association.
    """

    def __init__(self, settings: RecurrenceSettings | None = None) -> None:
        self.settings = settings or RecurrenceSettings()
        self.passages: dict[str, Passage] = {}
        self._pairs: dict[tuple[str, str], dict] = {}
        self._observed_at: pd.Timestamp | None = None
        self._history: list[dict] = []
        self._decisions: dict[str, tuple] = {}
        self.candidates, self.families = resolve_recurrences([], [], self.settings)
        for column in ("decision_status", "decision_reason", "decision_time"):
            self.families[column] = pd.Series(dtype="str")

    def update(
        self, observations: list[MagneticObservation], observed_at: str
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Add a chronological batch, or advance the clock with an empty batch.

        Parameters
        ----------
        observations : list[MagneticObservation]
            New measurements, grouped by exposure time when replaying a sequence.
        observed_at : str
            Timezone-aware decision time. Future or previously ingested exposures
            are rejected; decisions never use later observations.

        Returns
        -------
        candidates, families : tuple[pandas.DataFrame, pandas.DataFrame]
            Current evidence and family decisions. The family ``decision_status``
            separates pending returns from the scientific matching statuses.
        """
        now = pd.Timestamp(observed_at)
        if pd.isna(now) or now.tzinfo is None:
            raise ValueError("Decision time must include a timezone.")
        if self._observed_at is not None and now <= self._observed_at:
            raise ValueError("Decision times must strictly increase.")
        grouped: dict[str, list[MagneticObservation]] = {}
        for observation in observations:
            at = pd.Timestamp(observation.timestamp)
            if pd.isna(at) or at.tzinfo is None or at > now:
                raise ValueError("Observations must be timezone-aware and not future.")
            if self._observed_at is not None and at <= self._observed_at:
                raise ValueError("An exposure was already processed or arrived late.")
            grouped.setdefault(observation.passage_id, []).append(observation)
        updated = {}
        for identifier, additions in grouped.items():
            previous = self.passages.get(identifier)
            history = list(previous.observations) if previous else []
            updated[identifier] = build_passages(history + additions, self.settings)[0]
        self.passages.update(updated)
        passages = sorted(
            self.passages.values(),
            key=lambda p: (pd.Timestamp(p.observations[0].timestamp), p.passage_id),
        )
        affected = chain(
            product(updated.values(), passages),
            product(passages, updated.values()),
        )
        evaluated = set()
        for old, new in affected:
            key = (old.passage_id, new.passage_id)
            if key in evaluated:
                continue
            evaluated.add(key)
            gap = elapsed_days(
                old.observations[-1].timestamp, new.observations[0].timestamp
            )
            if gap <= 0:
                self._pairs.pop(key, None)
                continue
            self._pairs[key] = candidate_evidence(old, new, self.settings)
        positions = {p.passage_id: index for index, p in enumerate(passages)}
        pairs = sorted(
            self._pairs,
            key=lambda pair: (positions[pair[0]], positions[pair[1]]),
        )
        self._observed_at = now
        self.candidates, self.families = resolve_recurrences(
            [p.passage_id for p in passages],
            [self._pairs[key] for key in pairs],
            self.settings,
        )
        self._record_decisions(now)
        return self.candidates.copy(), self.families.copy()

    def _record_decisions(self, now: pd.Timestamp) -> None:
        incoming = self.candidates.loc[
            self.candidates.gap_days.between(
                self.settings.min_gap_days, self.settings.max_gap_days
            ),
            ["target_passage", "status"],
        ]
        ambiguous_targets = set(
            incoming.loc[incoming.status.eq("ambiguous"), "target_passage"]
        )
        related_targets = set(
            incoming.loc[
                incoming.status.eq("related_activity_candidate"), "target_passage"
            ]
        )
        statuses, reasons = [], []
        for family in self.families.itertuples():
            passage = self.passages[family.passage_id]
            reliable = sum(o.reliable for o in passage.observations)
            waiting = (
                passage.observations[-1].stonyhurst_deg < 0
                and elapsed_days(passage.observations[0].timestamp, now.isoformat())
                < self.settings.return_wait_days
                and (
                    reliable < self.settings.min_observations
                    or not passage.arrival_evidence
                )
            )
            if family.recurrence_status == "supported_recurrence":
                status = "supported_recurrence"
                reason = "position and magnetic evidence support return"
            elif waiting:
                status = "pending_evidence"
                reason = "waiting for reliable inward observations or arrival coverage"
            elif family.passage_id in ambiguous_targets:
                status = "ambiguous"
                reason = "evidence or competing candidates remain ambiguous"
            elif family.passage_id in related_targets:
                status = "related_activity_candidate"
                reason = "magnetic evidence does not establish continuity"
            elif reliable < self.settings.min_observations or not passage.arrival_evidence:
                status = "unresolved"
                reason = "waiting window ended or return coverage is insufficient"
            else:
                status, reason = "unmatched_passage", "no supported predecessor"
            statuses.append(status)
            reasons.append(reason)
            predecessor = (
                family.predecessor_passage
                if pd.notna(family.predecessor_passage)
                else None
            )
            decision = (status, predecessor, family.recurrent_family_id)
            previous = self._decisions.get(family.passage_id)
            if previous != decision:
                self._history.append(
                    {
                        "decision_time": now.isoformat(),
                        "passage_id": family.passage_id,
                        "previous_status": previous[0] if previous else None,
                        "decision_status": status,
                        "decision_reason": reason,
                        "predecessor_passage": predecessor,
                        "recurrent_family_id": family.recurrent_family_id,
                        "reliable_observations": reliable,
                        "latest_observation": passage.observations[-1].timestamp,
                    }
                )
            self._decisions[family.passage_id] = decision
        self.families["decision_status"] = statuses
        self.families["decision_reason"] = reasons
        self.families["decision_time"] = now.isoformat()

    @property
    def history(self) -> pd.DataFrame:
        """Return decision changes, including later revocations and confirmations."""
        return pd.DataFrame(
            self._history,
            columns=[
                "decision_time",
                "passage_id",
                "previous_status",
                "decision_status",
                "decision_reason",
                "predecessor_passage",
                "recurrent_family_id",
                "reliable_observations",
                "latest_observation",
            ],
        )


def _replay_signature(
    observations: list[MagneticObservation],
    settings: RecurrenceSettings,
    observed_at: str | None,
) -> str:
    digest = hashlib.sha256()
    digest.update(pickle.dumps((settings, observed_at, sys.version_info[:2]), protocol=5))
    for package in ("numpy", "pandas", "scipy"):
        digest.update(version(package).encode())
    directory = Path(__file__).resolve().parent
    for path in (
        directory / "recurrence.py",
        directory / "recurrence_updates.py",
        directory.parent / "geometry/solar_rotation.py",
    ):
        digest.update(path.read_bytes())
    for observation in observations:
        digest.update(pickle.dumps(observation, protocol=5))
    return digest.hexdigest()


def _save_replay_checkpoint(
    path: Path, signature: str, completed: int, updater: RecurrenceUpdater
) -> None:
    """Atomically preserve the full updater, including cached pairs and history."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
            temporary = Path(stream.name)
            pickle.dump((signature, completed, updater), stream, protocol=5)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    logger.info(
        "Recurrence replay: checkpoint saved at {} exposures to {}", completed, path
    )


def _load_replay_checkpoint(
    path: Path, signature: str
) -> tuple[int, RecurrenceUpdater] | None:
    """Load an internally generated pickle checkpoint for identical replay inputs."""
    if not path.is_file():
        return None
    try:
        with path.open("rb") as stream:
            saved_signature, completed, updater = pickle.load(stream)
        if saved_signature != signature:
            logger.info(
                "Recurrence replay: checkpoint inputs/settings/code changed; restarting"
            )
            return None
        if (
            type(completed) is not int
            or completed < 0
            or not isinstance(updater, RecurrenceUpdater)
        ):
            raise ValueError("Invalid replay checkpoint state")
        return completed, updater
    except (
        OSError, EOFError, pickle.UnpicklingError, ValueError, TypeError,
        AttributeError, ImportError,
    ) as error:
        logger.warning(
            "Recurrence replay: cannot load checkpoint {}; restarting: {}", path, error
        )
        return None


def replay_recurrence(
    observations: list[MagneticObservation],
    settings: RecurrenceSettings | None = None,
    observed_at: str | None = None,
    *,
    checkpoint_path: Path | None = None,
    checkpoint_interval_seconds: float = 300.0,
) -> RecurrenceUpdater:
    """Replay exposures chronologically, then optionally advance to the run end.

    Visible-tracker passage IDs are supplied retrospectively; this evaluates
    recurrence evidence timing, not an end-to-end online detector/tracker.

    When ``checkpoint_path`` is supplied, resume identical inputs automatically.
    Save after the first exposure, at the requested elapsed-time interval, and
    after final decisions. Checkpoints are internal pickle files and must come
    from a trusted run. A zero interval saves after every exposure.
    """
    if not 0 <= checkpoint_interval_seconds < float("inf"):
        raise ValueError("Checkpoint interval must be finite and nonnegative.")
    updater = RecurrenceUpdater(settings)
    ordered = sorted(observations, key=lambda o: pd.Timestamp(o.timestamp))
    total = len({pd.Timestamp(o.timestamp) for o in ordered})
    end = pd.Timestamp(observed_at) if observed_at is not None else None
    if end is not None:
        if pd.isna(end) or end.tzinfo is None:
            raise ValueError("Run end must include a timezone.")
        if ordered and end < pd.Timestamp(ordered[-1].timestamp):
            raise ValueError("Run end cannot precede the latest observation.")
    completed = 0
    signature = ""
    if checkpoint_path is not None:
        signature = _replay_signature(ordered, updater.settings, observed_at)
        saved = _load_replay_checkpoint(checkpoint_path, signature)
        if saved is not None:
            completed, updater = saved
            if completed > total:
                raise ValueError("Replay checkpoint exceeds the exposure count.")
            logger.info(
                "Recurrence replay: resuming {}/{} exposures; through {} from {}",
                completed, total, updater._observed_at, checkpoint_path,
            )
    logger.info(
        "Recurrence replay: starting {} exposures ({} observations) in one process",
        total,
        len(ordered),
    )
    started = reported_at = checkpointed_at = time.monotonic()
    resumed = completed
    for index, (at, batch) in enumerate(
        groupby(ordered, key=lambda o: pd.Timestamp(o.timestamp)), start=1
    ):
        if index <= resumed:
            continue
        updater.update(list(batch), at.isoformat())
        completed = index
        now = time.monotonic()
        if checkpoint_path is not None and (
            completed == 1 or now - checkpointed_at >= checkpoint_interval_seconds
        ):
            _save_replay_checkpoint(checkpoint_path, signature, completed, updater)
            checkpointed_at = time.monotonic()
        if completed == 1 or completed % 100 == 0 or now - reported_at >= 30:
            logger.info(
                "Recurrence replay: {}/{} exposures; through {}; {} passages; {:.1f}s elapsed",
                completed,
                total,
                at.isoformat(),
                len(updater.passages),
                now - started,
            )
            reported_at = now
    if end is not None and (
        updater._observed_at is None or end > updater._observed_at
    ):
        logger.info("Recurrence replay: advancing decisions to run end {}", observed_at)
        updater.update([], end.isoformat())
    if checkpoint_path is not None:
        _save_replay_checkpoint(checkpoint_path, signature, completed, updater)
    logger.info(
        "Recurrence replay: completed {}/{} exposures in {:.1f}s",
        completed,
        total,
        time.monotonic() - started,
    )
    return updater


def returning_fragment_candidates(
    passages: list[Passage], settings: RecurrenceSettings | None = None
) -> pd.DataFrame:
    """Flag nearby eastern passage breaks for review without combining IDs."""
    settings = settings or RecurrenceSettings()
    rows = []
    for old, new in product(passages, repeat=2):
        last, first = old.observations[-1], new.observations[0]
        gap = elapsed_days(last.timestamp, first.timestamp)
        if not (0 < gap <= 2 and last.stonyhurst_deg < 0 and first.stonyhurst_deg < 0):
            continue
        prediction = predict_position(old, first.timestamp, settings)
        dlon = abs(
            float(wrap_degrees(first.carrington_deg - prediction["carrington_deg"]))
        )
        dlat = abs(first.latitude_deg - prediction["latitude_deg"])
        if dlon <= 5 and dlat <= 3:
            rows.append(
                {
                    "source_passage": old.passage_id,
                    "target_passage": new.passage_id,
                    "gap_days": gap,
                    "longitude_error_deg": dlon,
                    "latitude_error_deg": dlat,
                    "status": "review_only",
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "source_passage", "target_passage", "gap_days",
            "longitude_error_deg", "latitude_error_deg", "status",
        ],
    )
