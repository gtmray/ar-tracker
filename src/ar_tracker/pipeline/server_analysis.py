"""Save notebook sensitivity experiments for every observed passage pair."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from ar_tracker.recurrence.recurrence import associate_recurrences, build_passages
from ar_tracker.recurrence.recurrence_workflow import extract_observations
from ar_tracker.pipeline.server_config import ServerConfig


def run_sensitivity(config: ServerConfig) -> list[Path]:
    """Evaluate score/magnetic thresholds and shared-alignment ablations.

    Parameters
    ----------
    config : ServerConfig
        Threshold arrays and the fixed evidence-extraction configuration.

    Returns
    -------
    list of pathlib.Path
        Per-trial candidate/family tables, summary, and trial settings.

    Notes
    -----
    No observations or detector settings change between trials. These are
    exploratory sensitivity results, not fitted parameters or validation scores.
    """
    from ar_tracker.pipeline.server_pipeline import write_json

    association = config.storage.output / "association"
    tracking = config.storage.output / "visible_tracking"
    observations = extract_observations(
        tracking, association / "evidence" / tracking.name, config.recurrence
    )
    passages = build_passages(observations, config.recurrence)
    output = association / "sensitivity"
    output.mkdir(exist_ok=True)
    trials = [
        (
            f"threshold_{index:03d}",
            replace(
                config.recurrence, min_score=score, min_magnetic_similarity=magnetic
            ),
        )
        for index, (score, magnetic) in enumerate(
            (score, magnetic)
            for score in config.sensitivity.score_thresholds
            for magnetic in config.sensitivity.magnetic_thresholds
        )
    ]
    if config.sensitivity.compare_unaligned:
        trials.extend(
            [
                (
                    "alignment_disabled",
                    replace(config.recurrence, max_magnetic_shift_deg=0.0),
                ),
                ("alignment_default", config.recurrence),
            ]
        )
    paths, summary, settings = [], [], {}
    for name, trial in trials:
        directory = output / name
        directory.mkdir(exist_ok=True)
        candidates, families = associate_recurrences(passages, trial)
        for table_name, table in (("candidates", candidates), ("families", families)):
            path = directory / f"{table_name}.csv"
            table.to_csv(path, index=False)
            paths.append(path)
        settings[name] = asdict(trial)
        summary.append(
            {
                "trial": name,
                "min_score": trial.min_score,
                "min_magnetic_similarity": trial.min_magnetic_similarity,
                "max_magnetic_shift_deg": trial.max_magnetic_shift_deg,
                "passages": len(passages),
                "candidate_pairs": len(candidates),
                "supported_links": int(
                    candidates.status.eq("supported_recurrence").sum()
                ),
                "families": int(families.recurrent_family_id.nunique()),
            }
        )
    summary_path = output / "summary.csv"
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    settings_path = output / "trial_settings.json"
    write_json(settings_path, settings)
    return [*paths, summary_path, settings_path]
