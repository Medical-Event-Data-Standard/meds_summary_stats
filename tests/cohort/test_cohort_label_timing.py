"""End-to-end runs of ``time_to_label_event``, from the label files' timing columns, against brute force.

No real data is used. Each subject is admitted once; the prediction is 24 hours later, and the subject then
either dies (a positive) or is discharged (a negative) some days on. The truth is computed here from those
times, without going through the package.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
from cohort_helpers import ID_OFFSET
from cohort_helpers import build_admissions as build

from meds_summary_stats.cohort import CohortConfig, extract_cohort_stats
from meds_summary_stats.privacy import rounded_distribution

CFG = CohortConfig()


def days(frame: pl.DataFrame, until: pl.Expr) -> pl.DataFrame:
    return frame.with_columns(((until - pl.col("prediction_time")).dt.total_seconds() / 86_400).alias("days"))


def expected(frame: pl.DataFrame, column: str = "days") -> dict:
    return rounded_distribution(frame[column], CFG, n_subjects=frame["subject_id"].n_unique())


def test_window_until_discharge_matches_brute_force(tmp_path: Path):
    labels, meds, truth = build(tmp_path, n_subjects=600, prevalence=0.3)
    stats = extract_cohort_stats(labels, meds)

    # A death's time is the death; a discharge's is the discharge, which ends the window.
    truth = days(truth, pl.col("end"))
    block = stats["time_to_label_event"]
    assert block["present"] is True
    assert block["days"]["all"] == expected(truth)
    assert block["days"]["positive"] == expected(truth.filter(pl.col("boolean_value")))
    assert block["window_end_days"] == expected(truth)
    assert block["window_start_days"]["quantiles"] == {f"p{q}": 0.0 for q in (5, 25, 50, 75, 95)}
    train = truth.filter(pl.col("split") == "train")
    assert block["by_split"]["train"]["all"] == expected(train)
    assert block["by_split"]["train"]["positive"] == expected(train.filter(pl.col("boolean_value")))
    assert stats["quality"]["n_samples_without_label_timing"] == 0
    assert stats["quality"]["n_samples_with_label_event_before_prediction"] == 0


def test_fixed_window_separates_the_outcome_from_the_window(tmp_path: Path):
    """The motivating case: a 60-day window whose positives all happen in the first two weeks."""
    labels, meds, truth = build(tmp_path, n_subjects=600, prevalence=0.3, window_days=60)
    block = extract_cohort_stats(labels, meds)["time_to_label_event"]

    positives = days(truth.filter(pl.col("boolean_value")), pl.col("end"))
    assert block["days"]["positive"] == expected(positives)
    assert block["days"]["positive"]["quantiles"]["p75"] < 14
    # Every negative is settled at the window's end, 60 days on, and so is the mixed median.
    assert block["days"]["all"]["quantiles"]["p50"] == 60.0
    assert block["window_end_days"]["quantiles"]["p5"] == 60.0


def test_positives_are_withheld_with_the_outcome(tmp_path: Path):
    labels, meds, _ = build(tmp_path, n_subjects=200, prevalence=0.04)
    stats = extract_cohort_stats(labels, meds)

    assert "prevalence" not in stats["counts"]
    block = stats["time_to_label_event"]
    assert block["days"]["positive"] == {"suppressed": True}
    assert "n" in block["days"]["all"]
    assert all(cell["positive"] == {"suppressed": True} for cell in block["by_split"].values())

    blob = json.dumps(block)
    assert '"min"' not in blob and '"max"' not in blob
    assert str(ID_OFFSET)[:6] not in blob and "2015-" not in blob


def test_samples_without_timing_are_counted(tmp_path: Path):
    """A positive whose label event is unknown has no time, and is counted in ``quality``."""
    labels, meds, _ = build(tmp_path, n_subjects=300, prevalence=0.3)
    fp = labels / "train" / "0.parquet"
    part = pl.read_parquet(fp)
    first_positives = pl.col("boolean_value") & (pl.col("boolean_value").cum_sum() <= 25)
    part.with_columns(
        pl.when(first_positives)
        .then(None)
        .otherwise(pl.col("time_to_label_event"))
        .alias("time_to_label_event")
    ).write_parquet(fp)
    stats = extract_cohort_stats(labels, meds)
    assert stats["quality"]["n_samples_without_label_timing"] == 25


def test_absent_without_the_columns_and_partial_across_files(tmp_path: Path):
    labels, meds, _ = build(tmp_path / "a", n_subjects=60, prevalence=0.3, timing=False)
    stats = extract_cohort_stats(labels, meds)
    assert stats["time_to_label_event"] == {"present": False}
    assert "n_samples_without_label_timing" not in stats["quality"]

    # One label file without the columns: its samples have no timing, the others do.
    labels, meds, truth = build(tmp_path / "b", n_subjects=300, prevalence=0.3)
    fp = labels / "held_out" / "0.parquet"
    pl.read_parquet(fp).select("subject_id", "prediction_time", "boolean_value").write_parquet(fp)
    stats = extract_cohort_stats(labels, meds, CohortConfig(round_counts=1))
    n_held_out = truth.filter(pl.col("split") == "held_out").height
    assert stats["quality"]["n_samples_without_label_timing"] == n_held_out
    held_out = stats["time_to_label_event"]["by_split"].get("held_out")
    assert held_out is None or held_out["all"] == {"suppressed": True}
