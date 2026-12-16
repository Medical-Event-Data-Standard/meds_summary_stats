"""End-to-end runs of ``time_to_label_event``: ACES over a synthetic dataset, checked against brute force.

No real data is used. Each subject is admitted once; the prediction is 24 hours later, and the subject then
either dies (a positive) or is discharged (a negative) some days on. The truth is computed here from those
times, without going through ACES or the package.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest
from cohort_helpers import FIXED_60D, ID_OFFSET, PREDICATES, UNTIL_DISCHARGE
from cohort_helpers import build_admissions as build

from meds_summary_stats.cohort import CohortConfig, extract_cohort_stats
from meds_summary_stats.cohort.cli import extract_main
from meds_summary_stats.privacy import rounded_distribution

pytest.importorskip("aces")

CFG = CohortConfig()


def days(frame: pl.DataFrame, until: pl.Expr) -> pl.DataFrame:
    return frame.with_columns(((until - pl.col("prediction_time")).dt.total_seconds() / 86_400).alias("days"))


def expected(frame: pl.DataFrame) -> dict:
    return rounded_distribution(frame["days"], CFG, n_subjects=frame["subject_id"].n_unique())


def test_until_discharge_matches_brute_force(tmp_path: Path):
    labels, meds, truth = build(tmp_path, n_subjects=600, prevalence=0.3)
    (tmp_path / "task.yaml").write_text(UNTIL_DISCHARGE)
    stats = extract_cohort_stats(labels, meds, task_config=tmp_path / "task.yaml", label_timing=True)

    # A death's time is the death; a discharge's is the discharge, which ends the window.
    truth = days(truth, pl.col("end"))
    block = stats["time_to_label_event"]
    assert block["present"] is True
    assert block["days"]["all"] == expected(truth)
    assert block["days"]["positive"] == expected(truth.filter(pl.col("boolean_value")))
    train = truth.filter(pl.col("split") == "train")
    assert block["by_split"]["train"]["all"] == expected(train)
    assert block["by_split"]["train"]["positive"] == expected(train.filter(pl.col("boolean_value")))
    assert stats["quality"]["n_samples_without_label_event"] == 0
    assert stats["quality"]["n_samples_with_label_event_before_prediction"] == 0


def test_fixed_window_separates_the_outcome_from_the_window(tmp_path: Path):
    """The motivating case: a 60-day window whose positives all happen in the first two weeks."""
    labels, meds, truth = build(tmp_path, n_subjects=600, prevalence=0.3)
    (tmp_path / "task.yaml").write_text(FIXED_60D)
    (tmp_path / "predicates.yaml").write_text(PREDICATES)
    # A discharge does not end a fixed window, but no one discharged dies, so the labels are the same.
    stats = extract_cohort_stats(
        labels,
        meds,
        task_config=tmp_path / "task.yaml",
        predicates=tmp_path / "predicates.yaml",
        label_timing=True,
    )
    block = stats["time_to_label_event"]["days"]
    positives = days(truth.filter(pl.col("boolean_value")), pl.col("end"))
    assert block["positive"] == expected(positives)
    assert block["positive"]["quantiles"]["p75"] < 14
    # Every negative's event is the window's end, 60 days on, so the mixed median sits there.
    assert block["all"]["quantiles"]["p50"] == 60.0


def test_positives_are_withheld_with_the_outcome(tmp_path: Path):
    labels, meds, _ = build(tmp_path, n_subjects=200, prevalence=0.04)
    (tmp_path / "task.yaml").write_text(UNTIL_DISCHARGE)
    stats = extract_cohort_stats(labels, meds, task_config=tmp_path / "task.yaml", label_timing=True)

    assert "prevalence" not in stats["counts"]
    block = stats["time_to_label_event"]
    assert block["days"]["positive"] == {"suppressed": True}
    assert "n" in block["days"]["all"]
    assert all(cell["positive"] == {"suppressed": True} for cell in block["by_split"].values())

    blob = json.dumps(block)
    assert '"min"' not in blob and '"max"' not in blob
    assert str(ID_OFFSET)[:6] not in blob and "2015-" not in blob


def test_labels_from_another_task_are_counted_not_matched(tmp_path: Path):
    """Labels ACES does not reproduce with this task are left out, and counted in ``quality``."""
    labels, meds, truth = build(tmp_path, n_subjects=300, prevalence=0.3)
    flipped = truth.with_columns(
        pl.when(pl.int_range(pl.len()) < 30).then(~pl.col("boolean_value")).otherwise(pl.col("boolean_value"))
    )
    for name in ("train", "tuning", "held_out"):
        part = flipped.filter(pl.col("split") == name)
        part.select("subject_id", "prediction_time", "boolean_value").write_parquet(
            labels / name / "0.parquet"
        )
    (tmp_path / "task.yaml").write_text(UNTIL_DISCHARGE)
    stats = extract_cohort_stats(labels, meds, task_config=tmp_path / "task.yaml", label_timing=True)

    assert stats["quality"]["n_samples_without_label_event"] == 30
    assert stats["time_to_label_event"]["days"]["all"]["n"] == 270


def test_off_by_default_and_needs_the_task(tmp_path: Path):
    labels, meds, _ = build(tmp_path, n_subjects=60, prevalence=0.3)
    assert extract_cohort_stats(labels, meds)["time_to_label_event"] == {"present": False}
    with pytest.raises(ValueError, match="needs the task configuration"):
        extract_cohort_stats(labels, meds, label_timing=True)


def test_without_data_shards_nothing_is_matched(tmp_path: Path):
    labels, meds, truth = build(tmp_path, n_subjects=60, prevalence=0.3)
    for shard in (meds / "data").rglob("*.parquet"):
        shard.unlink()
    (tmp_path / "task.yaml").write_text(UNTIL_DISCHARGE)
    stats = extract_cohort_stats(labels, meds, task_config=tmp_path / "task.yaml", label_timing=True)
    assert stats["quality"]["n_samples_without_label_event"] == truth.height
    assert stats["time_to_label_event"]["days"]["all"] == {"suppressed": True}


def test_cli_refuses_a_task_without_a_label(tmp_path: Path, capsys):
    labels, meds, _ = build(tmp_path, n_subjects=60, prevalence=0.3)
    (tmp_path / "task.yaml").write_text(UNTIL_DISCHARGE.replace("    label: death\n", ""))
    argv = [str(labels), str(meds), "-o", str(tmp_path / "s.json"), "--time-to-label-event"]
    assert extract_main([*argv, "--task-config", str(tmp_path / "task.yaml")]) == 2
    assert "no label window" in capsys.readouterr().err


def test_cli(tmp_path: Path):
    labels, meds, _ = build(tmp_path, n_subjects=200, prevalence=0.3)
    (tmp_path / "task.yaml").write_text(FIXED_60D)
    (tmp_path / "predicates.yaml").write_text(PREDICATES)
    out = tmp_path / "stats.json"
    argv = [str(labels), str(meds), "-o", str(out), "--task-config", str(tmp_path / "task.yaml")]
    argv += ["--predicates", str(tmp_path / "predicates.yaml"), "--time-to-label-event"]
    assert extract_main(argv) == 0
    assert json.loads(out.read_text())["time_to_label_event"]["present"] is True
