"""Checking a set of cohorts for overlaps before release, on synthetic cohorts."""

from __future__ import annotations

import shutil

import polars as pl
import pytest

from meds_summary_stats.cohort.cli import release_main
from meds_summary_stats.cohort.release import check_release, read_ledger, record_release


def subset(labels, dest, n_drop: int, offset: int = 0):
    """A copy of ``labels`` without ``n_drop`` subjects (starting at the ``offset``-th): a nested task."""
    shutil.copytree(labels, dest)
    files = sorted(dest.rglob("*.parquet"))
    subjects = pl.concat([pl.read_parquet(fp) for fp in files])["subject_id"].unique().sort()
    dropped = subjects.slice(offset, n_drop)
    for fp in files:
        pl.read_parquet(fp).filter(~pl.col("subject_id").is_in(dropped.implode())).write_parquet(fp)
    return dest


def test_nested_tasks_that_differ_by_a_few_subjects_conflict(cohort, tmp_path):
    labels, meds, _ = cohort
    base = subset(labels, tmp_path / "a", 100)
    nested = subset(labels, tmp_path / "b", 103)  # the same 100 dropped, and 3 more
    result = check_release({"task_a": base, "task_a_plus": nested}, meds)
    assert not result.ok
    assert [(c.first, c.second) for c in result.conflicts] == [("task_a", "task_a_plus")]


def test_tasks_that_differ_by_the_floor_or_more_pass(cohort, tmp_path):
    labels, meds, _ = cohort
    result = check_release(
        {"a": subset(labels, tmp_path / "a", 100), "b": subset(labels, tmp_path / "b", 120)}, meds
    )
    assert result.ok, result.conflicts
    assert result.n_pairs_checked == 3  # a-b, and each against the dataset


def test_a_cohort_leaving_out_a_few_dataset_subjects_conflicts_with_the_dataset(cohort, tmp_path):
    labels, meds, _ = cohort
    result = check_release({"almost_all": subset(labels, tmp_path / "a", 5)}, meds)
    assert [(c.first, c.second) for c in result.conflicts] == [("almost_all", "<dataset>")]
    # Every subject, or none of them left out, is no conflict: the two describe the same population.
    assert check_release({"all": labels}, meds).ok


def test_the_ledger_catches_a_later_version_that_differs_by_a_few_subjects(cohort, tmp_path):
    labels, meds, _ = cohort
    ledger = tmp_path / "ledger"
    first = check_release({"task": subset(labels, tmp_path / "v1", 100)}, meds, ledger)
    assert first.ok
    record_release(first, ledger)
    assert read_ledger(ledger, "synthetic").height > 0

    # A revised task definition drops two more subjects: the two releases would differ by two.
    revised = check_release({"task": subset(labels, tmp_path / "v2", 102)}, meds, ledger)
    assert [(c.first, c.second) for c in revised.conflicts] == [("task", "task (released before)")]
    # An unchanged re-release is no conflict.
    again = check_release({"task": subset(labels, tmp_path / "v3", 100)}, meds, ledger)
    assert again.ok


def test_cli_reports_names_only_and_records_only_a_clean_release(cohort, tmp_path, capsys):
    labels, meds, raw = cohort
    ledger = tmp_path / "ledger"
    a, b = subset(labels, tmp_path / "a", 100), subset(labels, tmp_path / "b", 104)
    code = release_main([f"a={a}", f"b={b}", "--meds-dir", str(meds), "--ledger", str(ledger), "--record"])
    out = capsys.readouterr().out
    assert code == 1
    assert "a and b differ by fewer than 20 subjects" in out
    # Neither a subject ID nor the size of the small difference is ever printed.
    assert not any(str(s) in out for s in raw["subject_id"].unique())
    assert " 4 " not in out
    assert not ledger.exists()

    assert release_main([f"a={a}", "--meds-dir", str(meds), "--ledger", str(ledger), "--record"]) == 0
    assert "recorded 1 cohort" in capsys.readouterr().out
    assert release_main([f"b={b}", "--meds-dir", str(meds), "--ledger", str(ledger)]) == 1


@pytest.mark.parametrize(
    "argv", [["a"], ["a=x", "a=y"], ["a=x", "--record"]], ids=["no-path", "same-name", "record-no-ledger"]
)
def test_cli_rejects_bad_arguments(argv):
    with pytest.raises(SystemExit) as exc:
        release_main([*argv, "--meds-dir", "unused"])
    assert exc.value.code == 2
