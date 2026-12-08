"""Cohort documents checked against the dataset document of the same synthetic dataset."""

from __future__ import annotations

import json

import polars as pl
from cohort_helpers import build_cohort

from meds_summary_stats.cohort import check_cohort_against_dataset, extract_cohort_stats
from meds_summary_stats.cohort.cli import against_dataset_main, extract_main
from meds_summary_stats.extract import extract_summary_stats, write_summary_stats


def errors(report):
    return [f.path for f in report.findings if f.severity == "error"]


def test_a_cohort_and_its_own_dataset_agree(cohort):
    labels, meds, _ = cohort
    report = check_cohort_against_dataset(extract_cohort_stats(labels, meds), extract_summary_stats(meds))
    assert report.status == "pass", [f.message for f in report.findings]
    assert report.n_paths_checked > 0


def test_labels_from_another_split_file_are_caught(tmp_path):
    """Labels extracted with another split file (50/25/25 instead of 70/15/15) fail.

    The cohort's held-out split is larger than the dataset's, and the shares are off.
    """
    labels, meds, _ = build_cohort(tmp_path / "resplit", split_weights=(0.5, 0.25, 0.25))
    _, dataset_meds, _ = build_cohort(tmp_path / "dataset")
    report = check_cohort_against_dataset(
        extract_cohort_stats(labels, meds), extract_summary_stats(dataset_meds)
    )
    assert report.failed
    assert "splits.by_split.held_out.n_subjects" in errors(report)
    assert "splits.by_split.train.share" in [f.path for f in report.findings]


def test_labels_from_another_release_are_caught(tmp_path):
    labels, meds, _ = build_cohort(tmp_path / "old", dataset_version="0.9")
    _, dataset_meds, _ = build_cohort(tmp_path / "new")
    report = check_cohort_against_dataset(
        extract_cohort_stats(labels, meds), extract_summary_stats(dataset_meds)
    )
    assert errors(report) == ["dataset.dataset_version"]
    assert report.dataset_version_changed


def test_a_cohort_restricted_to_one_split_is_flagged_but_not_failed(cohort):
    labels, meds, _ = cohort
    for split in ("tuning", "held_out"):
        for fp in (labels / split).glob("*.parquet"):
            fp.unlink()
    report = check_cohort_against_dataset(extract_cohort_stats(labels, meds), extract_summary_stats(meds))
    assert report.status == "warn" and not report.failed
    assert [f.path for f in report.findings] == ["splits.by_split.train.share"]


def test_cohort_subjects_missing_from_the_split_file_fail(cohort):
    labels, meds, raw = cohort
    splits_fp = meds / "metadata" / "subject_splits.parquet"
    dropped = raw["subject_id"].unique().sort().head(25)
    pl.read_parquet(splits_fp).filter(~pl.col("subject_id").is_in(dropped.implode())).write_parquet(splits_fp)
    report = check_cohort_against_dataset(extract_cohort_stats(labels, meds), extract_summary_stats(meds))
    assert "splits.by_split.<unassigned>" in errors(report)


def test_cli(cohort, tmp_path, capsys):
    labels, meds, _ = cohort
    cohort_fp, dataset_fp, report_fp = (
        tmp_path / "cohort.json",
        tmp_path / "dataset.json",
        tmp_path / "r.json",
    )
    assert extract_main([str(labels), str(meds), "-o", str(cohort_fp)]) == 0
    write_summary_stats(extract_summary_stats(meds), dataset_fp)
    capsys.readouterr()
    assert against_dataset_main([str(cohort_fp), str(dataset_fp), "--output", str(report_fp)]) == 0
    assert json.loads(report_fp.read_text())["status"] == "pass"
    assert capsys.readouterr().out

    doc = json.loads(dataset_fp.read_text())
    doc["dataset"]["dataset_version"] = "2.0"
    dataset_fp.write_text(json.dumps(doc))
    markdown = tmp_path / "r.md"
    assert (
        against_dataset_main([str(cohort_fp), str(dataset_fp), "--quiet", "--markdown", str(markdown)]) == 1
    )
    assert "dataset.dataset_version" in markdown.read_text()
    assert capsys.readouterr().out == ""
