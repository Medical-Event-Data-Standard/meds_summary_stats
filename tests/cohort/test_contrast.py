"""Contrasting populations end to end: synthetic datasets and cohorts, extracted and set side by side."""

from __future__ import annotations

import json

import polars as pl
from cohort_helpers import build_cohort

from meds_summary_stats.cli import contrast_main
from meds_summary_stats.cohort import extract_cohort_stats
from meds_summary_stats.contrast import contrast_populations
from meds_summary_stats.extract import extract_summary_stats


def row(contrast, key):
    return next(r for r in contrast.rows if r.key == key)


def keep_positive_subjects(labels) -> None:
    """Restricts the cohort to subjects with a positive sample: a different task on the same dataset."""
    files = sorted(labels.rglob("*.parquet"))
    frame = pl.concat([pl.read_parquet(fp) for fp in files])
    positive = frame.filter(pl.col("boolean_value"))["subject_id"].unique()
    for fp in files:
        pl.read_parquet(fp).filter(pl.col("subject_id").is_in(positive.implode())).write_parquet(fp)


def test_a_cohort_against_its_dataset(cohort):
    labels, meds, raw = cohort
    contrast = contrast_populations([extract_summary_stats(meds), extract_cohort_stats(labels, meds)])
    assert [p.kind for p in contrast.populations] == ["dataset", "cohort"]
    # The cohort is every subject, so the measures both documents share are identical.
    age = row(contrast, "per_subject.age_years")
    assert age.cells[1].smd == 0.0
    # Measures only a cohort has are shown for it, and absent for the dataset.
    prevalence = row(contrast, "counts.prevalence")
    assert prevalence.cells[0].display == "—" and prevalence.cells[1].smd is None
    assert row(contrast, "counts.n_subjects").cells[1].value == round(raw["subject_id"].n_unique() / 5) * 5


def test_two_tasks_on_the_same_dataset(cohort):
    labels, meds, _ = cohort
    everyone = extract_cohort_stats(labels, meds)
    keep_positive_subjects(labels)
    positives = extract_cohort_stats(labels, meds, task_name="positives")
    contrast = contrast_populations([everyone, positives])
    # Every subject of the second cohort has a positive sample, so it is far more positive.
    assert row(contrast, "counts.subject_prevalence").cells[1].display == "100.0%"
    prevalence = row(contrast, "counts.prevalence").cells[1]
    assert prevalence.smd > 0.5 and prevalence.flagged
    assert contrast.populations[1].label == "positives (synthetic 1.0)"


def test_cohorts_and_datasets_across_datasets(tmp_path):
    young_labels, young_meds, _ = build_cohort(tmp_path / "young", max_age=40.0, seed=1)
    old_labels, old_meds, _ = build_cohort(tmp_path / "old", max_age=100.0, seed=2)
    documents = [
        extract_summary_stats(young_meds),
        extract_summary_stats(old_meds),
        extract_cohort_stats(young_labels, young_meds),
        extract_cohort_stats(old_labels, old_meds),
    ]
    contrast = contrast_populations(documents, labels=["young", "old", "young cohort", "old cohort"])
    age = row(contrast, "per_subject.age_years")
    assert age.cells[1].smd > 1 and age.cells[1].flagged
    # Age at prediction exists only in cohorts, so a dataset reference gives it no SMD.
    assert row(contrast, "age_at_prediction").cells[3].smd is None
    # Any column can be the reference: here the young cohort, so the cohorts are compared directly.
    by_cohort = contrast_populations(documents, reference=2)
    assert row(by_cohort, "age_at_prediction").cells[3].smd > 1
    assert row(by_cohort, "per_subject.age_years").cells[0].smd == 0.0


def test_cli(cohort, tmp_path, capsys):
    labels, meds, _ = cohort
    dataset_fp, cohort_fp = tmp_path / "dataset.json", tmp_path / "cohort.json"
    dataset_fp.write_text(json.dumps(extract_summary_stats(meds)))
    cohort_fp.write_text(json.dumps(extract_cohort_stats(labels, meds)))
    out, markdown = tmp_path / "contrast.json", tmp_path / "contrast.md"
    code = contrast_main([str(dataset_fp), str(cohort_fp), "-o", str(out), "--markdown", str(markdown)])
    assert code == 0
    assert "Age at mid-follow-up" in capsys.readouterr().out
    assert json.loads(out.read_text())["reference"] == 0
    assert markdown.read_text().startswith("| Measure |")
    assert contrast_main([str(dataset_fp), str(tmp_path / "missing.json")]) == 3
