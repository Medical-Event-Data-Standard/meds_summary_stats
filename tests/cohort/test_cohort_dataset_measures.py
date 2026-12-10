"""The dataset document's per-subject measures, taken over a cohort's subjects."""

from __future__ import annotations

import polars as pl
import pytest

from meds_summary_stats.cohort import CohortConfig, extract_cohort_stats
from meds_summary_stats.config import SUPPRESSED, ExtractConfig
from meds_summary_stats.extract import PER_SUBJECT_MEASURES, extract_summary_stats

EXACT = CohortConfig(round_counts=1)


def drop_subjects(labels, n: int) -> None:
    """Removes the label rows of ``n`` subjects, so the cohort is the dataset minus them."""
    files = sorted(labels.rglob("*.parquet"))
    subjects = pl.concat([pl.read_parquet(fp) for fp in files])["subject_id"].unique().sort().head(n)
    for fp in files:
        pl.read_parquet(fp).filter(~pl.col("subject_id").is_in(subjects.implode())).write_parquet(fp)


def test_a_cohort_of_every_subject_reproduces_the_dataset_document(cohort):
    """Same subjects, same definitions, same code: the blocks must be identical, not merely close."""
    labels, meds, _ = cohort
    cohort_doc = extract_cohort_stats(labels, meds, EXACT)
    dataset_doc = extract_summary_stats(meds, ExtractConfig())
    assert {k: cohort_doc["per_subject"][k] for k in PER_SUBJECT_MEASURES} == dataset_doc["per_subject"]
    assert cohort_doc["counts"]["n_subjects_with_death"] == dataset_doc["counts"]["n_subjects_with_death"]


def test_the_measures_describe_only_the_cohorts_subjects(cohort):
    labels, meds, raw = cohort
    drop_subjects(labels, 100)
    doc = extract_cohort_stats(labels, meds, EXACT)
    n_cohort = raw["subject_id"].n_unique() - 100
    assert all(doc["per_subject"][k]["n"] == n_cohort for k in ("n_measurements", "n_events"))
    # Every synthetic subject has a death row.
    assert doc["counts"]["n_subjects_with_death"] == n_cohort


@pytest.mark.parametrize("n_outside", [1, 19])
def test_a_cohort_within_the_floor_of_its_dataset_withholds_the_measures(cohort, n_outside):
    """Subtracting the cohort from the published dataset document would describe ``n_outside`` people."""
    labels, meds, _ = cohort
    drop_subjects(labels, n_outside)
    doc = extract_cohort_stats(labels, meds, EXACT)
    assert all(doc["per_subject"][k] == {"suppressed": True} for k in PER_SUBJECT_MEASURES)
    assert "n_subjects_with_death" not in doc["counts"]
    assert "n_subjects_with_death" in doc["counts"][SUPPRESSED]
    # Measures with no counterpart in the dataset document are not affected.
    assert "mean" in doc["per_subject"]["n_samples"]


def test_twenty_subjects_outside_the_cohort_clear_the_floor(cohort):
    labels, meds, _ = cohort
    drop_subjects(labels, 20)
    doc = extract_cohort_stats(labels, meds, EXACT)
    assert all("mean" in doc["per_subject"][k] for k in ("n_measurements", "follow_up_days", "age_years"))


def test_counts_are_rounded_like_every_cohort_count(cohort):
    labels, meds, _ = cohort
    drop_subjects(labels, 103)
    doc = extract_cohort_stats(labels, meds, CohortConfig(round_counts=5))
    assert doc["per_subject"]["n_measurements"]["n"] % 5 == 0
    assert doc["counts"]["n_subjects_with_death"] % 5 == 0
