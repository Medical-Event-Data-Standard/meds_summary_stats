"""Properties the output must satisfy for any cohort, checked against the raw rows."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import polars as pl
import pytest
from cohort_helpers import UNTIL_DISCHARGE, build_admissions, build_cohort, truth_cells
from hypothesis import given, settings
from hypothesis import strategies as st

from meds_summary_stats.cohort import CohortConfig, extract_cohort_stats
from meds_summary_stats.config import SUPPRESSED

CFG = CohortConfig(round_counts=1)  # exact counts, so the floors can be checked precisely


def check_partition(rendered: dict, truth: dict[str, tuple[int, int, int]], cfg: CohortConfig) -> None:
    """Asserts a rendered keyed table respects both floors and cannot be un-hidden by subtraction."""
    named = {k: v for k, v in rendered.items() if k != SUPPRESSED}
    assert set(named) <= set(truth)

    for name, cell in named.items():
        subjects, with_positive, with_negative = truth[name]
        assert subjects >= cfg.min_cell_size
        if "n_positive" in cell:
            assert min(with_positive, with_negative) >= cfg.min_outcome_cell_size
            assert 0 < cell["prevalence"] < 1

    dropped = set(truth) - set(named)
    assert rendered.get(SUPPRESSED) == ({"n_keys": len(dropped)} if dropped else None)
    if dropped and named:
        assert len(dropped) > 1
        assert sum(truth[k][0] for k in dropped) >= cfg.min_cell_size

    unknown = dropped | {k for k, cell in named.items() if "n_positive" not in cell}
    if unknown and len(unknown) < len(truth):
        assert len(unknown) > 1
        assert sum(truth[k][1] for k in unknown) >= cfg.min_outcome_cell_size
        assert sum(truth[k][2] for k in unknown) >= cfg.min_outcome_cell_size


@settings(max_examples=40, deadline=None)
@given(
    n_subjects=st.integers(20, 300),
    prevalence=st.floats(0.0, 1.0),
    held_out=st.floats(0.0, 0.4),
    rare_sex=st.floats(0.0, 0.5),
    max_age=st.floats(1.0, 110.0),
    seed=st.integers(0, 10_000),
)
def test_floors_hold_for_any_cohort(n_subjects, prevalence, held_out, rare_sex, max_age, seed):
    with tempfile.TemporaryDirectory() as d:
        labels, meds, raw = build_cohort(
            Path(d),
            n_subjects=n_subjects,
            prevalence=prevalence,
            split_weights=(1 - 2 * held_out, held_out, held_out),
            max_age=max_age,
            rare_sex=rare_sex,
            seed=seed,
        )
        stats = extract_cohort_stats(
            labels, meds, CFG, demographics={"sex": {"F": ["SEX//F"], "M": ["SEX//M"]}}
        )
    blob = json.dumps(stats)

    # No subject ID and no timestamp of any row.
    assert not any(str(s) in blob for s in raw["subject_id"].unique())
    assert "2015-" not in blob.replace(stats["extracted_at"], "")
    assert '"min"' not in blob and '"max"' not in blob
    assert "SEX//" not in blob and "LAB//" not in blob and "MEDS_" not in blob

    check_partition(stats["splits"]["by_split"], truth_cells(raw, "split"), CFG)
    check_partition(stats["age_at_prediction"]["by_bin"], truth_cells(raw, "age_bin"), CFG)
    check_partition(stats["time"]["by_year"], truth_cells(raw, "year"), CFG)
    by_sex = truth_cells(raw.with_columns(pl.col("sex").replace("X", "<other>")), "sex")
    check_partition(stats["demographics"]["sex"]["by_category"], by_sex, CFG)

    # No age above the top code, in any statistic.
    age = stats["age_at_prediction"]
    assert all(v <= 90 for v in age.get("quantiles", {}).values())
    assert age.get("mean", 0) <= 90


@settings(max_examples=30, deadline=None)
@given(n_subjects=st.integers(60, 200), n_outside=st.integers(0, 39), seed=st.integers(0, 10_000))
def test_dataset_measures_never_isolate_the_subjects_outside_the_cohort(n_subjects, n_outside, seed):
    """The cohort's dataset measures never describe a handful of subjects left out of it.

    The dataset document publishes the same measures over every subject, so the cohort's may appear only
    when nobody, or at least ``min_cell_size`` subjects, are left out of the cohort.
    """
    from meds_summary_stats.extract import PER_SUBJECT_MEASURES

    with tempfile.TemporaryDirectory() as d:
        labels, meds, raw = build_cohort(Path(d), n_subjects=n_subjects, seed=seed)
        outside = raw["subject_id"].unique().sort().head(n_outside)
        for fp in sorted(labels.rglob("*.parquet")):
            pl.read_parquet(fp).filter(~pl.col("subject_id").is_in(outside.implode())).write_parquet(fp)
        stats = extract_cohort_stats(labels, meds, CFG)

    reported = [name for name in PER_SUBJECT_MEASURES if not stats["per_subject"][name].get("suppressed")]
    hidden = 0 < n_outside < CFG.min_cell_size
    assert not reported if hidden else reported
    assert ("n_subjects_with_death" in stats["counts"]) is not hidden
    age = stats["per_subject"]["age_years"]
    assert all(v <= 90 for v in age.get("quantiles", {}).values()) and age.get("mean", 0) <= 90


@settings(max_examples=25, deadline=None)
@given(n_subjects=st.integers(20, 400), prevalence=st.floats(0.0, 1.0), seed=st.integers(0, 10_000))
def test_time_to_label_event_shows_positives_only_with_the_outcome(n_subjects, prevalence, seed):
    """Positives' times are summarized only where their outcome is shown, and never as an extreme."""
    pytest.importorskip("aces")
    with tempfile.TemporaryDirectory() as d:
        labels, meds, raw = build_admissions(Path(d), n_subjects=n_subjects, prevalence=prevalence, seed=seed)
        (Path(d) / "task.yaml").write_text(UNTIL_DISCHARGE)
        stats = extract_cohort_stats(labels, meds, CFG, task_config=Path(d) / "task.yaml", label_timing=True)
    block = stats["time_to_label_event"]
    blob = json.dumps(block)
    assert not any(str(s) in blob for s in raw["subject_id"].unique())
    assert '"min"' not in blob and '"max"' not in blob

    cells = [(stats["counts"], block["days"])]
    cells += [(stats["splits"]["by_split"][k], v) for k, v in block["by_split"].items()]
    for outcome, timing in cells:
        if "prevalence" not in outcome:
            assert timing["positive"] == {"suppressed": True}
    # A split the splits table leaves out is not described here either.
    assert set(block["by_split"]) <= set(stats["splits"]["by_split"]) - {SUPPRESSED}
