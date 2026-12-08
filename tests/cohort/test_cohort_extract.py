"""End-to-end extraction over synthetic cohorts."""

from __future__ import annotations

import json

import polars as pl
import pytest
from cohort_helpers import build_cohort, truth_cells

from meds_summary_stats.cohort import CohortConfig, extract_cohort_stats, read_cohort_stats
from meds_summary_stats.cohort.cli import extract_main
from meds_summary_stats.cohort.extract import MissingDatasetVersionError, SubjectSpansShardsError

EXACT = CohortConfig(round_counts=1)
SEX = {"sex": {"F": ["SEX//F"], "M": ["SEX//M"]}}


def test_counts_match_the_raw_cohort(cohort):
    labels, meds, raw = cohort
    stats = extract_cohort_stats(labels, meds, EXACT)
    assert stats["counts"]["n_samples"] == raw.height
    assert stats["counts"]["n_subjects"] == raw["subject_id"].n_unique()
    assert stats["counts"]["n_positive"] == raw["boolean_value"].sum()
    assert stats["counts"]["prevalence"] == round(raw["boolean_value"].mean(), 4)


def test_every_split_reports_its_subjects(cohort):
    labels, meds, raw = cohort
    # Some of the fixture's splits have fewer than 20 subjects with a positive sample, under the default
    # outcome floor; this test is about the split assignment, so it uses a floor they all clear.
    cfg = CohortConfig(round_counts=1, min_outcome_cell_size=10)
    by_split = extract_cohort_stats(labels, meds, cfg)["splits"]["by_split"]
    expected = dict(raw.group_by("split").agg(pl.col("subject_id").n_unique()).iter_rows())
    assert {k: v["n_subjects"] for k, v in by_split.items()} == expected
    assert all("prevalence" in v for v in by_split.values())


def test_age_at_prediction_matches_the_raw_cohort(cohort):
    labels, meds, raw = cohort
    age = extract_cohort_stats(labels, meds, EXACT)["age_at_prediction"]
    assert age["quantiles"]["p50"] == pytest.approx(raw["age_years"].median(), rel=1e-5)
    assert age["quantiles"]["p75"] == pytest.approx(raw["age_years"].quantile(0.75, "linear"), rel=1e-5)
    assert all(v <= 90 for v in age["quantiles"].values())
    truth = truth_cells(raw, "age_bin")
    assert {k: v["n_subjects"] for k, v in age["by_bin"].items()} == {k: v[0] for k, v in truth.items()}
    assert "90+" in age["by_bin"]


def test_history_is_measured_from_the_first_event_not_from_birth(cohort):
    labels, meds, raw = cohort
    stats = extract_cohort_stats(labels, meds, EXACT)
    assert stats["history"]["days"]["quantiles"]["p50"] == pytest.approx(
        raw["history_days"].median(), rel=1e-5
    )
    assert stats["quality"]["n_samples_without_history"] == 0
    assert stats["quality"]["n_samples_without_birth"] == 0


def test_history_volume_matches_a_brute_force_count(cohort):
    labels, meds, raw = cohort
    history = extract_cohort_stats(labels, meds, EXACT)["history"]
    for name in ("n_measurements", "n_events", "n_unique_codes"):
        truth = raw[f"hist_{name}"]
        reported = history["per_sample"][name]
        assert reported["n"] == raw.height
        for label, q in (("p25", 0.25), ("p50", 0.5), ("p75", 0.75)):
            assert reported["quantiles"][label] == pytest.approx(truth.quantile(q, "linear"), rel=1e-5)
        assert reported["mean"] == pytest.approx(truth.mean(), abs=0.01)
    assert history["n_measurements"] == raw["footprint_n_measurements"][0]
    assert history["n_unique_codes"] == raw["footprint_n_codes"][0]


def test_history_never_sees_the_future(cohort):
    labels, meds, raw = cohort
    # Every subject also has a 2021 lab and a 2022 death row, after every prediction time. What is
    # left: eye colour, three sex codes, birth, the first lab, and the three drawn codes.
    reported = extract_cohort_stats(labels, meds, EXACT)["history"]["n_unique_codes"]
    assert reported == raw["footprint_n_codes"][0] == 9


def test_a_subject_spanning_shards_is_refused(cohort):
    labels, meds, _ = cohort
    (meds / "data" / "extra").mkdir()
    (meds / "data" / "extra" / "0.parquet").write_bytes((meds / "data" / "train" / "0.parquet").read_bytes())
    with pytest.raises(SubjectSpansShardsError):
        extract_cohort_stats(labels, meds)


def test_prediction_years_partition_the_samples(cohort):
    labels, meds, raw = cohort
    by_year = extract_cohort_stats(labels, meds, EXACT)["time"]["by_year"]
    assert {k: v["n_samples"] for k, v in by_year.items()} == dict(raw.group_by("year").len().iter_rows())


def test_sparse_cells_are_rolled_up_with_a_companion(tmp_path):
    # Predictions run to mid-2020, so a few of the oldest children turn 18: a thin second bin.
    labels, meds, raw = build_cohort(tmp_path, n_subjects=300, max_age=14.0)
    truth = truth_cells(raw, "age_bin")
    assert set(truth) == {"0-17", "18-29"} and 0 < truth["18-29"][0] < 20
    by_bin = extract_cohort_stats(labels, meds, EXACT)["age_at_prediction"]["by_bin"]
    # Hiding only "18-29" would leave it recoverable from the total, so "0-17" goes with it.
    assert by_bin == {"<suppressed>": {"n_keys": 2}}


def test_sex_comes_from_the_mapping_and_matches_the_raw_cohort(tmp_path):
    labels, meds, raw = build_cohort(tmp_path, rare_sex=0.0)
    stats = extract_cohort_stats(labels, meds, EXACT, demographics=SEX)
    by_category = stats["demographics"]["sex"]["by_category"]
    truth = truth_cells(raw, "sex")
    assert {k: v["n_subjects"] for k, v in by_category.items()} == {k: v[0] for k, v in truth.items()}
    assert all("prevalence" in v for v in by_category.values())
    assert "SEX//" not in json.dumps(stats)


def test_a_rare_unmapped_category_is_never_named(tmp_path):
    labels, meds, raw = build_cohort(tmp_path, rare_sex=0.015)
    assert 0 < truth_cells(raw, "sex")["X"][0] < 20
    by_category = extract_cohort_stats(labels, meds, EXACT, demographics=SEX)["demographics"]["sex"][
        "by_category"
    ]
    # The few unmapped subjects pool under "<other>", which is too small to show; one of F and M is
    # hidden with it so the total does not give it back.
    assert by_category["<suppressed>"] == {"n_keys": 2}
    assert len(set(by_category) & {"F", "M"}) == 1 and "<other>" not in by_category


def test_sex_defaults_to_the_meds_dev_predicates(tmp_path):
    labels, meds, raw = build_cohort(tmp_path, rare_sex=0.0)
    by_category = extract_cohort_stats(labels, meds, EXACT)["demographics"]["sex"]["by_category"]
    truth = truth_cells(raw, "sex")
    assert by_category["female"]["n_subjects"] == truth["F"][0]
    assert by_category["male"]["n_subjects"] == truth["M"][0]


def test_demographics_can_be_turned_off(cohort, tmp_path):
    labels, meds, _ = cohort
    assert extract_cohort_stats(labels, meds, demographics={})["demographics"] == {}
    out = tmp_path / "stats.json"
    assert extract_main([str(labels), str(meds), "-o", str(out), "--no-demographics"]) == 0
    assert read_cohort_stats(out)["demographics"] == {}


def test_default_rounding_applies_to_every_count(cohort):
    labels, meds, _ = cohort
    stats = extract_cohort_stats(labels, meds, demographics=SEX)

    def counts(node):
        for key, value in node.items():
            if isinstance(value, dict):
                yield from counts(value)
            elif key.startswith("n_") and key not in ("n_label_shards", "n_unique_codes"):
                yield value

    blocks = ("counts", "splits", "per_subject", "age_at_prediction", "history", "time", "quality")
    blocks += ("demographics",)
    found = list(counts({k: stats[k] for k in blocks}))
    assert found and all(v % 5 == 0 for v in found)


def test_dataset_version_is_required(tmp_path):
    labels, meds, _ = build_cohort(tmp_path, n_subjects=100, dataset_version=None)
    with pytest.raises(MissingDatasetVersionError):
        extract_cohort_stats(labels, meds)
    assert extract_cohort_stats(labels, meds, dataset_version="2.2")["dataset"]["dataset_version"] == "2.2"


def test_task_config_is_recorded_as_a_digest_only(cohort, tmp_path):
    labels, meds, _ = cohort
    task = tmp_path / "in_icu_mortality.yaml"
    task.write_text("predicates:\n  death:\n    code: SECRET//CODE\n")
    stats = extract_cohort_stats(labels, meds, task_config=task)
    assert stats["task"]["name"] == "in_icu_mortality"
    assert len(stats["task"]["config_sha256"]) == 64
    assert "SECRET" not in json.dumps(stats)


def test_cli_round_trip(cohort, tmp_path, capsys):
    labels, meds, _ = cohort
    out = tmp_path / "out" / "stats.json"
    mapping = tmp_path / "demographics.yaml"
    mapping.write_text("sex:\n  F: [SEX//F]\n  M: [SEX//M]\n")
    assert extract_main([str(labels), str(meds), "-o", str(out), "--demographics", str(mapping)]) == 0
    assert capsys.readouterr().out.strip() == str(out)
    stats = read_cohort_stats(out)
    assert stats["counts"]["n_subjects"] == 600
    assert stats["demographics"]["sex"]["present"] is True


def test_cli_refuses_a_tiny_cohort(tmp_path, capsys):
    labels, meds, _ = build_cohort(tmp_path, n_subjects=10)
    out = tmp_path / "stats.json"
    assert extract_main([str(labels), str(meds), "-o", str(out)]) == 2
    assert not out.exists()
    assert "min_cohort_size" in capsys.readouterr().err


def test_a_single_label_file_is_read_like_a_directory_of_one(tmp_path):
    labels, meds, _ = build_cohort(tmp_path, split_weights=(1.0, 0.0, 0.0))
    (only,) = sorted(labels.rglob("*.parquet"))
    assert (
        extract_cohort_stats(only, meds, EXACT)["counts"]
        == extract_cohort_stats(labels, meds, EXACT)["counts"]
    )


def test_unusable_labels_are_refused(cohort, tmp_path):
    _, meds, _ = cohort
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="No parquet label files"):
        extract_cohort_stats(tmp_path / "empty", meds)
    pl.DataFrame({"subject_id": [1], "prediction_time": [None]}).write_parquet(tmp_path / "no_label.parquet")
    with pytest.raises(ValueError, match=r"lack required columns \['boolean_value'\]"):
        extract_cohort_stats(tmp_path / "no_label.parquet", meds)


def drop_subjects_from_data(meds, keep):
    """Rewrites every data shard keeping only the rows of subjects for which ``keep`` is true."""
    for shard in (meds / "data").rglob("*.parquet"):
        pl.read_parquet(shard).filter(keep(pl.col("subject_id"))).write_parquet(shard)


def test_subjects_without_rows_have_an_empty_history(cohort):
    """A subject with no rows at all counts as a sample with no history, not a missing one.

    Dropping every held-out subject also leaves the held-out shard with none of the cohort's subjects.
    """
    labels, meds, raw = cohort
    held_out = raw.filter(pl.col("split") == "held_out")["subject_id"].unique()
    drop_subjects_from_data(meds, lambda s: ~s.is_in(held_out.implode()))
    stats = extract_cohort_stats(labels, meds, EXACT)
    assert stats["history"]["per_sample"]["n_events"]["n"] == raw.height
    assert stats["quality"]["n_samples_without_history"] == raw.filter(pl.col("split") == "held_out").height


def test_no_rows_for_any_cohort_subject_reports_no_history_volume(cohort):
    labels, meds, _ = cohort
    drop_subjects_from_data(meds, lambda s: s < 0)
    history = extract_cohort_stats(labels, meds, EXACT)["history"]
    assert "per_sample" not in history and "n_measurements" not in history


def test_cli_refuses_an_output_root_without_a_dataset_name(cohort, tmp_path, capsys):
    labels, meds, _ = cohort
    (meds / "metadata" / "dataset.json").write_text(json.dumps({"dataset_version": "1.0"}))
    assert extract_main([str(labels), str(meds), "--output-root", str(tmp_path / "root")]) == 2
    assert "needs dataset_name, dataset_version and a task name" in capsys.readouterr().err
    assert not (tmp_path / "root").exists()
