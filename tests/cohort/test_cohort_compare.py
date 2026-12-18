"""Comparison and the stats-file store, end to end over synthetic cohorts."""

from __future__ import annotations

import json

from cohort_helpers import build_cohort

from meds_summary_stats.cohort import compare_cohort_stats, extract_cohort_stats
from meds_summary_stats.cohort.cli import check_main, compare_main, extract_main


def extract(root, task, **kwargs):
    labels, meds, _ = build_cohort(root, **kwargs)
    return extract_cohort_stats(labels, meds, task_config=task, task_name="mortality/in_icu")


def test_the_same_cohort_extracted_twice_passes(tmp_path):
    task = tmp_path / "task.yaml"
    task.write_text("trigger: icu_admission\n")
    report = compare_cohort_stats(extract(tmp_path / "a", task), extract(tmp_path / "b", task))
    assert report.status == "pass" and report.n_paths_checked > 50


def test_a_shifted_cohort_fails_and_names_what_moved(tmp_path):
    task = tmp_path / "task.yaml"
    task.write_text("trigger: icu_admission\n")
    report = compare_cohort_stats(
        extract(tmp_path / "a", task), extract(tmp_path / "b", task, prevalence=0.25)
    )
    assert report.failed
    errors = {f.path for f in report.findings if str(f.severity) == "error"}
    assert "counts.prevalence" in errors and "counts.n_subjects" not in errors


def test_an_edited_task_fails_even_when_the_numbers_agree(tmp_path):
    before, after = tmp_path / "before.yaml", tmp_path / "after.yaml"
    before.write_text("trigger: icu_admission\n")
    after.write_text("trigger: hospital_admission\n")
    report = compare_cohort_stats(extract(tmp_path / "a", before), extract(tmp_path / "b", after))
    assert [f.path for f in report.findings if str(f.severity) == "error"] == [
        "task.config_sha256",
        "task.definition_sha256",
    ]


def test_a_new_dataset_version_relaxes_the_numbers(tmp_path):
    task = tmp_path / "task.yaml"
    task.write_text("trigger: icu_admission\n")
    report = compare_cohort_stats(
        extract(tmp_path / "a", task),
        extract(tmp_path / "b", task, n_subjects=800, dataset_version="2.0"),
    )
    assert report.dataset_version_changed and report.relaxed and not report.failed


def test_store_round_trip_through_the_cli(tmp_path, capsys):
    tasks, root = tmp_path / "tasks", tmp_path / "cohort_stats"
    (tasks / "mortality").mkdir(parents=True)
    task = tasks / "mortality" / "in_icu.yaml"
    task.write_text("trigger: icu_admission\n")
    labels, meds, _ = build_cohort(tmp_path / "data")
    args = [str(labels), str(meds), "--task-config", str(task), "--task-name", "mortality/in_icu"]

    assert extract_main([*args, "--output-root", str(root)]) == 0
    written = root / "synthetic" / "1.0" / "mortality" / "in_icu.json"
    assert capsys.readouterr().out.strip() == str(written) and written.is_file()

    assert check_main([str(root), "--tasks-dir", str(tasks)]) == 0
    assert "fresh" in capsys.readouterr().out

    # Editing only the task's metadata (e.g. unlisting a dataset) keeps it fresh.
    task.write_text("# x: unlisted\ntrigger: icu_admission\nmetadata: {supported_datasets: [synthetic]}\n")
    assert check_main([str(root), "--tasks-dir", str(tasks)]) == 0
    assert "fresh        synthetic/1.0/mortality/in_icu" in capsys.readouterr().out

    # Editing the task makes the stored file stale, with no data needed to notice.
    task.write_text("trigger: hospital_admission\n")
    assert check_main([str(root), "--tasks-dir", str(tasks)]) == 1
    assert "stale        synthetic/1.0/mortality/in_icu" in capsys.readouterr().out

    # Regenerating shows what the edit did: here only the definition changed.
    current = tmp_path / "current.json"
    assert extract_main([*args, "-o", str(current)]) == 0
    capsys.readouterr()
    report_md = tmp_path / "report.md"
    assert compare_main([str(written), str(current), "--markdown", str(report_md)]) == 1
    assert "task.config_sha256" in capsys.readouterr().out
    assert "task.config_sha256" in report_md.read_text()


def test_cli_writes_the_machine_readable_report(tmp_path):
    baseline, current = tmp_path / "baseline.json", tmp_path / "current.json"
    labels, meds, _ = build_cohort(tmp_path / "a")
    assert extract_main([str(labels), str(meds), "-o", str(baseline)]) == 0
    assert extract_main([str(labels), str(meds), "-o", str(current)]) == 0
    report = tmp_path / "report.json"
    assert compare_main([str(baseline), str(current), "--output", str(report), "--quiet"]) == 0
    assert json.loads(report.read_text())["status"] == "pass"


def test_a_metadata_only_edit_is_the_same_task(tmp_path):
    before, after = tmp_path / "before.yaml", tmp_path / "after.yaml"
    before.write_text("trigger: icu_admission\nmetadata:\n  supported_datasets: [a, b]\n")
    after.write_text("# b unlisted\ntrigger: icu_admission\nmetadata:\n  supported_datasets: [a]\n")
    baseline, current = extract(tmp_path / "a", before), extract(tmp_path / "b", after)
    assert baseline["task"]["config_sha256"] != current["task"]["config_sha256"]
    assert baseline["task"]["definition_sha256"] == current["task"]["definition_sha256"]
    assert not compare_cohort_stats(baseline, current).failed
