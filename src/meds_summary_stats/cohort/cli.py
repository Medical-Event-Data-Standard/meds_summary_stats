"""Command-line entry points: extract, compare, and check freshness."""

from __future__ import annotations

import argparse
import sys

from ..cli import add_report_arguments, emit_report
from ..config import CohortConfig
from .compare import compare_cohort_stats, load_cohort_policy
from .demographics import load_demographics
from .extract import (
    CohortTooSmallError,
    MissingDatasetVersionError,
    extract_cohort_stats,
    read_cohort_stats,
    write_cohort_stats,
)
from .label_timing import LabelTimingUnavailableError
from .store import check_freshness, stats_path


def _parser() -> argparse.ArgumentParser:
    defaults = CohortConfig()
    parser = argparse.ArgumentParser(
        prog="extract_MEDS_cohort_stats",
        description="Extract privacy-safe summary statistics from a MEDS task cohort.",
    )
    parser.add_argument("labels", help="Directory of MEDS label parquet files, or one such file.")
    parser.add_argument("meds_dir", help="The MEDS dataset root the labels were extracted from.")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("-o", "--output", help="Where to write the stats JSON.")
    output.add_argument(
        "--output-root",
        help="Write to <root>/<dataset_name>/<dataset_version>/<task name>.json instead.",
    )
    parser.add_argument(
        "--task-config",
        help="The task definition file (e.g. an ACES task YAML). Its sha256 is recorded; with "
        "--time-to-label-event it is also run with ACES.",
    )
    parser.add_argument(
        "--time-to-label-event",
        action="store_true",
        help="Also measure the days from each prediction to its label-defining event (the outcome for a "
        "positive, the end of its label window for a negative), by running ACES with --task-config. Needs "
        'the "aces" extra.',
    )
    parser.add_argument(
        "--predicates",
        help="The dataset's ACES predicates file, filling the task's ??? predicates (as in MEDS-DEV).",
    )
    parser.add_argument("--task-name", help="Task name; defaults to the task config's file stem.")
    demographics = parser.add_mutually_exclusive_group()
    demographics.add_argument(
        "--demographics",
        help="YAML mapping {attribute: {category: codes}}, e.g. sex: {F: [GENDER//F], M: [GENDER//M]}. "
        "Defaults to sex as MEDS-DEV tasks define it.",
    )
    demographics.add_argument("--no-demographics", action="store_true", help="Report no demographics.")
    parser.add_argument("--dataset-version", help="Overrides the version in metadata/dataset.json.")
    parser.add_argument("--min-cell-size", type=int, default=defaults.min_cell_size)
    parser.add_argument(
        "--min-outcome-cell-size",
        type=int,
        default=defaults.min_outcome_cell_size,
        help="0 turns the outcome floor off, so 0%% and 100%% prevalence are reported too (open data only).",
    )
    parser.add_argument("--min-numeric-cell-size", type=int, default=defaults.min_numeric_cell_size)
    parser.add_argument("--min-cohort-size", type=int, default=defaults.min_cohort_size)
    parser.add_argument(
        "--round-counts",
        type=int,
        default=defaults.round_counts,
        help="Round every count to a multiple of this; 1 turns rounding off.",
    )
    return parser


def extract_main(argv: list[str] | None = None) -> int:
    """Runs extraction and writes the document.

    Prints only the output path, never data.
    """
    args = _parser().parse_args(argv)
    cfg = CohortConfig(
        min_cell_size=args.min_cell_size,
        min_outcome_cell_size=args.min_outcome_cell_size,
        min_numeric_cell_size=args.min_numeric_cell_size,
        min_cohort_size=args.min_cohort_size,
        round_counts=args.round_counts,
    )
    demographics = {} if args.no_demographics else None
    if args.demographics:
        demographics = load_demographics(args.demographics)
    try:
        stats = extract_cohort_stats(
            args.labels,
            args.meds_dir,
            cfg,
            dataset_version=args.dataset_version,
            task_config=args.task_config,
            task_name=args.task_name,
            demographics=demographics,
            label_timing=args.time_to_label_event,
            predicates=args.predicates,
        )
    except (CohortTooSmallError, MissingDatasetVersionError, LabelTimingUnavailableError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        out_path = args.output or stats_path(args.output_root, stats)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(write_cohort_stats(stats, out_path))
    return 0


def compare_main(argv: list[str] | None = None) -> int:
    """Compares two stats files; exits 1 when the policy says the comparison failed."""
    parser = argparse.ArgumentParser(
        prog="compare_MEDS_cohort_stats",
        description="Compare a cohort stats file against a baseline under a tolerance policy.",
    )
    parser.add_argument("baseline", help="The reference stats JSON.")
    parser.add_argument("current", help="The stats JSON under test.")
    parser.add_argument(
        "--policy", help="A policy file; without `extends` it is layered on the built-in cohort policy."
    )
    add_report_arguments(parser)
    args = parser.parse_args(argv)

    policy = load_cohort_policy(args.policy)
    report = compare_cohort_stats(read_cohort_stats(args.baseline), read_cohort_stats(args.current), policy)
    emit_report(report, args)
    return 1 if report.failed else 0


def check_main(argv: list[str] | None = None) -> int:
    """Lists stats files whose task definition has changed since extraction; exits 1 if any has."""
    parser = argparse.ArgumentParser(
        prog="check_MEDS_cohort_stats",
        description="Check stats files against the current task definitions. Needs no data access.",
    )
    parser.add_argument("stats_root", help="Directory of stats files.")
    parser.add_argument("--tasks-dir", required=True, help="Directory of task YAMLs, by task name.")
    args = parser.parse_args(argv)

    results = check_freshness(args.stats_root, args.tasks_dir)
    for result in results:
        print(f"{result.status:13s}{result.task}")
    n_bad = sum(not result.ok for result in results)
    print(f"{len(results) - n_bad} of {len(results)} stats files are fresh.")
    return 1 if n_bad else 0


def against_dataset_main(argv: list[str] | None = None) -> int:
    """Checks a cohort file against its dataset's file; exits 1 when they are inconsistent."""
    from ..extract import read_summary_stats
    from .consistency import DEFAULT_SHARE_TOLERANCE, check_cohort_against_dataset

    parser = argparse.ArgumentParser(
        prog="check_MEDS_cohort_against_dataset",
        description="Check a cohort stats file against the dataset stats file of its dataset. Reads no data.",
    )
    parser.add_argument("cohort", help="The cohort stats JSON (extract_MEDS_cohort_stats).")
    parser.add_argument("dataset", help="The dataset stats JSON (extract_MEDS_summary_stats).")
    parser.add_argument(
        "--share-tolerance",
        type=float,
        default=DEFAULT_SHARE_TOLERANCE,
        help="How far a split's share of the cohort may be from its share of the dataset (default 0.05).",
    )
    add_report_arguments(parser)
    args = parser.parse_args(argv)

    report = check_cohort_against_dataset(
        read_cohort_stats(args.cohort), read_summary_stats(args.dataset), args.share_tolerance
    )
    emit_report(report, args)
    return 1 if report.failed else 0


def release_main(argv: list[str] | None = None) -> int:
    """Checks cohorts for overlaps before release; exits 1 on a conflict.

    Prints the names of conflicting cohorts only, never a subject ID or the size of a small difference.
    With ``--record``, a clean set is added to the ledger.
    """
    from ..config import CohortConfig
    from .release import check_release, record_release

    parser = argparse.ArgumentParser(
        prog="check_MEDS_cohort_release",
        description=(
            "Before publishing cohort stats files, check that no two of the cohorts, no cohort and its "
            "dataset, and no cohort and one released before differ by 1 to min_cell_size - 1 subjects. "
            "Runs where the data is: it reads the labels and the dataset's subject IDs."
        ),
    )
    parser.add_argument(
        "cohorts", nargs="+", help="NAME=LABELS: a cohort's name and its labels directory or file."
    )
    parser.add_argument("--meds-dir", required=True, help="The MEDS dataset the labels were extracted from.")
    parser.add_argument(
        "--ledger",
        help="Directory of earlier releases. It holds subject IDs: keep it with the data, never publish it.",
    )
    parser.add_argument("--record", action="store_true", help="Record a clean release in the ledger.")
    parser.add_argument("--min-cell-size", type=int, default=CohortConfig().min_cell_size)
    args = parser.parse_args(argv)

    cohorts = {}
    for item in args.cohorts:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            parser.error(f"expected NAME=LABELS, got {item!r}")
        if name in cohorts:
            parser.error(f"cohort {name!r} given twice")
        cohorts[name] = path
    if args.record and not args.ledger:
        parser.error("--record needs --ledger")

    check = check_release(cohorts, args.meds_dir, args.ledger, CohortConfig(min_cell_size=args.min_cell_size))
    print(check.render())
    if args.record and check.ok:
        record_release(check, args.ledger)
        print(f"recorded {len(cohorts)} cohort{'s' if len(cohorts) != 1 else ''} in the ledger.")
    return 0 if check.ok else 1
