"""Command-line entry points: extract, compare, and check freshness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
        help="The task definition file (e.g. an ACES task YAML); only its sha256 is recorded.",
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
        )
    except (CohortTooSmallError, MissingDatasetVersionError) as e:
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
    from ..report import render_markdown, render_text

    parser = argparse.ArgumentParser(
        prog="compare_MEDS_cohort_stats",
        description="Compare a cohort stats file against a baseline under a tolerance policy.",
    )
    parser.add_argument("baseline", help="The reference stats JSON.")
    parser.add_argument("current", help="The stats JSON under test.")
    parser.add_argument(
        "--policy", help="A policy file; without `extends` it is layered on the built-in cohort policy."
    )
    parser.add_argument("--output", help="Write the machine-readable report here.")
    parser.add_argument("--markdown", help="Write a markdown report here.")
    parser.add_argument("--quiet", action="store_true", help="Do not print the text report.")
    args = parser.parse_args(argv)

    policy = load_cohort_policy(args.policy)
    report = compare_cohort_stats(read_cohort_stats(args.baseline), read_cohort_stats(args.current), policy)
    if args.output:
        Path(args.output).write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n")
    if args.markdown:
        Path(args.markdown).write_text(render_markdown(report) + "\n")
    if not args.quiet:
        print(render_text(report))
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
    from ..report import render_markdown, render_text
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
    parser.add_argument("--output", help="Write the machine-readable report here.")
    parser.add_argument("--markdown", help="Write a markdown report here.")
    parser.add_argument("--quiet", action="store_true", help="Do not print the text report.")
    args = parser.parse_args(argv)

    report = check_cohort_against_dataset(
        read_cohort_stats(args.cohort), read_summary_stats(args.dataset), args.share_tolerance
    )
    if args.output:
        Path(args.output).write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n")
    if args.markdown:
        Path(args.markdown).write_text(render_markdown(report) + "\n")
    if not args.quiet:
        print(render_text(report))
    return 1 if report.failed else 0
