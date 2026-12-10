"""Command-line entry points.

Three commands, registered as console scripts in ``pyproject.toml``:

* ``extract_MEDS_summary_stats`` / ``python -m meds_summary_stats extract``
* ``compare_MEDS_summary_stats`` / ``python -m meds_summary_stats compare``
* ``baseline_MEDS_summary_stats`` / ``python -m meds_summary_stats baseline``, which lives in
  :mod:`meds_summary_stats.baseline`

All ``main`` functions take an explicit argument list and return an exit code rather than calling
``sys.exit``, which is what lets the whole CLI surface be exercised from doctests.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

from .compare import ComparisonReport, compare_summary_stats
from .config import ExtractConfig
from .extract import (
    DEFAULT_MAX_ROWS_PER_CHUNK,
    NotAMEDSDatasetError,
    extract_summary_stats,
    read_summary_stats,
    write_summary_stats,
)
from .policy import PRESETS, ComparePolicy, Severity  # noqa: F401  (Severity used in doctests)
from .report import render_markdown, render_text

#: Exit code for a comparison that failed its policy. Distinct from ``2``, which argparse uses for
#: a malformed command line, and from ``3``, which signals the inputs could not be read.
EXIT_REGRESSION = 1
EXIT_INPUT_ERROR = 3

#: Defaults shown in ``--help``. A ``slots=True`` dataclass replaces its class attributes with slot
#: descriptors, so the defaults have to be read off an instance rather than off the class.
_EXTRACT_DEFAULTS = ExtractConfig()


def _extract_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the extract command.

    Examples:
        >>> args = _extract_parser().parse_args(["/data/mimic", "-o", "stats.json"])
        >>> args.meds_dir, args.output, args.min_cell_size
        (PosixPath('/data/mimic'), PosixPath('stats.json'), 20)

        >>> _extract_parser().parse_args(["/data/mimic"]).output is None
        True
    """
    parser = argparse.ArgumentParser(
        prog="extract_MEDS_summary_stats",
        description="Extract privacy-safe summary statistics from a MEDS dataset.",
    )
    parser.add_argument("meds_dir", type=Path, help="Root of the MEDS dataset.")
    parser.add_argument(
        "-o", "--output", type=Path, default=None, help="Where to write the stats JSON. Default: stdout."
    )
    parser.add_argument("-c", "--config", type=Path, default=None, help="YAML extraction config.")
    parser.add_argument(
        "--min-cell-size",
        type=int,
        default=_EXTRACT_DEFAULTS.min_cell_size,
        help="Minimum distinct subjects for a keyed cell to be reported (default: %(default)s).",
    )
    parser.add_argument(
        "--numeric-detail",
        choices=("moments", "quantiles"),
        default=_EXTRACT_DEFAULTS.numeric_detail,
        help=(
            "'moments' reports counts/mean/std only; 'quantiles' adds full-column quantiles over "
            "numeric_value and time, at meaningfully higher cost (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--dataset-digest",
        choices=("none", "files"),
        default=_EXTRACT_DEFAULTS.dataset_digest,
        help=(
            "'files' (default) checksums the bytes of every file the MEDS schema defines, so two "
            "extractions can assert the dataset is byte-identical; 'none' skips it."
        ),
    )
    parser.add_argument(
        "--emit-ontology-keys",
        action="store_true",
        help="List every key observed in each external vocabulary referenced by parent_codes.",
    )
    parser.add_argument(
        "--max-rows-per-chunk",
        type=int,
        default=DEFAULT_MAX_ROWS_PER_CHUNK,
        help=(
            "Aggregate at most about this many rows at a time, which bounds peak memory. Changes only "
            "how the work is scheduled, never the output (default: %(default)s)."
        ),
    )
    return parser


def _resolve_extract_config(args: argparse.Namespace) -> ExtractConfig:
    """Merge the YAML config, if any, with command-line overrides.

    Flags win over the file, but only when the user actually passed them: an unspecified flag sitting
    at its default must not silently override a value the config file set on purpose.

    Examples:
        >>> parser = _extract_parser()
        >>> _resolve_extract_config(parser.parse_args(["/d", "--min-cell-size", "50"])).min_cell_size
        50

        With a config file and no conflicting flag, the file wins:

        >>> with yaml_disk({"c.yaml": {"min_cell_size": 77}}) as root:
        ...     args = parser.parse_args(["/d", "-c", str(root / "c.yaml")])
        ...     _resolve_extract_config(args).min_cell_size
        77

        With both, the explicit flag wins:

        >>> with yaml_disk({"c.yaml": {"min_cell_size": 77}}) as root:
        ...     args = parser.parse_args(["/d", "-c", str(root / "c.yaml"), "--min-cell-size", "5"])
        ...     _resolve_extract_config(args).min_cell_size
        5

        Every flag overrides independently:

        >>> cfg = _resolve_extract_config(parser.parse_args(
        ...     ["/d", "--numeric-detail", "quantiles", "--dataset-digest", "none",
        ...      "--emit-ontology-keys"]))
        >>> cfg.numeric_detail, cfg.dataset_digest, cfg.emit_ontology_keys
        ('quantiles', 'none', True)
    """
    base = ExtractConfig.from_yaml(args.config) if args.config else ExtractConfig()
    overrides = {}
    if args.min_cell_size != _EXTRACT_DEFAULTS.min_cell_size:
        overrides["min_cell_size"] = args.min_cell_size
    if args.numeric_detail != _EXTRACT_DEFAULTS.numeric_detail:
        overrides["numeric_detail"] = args.numeric_detail
    if args.dataset_digest != _EXTRACT_DEFAULTS.dataset_digest:
        overrides["dataset_digest"] = args.dataset_digest
    if args.emit_ontology_keys:
        overrides["emit_ontology_keys"] = True
    return ExtractConfig.from_dict({**base.to_dict(), **overrides})


def extract_main(argv: list[str] | None = None) -> int:
    """Run the extract command.

    Args:
        argv: Command-line arguments, excluding the program name. Defaults to ``sys.argv[1:]``.

    Returns:
        A process exit code.

    Examples:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = Path(tmp) / "stats.json"
        ...     extract_main([str(simple_static_MEDS), "-o", str(out)])
        ...     stats = json.loads(out.read_text())
        0
        >>> stats["counts"]["n_subjects"]
        6

        A directory that is not a MEDS dataset exits with the input-error code and a message on
        stderr, rather than a traceback:

        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     extract_main([tmp, "-o", str(Path(tmp) / "s.json")])
        3

        Configuration flows through to the output, and is recorded in it:

        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = Path(tmp) / "stats.json"
        ...     extract_main([str(simple_static_MEDS), "-o", str(out), "--min-cell-size", "1"])
        ...     stats = json.loads(out.read_text())
        0
        >>> stats["config"]["min_cell_size"]
        1
        >>> sorted(stats["splits"]["by_split"])
        ['held_out', 'train', 'tuning']

        The chunk budget schedules the work without being recorded, and a nonsensical one is an
        input error:

        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = Path(tmp) / "stats.json"
        ...     extract_main([str(simple_static_MEDS), "-o", str(out), "--max-rows-per-chunk", "10"])
        ...     "max_rows_per_chunk" in json.dumps(json.loads(out.read_text()))
        0
        False
        >>> extract_main([str(simple_static_MEDS), "--max-rows-per-chunk", "0"])
        3
    """
    args = _extract_parser().parse_args(argv)
    try:
        cfg = _resolve_extract_config(args)
        stats = extract_summary_stats(args.meds_dir, cfg, max_rows_per_chunk=args.max_rows_per_chunk)
    except (NotAMEDSDatasetError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    if args.output is None:
        json.dump(stats, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    else:
        write_summary_stats(stats, args.output)
        print(f"Wrote summary stats to {args.output}", file=sys.stderr)
    return 0


def add_report_arguments(parser: argparse.ArgumentParser) -> None:
    """Adds the report options every command that writes a ``ComparisonReport`` shares.

    Examples:
        >>> parser = argparse.ArgumentParser()
        >>> add_report_arguments(parser)
        >>> args = parser.parse_args(["-o", "r.json", "--markdown", "r.md", "--quiet"])
        >>> args.output, args.markdown, args.quiet
        (PosixPath('r.json'), PosixPath('r.md'), True)
        >>> args = parser.parse_args([])
        >>> args.output, args.markdown, args.quiet
        (None, None, False)
    """
    parser.add_argument("-o", "--output", type=Path, default=None, help="Where to write the JSON report.")
    parser.add_argument(
        "--markdown", type=Path, default=None, help="Where to write a markdown report for a CI summary."
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress the text report on stdout.")


def emit_report(report: ComparisonReport, args: argparse.Namespace) -> str:
    """Prints a report and writes the files ``add_report_arguments`` asked for.

    Args:
        report: The report.
        args: Parsed arguments carrying ``output``, ``markdown`` and ``quiet``.

    Returns:
        The markdown rendering, for a caller that also publishes it elsewhere.

    Examples:
        >>> report = ComparisonReport.from_findings([], fail_on=Severity.ERROR, n_paths_checked=3)
        >>> parser = argparse.ArgumentParser()
        >>> add_report_arguments(parser)
        >>> _ = emit_report(report, parser.parse_args([]))
        PASS - 3 paths checked, 0 ignored, no findings.
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out, md = Path(tmp) / "a" / "r.json", Path(tmp) / "b" / "r.md"
        ...     args = parser.parse_args(["-o", str(out), "--markdown", str(md), "--quiet"])
        ...     markdown = emit_report(report, args)
        ...     print(json.loads(out.read_text())["status"], md.read_text() == markdown)
        pass True
    """
    markdown = render_markdown(report)
    write_outputs(args, report.to_dict(), render_text(report), markdown)
    return markdown


def write_outputs(args: argparse.Namespace, payload: dict, text: str, markdown: str) -> None:
    """Prints ``text`` unless ``--quiet``, and writes the JSON ``payload`` and ``markdown`` where asked.

    The part of :func:`emit_report` that does not depend on what kind of report it is.
    """
    if not args.quiet:
        print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown)


def _compare_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the compare command.

    Examples:
        >>> args = _compare_parser().parse_args(["old.json", "new.json", "--fail-on", "warning"])
        >>> args.baseline, args.current, args.fail_on
        (PosixPath('old.json'), PosixPath('new.json'), 'warning')
    """
    parser = argparse.ArgumentParser(
        prog="compare_MEDS_summary_stats",
        description="Compare two MEDS summary-stats files and flag regressions.",
    )
    parser.add_argument("baseline", type=Path, help="The reference (known-good) stats file.")
    parser.add_argument("current", type=Path, help="The stats file under test.")
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help=f"YAML comparison policy, or the name of a built-in one ({', '.join(PRESETS)}).",
    )
    parser.add_argument(
        "--fail-on",
        choices=("error", "warning", "never"),
        default=None,
        help="Minimum severity that fails the run. Overrides the policy file.",
    )
    parser.add_argument(
        "--on-dataset-version-change",
        choices=("ignore", "warn", "error", "relax"),
        default=None,
        help=(
            "What to do when the two files describe different dataset versions. 'relax' downgrades "
            "numeric findings to informational while keeping schema and vocabulary checks hard."
        ),
    )
    add_report_arguments(parser)
    return parser


def _resolve_policy(args: argparse.Namespace) -> ComparePolicy:
    """Merge the YAML policy, if any, with command-line overrides.

    Examples:
        >>> parser = _compare_parser()
        >>> _resolve_policy(parser.parse_args(["a", "b"])).fail_on
        <Severity.ERROR: 'error'>
        >>> _resolve_policy(parser.parse_args(["a", "b", "--fail-on", "warning"])).fail_on
        <Severity.WARNING: 'warning'>

        ``never`` clears the threshold entirely, so the run reports findings but always exits
        zero -- useful for a first, advisory rollout of the check:

        >>> _resolve_policy(parser.parse_args(["a", "b", "--fail-on", "never"])).fail_on is None
        True

        >>> args = parser.parse_args(["a", "b", "--on-dataset-version-change", "relax"])
        >>> _resolve_policy(args).on_dataset_version_change
        <DatasetVersionChangeAction.RELAX: 'relax'>

        A policy file is loaded and then overridden by any flag the caller actually passed:

        >>> spec = {"p.yaml": {"fail_on": "warning",
        ...                    "rules": [{"path": "counts.n_subjects", "kind": "relative",
        ...                               "error": 0.3}]}}
        >>> with yaml_disk(spec) as root:
        ...     from_file = _resolve_policy(parser.parse_args(["a", "b", "-c", str(root / "p.yaml")]))
        ...     overridden = _resolve_policy(
        ...         parser.parse_args(["a", "b", "-c", str(root / "p.yaml"), "--fail-on", "error"]))
        >>> from_file.fail_on, from_file.rule_for("counts.n_subjects").error
        (<Severity.WARNING: 'warning'>, 0.3)
        >>> overridden.fail_on
        <Severity.ERROR: 'error'>

        ``--config`` also takes the name of a built-in policy, and flags override it too:

        >>> etl = _resolve_policy(parser.parse_args(["a", "b", "-c", "etl-regression", "--fail-on", "never"]))
        >>> etl.on_dataset_version_change, etl.fail_on
        (<DatasetVersionChangeAction.IGNORE: 'ignore'>, None)
    """
    raw: dict[str, object] = {}
    if args.config and str(args.config) in PRESETS and not Path(args.config).exists():
        raw = {"extends": str(args.config)}
    elif args.config:
        raw = yaml.safe_load(Path(args.config).read_text()) or {}
    if args.fail_on is not None:
        raw["fail_on"] = args.fail_on
    if args.on_dataset_version_change is not None:
        raw["on_dataset_version_change"] = args.on_dataset_version_change
    return ComparePolicy.from_dict(raw)


def compare_main(argv: list[str] | None = None) -> int:
    """Run the compare command.

    Args:
        argv: Command-line arguments, excluding the program name. Defaults to ``sys.argv[1:]``.

    Returns:
        ``0`` if the comparison passed, ``1`` if it failed its policy, ``3`` if an input could not
        be read.

    Examples:
        >>> import io, contextlib
        >>> def run(*args):
        ...     buf = io.StringIO()
        ...     with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        ...         code = compare_main(list(args))
        ...     return code, buf.getvalue()

        Extract the same dataset twice and the comparison passes:

        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     tmp = Path(tmp)
        ...     _ = extract_main([str(simple_static_MEDS), "-o", str(tmp / "a.json")])
        ...     _ = extract_main([str(simple_static_MEDS), "-o", str(tmp / "b.json")])
        ...     code, out = run(str(tmp / "a.json"), str(tmp / "b.json"))
        >>> code
        0
        >>> print(out, end="")
        PASS - ... paths checked, ... ignored, no findings.

        Perturb the baseline and the run fails, naming the offending path and writing a machine-
        readable report:

        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     tmp = Path(tmp)
        ...     _ = extract_main([str(simple_static_MEDS), "-o", str(tmp / "a.json")])
        ...     stats = json.loads((tmp / "a.json").read_text())
        ...     stats["counts"]["n_subjects"] = 5
        ...     _ = (tmp / "b.json").write_text(json.dumps(stats))
        ...     code, out = run(str(tmp / "a.json"), str(tmp / "b.json"),
        ...                     "-o", str(tmp / "report.json"))
        ...     report = json.loads((tmp / "report.json").read_text())
        >>> code
        1
        >>> report["status"], report["findings"][0]["path"]
        ('fail', 'counts.n_subjects')

        ``--fail-on never`` reports the same findings but exits zero:

        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     tmp = Path(tmp)
        ...     _ = extract_main([str(simple_static_MEDS), "-o", str(tmp / "a.json")])
        ...     stats = json.loads((tmp / "a.json").read_text())
        ...     stats["counts"]["n_subjects"] = 5
        ...     _ = (tmp / "b.json").write_text(json.dumps(stats))
        ...     code, out = run(str(tmp / "a.json"), str(tmp / "b.json"), "--fail-on", "never")
        >>> code
        0
        >>> out.splitlines()[0].startswith("FAIL")
        True
        >>> out.splitlines()[-1]
        'Errors were found, but fail_on=never, so the run is not failed.'

        A missing input file is an input error, not a regression:

        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     run(str(Path(tmp) / "nope.json"), str(Path(tmp) / "also-nope.json"))[0]
        3
    """
    args = _compare_parser().parse_args(argv)
    try:
        policy = _resolve_policy(args)
        baseline = read_summary_stats(args.baseline)
        current = read_summary_stats(args.current)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    report = compare_summary_stats(baseline, current, policy)

    markdown = emit_report(report, args)
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary_path).open("a") as f:
            f.write(markdown)
    _write_github_outputs(report)

    return EXIT_REGRESSION if report.failed else 0


def contrast_main(argv: list[str] | None = None) -> int:
    """Sets dataset and cohort documents side by side, with SMDs against a reference.

    Exits 0 whatever the differences, since a contrast describes and never judges, and 3 on input
    errors.

    Examples:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     tmp = Path(tmp)
        ...     _ = extract_main([str(simple_static_MEDS), "-o", str(tmp / "a.json")])
        ...     a = str(tmp / "a.json")
        ...     out = str(tmp / "c.json")
        ...     code = contrast_main([a, a, "--label", "a", "--label", "b", "--quiet", "-o", out])
        ...     contrast = json.loads((tmp / "c.json").read_text())
        >>> code, [p["label"] for p in contrast["populations"]]
        (0, ['a', 'b'])

        A file that cannot be read is an input error:

        >>> contrast_main(["nope.json"])
        3
    """
    from .contrast import DEFAULT_SMD_THRESHOLD, contrast_populations
    from .contrast import render_markdown as contrast_markdown
    from .contrast import render_text as contrast_text

    parser = argparse.ArgumentParser(
        prog="contrast_MEDS_populations",
        description=(
            "Set dataset and cohort stats files side by side as a Table 1, with standardized mean "
            "differences (SMD) against a reference. Reads no data."
        ),
    )
    parser.add_argument("documents", type=Path, nargs="+", help="Dataset and cohort stats JSON files.")
    parser.add_argument(
        "--label", action="append", default=None, help="A column label; give one per document, in order."
    )
    parser.add_argument(
        "--reference", type=int, default=0, help="Index of the document the others are contrasted with."
    )
    parser.add_argument(
        "--smd-threshold",
        type=float,
        default=DEFAULT_SMD_THRESHOLD,
        help=f"Flag an SMD at least this large (default {DEFAULT_SMD_THRESHOLD}).",
    )
    add_report_arguments(parser)
    args = parser.parse_args(argv)
    try:
        documents = [json.loads(path.read_text()) for path in args.documents]
        contrast = contrast_populations(documents, args.label, args.reference, args.smd_threshold)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    write_outputs(args, contrast.to_dict(), contrast_text(contrast), contrast_markdown(contrast))
    return 0


def _write_github_outputs(report: ComparisonReport) -> None:
    """Publish the verdict as GitHub Actions step outputs, when running inside one.

    Doing this here rather than in the composite action keeps the action's shell free of JSON
    parsing -- no ``jq`` dependency, no inline Python indented into a YAML block scalar, and no
    second place that has to know the report's field names.

    Args:
        report: The report to publish.

    Examples:
        Outside Actions, ``GITHUB_OUTPUT`` is unset and this does nothing:

        >>> import os
        >>> report = ComparisonReport(status="warn", failed=False, fail_on="error", findings=(),
        ...                           n_paths_checked=9, n_paths_ignored=1,
        ...                           dataset_version_changed=True, relaxed=False)
        >>> _write_github_outputs(report) is None
        True

        Inside one, it appends the fields the action keys on:

        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = Path(tmp) / "out.txt"
        ...     os.environ["GITHUB_OUTPUT"] = str(out)
        ...     _write_github_outputs(report)
        ...     del os.environ["GITHUB_OUTPUT"]
        ...     print(out.read_text(), end="")
        status=warn
        failed=false
        n_errors=0
        n_warnings=0
        dataset_version_changed=true
        relaxed=false
    """
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    counts = report.counts
    fields = {
        "status": report.status,
        "failed": str(report.failed).lower(),
        "n_errors": counts["error"],
        "n_warnings": counts["warning"],
        "dataset_version_changed": str(report.dataset_version_changed).lower(),
        "relaxed": str(report.relaxed).lower(),
    }
    with Path(output_path).open("a") as f:
        for key, value in fields.items():
            f.write(f"{key}={value}\n")


def main(argv: list[str] | None = None) -> int:
    """Dispatch ``python -m meds_summary_stats <extract|compare|baseline> ...``.

    Args:
        argv: Arguments excluding the program name.

    Returns:
        A process exit code.

    Examples:
        >>> main([])
        usage: python -m meds_summary_stats {extract,compare,baseline} ...
        2
        >>> main(["frobnicate"])
        usage: python -m meds_summary_stats {extract,compare,baseline} ...
        2
        >>> import contextlib, io
        >>> with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
        ...     main(["baseline", "full", "--project", tmp])
        3
    """
    from .baseline import baseline_main

    commands = {"extract": extract_main, "compare": compare_main, "baseline": baseline_main}
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in commands:
        print("usage: python -m meds_summary_stats {extract,compare,baseline} ...")
        return 2
    command, *rest = argv
    return commands[command](rest)
