"""Check a cohort document against the dataset document of the dataset it was extracted from.

A cohort is a subset of a dataset, so the two documents must agree on a few things whatever the task: they
describe the same build of the dataset, the cohort has no more subjects than the dataset (overall or in any
split), every cohort subject has a split in the dataset's split file, and each split holds roughly the same
share of the cohort as of the dataset. A mismatch usually means the labels were extracted from another build
of the dataset or with another split file, or the cohort was filtered.

Only the two documents are read, never the data, so the check publishes nothing that is not already in them.
Age, history and sex are not compared: the dataset document measures age at the middle of each subject's
record rather than at prediction time, and it has no sex at all, so the numbers are not comparable.

Expectations that depend on the task, such as how large a share of the dataset a cohort should be, are left to
the caller.
"""

from __future__ import annotations

from typing import Any

from ..compare import ComparisonReport, Finding
from ..config import SUPPRESSED, UNASSIGNED
from ..policy import Severity

#: The ``dataset`` fields both documents record, and how seriously a difference is taken. The dataset name
#: and version say which data the cohort came from; the ETL fields only say how it was built.
IDENTITY_FIELDS: tuple[tuple[str, Severity], ...] = (
    ("dataset_name", Severity.ERROR),
    ("dataset_version", Severity.ERROR),
    ("etl_name", Severity.WARNING),
    ("etl_version", Severity.WARNING),
    ("meds_version", Severity.WARNING),
)

#: Default for ``share_tolerance``: how far, in absolute terms, a split's share of the cohort may be from
#: its share of the dataset before it is reported.
DEFAULT_SHARE_TOLERANCE = 0.05


def _finding(path: str, severity: Severity, dataset: Any, cohort: Any, message: str, **kw: Any) -> Finding:
    # In the report, "baseline" is the dataset document and "current" the cohort document.
    return Finding(
        path=path,
        severity=severity,
        kind="cohort-vs-dataset",
        baseline=dataset,
        current=cohort,
        message=message,
        **kw,
    )


def check_cohort_against_dataset(
    cohort: dict[str, Any],
    dataset: dict[str, Any],
    share_tolerance: float = DEFAULT_SHARE_TOLERANCE,
) -> ComparisonReport:
    """Checks that a cohort document is consistent with the dataset document it should come from.

    Args:
        cohort: A cohort document (``extract_cohort_stats``).
        dataset: A dataset document (``extract_summary_stats``) of the dataset the cohort was extracted
            from.
        share_tolerance: How far a split's share of the cohort may be from its share of the dataset,
            in absolute terms, before a warning is raised.

    Returns:
        A report in the format of :func:`~meds_summary_stats.compare.compare_summary_stats`, with the
        dataset document as the baseline and the cohort document as the current one. It fails on an
        error: another dataset name or version, more cohort subjects than dataset subjects overall or in
        a split, a cohort split the dataset does not have, or cohort subjects without a split. A
        different ETL, or a split share off by more than ``share_tolerance``, is a warning.

    Raises:
        ValueError: The documents are not a cohort document and a dataset document.

    Examples:
        >>> dataset = {
        ...     "dataset": {"present": True, "dataset_name": "demo", "dataset_version": "1.0"},
        ...     "counts": {"n_subjects": 600},
        ...     "splits": {"present": True, "by_split": {"held_out": {"n_subjects": 90},
        ...                "train": {"n_subjects": 420}, "tuning": {"n_subjects": 90}}},
        ... }
        >>> cohort = {
        ...     "kind": "cohort", "config": {"round_counts": 5},
        ...     "dataset": {"dataset_name": "demo", "dataset_version": "1.0"},
        ...     "counts": {"n_subjects": 300},
        ...     "splits": {"present": True, "by_split": {"held_out": {"n_subjects": 45},
        ...                "train": {"n_subjects": 210}, "tuning": {"n_subjects": 45}}},
        ... }
        >>> check_cohort_against_dataset(cohort, dataset).status
        'pass'

        Labels extracted from another release of the dataset:

        >>> other = {**cohort, "dataset": {"dataset_name": "demo", "dataset_version": "2.0"}}
        >>> report = check_cohort_against_dataset(other, dataset)
        >>> report.failed, [f.path for f in report.findings]
        (True, ['dataset.dataset_version'])

        Labels extracted with another split file: the held-out split of the cohort is larger than the
        dataset's, and the split shares are off.

        >>> resplit = {**cohort, "splits": {"present": True, "by_split": {
        ...     "held_out": {"n_subjects": 100}, "train": {"n_subjects": 150}, "tuning": {"n_subjects": 50}}}}
        >>> for f in check_cohort_against_dataset(resplit, dataset).findings:
        ...     print(f.severity, f.path)
        error splits.by_split.held_out.n_subjects
        warning splits.by_split.held_out.share
        warning splits.by_split.train.share

        A count can sit up to half the rounding step above the exact count it was rounded from, so 95
        cohort subjects in a split of 93 is not a violation:

        >>> rounded = {**cohort, "splits": {"present": True, "by_split": {"held_out": {"n_subjects": 95}}}}
        >>> exact = {**dataset, "splits": {"present": True, "by_split": {"held_out": {"n_subjects": 93}}}}
        >>> [f.path for f in check_cohort_against_dataset(rounded, exact).findings]
        ['splits.by_split.held_out.share']

        Cohort subjects with no split in the dataset's split file, or a split the dataset does not have:

        >>> orphans = {**cohort, "splits": {"present": True, "by_split": {"<unassigned>": {"n_subjects": 20},
        ...            "train": {"n_subjects": 210}, "extra": {"n_subjects": 70}}}}
        >>> [(str(f.severity), f.path) for f in check_cohort_against_dataset(orphans, dataset).findings
        ...  if f.severity == "error"]
        [('error', 'splits.by_split.<unassigned>'), ('error', 'splits.by_split.extra')]

        A cohort larger than its dataset, or split cohort against a dataset with no split file:

        >>> report = check_cohort_against_dataset(cohort, {**dataset, "counts": {"n_subjects": 200}})
        >>> [str(f.severity) for f in report.findings if f.path == "counts.n_subjects"]
        ['error']
        >>> no_splits = {**dataset, "splits": {"present": False}}
        >>> [f.path for f in check_cohort_against_dataset(cohort, no_splits).findings]
        ['splits.present']

        A split the dataset document rolled up under ``<suppressed>`` may simply be small there, so it is a
        warning:

        >>> rolled_up = {**dataset, "splits": {"present": True, "by_split": {
        ...     "train": {"n_subjects": 420}, "<suppressed>": {"n_splits": 1}}}}
        >>> one = {**cohort, "splits": {"present": True, "by_split": {"held_out": {"n_subjects": 45}}}}
        >>> [(str(f.severity), f.path) for f in check_cohort_against_dataset(one, rolled_up).findings]
        [('warning', 'splits.by_split.held_out')]

        The documents must be what they claim to be:

        >>> check_cohort_against_dataset(dataset, dataset)
        Traceback (most recent call last):
            ...
        ValueError: The first document is not a cohort document (kind None).
        >>> check_cohort_against_dataset(cohort, cohort)
        Traceback (most recent call last):
            ...
        ValueError: The second document is not a dataset document (kind 'cohort').
    """
    if cohort.get("kind") != "cohort":
        raise ValueError(f"The first document is not a cohort document (kind {cohort.get('kind')!r}).")
    if dataset.get("kind", "dataset") != "dataset":
        raise ValueError(f"The second document is not a dataset document (kind {dataset.get('kind')!r}).")

    findings: list[Finding] = []
    n_checked = 0
    # A rounded count is at most half a rounding step above the exact count it came from.
    slack = int((cohort.get("config") or {}).get("round_counts", 1)) // 2

    c_meta, d_meta = cohort.get("dataset") or {}, dataset.get("dataset") or {}
    version_changed = False
    for field, severity in IDENTITY_FIELDS:
        c_value, d_value = c_meta.get(field), d_meta.get(field)
        if c_value is None or d_value is None:
            continue
        n_checked += 1
        if str(c_value) != str(d_value):
            version_changed |= field == "dataset_version"
            findings.append(
                _finding(
                    f"dataset.{field}",
                    severity,
                    d_value,
                    c_value,
                    f"the cohort records {field} {c_value!r}, the dataset document {d_value!r}",
                )
            )

    c_total = (cohort.get("counts") or {}).get("n_subjects")
    d_total = (dataset.get("counts") or {}).get("n_subjects")
    if c_total is not None and d_total is not None:
        n_checked += 1
        if c_total - slack > d_total:
            findings.append(
                _finding(
                    "counts.n_subjects",
                    Severity.ERROR,
                    d_total,
                    c_total,
                    f"the cohort has more subjects ({c_total}) than the dataset ({d_total})",
                )
            )

    c_splits, d_splits = cohort.get("splits") or {}, dataset.get("splits") or {}
    c_cells = c_splits.get("by_split") or {} if c_splits.get("present") else {}
    d_cells = d_splits.get("by_split") or {} if d_splits.get("present") else {}
    if UNASSIGNED in c_cells:
        n = c_cells[UNASSIGNED].get("n_subjects")
        findings.append(
            _finding(
                f"splits.by_split.{UNASSIGNED}",
                Severity.ERROR,
                None,
                n,
                f"{n} cohort subjects have no split in the dataset's split file",
            )
        )
    named = {k: v for k, v in c_cells.items() if k not in (SUPPRESSED, UNASSIGNED)}
    if named and not d_splits.get("present"):
        findings.append(
            _finding(
                "splits.present",
                Severity.WARNING,
                False,
                True,
                "the cohort's splits come from a split file, but the dataset document has none",
            )
        )
        named = {}

    for split, cell in sorted(named.items()):
        c_n = cell.get("n_subjects")
        if split not in d_cells:
            # A dataset split under the floor is rolled up; one the cohort reports cannot be that small
            # unless the two were extracted with different floors, so this is only a warning.
            hidden = SUPPRESSED in d_cells
            findings.append(
                _finding(
                    f"splits.by_split.{split}",
                    Severity.WARNING if hidden else Severity.ERROR,
                    None,
                    c_n,
                    f"the dataset document {'may have suppressed' if hidden else 'has no'} split {split!r}",
                )
            )
            continue
        # Every split cell of either document has a subject count.
        d_n = d_cells[split]["n_subjects"]
        n_checked += 1
        if c_n - slack > d_n:
            findings.append(
                _finding(
                    f"splits.by_split.{split}.n_subjects",
                    Severity.ERROR,
                    d_n,
                    c_n,
                    f"the cohort has more subjects in {split!r} ({c_n}) than the dataset ({d_n})",
                )
            )
        if c_total and d_total:
            n_checked += 1
            c_share, d_share = c_n / c_total, d_n / d_total
            if abs(c_share - d_share) > share_tolerance:
                findings.append(
                    _finding(
                        f"splits.by_split.{split}.share",
                        Severity.WARNING,
                        round(d_share, 4),
                        round(c_share, 4),
                        f"{split!r} holds {c_share:.1%} of the cohort but {d_share:.1%} of the dataset",
                        delta=round(c_share - d_share, 4),
                        threshold=share_tolerance,
                    )
                )

    findings.sort(key=lambda f: (-f.severity._rank, f.path))
    if any(f.severity is Severity.ERROR for f in findings):
        status = "fail"
    elif findings:
        status = "warn"
    else:
        status = "pass"
    return ComparisonReport(
        status=status,
        failed=status == "fail",
        fail_on=str(Severity.ERROR),
        findings=tuple(findings),
        n_paths_checked=n_checked,
        n_paths_ignored=0,
        dataset_version_changed=version_changed,
        relaxed=False,
    )
