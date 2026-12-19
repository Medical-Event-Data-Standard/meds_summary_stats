"""Compare two cohort documents.

The engine, policy format and reports are the ones dataset documents use; the cohort rules are the
built-in ``cohort`` policy (``meds_summary_stats/policies/cohort.yaml``).
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from ..compare import compare_summary_stats
from ..policy import ComparePolicy

if TYPE_CHECKING:
    from ..compare import ComparisonReport


def load_cohort_policy(path: str | Path | None = None) -> ComparePolicy:
    r"""The built-in ``cohort`` policy, or a policy file layered on it.

    A file that names no ``extends`` extends ``cohort``, not the dataset default, so its rules are
    added after the cohort ones and a rule for the same path replaces the built-in one.

    Examples:
        >>> str(load_cohort_policy().rule_for("counts.n_subjects").error)
        '0.01'
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     fp = Path(d) / "policy.yaml"
        ...     _ = fp.write_text("fail_on: warning\nrules:\n  - {path: counts.n_subjects, kind: exact}\n")
        ...     policy = load_cohort_policy(fp)
        >>> str(policy.fail_on), str(policy.rule_for("counts.n_subjects").kind)
        ('warning', 'exact')
    """
    if path is None:
        return ComparePolicy.load("cohort")
    raw = yaml.safe_load(Path(path).read_text()) or {}
    raw.setdefault("extends", "cohort")
    return ComparePolicy.from_dict(raw)


def compare_cohort_stats(
    baseline: dict[str, Any], current: dict[str, Any], policy: ComparePolicy | None = None
) -> ComparisonReport:
    """Compares two cohort stats documents.

    Examples:
        >>> from copy import deepcopy
        >>> base = {
        ...     "stats_schema_version": 1, "config": {"round_counts": 5},
        ...     "dataset": {"dataset_name": "demo", "dataset_version": "1.0"},
        ...     "task": {"name": "mortality", "config_sha256": "aa"},
        ...     "counts": {"n_samples": 1280, "n_subjects": 600, "n_positive": 130, "prevalence": 0.1016},
        ...     "splits": {"by_split": {"held_out": {"n_subjects": 90, "n_positive": 20, "prevalence": 0.1}}},
        ... }
        >>> compare_cohort_stats(base, deepcopy(base)).status
        'pass'

        Losing 5% of the subjects is a failure:

        >>> shrunk = deepcopy(base); shrunk["counts"]["n_subjects"] = 570
        >>> report = compare_cohort_stats(base, shrunk)
        >>> report.status, report.findings[0].path
        ('fail', 'counts.n_subjects')

        A split whose outcome drops under the floor is flagged, but as a warning:

        >>> hidden = deepcopy(base)
        >>> hidden["splits"]["by_split"]["held_out"] = {"n_subjects": 90, "outcome_suppressed": True}
        >>> compare_cohort_stats(base, hidden).status
        'warn'

        An edited task definition is a different cohort, whatever the numbers say:

        >>> edited = deepcopy(base); edited["task"]["config_sha256"] = "bb"
        >>> report = compare_cohort_stats(base, edited)
        >>> report.status, report.findings[0].path
        ('fail', 'task.config_sha256')

        When both documents record the definition digest and it is the same, the task file changed only
        in its ``metadata`` (e.g. its list of supported datasets), so the cohort is the same:

        >>> defined = deepcopy(base); defined["task"]["definition_sha256"] = "dd"
        >>> relisted = deepcopy(defined); relisted["task"]["config_sha256"] = "bb"
        >>> compare_cohort_stats(defined, relisted).status
        'pass'
        >>> redefined = deepcopy(relisted); redefined["task"]["definition_sha256"] = "ee"
        >>> [f.path for f in compare_cohort_stats(defined, redefined).findings if f.severity == "error"]
        ['task.config_sha256', 'task.definition_sha256']

        A new dataset release is expected to move the cohort, so its numbers only inform:

        >>> released = deepcopy(shrunk); released["dataset"]["dataset_version"] = "2.0"
        >>> report = compare_cohort_stats(base, released)
        >>> report.failed, report.relaxed
        (False, True)
    """
    current = _same_definition(baseline, current)
    return compare_summary_stats(baseline, current, policy or load_cohort_policy())


def _same_definition(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """``current``, with the baseline's ``config_sha256`` if both record the same ``definition_sha256``.

    The file digest then differs only because of the task's ``metadata``, which defines no cohort.
    """
    base_task, task = baseline.get("task") or {}, current.get("task") or {}
    definition = task.get("definition_sha256")
    if not definition or definition != base_task.get("definition_sha256"):
        return current
    if task.get("config_sha256") == base_task.get("config_sha256"):
        return current
    current = deepcopy(current)
    current["task"]["config_sha256"] = base_task.get("config_sha256")
    return current
