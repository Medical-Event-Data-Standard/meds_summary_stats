"""Set any number of populations side by side: datasets, cohorts, or both, as a "Table 1".

Every document this package writes describes a population: a dataset document describes every subject
of a dataset, a cohort document the subjects and samples of a prediction task. :func:`contrast_populations`
lines up the measures they have in common, one column per document, and gives each column's
standardized mean difference (SMD) against a reference column. That covers a cohort against the
dataset it was selected from, cohorts of different tasks or datasets, and datasets against each other.

It describes; it never fails. A cohort is meant to differ from its dataset, so there is no threshold
for an error, only a flag at ``smd_threshold`` (0.1 by convention, the usual mark of a meaningful
imbalance). P-values are deliberately absent: with thousands of subjects every difference is
"significant", while an SMD is comparable across populations of any size.

Only measures with the same definition in every document that has them are lined up. Age, for
example, appears twice: at the middle of each subject's follow-up (``per_subject.age_years``, in
dataset documents and, over the cohort's subjects, in cohort documents), and at prediction time
(``age_at_prediction``, in cohort documents only). The two are never mixed.

The contrast reads only the documents, which are already privacy-safe, so it discloses nothing new.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

from .config import SUPPRESSED, UNASSIGNED

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

#: The conventional threshold for a meaningful imbalance between two populations.
DEFAULT_SMD_THRESHOLD = 0.1


@dataclasses.dataclass(frozen=True)
class Withheld:
    """A value the document withheld under its privacy rules."""


WITHHELD = Withheld()


@dataclasses.dataclass(frozen=True)
class Summary:
    """A distribution as documents report it: ``n``, rounded moments, and the quantiles they release."""

    n: int | None
    mean: float
    std: float
    quantiles: Mapping[str, float]


@dataclasses.dataclass(frozen=True)
class Proportion:
    """A share of a population, e.g. of subjects with a recorded death."""

    p: float


def _get(doc: Mapping[str, Any], path: tuple[str, ...]) -> Any:
    node: Any = doc
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _summary(doc: Mapping[str, Any], path: tuple[str, ...]) -> None | Withheld | Summary:
    """Reads a distribution block.

    Examples:
        >>> _summary({"a": {"n": 40, "mean": 2.0, "std": 1.0, "quantiles": {"p50": 2.0}}}, ("a",))
        Summary(n=40, mean=2.0, std=1.0, quantiles={'p50': 2.0})
        >>> _summary({"a": {"suppressed": True}}, ("a",)), _summary({}, ("a",))
        (Withheld(), None)
    """
    block = _get(doc, path)
    if not isinstance(block, dict):
        return None
    if block.get("suppressed") or "mean" not in block:
        return WITHHELD
    return Summary(block.get("n"), block["mean"], block["std"], block.get("quantiles") or {})


def _count(doc: Mapping[str, Any], path: tuple[str, ...]) -> None | Withheld | int:
    """Reads a count, which a cohort document may list as withheld in its block's ``<suppressed>``.

    Examples:
        >>> doc = {"counts": {"n_subjects": 300, SUPPRESSED: ["n_subjects_with_death"]}}
        >>> _count(doc, ("counts", "n_subjects")), _count(doc, ("counts", "n_subjects_with_death"))
        (300, Withheld())
        >>> print(_count(doc, ("counts", "n_samples")))
        None
    """
    value = _get(doc, path)
    if isinstance(value, int | float) and not isinstance(value, bool):
        return int(value)
    if path[-1] in (_get(doc, (*path[:-1], SUPPRESSED)) or []):
        return WITHHELD
    return None


def _share(
    numerator: None | Withheld | int, denominator: None | Withheld | int
) -> None | Withheld | Proportion:
    """A share, withheld when either count is.

    Examples:
        >>> _share(1, 4), _share(WITHHELD, 4), _share(1, 0), _share(None, 4)
        (Proportion(p=0.25), Withheld(), Withheld(), None)
    """
    if numerator is None or denominator is None:
        return None
    if isinstance(numerator, Withheld) or isinstance(denominator, Withheld) or denominator <= 0:
        return WITHHELD
    return Proportion(numerator / denominator)


def _cell_share(doc: Mapping[str, Any], table: tuple[str, ...], key: str) -> None | Withheld | Proportion:
    """A cell's share of the population's subjects, from a keyed table such as ``splits.by_split``.

    A cell the table does not list is withheld when the table rolled cells up under ``<suppressed>``,
    and an empty share otherwise.

    Examples:
        >>> doc = {"counts": {"n_subjects": 200},
        ...        "splits": {"present": True, "by_split": {"train": {"n_subjects": 150},
        ...                                                 SUPPRESSED: {"n_keys": 2}}}}
        >>> _cell_share(doc, ("splits", "by_split"), "train")
        Proportion(p=0.75)
        >>> _cell_share(doc, ("splits", "by_split"), "tuning")
        Withheld()
        >>> print(_cell_share({"splits": {"present": False}}, ("splits", "by_split"), "train"))
        None
    """
    cells = _get(doc, table)
    if not isinstance(cells, dict):
        return None
    total = _count(doc, ("counts", "n_subjects"))
    if key not in cells:
        return WITHHELD if SUPPRESSED in cells else _share(0, total)
    return _share(_count(doc, (*table, key, "n_subjects")), total)


def _outcome(doc: Mapping[str, Any], field: str) -> None | Withheld | Proportion:
    """Reads a prevalence from a cohort document's ``counts``, withheld under the outcome floor."""
    counts = _get(doc, ("counts",))
    if not isinstance(counts, dict) or "n_samples" not in counts:
        return None
    value = counts.get(field)
    return Proportion(value) if isinstance(value, int | float) else WITHHELD


@dataclasses.dataclass(frozen=True)
class Measure:
    """One row of the table: a quantity, read the same way from every document that has it."""

    key: str
    label: str
    section: str
    read: Callable[[Mapping[str, Any]], Any]


def _distribution(key: str, label: str, section: str) -> Measure:
    path = tuple(key.split("."))
    return Measure(key, label, section, lambda doc: _summary(doc, path))


#: The measures every document can be read for, in table order. Keyed tables (splits, demographics)
#: add their categories after these, from whatever the documents list.
MEASURES: tuple[Measure, ...] = (
    Measure("counts.n_subjects", "Subjects", "Population", lambda d: _count(d, ("counts", "n_subjects"))),
    Measure("counts.n_samples", "Samples", "Population", lambda d: _count(d, ("counts", "n_samples"))),
    _distribution("per_subject.age_years", "Age at mid-follow-up, years", "Whole record"),
    _distribution("per_subject.follow_up_days", "Follow-up, days", "Whole record"),
    _distribution("per_subject.span_days", "Record span, days", "Whole record"),
    _distribution("per_subject.n_measurements", "Measurements per subject", "Whole record"),
    _distribution("per_subject.n_events", "Events per subject", "Whole record"),
    _distribution("per_subject.n_unique_codes", "Distinct codes per subject", "Whole record"),
    _distribution("per_subject.measurements_per_day", "Measurements per day", "Whole record"),
    Measure(
        "counts.n_subjects_with_death",
        "Subjects with a recorded death",
        "Whole record",
        lambda d: _share(_count(d, ("counts", "n_subjects_with_death")), _count(d, ("counts", "n_subjects"))),
    ),
    _distribution("age_at_prediction", "Age at prediction, years", "At prediction"),
    _distribution("history.days", "History before prediction, days", "At prediction"),
    _distribution("history.per_sample.n_measurements", "Measurements before prediction", "At prediction"),
    _distribution("per_subject.n_samples", "Samples per subject", "At prediction"),
    Measure("counts.prevalence", "Positive samples", "Outcome", lambda d: _outcome(d, "prevalence")),
    Measure(
        "counts.subject_prevalence",
        "Subjects with a positive sample",
        "Outcome",
        lambda d: _outcome(d, "subject_prevalence"),
    ),
)


def _keyed_measures(documents: Sequence[Mapping[str, Any]]) -> list[Measure]:
    """Rows for the categories of the keyed tables: splits, then each demographic attribute.

    Category names come from the documents, which take them from the split file or the
    demographics mapping, never from codes. Rollups (``<suppressed>``, ``<unassigned>``) get no row.

    Examples:
        >>> docs = [{"splits": {"by_split": {"train": {}, "held_out": {}, SUPPRESSED: {}}}},
        ...         {"demographics": {"sex": {"by_category": {"female": {}, "<other>": {}}}}}]
        >>> [m.key for m in _keyed_measures(docs)]
        ['splits.by_split.held_out', 'splits.by_split.train', 'demographics.sex.by_category.<other>',
         'demographics.sex.by_category.female']
    """
    tables: dict[tuple[str, ...], tuple[str, str]] = {("splits", "by_split"): ("Split", "Split")}
    for doc in documents:
        for attribute in sorted(_get(doc, ("demographics",)) or {}):
            tables[("demographics", attribute, "by_category")] = (attribute.capitalize(), attribute)
    out = []
    for table, (section, name) in tables.items():
        keys = sorted(
            {k for doc in documents for k in (_get(doc, table) or {}) if k not in (SUPPRESSED, UNASSIGNED)}
        )
        for key in keys:
            out.append(
                Measure(
                    ".".join((*table, key)),
                    f"{name}: {key}",
                    section,
                    lambda doc, table=table, key=key: _cell_share(doc, table, key),
                )
            )
    return out


def smd(value: Any, reference: Any) -> float | None:
    """The standardized mean difference of ``value`` from ``reference``, or ``None`` if undefined.

    For distributions it is the difference of means over the pooled standard deviation, for
    proportions the difference of shares over the pooled binomial standard deviation. Counts and
    withheld or absent values have none.

    Examples:
        >>> smd(Summary(500, 60.0, 15.0, {}), Summary(2000, 55.0, 17.0, {}))
        0.312
        >>> smd(Proportion(0.30), Proportion(0.20))
        0.232
        >>> smd(Proportion(0.5), Proportion(0.5)), smd(Summary(1, 3.0, 0.0, {}), Summary(1, 3.0, 0.0, {}))
        (0.0, 0.0)
        >>> print(smd(Summary(1, 3.0, 0.0, {}), Summary(1, 4.0, 0.0, {})), smd(300, 200), smd(WITHHELD, None))
        None None None
    """
    if isinstance(value, Summary) and isinstance(reference, Summary):
        diff, pooled = value.mean - reference.mean, math.sqrt((value.std**2 + reference.std**2) / 2)
    elif isinstance(value, Proportion) and isinstance(reference, Proportion):
        diff = value.p - reference.p
        pooled = math.sqrt((value.p * (1 - value.p) + reference.p * (1 - reference.p)) / 2)
    else:
        return None
    if pooled == 0:
        return 0.0 if diff == 0 else None
    return round(diff / pooled, 3)


def _fmt(x: float) -> str:
    """Formats a number for the table: thousands separators, at most three significant decimals.

    Examples:
        >>> [_fmt(x) for x in (2174, 64.19, 0.0532, 1895.5, 1e-07)]
        ['2,174', '64.2', '0.0532', '1,896', '1e-07']
    """
    if x == int(x) or abs(x) >= 100:
        return f"{x:,.0f}"
    if abs(x) < 1e-4:
        return f"{x:.0e}"
    return f"{x:.3g}"


def display(value: Any) -> str:
    """How a value is shown in the table.

    Examples:
        >>> display(Summary(2205, 64.19, 17.59, {"p25": 53.5, "p50": 67.5, "p75": 77.5}))
        '67.5 [53.5, 77.5]'
        >>> display(Summary(40, 2.0, 1.0, {})), display(Proportion(0.0724)), display(1920)
        ('2 (SD 1)', '7.2%', '1,920')
        >>> display(WITHHELD), display(None)
        ('suppressed', '—')
    """
    if value is None:
        return "—"
    if isinstance(value, Withheld):
        return "suppressed"
    if isinstance(value, Summary):
        q = value.quantiles
        if all(k in q for k in ("p25", "p50", "p75")):
            return f"{_fmt(q['p50'])} [{_fmt(q['p25'])}, {_fmt(q['p75'])}]"
        return f"{_fmt(value.mean)} (SD {_fmt(value.std)})"
    if isinstance(value, Proportion):
        return f"{100 * value.p:.1f}%"
    return _fmt(value)


@dataclasses.dataclass(frozen=True)
class Population:
    """A column: which document it is, in words."""

    label: str
    kind: str
    dataset_name: str | None
    dataset_version: str | None
    task: str | None


@dataclasses.dataclass(frozen=True)
class Cell:
    """One population's value for one measure, and its SMD against the reference column."""

    value: Any
    display: str
    smd: float | None
    flagged: bool


@dataclasses.dataclass(frozen=True)
class Row:
    """One measure across every population."""

    key: str
    label: str
    section: str
    cells: tuple[Cell, ...]


@dataclasses.dataclass(frozen=True)
class Contrast:
    """The table :func:`contrast_populations` builds."""

    populations: tuple[Population, ...]
    reference: int
    smd_threshold: float
    rows: tuple[Row, ...]

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON: the populations, and per row each cell's value and SMD.

        Examples:
            >>> doc = {"counts": {"n_subjects": 300}, "dataset": {"dataset_name": "demo"}}
            >>> out = contrast_populations([doc, doc]).to_dict()
            >>> out["reference"], out["rows"][0]["cells"][1]
            (0, {'display': '300', 'value': 300, 'smd': None, 'flagged': False})
        """

        def plain(value: Any) -> Any:
            if isinstance(value, Withheld):
                return "suppressed"
            if isinstance(value, Summary | Proportion):
                return dataclasses.asdict(value)
            return value

        return {
            "populations": [dataclasses.asdict(p) for p in self.populations],
            "reference": self.reference,
            "smd_threshold": self.smd_threshold,
            "rows": [
                {
                    "key": row.key,
                    "label": row.label,
                    "section": row.section,
                    "cells": [
                        {"display": c.display, "value": plain(c.value), "smd": c.smd, "flagged": c.flagged}
                        for c in row.cells
                    ],
                }
                for row in self.rows
            ],
        }


def _population(doc: Mapping[str, Any], label: str | None) -> Population:
    kind = doc.get("kind", "dataset")
    meta = doc.get("dataset") or {}
    name, version = meta.get("dataset_name"), meta.get("dataset_version")
    task = (doc.get("task") or {}).get("name") if kind == "cohort" else None
    if label is None:
        where = " ".join(str(x) for x in (name, version) if x) or "unnamed dataset"
        label = f"{task or 'cohort'} ({where})" if kind == "cohort" else where
    return Population(label, kind, name, None if version is None else str(version), task)


def contrast_populations(
    documents: Sequence[Mapping[str, Any]],
    labels: Sequence[str] | None = None,
    reference: int = 0,
    smd_threshold: float = DEFAULT_SMD_THRESHOLD,
) -> Contrast:
    """Lines up the measures of any dataset and cohort documents, with SMDs against a reference.

    Args:
        documents: Dataset documents (``extract_summary_stats``) and cohort documents
            (``extract_cohort_stats``), in any mix and order.
        labels: Column labels; by default the dataset name and version, and for a cohort its task.
        reference: The index of the column the others are contrasted with.
        smd_threshold: An SMD at least this large, in either direction, is flagged.

    Returns:
        A :class:`Contrast`, one row per measure that at least one document has. A measure a
        document does not have is shown as ``—``; one it withheld under its privacy rules, as
        ``suppressed``. Neither has an SMD.

    Raises:
        ValueError: There are no documents, the labels do not match them, or the reference is out of
            range.

    Examples:
        >>> dataset = {
        ...     "dataset": {"dataset_name": "demo", "dataset_version": "1.0"},
        ...     "counts": {"n_subjects": 2000, "n_subjects_with_death": 200},
        ...     "per_subject": {"age_years": {"n": 2000, "mean": 55.0, "std": 17.0,
        ...                                   "quantiles": {"p25": 42.0, "p50": 56.0, "p75": 68.0}}},
        ... }
        >>> cohort = {
        ...     "kind": "cohort", "task": {"name": "mortality"},
        ...     "dataset": {"dataset_name": "demo", "dataset_version": "1.0"},
        ...     "counts": {"n_subjects": 500, "n_samples": 600, "n_subjects_with_death": 150,
        ...                "prevalence": 0.1},
        ...     "per_subject": {"age_years": {"n": 500, "mean": 60.0, "std": 15.0,
        ...                                   "quantiles": {"p25": 50.0, "p50": 61.0, "p75": 71.0}}},
        ... }
        >>> contrast = contrast_populations([dataset, cohort])
        >>> [p.label for p in contrast.populations]
        ['demo 1.0', 'mortality (demo 1.0)']
        >>> print(render_text(contrast))
        Measure                            demo 1.0    mortality (demo 1.0)  SMD
        Population
          Subjects                         2,000       500
          Samples                          —           600
        Whole record
          Age at mid-follow-up, years      56 [42, 68]  61 [50, 71]           0.312 *
          Subjects with a recorded death   10.0%       30.0%                 0.516 *
        Outcome
          Positive samples                 —           10.0%
          Subjects with a positive sample  —           suppressed
        <BLANKLINE>
        SMD against demo 1.0; * marks |SMD| >= 0.1.

        Any document can be the reference:

        >>> contrast_populations([dataset, cohort], reference=1).rows[2].cells[0].smd
        -0.312

        >>> contrast_populations([])
        Traceback (most recent call last):
            ...
        ValueError: Nothing to contrast: no documents.
        >>> contrast_populations([dataset, cohort], labels=["one"])
        Traceback (most recent call last):
            ...
        ValueError: 1 labels for 2 documents.
        >>> contrast_populations([dataset, cohort], reference=2)
        Traceback (most recent call last):
            ...
        ValueError: Reference 2 is not one of the 2 documents.
    """
    if not documents:
        raise ValueError("Nothing to contrast: no documents.")
    if labels is not None and len(labels) != len(documents):
        raise ValueError(f"{len(labels)} labels for {len(documents)} documents.")
    if not 0 <= reference < len(documents):
        raise ValueError(f"Reference {reference} is not one of the {len(documents)} documents.")

    populations = tuple(
        _population(doc, None if labels is None else labels[i]) for i, doc in enumerate(documents)
    )
    rows = []
    for measure in (*MEASURES, *_keyed_measures(documents)):
        values = [measure.read(doc) for doc in documents]
        if all(v is None for v in values):
            continue
        cells = []
        for i, value in enumerate(values):
            d = None if i == reference else smd(value, values[reference])
            cells.append(Cell(value, display(value), d, d is not None and abs(d) >= smd_threshold))
        rows.append(Row(measure.key, measure.label, measure.section, tuple(cells)))
    return Contrast(populations, reference, smd_threshold, tuple(rows))


def _smd_column(row: Row, reference: int) -> list[str]:
    return [
        "" if c.smd is None else f"{c.smd:.3f}{' *' if c.flagged else ''}"
        for i, c in enumerate(row.cells)
        if i != reference
    ]


def render_text(contrast: Contrast) -> str:
    """A plain-text table for a terminal: sections, a column per population, and the SMDs.

    With two populations there is one SMD column; with more, one per non-reference population.
    """
    others = [p.label for i, p in enumerate(contrast.populations) if i != contrast.reference]
    smd_headers = ["SMD"] if len(others) == 1 else [f"SMD {label}" for label in others]
    header = ["Measure", *(p.label for p in contrast.populations), *smd_headers]
    lines: list[list[str]] = [header]
    section = None
    for row in contrast.rows:
        if row.section != section:
            section = row.section
            lines.append([section])
        lines.append(
            [f"  {row.label}", *(c.display for c in row.cells), *_smd_column(row, contrast.reference)]
        )
    widths = [
        max(len(line[i]) for line in lines if len(line) > i and len(line) > 1) for i in range(len(header))
    ]
    out = []
    for line in lines:
        if len(line) == 1:
            out.append(line[0])
            continue
        cells = [cell.ljust(widths[i] + 2) if i < len(line) - 1 else cell for i, cell in enumerate(line)]
        out.append("".join(cells).rstrip())
    reference = contrast.populations[contrast.reference].label
    out += ["", f"SMD against {reference}; * marks |SMD| >= {contrast.smd_threshold:g}."]
    return "\n".join(out)


def render_markdown(contrast: Contrast) -> str:
    r"""A markdown table, for a job summary or a web page.

    Examples:
        >>> doc = {"counts": {"n_subjects": 300}, "dataset": {"dataset_name": "demo"}}
        >>> print(render_markdown(contrast_populations([doc, doc], labels=["a", "b"])), end="")
        | Measure | a | b | SMD |
        | --- | --- | --- | --- |
        | **Population** | | | |
        | Subjects | 300 | 300 |  |
        <BLANKLINE>
        SMD against a; **bold** marks \|SMD\| ≥ 0.1.
    """
    others = [p.label for i, p in enumerate(contrast.populations) if i != contrast.reference]
    smd_headers = ["SMD"] if len(others) == 1 else [f"SMD {label}" for label in others]
    header = ["Measure", *(p.label for p in contrast.populations), *smd_headers]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    section = None
    for row in contrast.rows:
        if row.section != section:
            section = row.section
            lines.append(f"| **{section}** |" + " |" * (len(header) - 1))
        smds = [
            "" if c.smd is None else (f"**{c.smd:.3f}**" if c.flagged else f"{c.smd:.3f}")
            for i, c in enumerate(row.cells)
            if i != contrast.reference
        ]
        lines.append("| " + " | ".join([row.label, *(c.display for c in row.cells), *smds]) + " |")
    reference = contrast.populations[contrast.reference].label
    lines += ["", f"SMD against {reference}; **bold** marks \\|SMD\\| ≥ {contrast.smd_threshold:g}."]
    return "\n".join(lines) + "\n"


__all__ = [
    "DEFAULT_SMD_THRESHOLD",
    "MEASURES",
    "Contrast",
    "contrast_populations",
    "render_markdown",
    "render_text",
    "smd",
]
