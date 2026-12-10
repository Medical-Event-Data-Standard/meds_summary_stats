"""Check a set of cohorts for overlaps before their stats files are released, where the data is.

Each privacy rule of a cohort document applies to that document alone. Two documents over almost the
same subjects can still be subtracted to describe the few subjects that differ: two tasks whose cohorts
differ by a handful (ACES makes nested cohorts cheap), two versions of a task, or a cohort that leaves
out only a few of its dataset's subjects. The published documents do not carry their subject sets, so
only something that sees the labels can tell. This module is that check:

- every pair of cohorts being released, and each cohort against its dataset, must differ by zero or at
  least ``min_cell_size`` subjects;
- so must each cohort and every cohort released before for the same dataset, as recorded in a
  *ledger*: one parquet file of ``(name, dataset_version, subject_id)`` rows per release.

The ledger holds subject IDs, so it must stay with the data, under the same access rules, and never be
published. Reports name the conflicting cohorts only: never a subject ID, and never the size of a
difference below the floor.

Two populations with the same subjects are no conflict: subtracting them isolates nobody. Subject IDs
are compared as they are, so a dataset version that re-keys its subjects cannot be checked against
releases before it.
"""

from __future__ import annotations

import dataclasses
import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from ..config import CohortConfig
from ..extract import _read_dataset_metadata, _shard_paths
from .extract import _label_files

if TYPE_CHECKING:
    from collections.abc import Mapping

#: How the dataset itself is named in a conflict.
DATASET = "<dataset>"

#: Suffix naming a cohort recorded in the ledger by an earlier release.
RELEASED = " (released before)"

_LEDGER_SCHEMA = {"name": pl.String, "dataset_version": pl.String, "subject_id": pl.Int64}


@dataclasses.dataclass(frozen=True)
class Conflict:
    """Two populations that differ by between 1 and ``min_cell_size - 1`` subjects."""

    first: str
    second: str


@dataclasses.dataclass(frozen=True)
class ReleaseCheck:
    """The outcome of :func:`check_release`, and what :func:`record_release` needs to record it.

    Attributes:
        dataset_name: The dataset the cohorts come from, from its ``metadata/dataset.json``.
        dataset_version: Its version.
        conflicts: Every pair that differs by too few subjects, in the order checked.
        n_pairs_checked: How many pairs were compared, the dataset and released cohorts included.
        min_cell_size: The floor applied.
        subjects: Each cohort's subject IDs, for recording; never rendered.
    """

    dataset_name: str
    dataset_version: str | None
    conflicts: tuple[Conflict, ...]
    n_pairs_checked: int
    min_cell_size: int
    subjects: Mapping[str, frozenset[int]] = dataclasses.field(repr=False)

    @property
    def ok(self) -> bool:
        """Whether the cohorts can be released as they are."""
        return not self.conflicts

    def render(self) -> str:
        """A report naming conflicts only.

        Examples:
            >>> check = ReleaseCheck("demo", "1.0", (Conflict("a", "b"),), 3, 20, {})
            >>> print(check.render())
            CONFLICT - 3 pairs checked for demo 1.0.
              a and b differ by fewer than 20 subjects
            Subtracting the stats files of such a pair describes the subjects that differ. Release only one
            of them, or neither, as they are.
        """
        head = f"{'OK' if self.ok else 'CONFLICT'} - {self.n_pairs_checked} pairs checked for "
        lines = [f"{head}{self.dataset_name} {self.dataset_version or '(no version)'}."]
        lines += [
            f"  {c.first} and {c.second} differ by fewer than {self.min_cell_size} subjects"
            for c in self.conflicts
        ]
        if self.conflicts:
            lines.append(
                "Subtracting the stats files of such a pair describes the subjects that differ. Release only"
                " one\nof them, or neither, as they are."
            )
        return "\n".join(lines)


def _too_close(a: frozenset[int], b: frozenset[int], floor: int) -> bool:
    """Whether two subject sets differ by between 1 and ``floor - 1`` subjects.

    Sets whose sizes alone are ``floor`` apart are not compared element by element.

    Examples:
        >>> _too_close(frozenset(range(100)), frozenset(range(97)), 20)
        True
        >>> _too_close(frozenset(range(100)), frozenset(range(100)), 20)
        False
        >>> _too_close(frozenset(range(100)), frozenset(range(10, 110)), 20)
        False
        >>> _too_close(frozenset(range(100)), frozenset(range(5, 105)), 20)
        True
    """
    if abs(len(a) - len(b)) >= floor:
        return False
    return 0 < len(a ^ b) < floor


def _subjects(labels: Path) -> frozenset[int]:
    files = _label_files(labels)
    ids = pl.concat([pl.read_parquet(fp, columns=["subject_id"]) for fp in files])["subject_id"]
    return frozenset(ids.cast(pl.Int64).unique().to_list())


def _dataset_subjects(meds_dir: Path) -> frozenset[int]:
    frames = [
        pl.scan_parquet(fp).select(pl.col("subject_id").cast(pl.Int64)) for fp in _shard_paths(meds_dir)
    ]
    return frozenset(pl.concat(frames).unique().collect(engine="streaming")["subject_id"].to_list())


def _ledger_dir(ledger: str | Path, dataset_name: str) -> Path:
    if not dataset_name or dataset_name in (".", "..") or "/" in dataset_name or "\\" in dataset_name:
        raise ValueError(f"Unsafe dataset name for a ledger directory: {dataset_name!r}")
    return Path(ledger) / dataset_name


def read_ledger(ledger: str | Path, dataset_name: str) -> pl.DataFrame:
    """Every cohort recorded as released for ``dataset_name``, as ``(name, dataset_version, subject_id)``.

    Examples:
        >>> with tempfile.TemporaryDirectory() as d:
        ...     read_ledger(d, "demo").height
        0
        >>> read_ledger("ledger", "../escape")
        Traceback (most recent call last):
            ...
        ValueError: Unsafe dataset name for a ledger directory: '../escape'
    """
    files = sorted(_ledger_dir(ledger, dataset_name).glob("*.parquet"))
    if not files:
        return pl.DataFrame(schema=_LEDGER_SCHEMA)
    return pl.concat([pl.read_parquet(fp) for fp in files])


def check_release(
    cohorts: Mapping[str, str | Path],
    meds_dir: str | Path,
    ledger: str | Path | None = None,
    cfg: CohortConfig | None = None,
) -> ReleaseCheck:
    """Checks that no two of the populations to be published differ by too few subjects.

    Compares every pair of ``cohorts``, each cohort with the dataset at ``meds_dir``, and each cohort
    with every cohort the ``ledger`` records for the same dataset. A pair conflicts when it differs by
    between 1 and ``cfg.min_cell_size - 1`` subjects.

    Args:
        cohorts: Cohort name (e.g. the task name) to its labels: a directory of label parquet files or
            one such file.
        meds_dir: The MEDS dataset the labels were extracted from.
        ledger: The directory of earlier releases (see :func:`record_release`); ``None`` checks the
            cohorts against each other and the dataset only.
        cfg: Supplies ``min_cell_size``.

    Returns:
        A :class:`ReleaseCheck`.

    Examples:
        >>> def labels(root, name, subjects):
        ...     path = root / f"{name}.parquet"
        ...     pl.DataFrame({"subject_id": subjects, "prediction_time": [None] * len(subjects),
        ...                   "boolean_value": [True] * len(subjects)},
        ...                  schema_overrides={"prediction_time": pl.Datetime("us")}).write_parquet(path)
        ...     return path
        >>> with tempfile.TemporaryDirectory() as d:
        ...     root = Path(d)
        ...     (root / "meds" / "data").mkdir(parents=True)
        ...     pl.DataFrame({"subject_id": list(range(200)), "time": [None] * 200, "code": ["A"] * 200},
        ...                  schema_overrides={"time": pl.Datetime("us")}
        ...                  ).write_parquet(root / "meds" / "data" / "0.parquet")
        ...     cohorts = {"a": labels(root, "a", list(range(100))), "b": labels(root, "b", list(range(97))),
        ...                "c": labels(root, "c", list(range(150)))}
        ...     check = check_release(cohorts, root / "meds")
        >>> check.ok, check.n_pairs_checked, [(c.first, c.second) for c in check.conflicts]
        (False, 6, [('a', 'b')])
    """
    cfg = cfg or CohortConfig()
    meds_dir = Path(meds_dir)
    _, metadata = _read_dataset_metadata(meds_dir)
    dataset_name = str(metadata.get("dataset_name") or "unnamed")
    version = metadata.get("dataset_version")

    subjects = {name: _subjects(Path(path)) for name, path in cohorts.items()}
    others: dict[str, frozenset[int]] = {DATASET: _dataset_subjects(meds_dir)}
    if ledger is not None:
        released = read_ledger(ledger, dataset_name)
        for (name, released_version), part in released.group_by(
            "name", "dataset_version", maintain_order=True
        ):
            label = f"{name}{RELEASED}" if released_version == version else f"{name} ({released_version})"
            others[label] = frozenset(part["subject_id"].to_list())

    conflicts, n_pairs = [], 0
    names = list(subjects)
    for i, name in enumerate(names):
        pairs = [(other, subjects[other]) for other in names[i + 1 :]] + list(others.items())
        for other, other_subjects in pairs:
            n_pairs += 1
            if _too_close(subjects[name], other_subjects, cfg.min_cell_size):
                conflicts.append(Conflict(name, other))
    return ReleaseCheck(dataset_name, version, tuple(conflicts), n_pairs, cfg.min_cell_size, subjects)


def record_release(check: ReleaseCheck, ledger: str | Path) -> Path:
    """Records the cohorts of a clean check as released, in a new file under the ledger.

    Files are only ever added, never rewritten, so the ledger is the history of what was published.

    Raises:
        ValueError: The check found conflicts; a release with conflicts is not recorded.

    Examples:
        >>> check = ReleaseCheck("demo", "1.0", (), 1, 20, {"a": frozenset({1, 2})})
        >>> with tempfile.TemporaryDirectory() as d:
        ...     _ = record_release(check, d)
        ...     read_ledger(d, "demo").sort("subject_id").rows()
        [('a', '1.0', 1), ('a', '1.0', 2)]
        >>> record_release(dataclasses.replace(check, conflicts=(Conflict("a", "b"),)), "unused")
        Traceback (most recent call last):
            ...
        ValueError: The check found conflicts; resolve them before recording the release.
    """
    if not check.ok:
        raise ValueError("The check found conflicts; resolve them before recording the release.")
    rows = pl.DataFrame(
        [
            {"name": name, "dataset_version": check.dataset_version, "subject_id": subject}
            for name, subjects in check.subjects.items()
            for subject in sorted(subjects)
        ],
        schema=_LEDGER_SCHEMA,
    )
    directory = _ledger_dir(ledger, check.dataset_name)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = directory / f"release-{stamp}.parquet"
    rows.write_parquet(path)
    return path


__all__ = ["Conflict", "ReleaseCheck", "check_release", "read_ledger", "record_release"]
