"""A directory of cohort stats files, one per dataset, dataset version and task.

The layout is ``<root>/<dataset_name>/<dataset_version>/<task name>.json``, where a task name may
itself contain slashes (``mortality/in_icu/first_24h``). A new dataset version adds files next to
the old ones instead of overwriting them.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any


def stats_path(root: str | Path, stats: dict[str, Any]) -> Path:
    """Where a stats document belongs under ``root``.

    Examples:
        >>> doc = {"dataset": {"dataset_name": "MIMIC-IV", "dataset_version": "3.1"},
        ...        "task": {"name": "mortality/in_icu/first_24h"}}
        >>> stats_path("cohort_stats", doc).as_posix()
        'cohort_stats/MIMIC-IV/3.1/mortality/in_icu/first_24h.json'

        Both names are needed, and neither may climb out of the root:

        >>> stats_path("cohort_stats", {"dataset": {"dataset_version": "3.1"}, "task": {"name": "t"}})
        Traceback (most recent call last):
            ...
        ValueError: A stats file needs dataset_name, dataset_version and a task name to be placed.
        >>> stats_path("cohort_stats", {**doc, "task": {"name": "../../etc"}})
        Traceback (most recent call last):
            ...
        ValueError: Unsafe path component '..' in '../../etc'
    """
    dataset, task = stats.get("dataset") or {}, stats.get("task") or {}
    parts = [dataset.get("dataset_name"), dataset.get("dataset_version"), task.get("name")]
    if not all(parts):
        raise ValueError("A stats file needs dataset_name, dataset_version and a task name to be placed.")
    path = Path(root)
    for part in parts:
        for component in str(part).split("/"):
            if component in ("", ".", "..") or "\\" in component:
                raise ValueError(f"Unsafe path component {component!r} in {part!r}")
            path = path / component
    return path.with_name(path.name + ".json")


@dataclasses.dataclass(frozen=True)
class Freshness:
    """Whether one stats file still describes its task definition.

    Attributes:
        path: The stats file.
        task: The task name it records.
        status: ``fresh`` (the task YAML has the recorded sha256), ``stale`` (it has changed),
            ``task_missing`` (no such task YAML), or ``no_digest`` (the file records no digest).
    """

    path: Path
    task: str | None
    status: str

    @property
    def ok(self) -> bool:
        """Only a fresh file passes."""
        return self.status == "fresh"


def check_freshness(stats_root: str | Path, tasks_dir: str | Path) -> list[Freshness]:
    """Checks every stats file under ``stats_root`` against the task YAMLs under ``tasks_dir``.

    This needs no access to any dataset, so it can run in public CI: after a task definition is
    edited, the stats files extracted with the old definition are reported as stale until someone
    with data access regenerates them.

    Examples:
        >>> import tempfile
        >>> def doc(name, digest):
        ...     return {"dataset": {"dataset_name": "demo", "dataset_version": "1.0"},
        ...             "task": {"name": name, "config_sha256": digest}}
        >>> with tempfile.TemporaryDirectory() as d:
        ...     tasks, root = Path(d) / "tasks", Path(d) / "stats"
        ...     (tasks / "mortality").mkdir(parents=True)
        ...     _ = (tasks / "mortality" / "in_icu.yaml").write_text("trigger: icu_admission")
        ...     _ = (tasks / "readmission.yaml").write_text("trigger: discharge")
        ...     digest = hashlib.sha256(b"trigger: icu_admission").hexdigest()
        ...     for d_ in (doc("mortality/in_icu", digest), doc("readmission", "0" * 64),
        ...                doc("deleted_task", "0" * 64), doc("legacy", None)):
        ...         fp = stats_path(root, d_)
        ...         fp.parent.mkdir(parents=True, exist_ok=True)
        ...         _ = fp.write_text(json.dumps(d_))
        ...     for result in check_freshness(root, tasks):
        ...         print(f"{result.status:13s}{result.task}")
        task_missing demo/1.0/deleted_task
        no_digest    demo/1.0/legacy
        fresh        demo/1.0/mortality/in_icu
        stale        demo/1.0/readmission
    """
    stats_root, tasks_dir = Path(stats_root), Path(tasks_dir)
    results = []
    for path in sorted(stats_root.rglob("*.json")):
        task = (json.loads(path.read_text()).get("task") or {}) if path.is_file() else {}
        name, recorded = task.get("name"), task.get("config_sha256")
        label = path.relative_to(stats_root).with_suffix("").as_posix()
        task_fp = tasks_dir / f"{name}.yaml" if name else None
        if not recorded:
            status = "no_digest"
        elif task_fp is None or not task_fp.is_file():
            status = "task_missing"
        elif hashlib.sha256(task_fp.read_bytes()).hexdigest() == recorded:
            status = "fresh"
        else:
            status = "stale"
        results.append(Freshness(path=path, task=label, status=status))
    return results
