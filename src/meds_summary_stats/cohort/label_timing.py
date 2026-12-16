"""When each sample's label is settled: the time from its prediction to its label-defining event.

A task's label window, as its configuration defines it, can be much longer than the time in which its
outcomes happen: a window that runs for a year may see every positive in its first month. A model that is
good at the next month and poor after it looks fine on such a task, and the defined window does not say
why. This module measures the realized time instead, sample by sample:

- a **positive** sample's event is the first event in its label window that matches the label predicate,
  which is the outcome itself;
- a **negative** sample's event is the end of its label window, the last moment the outcome could still
  have made it positive. For a window that ends on an event (``start -> discharge``) that is the event; for
  a fixed window (``start + 30d``) it is the fixed end.

Neither time is in a MEDS label file, so they are recovered by running ACES with the task configuration:
its result gives each sample's label window, and its predicate table gives the times of the label
predicate. ACES is an optional dependency (``pip install "meds_summary_stats[aces]"``).

The frames this module returns are row-level. They are internal to ``extract``, which reduces them to
suppressed, rounded distributions; never emit, log or print them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

#: The column of the returned frame holding each sample's label-defining event time.
EVENT_TIME = "label_event_time"

#: The columns of the returned frame.
EVENT_COLUMNS = ("subject_id", "prediction_time", "boolean_value", EVENT_TIME)


class LabelTimingUnavailableError(ValueError):
    """The task configuration cannot give label event times: it has no label window or no prediction time."""


@dataclass(frozen=True)
class LabelWindow:
    """What ACES needs to say about a task's label window to place each sample's label event.

    Attributes:
        summary_column: The column of ACES's result summarizing the label window, the same one ACES
            reads the label from.
        predicate: The label predicate's column in ACES's predicate table.
        start_inclusive: Whether an event at the window's start is in it.
        end_inclusive: Whether an event at the window's end is in it.
    """

    summary_column: str
    predicate: str
    start_inclusive: bool
    end_inclusive: bool

    @classmethod
    def of(cls, task: Any) -> LabelWindow:
        """Reads the label window of an ACES ``TaskExtractorConfig``.

        Examples:
            A task with no label, or no prediction time, has no label event to measure:

            >>> from types import SimpleNamespace as Task
            >>> LabelWindow.of(Task(label_window=None, index_timestamp_window="input"))
            Traceback (most recent call last):
                ...
            meds_summary_stats.cohort.label_timing.LabelTimingUnavailableError: The task configuration has
            no label window (no `label:`).
            >>> LabelWindow.of(Task(label_window="target", index_timestamp_window=None))
            Traceback (most recent call last):
                ...
            meds_summary_stats.cohort.label_timing.LabelTimingUnavailableError: The task configuration sets
            no prediction time (no `index_timestamp:`).
        """
        if not task.label_window:
            raise LabelTimingUnavailableError("The task configuration has no label window (no `label:`).")
        if not task.index_timestamp_window:
            raise LabelTimingUnavailableError(
                "The task configuration sets no prediction time (no `index_timestamp:`)."
            )
        window = task.windows[task.label_window]
        # The summary ACES reads the label from (``aces.query.query``).
        side = "end" if window.root_node == "start" else "start"
        return cls(
            summary_column=f"{task.label_window}.{side}_summary",
            predicate=window.label,
            start_inclusive=bool(window.start_inclusive),
            end_inclusive=bool(window.end_inclusive),
        )


def events_from_aces(result: pl.DataFrame, predicates: pl.DataFrame, window: LabelWindow) -> pl.DataFrame:
    """Each sample's label and label-defining event time, from ACES's result and predicate table.

    Args:
        result: What ``aces.query.query`` returns: ``subject_id``, ``index_timestamp``, ``label`` and the
            window summaries.
        predicates: The predicate table ACES queried (``aces.predicates.get_predicates_df``):
            ``subject_id``, ``timestamp`` and a count per predicate.
        window: The task's label window.

    Returns:
        ``subject_id``, ``prediction_time``, ``boolean_value`` and ``label_event_time``, one row per sample
        with a prediction time. The event time is null for a positive whose label event could not be
        placed in its window, which does not happen for a result ACES produced from the same table.

    Examples:
        A window from the prediction time to discharge or death, labeled by death. Subject 1 dies three
        days in; subject 2 is discharged after five days; subject 3 has a death one day before its window
        opens and one inside it:

        >>> from datetime import datetime as dt
        >>> def summary(start, end):
        ...     return {"timestamp_at_start": start, "timestamp_at_end": end}
        >>> result = pl.DataFrame({
        ...     "subject_id": [1, 2, 3],
        ...     "index_timestamp": [dt(2020, 1, 1), dt(2020, 1, 1), dt(2020, 1, 10)],
        ...     "label": [1, 0, 1],
        ...     "target.end_summary": [
        ...         summary(dt(2020, 1, 1), dt(2020, 1, 4)),
        ...         summary(dt(2020, 1, 1), dt(2020, 1, 6)),
        ...         summary(dt(2020, 1, 10), dt(2020, 1, 12)),
        ...     ],
        ... })
        >>> predicates = pl.DataFrame({
        ...     "subject_id": [1, 1, 2, 3, 3],
        ...     "timestamp": [
        ...         dt(2020, 1, 1), dt(2020, 1, 4), dt(2020, 1, 6), dt(2020, 1, 9), dt(2020, 1, 12)
        ...     ],
        ...     "death": [0, 1, 0, 1, 1],
        ... })
        >>> window = LabelWindow("target.end_summary", "death", start_inclusive=False, end_inclusive=True)
        >>> events_from_aces(result, predicates, window).sort("subject_id")
        shape: (3, 4)
        ┌────────────┬─────────────────────┬───────────────┬─────────────────────┐
        │ subject_id ┆ prediction_time     ┆ boolean_value ┆ label_event_time    │
        │ ---        ┆ ---                 ┆ ---           ┆ ---                 │
        │ i64        ┆ datetime[μs]        ┆ bool          ┆ datetime[μs]        │
        ╞════════════╪═════════════════════╪═══════════════╪═════════════════════╡
        │ 1          ┆ 2020-01-01 00:00:00 ┆ true          ┆ 2020-01-04 00:00:00 │
        │ 2          ┆ 2020-01-01 00:00:00 ┆ false         ┆ 2020-01-06 00:00:00 │
        │ 3          ┆ 2020-01-10 00:00:00 ┆ true          ┆ 2020-01-12 00:00:00 │
        └────────────┴─────────────────────┴───────────────┴─────────────────────┘

        The bounds follow the window's inclusivity. With an exclusive end, a death on the window's last
        instant is not in it, so the positive cannot be placed:

        >>> window = LabelWindow("target.end_summary", "death", start_inclusive=False, end_inclusive=False)
        >>> events_from_aces(result, predicates, window).filter(pl.col("subject_id") == 1)[EVENT_TIME]
        shape: (1,)
        Series: 'label_event_time' [datetime[μs]]
        [
            null
        ]

        Rows without a prediction time are dropped, and an empty result gives an empty frame:

        >>> events_from_aces(result.head(0), predicates, window).columns
        ['subject_id', 'prediction_time', 'boolean_value', 'label_event_time']
    """
    time_dtype = predicates.schema["timestamp"] if "timestamp" in predicates.columns else pl.Datetime("us")
    empty = pl.DataFrame(
        schema={
            "subject_id": pl.Int64,
            "prediction_time": time_dtype,
            "boolean_value": pl.Boolean,
            EVENT_TIME: time_dtype,
        }
    )
    if result.is_empty() or window.summary_column not in result.columns:
        return empty

    summary = pl.col(window.summary_column).struct
    samples = (
        result.filter(pl.col("index_timestamp").is_not_null())
        .select(
            pl.col("subject_id").cast(pl.Int64),
            pl.col("index_timestamp").alias("prediction_time"),
            (pl.col("label") > 0).alias("boolean_value"),
            summary.field("timestamp_at_start").alias("__start"),
            summary.field("timestamp_at_end").alias("__end"),
        )
        .with_row_index("__row")
    )

    after_start = (
        pl.col("timestamp") >= pl.col("__start")
        if window.start_inclusive
        else pl.col("timestamp") > pl.col("__start")
    )
    before_end = (
        pl.col("timestamp") <= pl.col("__end")
        if window.end_inclusive
        else pl.col("timestamp") < pl.col("__end")
    )
    occurrences = predicates.filter(pl.col(window.predicate) > 0).select(
        pl.col("subject_id").cast(pl.Int64), "timestamp"
    )
    first_in_window = (
        samples.filter(pl.col("boolean_value"))
        .join(occurrences, on="subject_id")
        .filter(after_start & before_end)
        .group_by("__row")
        .agg(pl.col("timestamp").min().alias("__first"))
    )
    return (
        samples.join(first_in_window, on="__row", how="left")
        .with_columns(
            pl.when(pl.col("boolean_value"))
            .then(pl.col("__first"))
            .otherwise(pl.col("__end"))
            .alias(EVENT_TIME)
        )
        .select(EVENT_COLUMNS)
    )


def _quiet_aces() -> None:
    """Silences ACES's progress logging, which reports its row and subject counts per shard."""
    logging.getLogger("aces").setLevel(logging.ERROR)


def load_task(task_config: str | Path, predicates: str | Path | None = None) -> Any:
    """Loads an ACES task configuration, with a dataset's predicates file filling its ``???`` predicates.

    Raises:
        ImportError: ACES is not installed.
        LabelTimingUnavailableError: The task has no label window or no prediction time.
    """
    try:
        from aces.config import TaskExtractorConfig
    except ImportError as e:  # pragma: no cover - the extra is installed for the tests
        raise ImportError(
            'Label event times need ACES: install "meds_summary_stats[aces]" (or es-aces).'
        ) from e
    _quiet_aces()
    task = TaskExtractorConfig.load(
        config_path=Path(task_config), predicates_path=Path(predicates) if predicates else None
    )
    LabelWindow.of(task)
    return task


def label_event_times(task: Any, meds_dir: Path) -> pl.DataFrame:
    """Runs ACES on each data shard and returns every sample's label-defining event time.

    Shards are queried one at a time, as MEDS shards hold disjoint subjects, so memory follows the largest
    shard rather than the dataset.

    Args:
        task: A task configuration from :func:`load_task`.
        meds_dir: The MEDS dataset root.

    Returns:
        The frame of :func:`events_from_aces` over all shards. Row-level: internal only.
    """
    from aces import predicates as aces_predicates
    from aces import query as aces_query
    from omegaconf import DictConfig

    _quiet_aces()
    window = LabelWindow.of(task)
    parts = []
    for shard in sorted((meds_dir / "data").rglob("*.parquet")):
        table = aces_predicates.get_predicates_df(task, DictConfig({"path": str(shard), "standard": "meds"}))
        if table.is_empty():
            continue
        result = aces_query.query(task, table)
        parts.append(events_from_aces(result, table, window))
    if not parts:
        return events_from_aces(pl.DataFrame(), pl.DataFrame(), window)
    return pl.concat(parts, how="vertical_relaxed")
