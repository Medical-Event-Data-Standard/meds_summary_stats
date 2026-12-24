"""Reduce a task cohort (a MEDS label set and the dataset it came from) to aggregate statistics.

This module reads row-level data and must only ever return, log, or raise aggregates: no subject ID,
timestamp, or label of an individual row may leave it.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from .. import __version__
from ..config import OTHER, SUPPRESSED, UNASSIGNED, CohortConfig
from ..extract import (
    AGE_TOP_CODE_YEARS,
    PER_SUBJECT_MEASURES,
    _per_subject_block,
    _read_dataset_metadata,
    subject_profile,
)
from ..privacy import (
    keyed_outcome_cells,
    outcome_cell,
    outcome_reportable,
    round_count,
    rounded_distribution,
    small_counts,
)
from .demographics import (
    DEFAULT_DEMOGRAPHICS,
    Demographics,
    any_mapped,
    assign_categories,
    validate_demographics,
)
from .store import definition_sha256

if TYPE_CHECKING:
    from collections.abc import Mapping

#: Columns of the MEDS label schema this version reads.
LABEL_COLUMNS = ("subject_id", "prediction_time", "boolean_value")

#: Optional columns of the MEDS label schema, read when present: durations from each prediction time to the
#: event that settled its label (null for a negative), and to the start and end of its label window.
LABEL_TIMING_COLUMNS = ("time_to_label_event", "time_to_label_window_start", "time_to_label_window_end")

#: Fields of ``metadata/dataset.json`` copied into the ``dataset`` block.
DATASET_FIELDS = ("dataset_name", "dataset_version", "etl_name", "etl_version", "meds_version")

#: The two life events MEDS defines. Neither marks the start of a subject's observed history.
BIRTH_CODE = "MEDS_BIRTH"
DEATH_CODE = "MEDS_DEATH"

#: Version of the cohort document format, separate from the dataset document's ``STATS_SCHEMA_VERSION``.
#: Bumped whenever the meaning of an existing field changes. 2: the document moved into
#: ``meds_summary_stats`` (it was ``meds_cohort_stats``), gained ``kind``, and shares the dataset
#: document's distribution rules.
COHORT_STATS_SCHEMA_VERSION = 2

#: The ``kind`` of a cohort document. Dataset documents have no ``kind``; comparison refuses to mix the two.
KIND = "cohort"

#: Ages at or above this enter every statistic as exactly this value (HIPAA Safe Harbor's "90 or older"),
#: the same top code as dataset documents.
AGE_TOP_CODE = int(AGE_TOP_CODE_YEARS)

#: Lower edges of the age bins after the first, and the label of every bin. Fixed, never data-driven.
AGE_BIN_EDGES = (18, 30, 40, 50, 60, 70, 80, 90)
AGE_BIN_LABELS = ("0-17", "18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89", "90+")

#: Static (null-time) rows are placed here, before everything, so they are in every sample's history.
_STATIC_TIME = datetime.datetime(1700, 1, 1)  # noqa: DTZ001 - MEDS times are timezone-naive

_SECONDS_PER_DAY = 86_400
_DAYS_PER_YEAR = 365.25


class CohortTooSmallError(ValueError):
    """The cohort has fewer subjects than ``min_cohort_size``, so nothing is emitted."""


class MissingDatasetVersionError(ValueError):
    """Neither ``metadata/dataset.json`` nor the caller says which dataset version this is."""


def _label_files(labels: Path) -> list[Path]:
    if labels.is_file():
        return [labels]
    files = sorted(labels.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet label files under {labels}")
    return files


def _read_labels(files: list[Path]) -> pl.DataFrame:
    schema = pl.read_parquet_schema(files[0])
    missing = [c for c in LABEL_COLUMNS if c not in schema]
    if missing:
        raise ValueError(f"Label files lack required columns {missing}; found {sorted(schema)}")
    parts = []
    for fp in files:
        timing = [c for c in LABEL_TIMING_COLUMNS if c in pl.read_parquet_schema(fp)]
        parts.append(pl.read_parquet(fp, columns=[*LABEL_COLUMNS, *timing]))
    # A file without the timing columns contributes nulls to them.
    return pl.concat(parts, how="diagonal_relaxed")


def _raw_cell(frame: pl.DataFrame) -> dict[str, int]:
    """Exact counts for one group of samples.

    Internal only: never emit these without ``privacy``.
    """
    positive = frame.filter(pl.col("boolean_value"))
    negative = frame.filter(~pl.col("boolean_value"))
    return {
        "n_samples": frame.height,
        "n_subjects": frame["subject_id"].n_unique(),
        "n_positive": positive.height,
        "n_negative": negative.height,
        "n_subjects_with_positive": positive["subject_id"].n_unique(),
        "n_subjects_with_negative": negative["subject_id"].n_unique(),
    }


def _cells(frame: pl.DataFrame, key: str) -> dict[str, dict[str, int]]:
    """Exact counts for each value of ``key``.

    Internal only, like ``_raw_cell``.
    """
    return {str(name): _raw_cell(part) for (name,), part in frame.group_by(key)}


def _is_code(code: str) -> pl.Expr:
    return (pl.col("code") == code) | pl.col("code").str.starts_with(f"{code}//")


def _subject_anchors(meds_dir: Path, subject_ids: pl.Series) -> pl.DataFrame | None:
    """Each cohort subject's birth time and first observed event time, or None without data shards.

    The data is scanned lazily and reduced to one row per cohort subject, so memory does not grow with the
    size of the dataset.
    """
    files = sorted((meds_dir / "data").rglob("*.parquet"))
    if not files:
        return None
    is_birth, is_death = _is_code(BIRTH_CODE), _is_code(DEATH_CODE)
    return (
        pl.scan_parquet(files)
        .select("subject_id", "time", "code")
        .filter(pl.col("time").is_not_null())
        .join(pl.LazyFrame({"subject_id": subject_ids}), on="subject_id", how="semi")
        .group_by("subject_id")
        .agg(
            pl.col("time").filter(is_birth).min().alias("birth_time"),
            pl.col("time").filter(~(is_birth | is_death)).min().alias("first_event_time"),
        )
        .collect(engine="streaming")
    )


def _demographic_blocks(
    df: pl.DataFrame, meds_dir: Path, mapping: Demographics, cfg: CohortConfig
) -> dict[str, Any]:
    """One keyed table per mapped attribute.

    Category names come from the mapping, never the data.
    """
    files = sorted((meds_dir / "data").rglob("*.parquet"))
    if not files or not mapping:
        return {attribute: {"present": False} for attribute in mapping}
    subject_codes = (
        pl.scan_parquet(files)
        .select("subject_id", "code")
        .filter(any_mapped(mapping))
        .join(pl.LazyFrame({"subject_id": df["subject_id"].unique()}), on="subject_id", how="semi")
        .unique()
        .collect(engine="streaming")
    )
    assigned = assign_categories(subject_codes, mapping)
    out: dict[str, Any] = {}
    for attribute in mapping:
        category = assigned.filter(pl.col("attribute") == attribute).select(
            "subject_id", pl.col("category").alias("__category")
        )
        framed = df.join(category, on="subject_id", how="left").with_columns(
            pl.col("__category").fill_null(OTHER)
        )
        out[attribute] = {
            "present": True,
            "by_category": keyed_outcome_cells(_cells(framed, "__category"), cfg),
        }
    return out


_VOLUME_COLUMNS = ("n_measurements", "n_events", "n_unique_codes")


class SubjectSpansShardsError(ValueError):
    """A cohort subject has rows in more than one data shard, which MEDS does not allow."""


def _shard_history(shard: Path, samples: pl.DataFrame) -> tuple[pl.DataFrame, pl.Series, int] | None:
    """Per-sample history volume for the cohort subjects of one data shard.

    Returns one row per sample of those subjects with the running counts as of its prediction time, the
    distinct codes in any of those histories, and the number of rows in them (each subject's rows up to their
    last prediction). None if the shard holds no cohort subject.

    The counts are running totals over each subject's time-ordered rows, looked up at each prediction time, so
    the cost does not grow with the number of samples per subject.
    """
    time_dtype = samples.schema["prediction_time"]
    events = (
        pl.scan_parquet(shard)
        .select("subject_id", "time", "code")
        .join(samples.lazy().select("subject_id").unique(), on="subject_id", how="semi")
        .with_columns(pl.col("time").cast(time_dtype).fill_null(pl.lit(_STATIC_TIME).cast(time_dtype)))
        .collect()
    )
    if events.is_empty():
        return None
    samples = samples.join(events.select("subject_id").unique(), on="subject_id", how="semi")

    last = samples.group_by("subject_id").agg(pl.col("prediction_time").max().alias("last"))
    seen = events.join(last, on="subject_id").filter(pl.col("time") <= pl.col("last"))

    running = (
        events.sort("subject_id", "time")
        .with_columns(
            pl.int_range(1, pl.len() + 1).over("subject_id").alias("n_measurements"),
            (pl.col("time") != pl.col("time").shift())
            .fill_null(True)
            .cum_sum()
            .over("subject_id")
            .alias("n_events"),
            pl.col("code").is_first_distinct().cum_sum().over("subject_id").alias("n_unique_codes"),
        )
        .group_by("subject_id", "time")
        .agg(pl.col(_VOLUME_COLUMNS).max())
        .sort("subject_id", "time")
    )
    per_sample = (
        samples.sort("subject_id", "prediction_time")
        .join_asof(
            running,
            left_on="prediction_time",
            right_on="time",
            by="subject_id",
            strategy="backward",
            check_sortedness=False,  # both sides were just sorted by (subject_id, time)
        )
        .select("subject_id", *(pl.col(c).fill_null(0) for c in _VOLUME_COLUMNS))
    )
    return per_sample, seen["code"].unique(), seen.height


def _history_volume(df: pl.DataFrame, meds_dir: Path, cfg: CohortConfig) -> dict[str, Any]:
    """How much data precedes each prediction: the model's input, with nothing from the future.

    A sample's history is its subject's rows timestamped at or before the prediction time, plus
    their static rows. Shards are processed one at a time, since MEDS shards hold disjoint subjects.
    """
    samples = df.filter(pl.col("prediction_time").is_not_null()).select("subject_id", "prediction_time")
    parts, codes, n_measurements = [], [], 0
    for shard in sorted((meds_dir / "data").rglob("*.parquet")):
        result = _shard_history(shard, samples)
        if result is not None:
            parts.append(result[0])
            codes.append(result[1])
            n_measurements += result[2]
    if not parts:
        return {}

    if sum(part["subject_id"].n_unique() for part in parts) != pl.concat(parts)["subject_id"].n_unique():
        raise SubjectSpansShardsError(
            "A cohort subject has rows in more than one data shard; history statistics need each "
            "subject's rows to be in a single shard, as MEDS requires."
        )
    # Samples of subjects with no rows at all have an empty history, not a missing one.
    missing = samples.height - sum(part.height for part in parts)
    per_sample = pl.concat(parts).select(_VOLUME_COLUMNS)
    if missing:
        per_sample = pl.concat(
            [per_sample, pl.DataFrame({c: [0] * missing for c in _VOLUME_COLUMNS})], how="vertical_relaxed"
        )

    n_subjects = samples["subject_id"].n_unique()
    return {
        "per_sample": {
            c: rounded_distribution(per_sample[c], cfg, n_subjects=n_subjects) for c in _VOLUME_COLUMNS
        },
        "n_measurements": round_count(n_measurements, cfg.round_counts),
        # A size of the vocabulary, not a count of people, so it is not rounded.
        "n_unique_codes": pl.concat(codes).n_unique(),
    }


def _temporal_blocks(
    df: pl.DataFrame, meds_dir: Path, cfg: CohortConfig
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """The ``age_at_prediction`` block and the ``days`` of ``history``, plus their quality counters."""
    anchors = _subject_anchors(meds_dir, df["subject_id"].unique())
    if anchors is None:
        return {"present": False}, {"present": False}, {}

    elapsed = pl.col("prediction_time") - pl.col("birth_time")
    since_first = pl.col("prediction_time") - pl.col("first_event_time")
    df = df.join(anchors, on="subject_id", how="left").with_columns(
        (elapsed.dt.total_seconds() / (_SECONDS_PER_DAY * _DAYS_PER_YEAR))
        .clip(upper_bound=AGE_TOP_CODE)
        .alias("age_years"),
        # A first event after the prediction time is no history at all, which is zero days of it.
        (since_first.dt.total_seconds() / _SECONDS_PER_DAY).clip(lower_bound=0).alias("history_days"),
    )

    def _n_subjects(column: str) -> int:
        return df.filter(pl.col(column).is_not_null())["subject_id"].n_unique()

    # The bin index is how many lower edges the age has reached, so each bin is closed on the left.
    bin_index = pl.sum_horizontal([(pl.col("age_years") >= edge).cast(pl.Int8) for edge in AGE_BIN_EDGES])
    binned = df.filter(pl.col("age_years") >= 0).with_columns(
        bin_index.replace_strict(dict(enumerate(AGE_BIN_LABELS)), return_dtype=pl.String).alias("age_bin")
    )
    age = {
        "present": True,
        "top_coded_at": AGE_TOP_CODE,
        **rounded_distribution(df["age_years"], cfg, n_subjects=_n_subjects("age_years")),
        "by_bin": keyed_outcome_cells(_cells(binned, "age_bin"), cfg),
    }
    history = {
        "present": True,
        "days": rounded_distribution(df["history_days"], cfg, n_subjects=_n_subjects("history_days")),
    }
    timed = pl.col("prediction_time").is_not_null()
    quality = {
        "n_samples_without_birth": df.filter(timed & pl.col("birth_time").is_null()).height,
        "n_samples_before_birth": df.filter(pl.col("age_years") < 0).height,
        "n_samples_without_history": df.filter(
            timed
            & (
                pl.col("first_event_time").is_null()
                | (pl.col("first_event_time") > pl.col("prediction_time"))
            )
        ).height,
    }
    return age, history, quality


def _timing_cell(frame: pl.DataFrame, cfg: CohortConfig, show_positive: bool) -> dict[str, Any]:
    """The days to the label event over all of ``frame``'s samples, and over its positives when allowed."""

    def days(part: pl.DataFrame) -> dict[str, Any]:
        part = part.filter(pl.col("days").is_not_null())
        return rounded_distribution(part["days"], cfg, n_subjects=part["subject_id"].n_unique())

    positive = frame.filter(pl.col("boolean_value"))
    return {
        "all": days(frame),
        "positive": days(positive) if show_positive else {"suppressed": True},
    }


def _in_days(column: str) -> pl.Expr:
    return pl.col(column).dt.total_microseconds() / (_SECONDS_PER_DAY * 1_000_000)


def _label_timing(
    df: pl.DataFrame,
    assignment: pl.DataFrame | None,
    by_split: Mapping[str, Any] | None,
    cfg: CohortConfig,
) -> tuple[dict[str, Any], dict[str, int]]:
    """The ``time_to_label_event`` block and its quality counters, from the label files' timing columns.

    A sample's ``days`` is the time from its prediction to the event that settled its label: the label event
    for a positive, the end of its label window for a negative. Positives are summarized only where the
    outcome itself may be shown: in the cohort when ``outcome_reportable``, and in a split only when
    ``by_split`` shows that split's outcome. A split ``by_split`` leaves out is left out here too, so its size
    does not reappear as a distribution's ``n``.
    """
    if not any(c in df.columns for c in LABEL_TIMING_COLUMNS):
        return {"present": False}, {}
    df = df.with_columns(
        pl.col(c).cast(pl.Duration("us")) if c in df.columns else pl.lit(None, pl.Duration("us")).alias(c)
        for c in LABEL_TIMING_COLUMNS
    )
    labeled = df.filter(pl.col("prediction_time").is_not_null() & pl.col("boolean_value").is_not_null())
    frame = labeled.with_columns(
        pl.when(pl.col("boolean_value"))
        .then(_in_days("time_to_label_event"))
        .otherwise(_in_days("time_to_label_window_end"))
        .alias("days"),
        _in_days("time_to_label_window_start").alias("window_start_days"),
        _in_days("time_to_label_window_end").alias("window_end_days"),
    )
    quality = {
        "n_samples_without_label_timing": frame.filter(pl.col("days").is_null()).height,
        "n_samples_with_label_event_before_prediction": frame.filter(pl.col("days") < 0).height,
    }

    def window(column: str) -> dict[str, Any]:
        part = frame.filter(pl.col(column).is_not_null())
        return rounded_distribution(part[column], cfg, n_subjects=part["subject_id"].n_unique())

    block: dict[str, Any] = {
        "present": True,
        "days": _timing_cell(frame, cfg, outcome_reportable(_raw_cell(frame), cfg)),
        "window_start_days": window("window_start_days"),
        "window_end_days": window("window_end_days"),
    }
    if assignment is not None and by_split is not None:
        split_frame = frame.join(assignment, on="subject_id", how="left").with_columns(
            pl.col("split").fill_null(UNASSIGNED)
        )
        block["by_split"] = {
            str(name): _timing_cell(
                part,
                cfg,
                "prevalence" in by_split[str(name)] and outcome_reportable(_raw_cell(part), cfg),
            )
            for (name,), part in sorted(split_frame.group_by("split"), key=lambda kv: str(kv[0][0]))
            if str(name) in by_split
        }
    return block, quality


#: The ``counts`` field that, with ``PER_SUBJECT_MEASURES``, mirrors the dataset document.
DEATH_COUNT = "n_subjects_with_death"


def _dataset_measures(
    df: pl.DataFrame, meds_dir: Path, cfg: CohortConfig
) -> tuple[dict[str, Any], dict[str, int]]:
    """The dataset document's ``per_subject`` measures and death count, over the cohort's subjects.

    They are computed by the dataset extractor's own query (``extract.subject_profile``), so a cohort
    and its dataset are described with the same definitions and can be set side by side.

    Both are withheld when the dataset has between 1 and ``min_cell_size - 1`` subjects outside the
    cohort: the dataset document publishes the same measures over every subject, so subtracting the
    cohort's from it would describe that handful of people.

    Returns:
        The measures (empty without data shards) and the death count to report (empty when there is
        none to report; a withheld count is ``-1``).
    """
    result = subject_profile(meds_dir, df["subject_id"])
    if result is None:
        return {}, {}
    profile, n_dataset = result
    if 0 < n_dataset - profile.height < cfg.min_cell_size:
        return {name: {"suppressed": True} for name in PER_SUBJECT_MEASURES}, {DEATH_COUNT: -1}
    measures = _per_subject_block(profile, cfg, rounded_distribution)
    return measures, {DEATH_COUNT: int(profile["has_death"].fill_null(False).sum())}


def _provenance(
    meds_dir: Path, dataset_version: str | None, task_config: Path | None, task_name: str | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The ``dataset`` block (from ``metadata/dataset.json``) and the ``task`` block."""
    dataset_fp = meds_dir / "metadata" / "dataset.json"
    _, recorded = _read_dataset_metadata(meds_dir)
    dataset: dict[str, Any] = {k: recorded.get(k) for k in DATASET_FIELDS}
    if dataset_version is not None:
        dataset["dataset_version"] = dataset_version
    if not dataset["dataset_version"]:
        raise MissingDatasetVersionError(
            f"{dataset_fp} has no dataset_version; pass dataset_version explicitly (--dataset-version)."
        )
    dataset["dataset_version"] = str(dataset["dataset_version"])

    task: dict[str, Any] = {"name": task_name}
    if task_config is not None:
        task["config_sha256"] = hashlib.sha256(Path(task_config).read_bytes()).hexdigest()
        task["definition_sha256"] = definition_sha256(task_config)
        if task_name is None:
            task["name"] = Path(task_config).stem
    return dataset, task


def extract_cohort_stats(
    labels: str | Path,
    meds_dir: str | Path,
    cfg: CohortConfig | None = None,
    *,
    dataset_version: str | None = None,
    task_config: str | Path | None = None,
    task_name: str | None = None,
    demographics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarizes a cohort as a JSON-serializable document of suppressed, rounded aggregates.

    Args:
        labels: A directory of MEDS label parquet files (searched recursively), or one such file. Their
            optional label timing columns (``time_to_label_event``, ``time_to_label_window_start``,
            ``time_to_label_window_end``), when present, fill ``time_to_label_event``.
        meds_dir: The MEDS dataset root the labels were extracted from. Its
            ``metadata/subject_splits.parquet`` assigns splits, its ``metadata/dataset.json``
            supplies provenance, and its ``data`` shards give each subject's birth and first event,
            from which age and history at prediction time are measured.
        cfg: Suppression and rounding thresholds; the defaults if omitted.
        dataset_version: Overrides (or supplies) the dataset version from ``dataset.json``.
        task_config: The task definition file, e.g. an ACES task YAML. Only its sha256 is recorded,
            since its predicates name dataset codes.
        task_name: A name for the task; defaults to the task config's file stem.
        demographics: ``{attribute: {category: codes}}``, e.g. ``{"sex": {"F": ["GENDER//F"]}}``,
            where codes are given as in an ACES predicate. Each attribute gets a table by category.
            Subjects with no mapped code, or with codes for two categories, are pooled under
            ``<other>``. The codes are never written out. If omitted, sex is read with the
            predicates MEDS-DEV tasks use; pass ``{}`` for no demographics at all.

    Raises:
        CohortTooSmallError: The cohort has fewer than ``cfg.min_cohort_size`` subjects.
        MissingDatasetVersionError: No dataset version is available.
        SubjectSpansShardsError: A cohort subject has rows in more than one data shard.

    Examples:
        >>> import tempfile
        >>> from datetime import datetime
        >>> def build(root, n_subjects, positive_every):
        ...     ids = [9_000_000 + i for i in range(n_subjects)]
        ...     (root / "labels").mkdir()
        ...     (root / "meds" / "metadata").mkdir(parents=True)
        ...     pl.DataFrame({
        ...         "subject_id": ids,
        ...         "prediction_time": [datetime(2015, 1, 1)] * n_subjects,
        ...         "boolean_value": [i % positive_every == 0 for i in range(n_subjects)],
        ...     }).write_parquet(root / "labels" / "0.parquet")
        ...     pl.DataFrame({
        ...         "subject_id": ids, "split": ["train" if i % 4 else "held_out" for i in range(n_subjects)],
        ...     }).write_parquet(root / "meds" / "metadata" / "subject_splits.parquet")
        ...     (root / "meds" / "metadata" / "dataset.json").write_text(
        ...         '{"dataset_name": "demo", "dataset_version": "1.0"}')
        ...     return root / "labels", root / "meds"

        >>> with tempfile.TemporaryDirectory() as d:
        ...     stats = extract_cohort_stats(*build(Path(d), 400, 5))
        >>> stats["counts"]
        {'n_samples': 400, 'n_subjects': 400, 'n_positive': 80, 'prevalence': 0.2,
         'n_subjects_with_positive': 80, 'subject_prevalence': 0.2, 'n_null_labels': 0}
        >>> stats["splits"]["by_split"]
        {'held_out': {'n_samples': 100, 'n_subjects': 100, 'n_positive': 20, 'prevalence': 0.2},
         'train': {'n_samples': 300, 'n_subjects': 300, 'n_positive': 60, 'prevalence': 0.2}}
        >>> stats["dataset"]["dataset_version"], stats["layout"]["n_label_shards"]
        ('1.0', 1)

        All 400 samples fall in one year, so the year table is a single cell:

        >>> stats["time"]["by_year"]
        {'2015': {'n_samples': 400, 'n_subjects': 400, 'n_positive': 80, 'prevalence': 0.2}}

        This root has no ``data`` shards, so there is no birth or first event to measure from:

        >>> stats["age_at_prediction"], stats["history"]
        ({'present': False}, {'present': False})

        A cohort too small to describe safely is refused outright:

        >>> with tempfile.TemporaryDirectory() as d:
        ...     extract_cohort_stats(*build(Path(d), 12, 5))
        Traceback (most recent call last):
            ...
        meds_summary_stats.cohort.extract.CohortTooSmallError: The cohort has fewer than 20 subjects
        (min_cohort_size); no statistics are emitted.
    """
    cfg = cfg or CohortConfig()
    mapping = validate_demographics(DEFAULT_DEMOGRAPHICS if demographics is None else demographics)
    labels, meds_dir = Path(labels), Path(meds_dir)
    dataset, task = _provenance(
        meds_dir, dataset_version, Path(task_config) if task_config else None, task_name
    )

    files = _label_files(labels)
    df = _read_labels(files)
    whole = _raw_cell(df)
    if whole["n_subjects"] < cfg.min_cohort_size:
        raise CohortTooSmallError(
            f"The cohort has fewer than {cfg.min_cohort_size} subjects (min_cohort_size); "
            "no statistics are emitted."
        )

    counts = outcome_cell(whole, cfg)
    if outcome_reportable(whole, cfg):
        with_positive = round_count(whole["n_subjects_with_positive"], cfg.round_counts)
        counts["n_subjects_with_positive"] = with_positive
        counts["subject_prevalence"] = round(with_positive / counts["n_subjects"], 4)
    measures, deaths = _dataset_measures(df, meds_dir, cfg)
    withheld = [name for name, value in deaths.items() if value < 0]
    counts.update(
        small_counts(
            {
                "n_null_labels": df["boolean_value"].null_count(),
                **{name: value for name, value in deaths.items() if value >= 0},
            },
            cfg,
        )
    )
    if withheld:
        counts[SUPPRESSED] = sorted([*counts.get(SUPPRESSED, []), *withheld])

    splits_fp = meds_dir / "metadata" / "subject_splits.parquet"
    splits: dict[str, Any] = {"present": splits_fp.is_file()}
    assignment = None
    if splits["present"]:
        assignment = pl.read_parquet(splits_fp, columns=["subject_id", "split"]).unique("subject_id")
        by_split = df.join(assignment, on="subject_id", how="left").with_columns(
            pl.col("split").fill_null(UNASSIGNED)
        )
        splits["by_split"] = keyed_outcome_cells(_cells(by_split, "split"), cfg)

    by_year = df.filter(pl.col("prediction_time").is_not_null()).with_columns(
        pl.col("prediction_time").dt.year().cast(pl.String).alias("year")
    )
    age, history, temporal_quality = _temporal_blocks(df, meds_dir, cfg)
    if history["present"]:
        history.update(_history_volume(df, meds_dir, cfg))

    timing, timing_quality = _label_timing(df, assignment, splits.get("by_split"), cfg)

    per_subject = df.group_by("subject_id").agg(pl.len().alias("n_samples"))
    duplicates = df.height - df.select("subject_id", "prediction_time").n_unique()

    return {
        "kind": KIND,
        "stats_schema_version": COHORT_STATS_SCHEMA_VERSION,
        "meds_summary_stats_version": __version__,
        "extracted_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "config": cfg.to_dict(),
        "dataset": dataset,
        "task": task,
        "counts": counts,
        "splits": splits,
        "per_subject": {"n_samples": rounded_distribution(per_subject["n_samples"], cfg), **measures},
        "age_at_prediction": age,
        "history": history,
        "time_to_label_event": timing,
        "time": {"by_year": keyed_outcome_cells(_cells(by_year, "year"), cfg)},
        "demographics": _demographic_blocks(df, meds_dir, mapping, cfg),
        "quality": small_counts(
            {
                "n_duplicate_samples": duplicates,
                "n_null_prediction_time": df["prediction_time"].null_count(),
                **temporal_quality,
                **timing_quality,
            },
            cfg,
        ),
        "layout": {
            "n_label_shards": len(files),
            "label_columns": {name: str(dtype) for name, dtype in sorted(df.schema.items())},
        },
    }


def write_cohort_stats(stats: dict[str, Any], out_path: str | Path) -> Path:
    """Writes a stats document as canonical JSON (sorted keys, trailing newline), for clean diffs."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return out_path


def read_cohort_stats(path: str | Path) -> dict[str, Any]:
    """Reads a cohort document, refusing a dataset document or one written under another schema version.

    Examples:
        >>> import tempfile
        >>> doc = {"kind": "cohort", "stats_schema_version": COHORT_STATS_SCHEMA_VERSION, "counts": {}}
        >>> with tempfile.TemporaryDirectory() as d:
        ...     fp = write_cohort_stats(doc, Path(d) / "a" / "s.json")
        ...     read_cohort_stats(fp) == doc
        True
        >>> with tempfile.TemporaryDirectory() as d:
        ...     fp = write_cohort_stats({**doc, "stats_schema_version": 1}, Path(d) / "s.json")
        ...     read_cohort_stats(fp)
        Traceback (most recent call last):
            ...
        ValueError: .../s.json has stats_schema_version 1; this build understands 2
        >>> with tempfile.TemporaryDirectory() as d:
        ...     fp = write_cohort_stats({"stats_schema_version": 3}, Path(d) / "s.json")
        ...     read_cohort_stats(fp)
        Traceback (most recent call last):
            ...
        ValueError: .../s.json is not a cohort stats document (kind None); read it with read_summary_stats
    """
    path = Path(path)
    stats = json.loads(path.read_text())
    if not isinstance(stats, dict) or stats.get("kind") != KIND:
        kind = stats.get("kind") if isinstance(stats, dict) else None
        raise ValueError(
            f"{path} is not a cohort stats document (kind {kind}); read it with read_summary_stats"
        )
    found = stats.get("stats_schema_version")
    if found != COHORT_STATS_SCHEMA_VERSION:
        raise ValueError(
            f"{path} has stats_schema_version {found}; this build understands {COHORT_STATS_SCHEMA_VERSION}"
        )
    return stats
