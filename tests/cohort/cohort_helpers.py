"""Synthetic cohorts for the cohort tests.

No real data is ever used here.
"""

from __future__ import annotations

import bisect
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

#: Far above any count the tests produce, so an ID in the output cannot be mistaken for a count.
ID_OFFSET = 9_000_000_000

AGE_EDGES = (18, 30, 40, 50, 60, 70, 80, 90)
AGE_LABELS = ("0-17", "18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89", "90+")


def age_bin(age_years: float) -> str:
    """The expected bin label, written independently of the package's own binning."""
    return AGE_LABELS[bisect.bisect_right(AGE_EDGES, age_years)]


def build_cohort(
    root: Path,
    n_subjects: int = 600,
    prevalence: float = 0.1,
    max_samples: int = 4,
    split_weights: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
    dataset_version: str | None = "1.0",
    max_age: float = 100.0,
    rare_sex: float = 0.03,
) -> tuple[Path, Path, pl.DataFrame]:
    """Writes a labels directory and a minimal MEDS root; returns both and the joined raw rows.

    The raw frame carries each sample's split, the subject's sex, birth time, and first event
    time, plus brute-force counts of each sample's history (``hist_*``) and of the cohort's
    footprint, so tests can compute the truth without going through the package. Sex is recorded as a
    static ``SEX//F``, ``SEX//M`` or (with probability ``rare_sex``) ``SEX//X`` row.
    """
    rng = random.Random(seed)
    labels_dir, meds_dir = root / "labels", root / "meds"
    (meds_dir / "metadata").mkdir(parents=True)

    names = ("train", "tuning", "held_out")
    subjects = [ID_OFFSET + i for i in range(n_subjects)]
    split_of = {s: rng.choices(names, split_weights)[0] for s in subjects}
    birth_of = {s: datetime(2015, 1, 1) - timedelta(days=rng.uniform(0, max_age) * 365.25) for s in subjects}
    first_of = {s: datetime(2014, 12, 31) - timedelta(days=rng.randrange(400)) for s in subjects}
    # A separate stream, so adding sex did not change any other draw for a given seed.
    sex_rng = random.Random(f"sex-{seed}")
    sex_of = {s: "X" if sex_rng.random() < rare_sex else sex_rng.choice("FM") for s in subjects}
    raw = pl.DataFrame(
        [
            {
                "subject_id": s,
                "sex": sex_of[s],
                "prediction_time": datetime(2015, 1, 1) + timedelta(days=rng.randrange(2000), hours=k),
                "boolean_value": rng.random() < prevalence,
                "split": split_of[s],
                "birth_time": birth_of[s],
                "first_event_time": first_of[s],
            }
            for s in subjects
            for k in range(rng.randint(1, max_samples))
        ]
    )

    # Each subject's rows as (time, code); a time of None is a static row. A separate stream again.
    event_rng = random.Random(f"events-{seed}")
    rows_of = {
        s: [
            (None, "EYE_COLOR//BROWN"),
            (None, f"SEX//{sex_of[s]}"),
            (birth_of[s], "MEDS_BIRTH"),
            (first_of[s], "LAB//A"),
            *(
                (
                    datetime(2015, 1, 1)
                    + timedelta(days=event_rng.randrange(2200), hours=event_rng.randrange(3)),
                    event_rng.choice(("LAB//C", "LAB//D", "MED//E")),
                )
                for _ in range(event_rng.randrange(8))
            ),
            (datetime(2021, 6, 1), "LAB//B"),
            (datetime(2022, 1, 1), "MEDS_DEATH"),
        ]
        for s in subjects
    }

    def history(subject: int, prediction_time: datetime) -> list[tuple[datetime | None, str]]:
        return [(t, c) for t, c in rows_of[subject] if t is None or t <= prediction_time]

    histories = [history(s, t) for s, t in raw.select("subject_id", "prediction_time").iter_rows()]
    last_of = dict(raw.group_by("subject_id").agg(pl.col("prediction_time").max()).iter_rows())
    raw = raw.with_columns(
        pl.Series("hist_n_measurements", [len(h) for h in histories]),
        pl.Series("hist_n_events", [len({t for t, _ in h}) for h in histories]),
        pl.Series("hist_n_unique_codes", [len({c for _, c in h}) for h in histories]),
        # The same two numbers on every row: what the cohort as a whole can see.
        pl.lit(sum(len(history(s, last_of[s])) for s in subjects)).alias("footprint_n_measurements"),
        pl.lit(len({c for s in subjects for _, c in history(s, last_of[s])})).alias("footprint_n_codes"),
    )

    events = pl.DataFrame(
        [
            {"subject_id": s, "time": t, "code": c, "split": split_of[s]}
            for s in subjects
            for t, c in rows_of[s]
        ],
        schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String, "split": pl.String},
    )
    for name in names:
        part = raw.filter(pl.col("split") == name)
        if part.height:
            (labels_dir / name).mkdir(parents=True, exist_ok=True)
            part.select("subject_id", "prediction_time", "boolean_value").write_parquet(
                labels_dir / name / "0.parquet"
            )
            (meds_dir / "data" / name).mkdir(parents=True, exist_ok=True)
            events.filter(pl.col("split") == name).drop("split").write_parquet(
                meds_dir / "data" / name / "0.parquet"
            )
    pl.DataFrame({"subject_id": subjects, "split": [split_of[s] for s in subjects]}).write_parquet(
        meds_dir / "metadata" / "subject_splits.parquet"
    )
    dataset = {"dataset_name": "synthetic", "etl_name": "tests", "etl_version": "0", "meds_version": "0.4.1"}
    if dataset_version is not None:
        dataset["dataset_version"] = dataset_version
    (meds_dir / "metadata" / "dataset.json").write_text(json.dumps(dataset))

    age = (pl.col("prediction_time") - pl.col("birth_time")).dt.total_seconds() / (86_400 * 365.25)
    history = (pl.col("prediction_time") - pl.col("first_event_time")).dt.total_seconds() / 86_400
    raw = raw.with_columns(age.clip(upper_bound=90).alias("age_years"), history.alias("history_days"))
    raw = raw.with_columns(
        pl.col("age_years").map_elements(age_bin, return_dtype=pl.String).alias("age_bin"),
        pl.col("prediction_time").dt.year().cast(pl.String).alias("year"),
    )
    return labels_dir, meds_dir, raw


def truth_cells(raw: pl.DataFrame, key: str) -> dict[str, tuple[int, int, int]]:
    """For each value of ``key``: distinct subjects, and those with a positive / a negative sample."""
    return {
        name: (
            part["subject_id"].n_unique(),
            part.filter(pl.col("boolean_value"))["subject_id"].n_unique(),
            part.filter(~pl.col("boolean_value"))["subject_id"].n_unique(),
        )
        for (name,), part in raw.group_by(key)
    }
