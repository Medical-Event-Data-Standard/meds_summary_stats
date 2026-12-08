"""Disclosure-control primitives shared by dataset and cohort extraction.

Every number either extractor emits passes through one of these. The rounding and gating rules are
the privacy contract of ``meds_summary_stats`` (see ``AGENTS.md``); the cohort-only rules (outcome
floors, rounded counts, secondary suppression) build on them further down.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

# ExtractConfig is imported at runtime because the doctests below build configs with it.
from .config import SUPPRESSED, CohortConfig, ExtractConfig

if TYPE_CHECKING:
    from collections.abc import Mapping

    import polars as pl


def round_sig(value: float | None, sig_digits: int = 6) -> float | None:
    """Round a float to a fixed number of significant digits, passing through null and non-finite.

    Emitted floats are rounded so that irrelevant last-bit jitter -- which varies with shard count and
    thread scheduling -- does not show up as a diff.

    Examples:
        >>> round_sig(123.4567891), round_sig(0.000123456789), round_sig(0.0)
        (123.457, 0.000123457, 0.0)
        >>> round_sig(None) is None
        True
        >>> round_sig(float("nan"))
        nan
    """
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or value == 0:
        return value
    return round(value, sig_digits - 1 - math.floor(math.log10(abs(value))))


def quantile_key(q: float) -> str:
    """Render a quantile as its stats-document key.

    Percentile spelling rather than the raw fraction, because a key of ``0.5`` would contain the
    path separator and force escaping into every policy rule and every report line that mentions a
    quantile. Fractional percentiles use an underscore for the same reason.

    Examples:
        >>> [quantile_key(q) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)]
        ['p1', 'p5', 'p25', 'p50', 'p75', 'p95', 'p99']
        >>> [quantile_key(q) for q in (0.001, 0.999, 0.125)]
        ['p0_1', 'p99_9', 'p12_5']

        No key contains a path separator, at any precision:

        >>> any("." in quantile_key(q) for q in (0.001, 0.0125, 0.5, 0.9999))
        False
    """
    return f"p{q * 100:g}".replace(".", "_")


def reportable_quantiles(n: int, cfg: ExtractConfig | CohortConfig) -> tuple[float, ...]:
    """The configured quantiles that leave at least ``cfg.min_numeric_cell_size`` values beyond them.

    Every quantile in the document is computed with linear interpolation, which places quantile
    ``q`` at position ``(n - 1) * q`` in the sorted values and mixes the two values either side of
    it. Near the tail of a small sample, both of those can be the extremes: at ``n = 20``, ``p95``
    and ``p99`` both lie between the second-largest and the largest value, and two linear
    equations in two unknowns give the maximum back exactly. That would defeat the point of
    reporting quantiles instead of a ``max``.

    Keeping the extremes themselves out is not enough. At ``n = 101``, ``p99`` falls exactly on the
    second-largest value: one subject's value, with a single subject beyond it. So a quantile is
    reported only if at least ``k = cfg.min_numeric_cell_size`` values lie strictly below the lower
    value it mixes and at least ``k`` strictly above the upper one, i.e. if its position is at least
    ``k`` and at most ``n - 1 - k``. This is the same floor that governs every other cell, applied
    to the tail a quantile describes; no change to the ``k`` smallest or ``k`` largest values can
    move a reported quantile. The check is the same floating-point product polars uses to place the
    quantile, so the two cannot disagree at a boundary such as ``p5`` at ``n = 401``, which falls
    exactly on the 21st value.

    Below ``cfg.min_numeric_cell_size`` values nothing is reportable at all.

    Args:
        n: The number of values the quantiles would be computed over.
        cfg: Supplies the suppression floor and the configured quantiles.

    Returns:
        The reportable subset of ``cfg.quantiles``, in order.

    Examples:
        With the default quantiles and floor of 20, every quantile needs twenty values beyond it on
        each side. The median needs 41 values, the quartiles 81, ``p5`` and ``p95`` 401, and ``p1``
        and ``p99`` 2,001:

        >>> cfg = ExtractConfig()
        >>> cfg.quantiles, cfg.min_numeric_cell_size
        ((0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99), 20)
        >>> reportable_quantiles(40, cfg), reportable_quantiles(41, cfg)
        ((), (0.5,))
        >>> reportable_quantiles(81, cfg)
        (0.25, 0.5, 0.75)
        >>> reportable_quantiles(400, cfg) == reportable_quantiles(81, cfg)
        True
        >>> reportable_quantiles(401, cfg)
        (0.05, 0.25, 0.5, 0.75, 0.95)
        >>> reportable_quantiles(2000, cfg) == reportable_quantiles(401, cfg)
        True
        >>> reportable_quantiles(2001, cfg) == cfg.quantiles
        True

        With the floor lowered to 1, only the extremes themselves are kept out. Even the median of
        two values is their midpoint, a mix of both extremes, so it is withheld; three values are
        the fewest that leave a median to report:

        >>> low = ExtractConfig(min_numeric_cell_size=1, quantiles=(0.25, 0.5, 0.75))
        >>> [reportable_quantiles(n, low) for n in (1, 2, 3, 4, 5)]
        [(), (), (0.5,), (0.5,), (0.25, 0.5, 0.75)]
    """
    k = cfg.min_numeric_cell_size
    if n < k:
        return ()
    k = max(k, 1)
    return tuple(q for q in cfg.quantiles if k <= (n - 1) * q <= n - 1 - k)


def round_moments(mean: float | None, std: float | None, n: int) -> tuple[float | None, float | None]:
    """Round a mean and standard deviation so that differencing two documents gives back no value.

    If an ETL adds or drops one subject between two committed baselines, the two means give that
    subject's value back as ``x = n_after * mean_after - n_before * mean_before``, and the two
    standard deviations give back ``(x - mean_before) ** 2``. With six significant digits that is
    exact to a fraction of a unit.

    So both are rounded to the smallest power of ten that is at least ``std / n``. Multiplied back
    up by ``n``, a rounding step of that size is at least one standard deviation, so the differenced
    value is no sharper than the spread of the population it came from. The step is far below the
    standard error ``std / sqrt(n)``, so it costs nothing a comparison could detect. Rounding to
    :func:`round_sig`'s six significant digits is applied on top, so large samples are never
    reported more finely than before.

    With no spread (``std`` of 0, or a single value) there is nothing to protect beyond what the
    count already says -- every value equals the mean -- and only :func:`round_sig` applies.

    Args:
        mean: The raw mean.
        std: The raw sample standard deviation.
        n: The number of values both were computed over.

    Returns:
        The rounded ``(mean, std)``.

    Examples:
        Twenty ages with a spread of about 18 years get a step of 1 year, so one subject more or
        less cannot be located more finely than 20 years:

        >>> round_moments(67.19523, 18.2875, 20)
        (67.0, 18.0)

        At 2,788 subjects the step is 0.01 years, and at 364,627 it is 0.0001:

        >>> round_moments(67.19523, 18.2875, 2788)
        (67.2, 18.29)
        >>> round_moments(50.24487, 21.31502, 364_627)
        (50.2449, 21.315)

        A step coarser than the units digit rounds to a multiple of it:

        >>> round_moments(123.4, 1500.0, 20)
        (100.0, 1500.0)

        Below ten values the step can exceed the standard deviation itself, which then rounds to 0
        or to the step. That only happens with ``min_numeric_cell_size`` lowered below its default
        of 20; from 20 values on, the step is less than half the standard deviation.

        >>> round_moments(6.25, 4.59619, 2)
        (10.0, 0.0)

        Without spread, or without values, only the significant-digit rounding applies:

        >>> round_moments(3.14159265, 0.0, 50), round_moments(None, None, 0)
        ((3.14159, 0.0), (None, None))
    """
    if mean is None or std is None or n < 1 or not math.isfinite(std) or std <= 0:
        return round_sig(mean), round_sig(std)
    digits = -math.ceil(math.log10(std / n))
    return round_sig(round(float(mean), digits)), round_sig(round(float(std), digits))


def distribution(
    series: pl.Series, cfg: ExtractConfig | CohortConfig, n_subjects: int | None = None
) -> dict[str, Any]:
    """Summarize a numeric series as counts, moments, and quantiles.

    Below ``cfg.min_numeric_cell_size`` non-null values, only the count is emitted: quantiles over a
    handful of observations are close to reporting the observations themselves. Above it, a
    quantile with fewer than ``cfg.min_numeric_cell_size`` values beyond it on either side is left
    out of ``quantiles`` (see :func:`reportable_quantiles`), so small samples report fewer
    quantiles than large ones. The mean and standard deviation are rounded so that two documents
    differing by one value cannot be differenced into it (see :func:`round_moments`).

    Args:
        series: The values to summarize. Nulls are excluded from every statistic.
        n_subjects: The number of distinct subjects behind ``series``, when a subject can contribute
            more than one value (as in a cohort, where a subject has a value per prediction). The floor,
            the moment rounding and the quantile gating then use the smaller of the two counts.
            ``None``, the default, counts values only.
        cfg: Supplies the suppression floor and the quantiles to report.

    Returns:
        A dict with ``n`` and, when not suppressed, ``mean``, ``std``, and ``quantiles``. The
        ``quantiles`` key is present whenever the summary is not suppressed, so the document's shape
        depends only on the floor; it is an empty mapping when no configured quantile can be
        reported at this ``n``.

    Examples:
        With a floor of 3, the median of seven values has three on each side and is reported. The
        standard deviation of 2.16 over seven values is rounded to a step of 1:

        >>> cfg = ExtractConfig(min_numeric_cell_size=3, quantiles=(0.5,))
        >>> distribution(pl.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, None]), cfg)
        {'n': 7, 'mean': 4.0, 'std': 2.0, 'quantiles': {'p50': 4.0}}

        The tails are withheld until the sample is large enough that twenty values lie beyond them.
        With the default quantiles at 81 values, the quartiles are reported but nothing nearer the
        tails, so a record of 3,652 days among eighty of under a month cannot be read back out:

        >>> spans = pl.Series([10 + 0.25 * i for i in range(80)] + [3652.75])
        >>> distribution(spans, ExtractConfig())["quantiles"]
        {'p25': 15.0, 'p50': 20.0, 'p75': 25.0}

        When no quantile can be reported, the mapping is empty rather than absent:

        >>> distribution(pl.Series([1.0, 2.0]), ExtractConfig(min_numeric_cell_size=2, quantiles=(0.5,)))
        {'n': 2, 'mean': 2.0, 'std': 1.0, 'quantiles': {}}

        Below the floor, the summary collapses to a bare count plus an explicit marker, so a reader
        can tell "suppressed" from "absent":

        >>> distribution(pl.Series([1.0, 2.0]), cfg)
        {'n': 2, 'suppressed': True}

        An all-null series is reported as empty rather than as a wall of nulls:

        >>> distribution(pl.Series([None, None], dtype=pl.Float64), cfg)
        {'n': 0, 'suppressed': True}

        The summary depends only on the values, not on their order or on how they are laid out in
        memory. Floating-point sums do depend on both. Without sorting, the standard deviation of a
        hundred copies of 4/3, which is zero in exact arithmetic, comes out as 4e-16 or 7e-16
        depending on how the series is split:

        >>> same = [4 / 3] * 100
        >>> split = pl.concat([pl.Series(same[:37]), pl.Series(same[37:])], rechunk=False)
        >>> distribution(pl.Series(same), cfg) == distribution(split, cfg)
        True

        The same 101 values from only 50 subjects support the median but not the quartiles:

        >>> cohort = CohortConfig(round_counts=1)
        >>> distribution(pl.Series([float(i) for i in range(1, 102)]), cohort, n_subjects=50)["quantiles"]
        {'p50': 51.0}
    """
    # The per-subject and per-code frames come out of group-bys and chunk concatenation in no fixed
    # order. Sorting first means the same values always give the same document, which the
    # comparison relies on.
    series = series.drop_nulls().sort()
    n = series.len()
    # When a subject can contribute several values, the floors count the smaller of values and subjects.
    effective = n if n_subjects is None else min(n, n_subjects)
    if effective < cfg.min_numeric_cell_size:
        return {"n": n, "suppressed": True}
    mean, std = round_moments(series.mean(), series.std(), effective)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "quantiles": {
            quantile_key(q): round_sig(series.quantile(q, "linear"))
            for q in reportable_quantiles(effective, cfg)
        },
    }


def suppress_keyed(
    rows: list[dict[str, Any]],
    key: str,
    cfg: ExtractConfig,
    sum_fields: tuple[str, ...],
    count_name: str,
) -> dict[str, Any]:
    """Drop keyed entries backed by too few subjects, rolling them into a single aggregate.

    The suppressed entries' keys are never emitted -- only how many there were and their pooled
    volume. Pooled subject counts are deliberately omitted, because summing distinct-subject counts
    across keys double-counts and would read as a larger cohort than exists.

    Args:
        rows: One dict per keyed entry. Each must carry ``key`` and ``n_subjects``.
        key: The field naming the entry.
        cfg: Supplies ``min_cell_size``.
        sum_fields: Numeric fields to total across suppressed entries.
        count_name: Name for the count of suppressed entries in the rollup.

    Returns:
        A mapping from surviving key to its stats, plus a ``<suppressed>`` entry when anything was
        dropped.

    Examples:
        >>> from pprint import pprint
        >>> cfg = ExtractConfig(min_cell_size=10)
        >>> rows = [
        ...     {"split": "train", "n_subjects": 800, "n_measurements": 9000},
        ...     {"split": "tuning", "n_subjects": 100, "n_measurements": 1000},
        ...     {"split": "pilot", "n_subjects": 3, "n_measurements": 40},
        ... ]
        >>> pprint(suppress_keyed(rows, "split", cfg, ("n_measurements",), "n_splits"))
        {'<suppressed>': {'n_measurements': 40, 'n_splits': 1},
         'train': {'n_measurements': 9000, 'n_subjects': 800},
         'tuning': {'n_measurements': 1000, 'n_subjects': 100}}

        With nothing below the floor, no rollup entry is emitted at all:

        >>> pprint(suppress_keyed(rows[:2], "split", cfg, ("n_measurements",), "n_splits"))
        {'train': {'n_measurements': 9000, 'n_subjects': 800},
         'tuning': {'n_measurements': 1000, 'n_subjects': 100}}

        A key colliding with the sentinel would make the rollup ambiguous, so it is rejected:

        >>> suppress_keyed([{"split": SUPPRESSED, "n_subjects": 99}], "split", cfg, (), "n_splits")
        Traceback (most recent call last):
            ...
        ValueError: Key '<suppressed>' collides with the suppression sentinel
    """
    kept: dict[str, Any] = {}
    rollup: dict[str, Any] = {count_name: 0, **dict.fromkeys(sum_fields, 0)}
    n_suppressed = 0

    for row in rows:
        name = row[key]
        if name == SUPPRESSED:
            raise ValueError(f"Key {SUPPRESSED!r} collides with the suppression sentinel")
        if (row.get("n_subjects") or 0) < cfg.min_cell_size:
            n_suppressed += 1
            for field in sum_fields:
                rollup[field] += row.get(field) or 0
            continue
        kept[name] = {k: v for k, v in sorted(row.items()) if k != key}

    if n_suppressed:
        rollup[count_name] = n_suppressed
        kept[SUPPRESSED] = dict(sorted(rollup.items()))
    return dict(sorted(kept.items()))


# Cohort rules. A cohort document publishes an outcome and totals over every table, so on top of the
# rules above it rounds every count, withholds small outcomes and small single counts, and hides further
# cells until the hidden ones cannot be recovered from the totals.


def round_count(n: int, base: int) -> int:
    """Rounds a count to the nearest multiple of ``base`` (halves round up).

    Examples:
        >>> round_count(1279, 5), round_count(132, 5), round_count(132, 1)
        (1280, 130, 132)
        >>> round_count(2, 5), round_count(3, 5)
        (0, 5)
    """
    if base <= 1:
        return int(n)
    return int(base * math.floor(n / base + 0.5))


def small_counts(values: Mapping[str, int], cfg: CohortConfig) -> dict[str, Any]:
    """Renders single counts that stand outside any table, withholding the small ones.

    A count from 1 to ``min_cell_size - 1`` is a handful of people (e.g. "3 samples have no birth
    date"), so it is replaced by its name in a ``<suppressed>`` list. Zero is reported: it describes
    nobody. The others are rounded like every count.

    Examples:
        >>> counts = {"n_duplicate_samples": 0, "n_samples_without_birth": 3, "n_null": 240}
        >>> small_counts(counts, CohortConfig())
        {'n_duplicate_samples': 0, 'n_null': 240, '<suppressed>': ['n_samples_without_birth']}
        >>> small_counts({"n_samples_without_birth": 3}, CohortConfig(min_cell_size=1, round_counts=1))
        {'n_samples_without_birth': 3}
    """
    out: dict[str, Any] = {}
    hidden = []
    for name, value in values.items():
        if 0 < value < cfg.min_cell_size:
            hidden.append(name)
        else:
            out[name] = round_count(value, cfg.round_counts)
    if hidden:
        out[SUPPRESSED] = sorted(hidden)
    return out


def rounded_distribution(
    series: pl.Series, cfg: CohortConfig, n_subjects: int | None = None
) -> dict[str, Any]:
    """A :func:`distribution` for a cohort document: its count rounded, and nothing at all below the floor.

    Cohort documents publish totals of rounded counts, so the exact ``n`` of a summary would undo the
    rounding, and the ``n`` of a suppressed one would be a small count in plain sight.

    Examples:
        >>> values = pl.Series([float(i) for i in range(1, 102)])
        >>> rounded_distribution(values, CohortConfig())
        {'n': 100, 'mean': 51.0, 'std': 29.0, 'quantiles': {'p25': 26.0, 'p50': 51.0, 'p75': 76.0}}
        >>> rounded_distribution(pl.Series([1.0, 2.0]), CohortConfig())
        {'suppressed': True}
    """
    out = distribution(series, cfg, n_subjects=n_subjects)
    if out.get("suppressed"):
        return {"suppressed": True}
    return {**out, "n": round_count(out["n"], cfg.round_counts)}


def with_secondary(hidden: set[str], sizes: Mapping[str, tuple[int, ...]], floor: int) -> set[str]:
    """Grows ``hidden`` until what it conceals cannot be recovered from the published totals.

    The totals of a partition are published, so subtracting the visible cells gives the pooled
    size of the hidden ones. That pool is safe only when it spans at least two cells and every
    component of its summed ``sizes`` reaches ``floor``; until then the smallest visible cell is
    hidden as well.

    Args:
        hidden: Keys already hidden for being too small.
        sizes: For every key of the partition, the subject counts the floor applies to.
        floor: The minimum each pooled component must reach.

    Examples:
        >>> sizes = {"held_out": (8,), "train": (400,), "tuning": (90,)}
        >>> sorted(with_secondary({"held_out"}, sizes, 20))
        ['held_out', 'tuning']

        Two hidden cells are still not enough when together they are tiny:

        >>> sizes = {"0-17": (3,), "90+": (4,), "80-89": (30,), "40-49": (500,)}
        >>> sorted(with_secondary({"0-17", "90+"}, sizes, 20))
        ['0-17', '80-89', '90+']

        Nothing hidden means nothing to protect, and a lone cell has no companion to take:

        >>> sorted(with_secondary(set(), sizes, 20)), sorted(with_secondary({"only"}, {"only": (5,)}, 20))
        ([], ['only'])
    """
    hidden = set(hidden)
    if not hidden:
        return hidden
    visible = sorted((k for k in sizes if k not in hidden), key=lambda k: (min(sizes[k]), k))

    def _safe() -> bool:
        pooled = [sum(component) for component in zip(*(sizes[k] for k in hidden), strict=True)]
        return len(hidden) > 1 and min(pooled) >= floor

    while visible and not _safe():
        hidden.add(visible.pop(0))
    return hidden


def outcome_cell(raw: Mapping[str, int], cfg: CohortConfig, hide_outcome: bool = False) -> dict[str, Any]:
    """Renders one cell's raw counts: volume always, the outcome only above the outcome floor.

    Args:
        raw: ``n_samples``, ``n_subjects``, ``n_positive``, ``n_negative``,
            ``n_subjects_with_positive`` and ``n_subjects_with_negative``.
        cfg: The extraction config.
        hide_outcome: Withhold the outcome regardless (secondary suppression).

    Examples:
        >>> raw = {"n_samples": 194, "n_subjects": 90, "n_positive": 39, "n_negative": 155,
        ...        "n_subjects_with_positive": 35, "n_subjects_with_negative": 80}
        >>> outcome_cell(raw, CohortConfig(round_counts=1))
        {'n_samples': 194, 'n_subjects': 90, 'n_positive': 39, 'prevalence': 0.201}

        Rounded counts, and a prevalence that is their ratio, so it gives nothing extra back:

        >>> outcome_cell(raw, CohortConfig())
        {'n_samples': 195, 'n_subjects': 90, 'n_positive': 40, 'prevalence': 0.2051}

        Too few subjects on either side of the outcome, and the outcome is withheld:

        >>> outcome_cell(raw, CohortConfig(min_outcome_cell_size=40))
        {'n_samples': 195, 'n_subjects': 90, 'outcome_suppressed': True}
    """
    out: dict[str, Any] = {
        "n_samples": round_count(raw["n_samples"], cfg.round_counts),
        "n_subjects": round_count(raw["n_subjects"], cfg.round_counts),
    }
    if hide_outcome or not outcome_reportable(raw, cfg):
        out["outcome_suppressed"] = True
        return out
    n_positive = round_count(raw["n_positive"], cfg.round_counts)
    n_labeled = n_positive + round_count(raw["n_negative"], cfg.round_counts)
    out["n_positive"] = n_positive
    out["prevalence"] = round(n_positive / n_labeled, 4) if n_labeled else None
    return out


def outcome_reportable(raw: Mapping[str, int], cfg: CohortConfig) -> bool:
    """Whether enough subjects stand on both sides of the outcome to report it.

    Examples:
        >>> cfg = CohortConfig()
        >>> outcome_reportable({"n_subjects_with_positive": 20, "n_subjects_with_negative": 300}, cfg)
        True
        >>> outcome_reportable({"n_subjects_with_positive": 19, "n_subjects_with_negative": 300}, cfg)
        False
        >>> outcome_reportable({"n_subjects_with_positive": 40, "n_subjects_with_negative": 0}, cfg)
        False

        A one-sided outcome is withheld even at a floor of 1. Only a floor of 0 reports it:

        >>> one_sided = {"n_subjects_with_positive": 0, "n_subjects_with_negative": 2}
        >>> outcome_reportable(one_sided, CohortConfig(min_outcome_cell_size=1))
        False
        >>> outcome_reportable(one_sided, CohortConfig(min_outcome_cell_size=0))
        True
    """
    return min(raw["n_subjects_with_positive"], raw["n_subjects_with_negative"]) >= cfg.min_outcome_cell_size


def keyed_outcome_cells(cells: Mapping[str, Mapping[str, int]], cfg: CohortConfig) -> dict[str, Any]:
    """Renders a partition of the cohort (one raw cell per key), suppressing small cells.

    Cells under ``min_cell_size`` subjects are dropped and replaced by a ``<suppressed>`` rollup
    that says only how many were dropped. Both kinds of suppression take further cells with them
    (see ``with_secondary``) until the published totals no longer give the hidden ones back.

    Examples:
        >>> def raw(subjects, positive):
        ...     return {"n_samples": subjects, "n_subjects": subjects, "n_positive": positive,
        ...             "n_negative": subjects - positive, "n_subjects_with_positive": positive,
        ...             "n_subjects_with_negative": subjects - positive}
        >>> cfg = CohortConfig(round_counts=1)
        >>> keyed_outcome_cells({"train": raw(400, 80), "tuning": raw(90, 24)}, cfg)
        {'train': {'n_samples': 400, 'n_subjects': 400, 'n_positive': 80, 'prevalence': 0.2},
         'tuning': {'n_samples': 90, 'n_subjects': 90, 'n_positive': 24, 'prevalence': 0.2667}}

        One split with too few positives hides its outcome, and the next-smallest goes with it:

        >>> out = keyed_outcome_cells(
        ...     {"train": raw(400, 80), "tuning": raw(90, 24), "held_out": raw(90, 6)}, cfg)
        >>> {k: v.get("outcome_suppressed", False) for k, v in out.items()}
        {'held_out': True, 'train': False, 'tuning': True}

        One split with too few subjects is dropped by name, again with a companion:

        >>> out = keyed_outcome_cells(
        ...     {"train": raw(400, 80), "tuning": raw(90, 24), "held_out": raw(8, 1)}, cfg)
        >>> out["<suppressed>"], sorted(out)
        ({'n_keys': 2}, ['<suppressed>', 'train'])

        With every floor off (``min_cell_size=1``, ``min_outcome_cell_size=0``) each cell is reported
        as it is, a prevalence of 0 included:

        >>> off = CohortConfig(min_cell_size=1, min_outcome_cell_size=0, round_counts=1)
        >>> keyed_outcome_cells({"train": raw(400, 40), "held_out": raw(2, 0)}, off)
        {'held_out': {'n_samples': 2, 'n_subjects': 2, 'n_positive': 0, 'prevalence': 0.0},
         'train': {'n_samples': 400, 'n_subjects': 400, 'n_positive': 40, 'prevalence': 0.1}}
    """
    dropped = {k for k, raw in cells.items() if raw["n_subjects"] < cfg.min_cell_size}
    dropped = with_secondary(
        dropped, {k: (raw["n_subjects"],) for k, raw in cells.items()}, cfg.min_cell_size
    )

    # A dropped cell hides its outcome too, so both kinds count toward what the totals give back.
    unknown = dropped | {k for k, raw in cells.items() if not outcome_reportable(raw, cfg)}
    unknown = with_secondary(
        unknown,
        {k: (raw["n_subjects_with_positive"], raw["n_subjects_with_negative"]) for k, raw in cells.items()},
        cfg.min_outcome_cell_size,
    )

    out: dict[str, Any] = {
        k: outcome_cell(cells[k], cfg, hide_outcome=k in unknown) for k in sorted(cells) if k not in dropped
    }
    if dropped:
        out[SUPPRESSED] = {"n_keys": len(dropped)}
    return out
