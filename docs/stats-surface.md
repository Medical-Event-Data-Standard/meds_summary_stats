# The stats surface

Every example on this page is executed as a doctest, so what is printed here is what the tool
actually emits.

All examples use `simple_static_MEDS`, a six-subject dataset from
[`meds-testing-helpers`](https://github.com/Medical-Event-Data-Standard/meds_testing_helpers), with
suppression turned down to 1 so the structure is visible. On real data you would leave the default
floor of 20 in place, and most of the keyed cells below would collapse into `<suppressed>` rollups.

```python
>>> from meds_summary_stats.config import ExtractConfig
>>> from meds_summary_stats.extract import extract_summary_stats
>>> cfg = ExtractConfig(min_cell_size=1, min_numeric_cell_size=1)
>>> stats = extract_summary_stats(simple_static_MEDS, cfg)
>>> sorted(stats)
['code_metadata', 'codes', 'config', 'counts', 'dataset', 'dataset_digest', 'extracted_at',
 'layout', 'meds_summary_stats_version', 'per_subject', 'splits', 'stats_schema_version',
 'time']

```

## The privacy contract

Four rules, enforced structurally rather than by convention:

1. **No code string is ever emitted.** Not at any suppression threshold, not under any flag. The
    vocabulary is represented only by digests and by aggregate distributions over it.

2. **No cell is reported below the subject floor.** Split, calendar-year, and ontology-vocabulary
    entries backed by fewer than `min_cell_size` distinct subjects are dropped — the *key itself* is
    never written, only a `<suppressed>` rollup of how many were dropped and their pooled volume.
    The rollup deliberately omits a pooled subject count, since summing distinct-subject counts
    across keys would overstate the cohort.

3. **No extremes, and no thin tails.** There is no `min` or `max` anywhere in the document — not
    on `numeric_value`, not on `time`. The subject with the longest record or the most extreme lab
    value is precisely where re-identification starts; quantiles replace them, and quantiles are
    themselves suppressed below `min_numeric_cell_size` observations. A quantile is also withheld
    unless at least `min_numeric_cell_size` observations lie beyond it on each side. Near the tail
    of a small sample, linear interpolation mixes in the extreme itself, and two such quantiles
    give it back exactly; and even a quantile that misses the extreme can sit on a single
    subject's value with only a handful beyond it (at 101 observations, `p99` *is* the
    second-largest). With the default floor of 20, the median needs 41 observations, the quartiles
    81, `p5` and `p95` 401, and `p1` and `p99` 2,001; smaller samples report only the quantiles
    further in.

4. **No single subject's value can be differenced out of the moments.** If a baseline and its successor differ by one subject,
    two full-precision means give that subject's value back:
    `x = n_after * mean_after - n_before * mean_before`, and two standard deviations give back its
    distance from the mean. So every `mean` and `std` is rounded to the smallest power of ten that
    is at least `std / n`. Multiplied back up by `n`, that step is at least one standard
    deviation, so the differenced value is no sharper than the population it came from; and it is
    far below the standard error `std / sqrt(n)`, so no real shift is hidden. On a small sample the
    rounding is visibly coarse, which is the point: over the six subjects of the examples below,
    some means are reported to the nearest 10,000.

    This bounds differencing; it does not prevent it. The error of a differenced sum stays about one
    standard deviation however many subjects differ, so when two documents differ by `k` subjects their
    mean comes back to roughly `std / k`: one subject is protected, a group of a few is not. Quantiles
    are not rounded for this purpose, so a subject added or removed moves each one towards the side
    its value lies on. Exact counts difference exactly. A rule applied to one document cannot see the
    others published alongside it (successive baselines, related cohorts), so a set of documents over
    nearly the same subjects needs review before release; see risk 4.6 in
    [`cohort-design.md`](cohort-design.md).

```python
>>> import json
>>> blob = json.dumps(stats)
>>> any(code in blob for code in ("EYE_COLOR//BROWN", "MEDS_BIRTH", "HR", "TEMP"))
False
>>> any(str(subject_id) in blob for subject_id in (239684, 1195293, 68729))
False
>>> "max" in blob or '"min"' in blob
False

```

## `counts` — headline volume

The numbers the motivating use case turns on. `n_events` counts distinct `(subject_id, time)` pairs,
with all of a subject's static (null-time) rows counting as one event.

```python
>>> print(json.dumps(stats["counts"], indent=2, sort_keys=True))
{
  "n_events": 34,
  "n_measurements": 62,
  "n_static_measurements": 12,
  "n_subjects": 6,
  "n_subjects_with_birth": 6,
  "n_subjects_with_death": 0,
  "n_subjects_with_static": 6,
  "n_unique_codes": 11,
  "numeric": {
    "mean": 114.0,
    "n_finite": 38,
    "n_infinite": 0,
    "n_nan": 0,
    "n_negative": 0,
    "n_present": 38,
    "n_zero": 0,
    "std": 26.0
  },
  "quality": {
    "n_empty_code": 0,
    "n_null_code": 0,
    "n_null_subject_id": 0
  }
}

```

`numeric.mean` and `numeric.std` are computed over *finite* values only. A single NaN would
otherwise propagate through the mean and erase the statistic; NaN and infinity are counted
separately instead. The `quality` block holds invariants that should never move off zero, which is
why the default policy compares them with an absolute threshold of 0.

## `codes` — the vocabulary, without the vocabulary

The hardest part of the design: be sensitive to vocabulary drift without publishing the vocabulary.
Three complementary views, which fail differently.

### Digests

```python
>>> digests = stats["codes"]["digests"]
>>> sorted(digests)
['alphabetical', 'by_measurement_frequency', 'by_subject_frequency', 'numeric_moments',
 'thresholded']
>>> digests["alphabetical"]
'sha256:...'

```

| Digest                     | Changes when                                              | Default severity |
| -------------------------- | --------------------------------------------------------- | ---------------- |
| `alphabetical`             | the **set** of codes changes — and only then              | error            |
| `by_measurement_frequency` | the set changes, or codes reorder by occurrence count     | warning          |
| `by_subject_frequency`     | the set changes, or codes reorder by subject count        | warning          |
| `numeric_moments`          | any code's mean or std shifts beyond 6 significant digits | warning          |
| `thresholded.<k>.*`        | as above, restricted to codes with ≥ *k* subjects         | error / warning  |

The frequency-ordered digests are sensitive tripwires but noisy ones: two codes with counts 1000 and
1001 swap places if either moves by two. That is exactly why the thresholded variants exist —
restricted to codes common enough that their ordering is stable, they trip on real reshuffling
rather than on counting noise. Each thresholded entry reports its own `n_codes`, so a digest change
can be read against a changing denominator.

```python
>>> {k: v["n_codes"] for k, v in sorted(digests["thresholded"].items())}
{'100': 0, '1000': 0, '20': 0}

```

(All zero here: a six-subject dataset has no code with 20 subjects behind it. On real data these
cover most of the vocabulary.)

`numeric_moments` is a change *detector* rather than a change *description*: it hashes each
sufficiently-common code's rounded mean and standard deviation, so a unit-conversion regression on
any single lab trips it without the report saying which lab. Combined with the per-vocabulary
moments in the [ontology block](#code_metadata-and-ontology--the-only-grouping-axis),
you get "something shifted, and it was among the LOINC-mapped codes" — enough to start debugging,
and no more than that.

### Shape and concentration

```python
>>> print(json.dumps(stats["codes"]["concentration"], indent=2, sort_keys=True))
{
  "frac_measurements_in_top_10": 0.983871,
  "frac_measurements_in_top_100": 1.0,
  "frac_measurements_in_top_1000": 1.0,
  "n_codes_covering_50pct": 2,
  "n_codes_covering_90pct": 8,
  "n_codes_covering_99pct": 11
}

```

A mapping regression that collapses many codes into one, or explodes one into many, moves these
sharply even when the total measurement count is unchanged. `codes.occurrence` complements them with
the distribution of per-code measurement and subject counts.

### What is deliberately absent: any partition by code structure

Many MEDS ETLs write codes as `SPACE//CODE` — `LAB//GLUCOSE`, `DIAGNOSIS//ICD10CM//E11.9`. Splitting
on `//` would give a cheap "which part of the vocabulary moved" axis, and this package does not do
it. Two reasons, either sufficient:

- **MEDS does not require the convention.** An axis that exists on some datasets and not others is
    not something a comparison policy can be written against, and its silent absence would read as
    "nothing changed here" rather than "this was never measured".
- **For a flat vocabulary it is not a partition at all.** If codes are `HR`, `HEIGHT`, `TEMP`, then
    the "namespace" of each code is the code, and emitting the namespace list emits the vocabulary.

So the entire `codes` block is structure-blind:

```python
>>> sorted(stats["codes"])
['concentration', 'digests', 'n_codes_below_min_cell_size', 'n_unique_codes', 'occurrence']

```

The grouping axis comes from `parent_codes` instead, where the groups are declared by the dataset
rather than inferred from string shape. That is the next section.

## `code_metadata` and `ontology` — the only grouping axis

`parent_codes` entries point into published external terminologies — `LOINC/8867-4`,
`ICD10CM/E11.9`. Unlike a dataset's own code strings, the identity of those vocabularies is a
property of the terminology, not of any patient, and — decisively — the grouping is *declared by the
dataset* rather than inferred from how the codes happen to be spelled. That is why this is both the
one block that reports names and the one axis along which the vocabulary is partitioned.

### Per-vocabulary statistics

```python
>>> print(json.dumps(stats["code_metadata"]["ontology"]["by_vocabulary"], indent=2, sort_keys=True))
{
  "LOINC": {
    "keys_digest": "sha256:...",
    "n_child_codes": 2,
    "n_distinct_keys": 2,
    "n_measurements": 32,
    "n_subjects": 6,
    "numeric": {
      "mean": 105.0,
      "n_finite": 32,
      "std": 16.0
    },
    "recognized": true
  }
}

```

`numeric` is the finest-grained "where did it move" signal the document offers, and the direct
replacement for a per-namespace view: a unit conversion applied to the LOINC-mapped labs moves this
mean while leaving every global count untouched.

`recognized` flags whether the vocabulary is a known OMOP CDM `vocabulary_id`. Suppression applies
to the statistics as everywhere else — a vocabulary reached by too few subjects is rolled up into
`<suppressed>`, because its measurement count would otherwise describe a tiny cohort. Set
`emit_ontology_keys: true` to list every key per vocabulary; that is off by default for output
size, not for privacy.

`keys_digest` is the check; `keys`, when emitted, is its explanation. A changed key is therefore one
error, from the digest, which is there whether or not keys are listed, plus an `info` finding that
names what was added and removed:

```python
>>> from meds_summary_stats.compare import compare_summary_stats
>>> def loinc(keys, digest):
...     return {"code_metadata": {"ontology": {"by_vocabulary": {"LOINC": {
...         "keys": keys, "keys_digest": digest}}}}}
>>> report = compare_summary_stats(loinc(["8867-4", "2345-7"], "sha256:a"),
...                                loinc(["8867-4", "2339-0"], "sha256:b"))
>>> for f in report.findings:
...     print(f"{f.severity}: {f.path.rsplit('.', 1)[-1]} {f.message}")
error: keys_digest changed from 'sha256:a' to 'sha256:b'
info: keys added '2339-0'; removed '2345-7'

```

A code with parents in two vocabularies is counted under both, so `n_measurements` across
vocabularies deliberately over-sums relative to the dataset total.

### Coverage — where an unresolved mapping table announces itself

These are dataset-level ratios and counts, so they are never suppressed.

```python
>>> print(json.dumps(stats["code_metadata"]["ontology"]["coverage"], indent=2, sort_keys=True))
{
  "frac_measurements_mapped": 0.516129,
  "frac_observed_codes_with_parents": 0.181818,
  "n_measurements_mapped": 32,
  "n_measurements_unmapped": 30,
  "n_observed_codes": 11,
  "n_observed_codes_with_parents": 2,
  "n_observed_codes_without_parents": 9
}

```

This is the block that catches a class of regression nothing else can. When a concept-mapping join
silently stops resolving, the ETL still emits every row: the subject count, measurement count, code
count, and schema are all identical. What changes is that codes stop reaching an ontology —
`frac_measurements_mapped` falls, `n_observed_codes_without_parents` rises. The default policy
treats any movement in the former, in either direction, as at least a warning: a fall is the
regression described above, and an unexpected rise, such as a join that starts fanning out, deserves
a look too.

### Structure of the linkage

```python
>>> ontology = stats["code_metadata"]["ontology"]
>>> {k: ontology[k] for k in ("n_parent_links", "n_distinct_parents", "n_vocabularies",
...                           "n_vocabularies_recognized", "n_codes_in_multiple_vocabularies",
...                           "n_parents_without_vocabulary")}
{'n_parent_links': 2, 'n_distinct_parents': 2, 'n_vocabularies': 1, 'n_vocabularies_recognized': 1,
 'n_codes_in_multiple_vocabularies': 0, 'n_parents_without_vocabulary': 0}

```

`parents_per_code` and `vocabularies_per_code` report the distributions of those two counts across
the metadata vocabulary. `n_parents_without_vocabulary` counts parent codes with no `/` separator at
all — those cannot be attributed to a terminology and are pooled rather than guessed at.

### In-dataset parents

Not every `parent_codes` entry names a terminology. MEDS ETLs give codes that differ only in a
trailing unit, such as `LAB//50912//mg/dL` and `LAB//50912//mmol/L`, their stem `LAB//50912` as a
parent, and the stem a row of its own in `codes.parquet`, with no events. Hierarchies within a
dataset's own codes look the same. Read as a vocabulary reference, such a parent would make `LAB` a
"vocabulary", count its children as mapped, and print a fragment of the dataset's own codes as a
vocabulary name.

So a parent that is itself a code of the same `codes.parquet` (other than the code itself) is an
**in-dataset parent**, and the ontology block leaves it out of every figure: vocabularies, keys,
parent links and mapping coverage. The comparison is by string identity with a code of the table,
never by the shape of the code strings. One exception keeps OMOP-derived datasets intact, whose codes
are themselves vocabulary concepts: a parent that names a recognized vocabulary, such as
`SNOMED/44054006` above `ICD10CM/E11.9`, stays a reference even when it is also a code of the table.

In-dataset parents are counted, never named, in `code_metadata.dataset_parents`. Here two unit
siblings of a medication have only their stem as a parent:

```python
>>> spec = {
...     "data": {"0.parquet": {
...         "subject_id": [1, 1, 2, 2], "time": [None] * 4,
...         "code": ["HR", "MED//A//mg", "MED//A//mcg", "HR"],
...         "numeric_value": [60.0, 1.0, 2.0, 70.0]}},
...     "metadata": {"codes.parquet": {
...         "code": ["HR", "MED//A//mg", "MED//A//mcg", "MED//A"],
...         "parent_codes": [["LOINC/8867-4"], ["MED//A"], ["MED//A"], None]}},
... }
>>> with yaml_disk(spec) as d:
...     stems = extract_summary_stats(d, cfg)["code_metadata"]
>>> sorted(stems["ontology"]["by_vocabulary"]), stems["ontology"]["coverage"]["frac_measurements_mapped"]
(['LOINC'], 0.5)
>>> stems["dataset_parents"]
{'present': True, 'n_codes_with_dataset_parents': 2, 'n_parent_links': 2, 'n_distinct_parents': 1,
 'n_parents_absent_from_data': 1}

```

The stem row is still a row of `codes.parquet`, so it counts wherever rows of `codes.parquet`
count: in `n_codes`, `vocabulary_digest` and the description figures, as one of the
`n_metadata_codes_absent_from_data` (it has no events), and, through any vocabulary parents of its
own, in `n_codes_with_parents`, `parents_per_code` and a vocabulary's `n_child_codes`. Nothing
computed over the data changes, since it has no events. `n_parents_absent_from_data` says how many
of the codes without events are in-dataset parents. `code_metadata.n_with_parent_codes` counts every
non-null entry, in-dataset or not, as a description of the column itself. A dataset without
in-dataset parents gets the same document as before, plus this block with zero counts; the default
policy reports the block's appearance in an older baseline as `info`.

Alongside all of this, `code_metadata` checks the MEDS invariant that every code in the data appears
in `metadata/codes.parquet`:

```python
>>> {k: stats["code_metadata"][k] for k in
...  ("n_codes", "n_data_codes_missing_from_metadata", "n_metadata_codes_absent_from_data")}
{'n_codes': 5, 'n_data_codes_missing_from_metadata': 6, 'n_metadata_codes_absent_from_data': 0}

```

(This particular fixture is deliberately incomplete; on a valid dataset the middle number is 0, and
the default policy treats any nonzero value as an error.)

## `dataset_digest` — "is this the same dataset at all?"

Everything else on this page measures the data. This block asks the prior question, and answers it
exactly: a sha256 over the bytes of every file the MEDS schema defines.

```python
>>> digest = stats["dataset_digest"]
>>> digest["method"], digest["n_files"], digest["data"]["n_files"]
('files', 7, 4)
>>> digest["combined"]
'sha256:...'

```

Three deliberate choices, each of which would otherwise make it useless:

- **Only schema files count.** `data/**/*.parquet`, `metadata/codes.parquet`,
    `metadata/subject_splits.parquet`, `metadata/dataset.json`. Task labels, caches, notes, and
    editor droppings in the dataset root are ignored, so they cannot make two copies of the same
    dataset compare unequal.
- **`metadata/dataset.json` is excluded from `combined`.** It carries `created_at` and
    `etl_version`, which change on every run by design; folding them in would invalidate the digest
    every time and mean nothing. It gets its own `dataset_metadata` digest, which the default policy
    ignores.
- **`combined` hashes the set of file *contents*, not their paths.** Renaming or re-nesting a shard
    without changing what is in it leaves it alone. Shard naming is tracked separately by
    `layout.shard_names_digest`, so a rename is reported once, in the right place.

```python
>>> sorted(digest)
['by_file', 'code_metadata', 'combined', 'data', 'dataset_metadata', 'method', 'n_files',
 'subject_splits']
>>> sorted(digest["by_file"])
['data/held_out/0.parquet', 'data/train/0.parquet', 'data/train/1.parquet',
 'data/tuning/0.parquet', 'metadata/codes.parquet', 'metadata/dataset.json',
 'metadata/subject_splits.parquet']

```

`by_file` pinpoints *which* file moved, and is dropped above 64 files so a thousand-shard dataset
does not produce a thousand-line block.

> [!IMPORTANT]
> This is a digest of **bytes**, which makes it the strictest identity check available and also
> means it is sensitive to re-encoding. The same rows rewritten by a different parquet writer, or
> with different compression or row-group sizes, produce a different digest. That is why the default
> policy treats a digest change as a **warning** rather than an error.
>
> The false positive is self-diagnosing: when only the encoding changed, the digest moves and every
> single statistic stays put. When the data changed, both move. Once you have confirmed your ETL is
> byte-reproducible, promote it in your policy:
>
> ```yaml
> rules:
>   - {path: dataset_digest.combined, kind: exact, on_change: error}
> ```

Set `dataset_digest: none` (or `--dataset-digest none`) to skip it, which also skips the extra pass
over the raw bytes.

## `layout` — schema and physical structure

Schema drift is the cheapest regression to detect and among the most damaging to miss.

```python
>>> layout = stats["layout"]
>>> for name, dtype in layout["data_columns"].items():
...     print(f"{name:15s} {dtype}")
code            String
numeric_value   Float32
subject_id      Int64
time            Datetime(time_unit='us', time_zone=None)
>>> layout["n_data_shards"], layout["column_dtype_conflicts"], layout["missing_core_columns"]
(4, {}, [])

```

`column_presence` counts how many shards carry each column, so a column present in only some shards
— a real ETL bug that a union-only view hides — is visible. `column_dtype_conflicts` does the same
for dtypes. Shard names are reported in full up to 64 shards and as a digest always, so a
thousand-shard dataset does not produce a thousand-line document.

## `per_subject` and `time` — distributions, never extremes

```python
>>> stats["per_subject"]["n_measurements"]
{'n': 6, 'mean': 10.0, 'std': 4.0, 'quantiles': {'p25': 7.0, 'p50': 9.0, 'p75': 12.5}}
>>> sorted(stats["per_subject"])
['age_years', 'follow_up_days', 'measurements_per_day', 'n_events', 'n_measurements',
 'n_unique_codes', 'span_days']

```

Six subjects are too few for the tails, so only the quartiles and the median are reported: every
other quantile would depend on the smallest or largest value. This fixture is extracted with
`min_numeric_cell_size=1`; at the default of 20 none of these quantiles would be reported, since
the median alone needs 41 subjects. The mean and standard deviation are rounded to a step of 1,
the smallest power of ten at least `std / n` (see [the privacy contract](#the-privacy-contract)).

`span_days` runs from a subject's first timestamped row to their last, whatever the code, so it
includes the birth row and is usually decades long. `follow_up_days` is the time the dataset
actually observed each subject; see [below](#follow_up_days--how-long-each-subject-was-observed).

### `measurements_per_day` — each subject's own pace

Dividing `n_measurements.mean` by `span_days.mean` gives a ratio of two averages, not the rate of a
typical subject. `measurements_per_day` computes a rate for each subject first and then summarizes
those rates, so its quantiles describe subjects.

For each subject, it uses the rows that have a `time` and whose `code` is neither `MEDS_BIRTH` nor
`MEDS_DEATH` (`meds.birth_code` and `meds.death_code`):

- **numerator**: the number of those rows;
- **span**: the time from the earliest of those rows to the latest, in days (exact to the
    microsecond, 86,400 seconds to the day);
- **rate**: numerator / span.

The numerator and the span use exactly the same rows, so every row counted falls inside the span.
Static rows have no time, so they cannot fall inside a span. The two life events that MEDS defines
are left out because neither marks the start or end of care. Birth is usually decades before the
record starts. A death recorded from a registry can come long after the last encounter. A death
recorded in hospital is at the end of the stay anyway, so leaving it out changes little. No other
code is treated specially.

A subject whose span is zero has no rate: fewer than two distinct timestamps are left, or none at
all. Such subjects are left out of the distribution rather than given an infinite or zero rate, so
`n` counts only the subjects that have a rate. Every other `per_subject` distribution covers every
subject, so the number left out is `n_measurements.n - measurements_per_day.n`. Quantiles are
suppressed below `min_numeric_cell_size` of the counted subjects, as for every other distribution.

On the fixture, the birth row alone stretches `span_days` to decades. Over six subjects its mean is
rounded to the nearest 10,000 days, which still shows the scale:

```python
>>> stats["per_subject"]["span_days"]["mean"]
10000.0
>>> stats["per_subject"]["measurements_per_day"]
{'n': 6, 'mean': 100.0, 'std': 100.0, 'quantiles': {'p25': 59.3581, 'p50': 95.5405,
 'p75': 128.632}}

```

Each subject's stay lasts a couple of hours, so the rates are around a hundred measurements per
day. The ratio of averages, about 10 / 10,000, would report about 0.001.

A small worked example, where the values can be checked by hand:

```python
>>> spec = {"data": {"0.parquet": {
...     "subject_id": [1, 1, 1, 1, 1, 1,  2, 2, 2, 2, 2,  3, 3, 3,  4, 4],
...     "time": [None, datetime(1980, 1, 1), datetime(2020, 1, 1), datetime(2020, 1, 1, 12),
...              datetime(2020, 1, 3), datetime(2025, 6, 1),
...              datetime(1990, 5, 5), datetime(2020, 2, 1), datetime(2020, 2, 1, 2),
...              datetime(2020, 2, 1, 4), datetime(2020, 2, 1, 6),
...              datetime(1970, 3, 3), datetime(2021, 1, 1), datetime(2021, 1, 1),
...              None, datetime(1960, 7, 7)],
...     "code": ["EYE_COLOR//BLUE", "MEDS_BIRTH", "HR", "HR", "TEMP", "MEDS_DEATH",
...              "MEDS_BIRTH", "HR", "HR", "TEMP", "HR",
...              "MEDS_BIRTH", "HR", "TEMP",
...              "EYE_COLOR//BROWN", "MEDS_BIRTH"],
... }}}
>>> small = ExtractConfig(min_cell_size=1, min_numeric_cell_size=2, quantiles=(0.5,))
>>> with yaml_disk(spec) as d:
...     per_subject = extract_summary_stats(d, small)["per_subject"]
>>> per_subject["measurements_per_day"]
{'n': 2, 'mean': 10.0, 'std': 10.0, 'quantiles': {}}

```

- Subject 1 has three rows left, from 1 January 00:00 to 3 January 00:00: 3 / 2 days = 1.5. Their
    static row, their birth in 1980 and their death in 2025 are all left out.
- Subject 2 has four rows left over six hours: 4 / 0.25 days = 16.
- Subject 3 has two rows, both at the same timestamp, so their span is zero and they have no rate.
- Subject 4 has only a static row and a birth, so no rows are left and they have no rate.

The mean of the two rates is (1.5 + 16) / 2 = 8.75; over two subjects it is reported to the nearest
10\. The median is not reported: of two rates it would be their midpoint, which depends on both
extreme values, so it is withheld like every other quantile that would.

All four count toward `n_measurements`, but only two have a rate:

```python
>>> per_subject["n_measurements"]["n"] - per_subject["measurements_per_day"]["n"]
2

```

With a floor of three, those two subjects are too few, and only the count is reported:

```python
>>> with yaml_disk(spec) as d:
...     extract_summary_stats(d, ExtractConfig(min_numeric_cell_size=3))["per_subject"][
...         "measurements_per_day"]
{'n': 2, 'suppressed': True}

```

Adding this field did not change the meaning of any existing field, so on its own it would not have
needed a new `stats_schema_version`. It ships in the same release as version 2, though, which
changes how `code_metadata.n_with_description` and `n_with_parent_codes` count. Every baseline
extracted before this field existed is version 1, and this build will not read it:

```python
>>> from meds_summary_stats.extract import read_summary_stats, write_summary_stats
>>> with tempfile.TemporaryDirectory() as tmp:
...     fp = write_summary_stats({**stats, "stats_schema_version": 1}, Path(tmp) / "baseline.json")
...     read_summary_stats(fp)
Traceback (most recent call last):
    ...
ValueError: .../baseline.json has stats_schema_version 1; this build understands 3

```

Re-extract such baselines with this release. From then on, a purely additive field like this one is
reported as `added`, which the default policy treats as a warning rather than an error, so the
comparison does not fail. Here the older baseline is simulated by removing the field:

```python
>>> from copy import deepcopy
>>> from meds_summary_stats.compare import compare_summary_stats
>>> older = deepcopy(stats)
>>> del older["per_subject"]["measurements_per_day"]
>>> report = compare_summary_stats(older, stats)
>>> report.status, report.failed, {f.kind for f in report.findings}, len(report.findings)
('warn', False, {'added'}, 6)

```

### `follow_up_days` — how long each subject was observed

`follow_up_days` uses the same rows as `measurements_per_day`: timestamped, and neither
`MEDS_BIRTH` nor `MEDS_DEATH`. For each subject it is the time from the earliest of those rows to
the latest, in days. This is the follow-up, or study duration, of a subject: birth would add the
decades before the record starts, and a death taken from a registry can come long after the last
encounter.

A subject whose counted rows share one timestamp has a follow-up of zero, and that zero is kept:
it is a real, if short, observation. Only a subject with no counted rows at all is left out of
`n`. On the worked example above, subjects 1, 2 and 3 have follow-ups of 2, 0.25 and 0 days, and
subject 4 has none. Their mean, 0.75 days, is reported to the nearest day over three subjects (see
[the privacy contract](#the-privacy-contract)):

```python
>>> per_subject["follow_up_days"]["n"], per_subject["follow_up_days"]["mean"]
(3, 1.0)

```

On the fixture, every subject's stay lasts a couple of hours: the median follow-up is 0.075 days,
about 1.8 hours, against decades for `span_days`:

```python
>>> stats["per_subject"]["follow_up_days"]
{'n': 6, 'mean': 0.07, 'std': 0.02, 'quantiles': {'p25': 0.063206, 'p50': 0.0747454, 'p75': 0.078559}}

```

As with every distribution, no minimum or maximum is reported: the shortest and the longest
follow-up belong to single subjects.

### `age_years` — age at the middle of follow-up

`age_years` is each subject's age halfway through their follow-up: from the earliest timestamped
`MEDS_BIRTH` row to the midpoint of the `follow_up_days` span, in years of 365.25 days. The
midpoint needs only the first and last counted timestamps, which extraction already keeps, so the
field costs nothing extra; the median event time would need every subject's timestamps sorted. For
a single stay the two are close.

A subject without a timestamped `MEDS_BIRTH` row, or without a counted row, has no age and is left
out of `n`, so `counts.n_subjects_with_birth` is an upper bound on it. A birth recorded after a
subject's events gives a negative age. That is an error in the data, and it is reported as it is,
never clipped.

Ages of 90 or more are top-coded: they enter every statistic, the mean and standard deviation
included, as exactly 90. The oldest subjects are few and easy to single out, which is why HIPAA's
Safe Harbor method only allows "90 or older", and several sources already cap or randomize ages
there (eICU, SICdb, MIMIC-IV, Zigong), so an exact age above 90 is often not even real. A quantile
of 90 therefore means "90 or older".

In the worked example above, subjects 1, 2 and 3 have a birth and counted rows; subject 4 has a
birth but nothing to measure an age at. With a floor of two, the median of three ages has only one
beyond it on each side and is withheld, and over three subjects the mean of 40.19 years is
reported to the nearest 10:

```python
>>> per_subject["age_years"]
{'n': 3, 'mean': 40.0, 'std': 10.0, 'quantiles': {}}

```

- Subject 1 was born on 1 January 1980, and their follow-up runs from 1 to 3 January 2020, so
    its middle is 2 January 2020: 40.0027 years. Their death in 2025 changes nothing.
- Subject 2 was born on 5 May 1990 and observed on 1 February 2020 from 00:00 to 06:00, so the
    middle is 03:00: about 29.7 years.
- Subject 3 was born on 3 March 1970, and both their rows are at 1 January 2021: about 50.8
    years. A follow-up of zero still has a middle.

`time.by_year` is the workhorse of the time block: cheap, high-count, and immediately legible when
something goes wrong, since a timezone or epoch-parsing regression relocates whole years of data at
once. Suppression also disposes of the stray year-1900 and year-2099 rows that bad date parsing
produces — they land in the rollup rather than as reportable cells.

```python
>>> stats["time"]["by_year"]["2010"]
{'n_measurements': 44, 'n_subjects': 6}
>>> stats["time"]["n_years_observed"], stats["time"]["n_measurements_with_time"]
(6, 50)

```

Full-column quantiles over `numeric_value` and `time` are opt-in via `numeric_detail: quantiles`,
because unlike the per-subject and per-code distributions (whose frames are small) they require
materializing a column of the full dataset.

## `dataset`, `config`, and provenance

`dataset` is a verbatim passthrough of `metadata/dataset.json` — every field in the MEDS dataset
metadata schema is dataset-level provenance, not subject data. `config` records the exact extraction
settings, and comparison refuses to diff two documents whose configs differ: digests taken at
different subject thresholds are simply different quantities, and their inequality carries no
information.

```python
>>> stats["config"]["min_cell_size"], stats["stats_schema_version"]
(1, 3)

```
