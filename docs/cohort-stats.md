# Cohort statistics

Privacy-safe summary statistics over task cohorts in [MEDS](https://github.com/Medical-Event-Data-Standard/meds):
a set of label files in the MEDS label schema (`subject_id`, `prediction_time`, `boolean_value`) plus the
MEDS dataset it was extracted from. The labels can come from [ACES](https://github.com/justin13601/ACES) or
from any other tool that writes that schema. This is the cohort counterpart of the dataset documents the
rest of `meds_summary_stats` produces: the unit is a prediction sample in a task cohort instead of a
dataset, and it lives in `meds_summary_stats.cohort`. It was developed as `meds_cohort_stats` (before that,
`aces_cohort_stats`).

> [!WARNING]
> Under initial development. The output format is not stable, and it has only been run on synthetic
> cohorts and on the open MIMIC-IV and eICU demos so far.

## Three commands

```bash
# Reduce a cohort to a small, aggregated file.
extract_MEDS_cohort_stats /path/to/labels /path/to/meds -o stats.json --task-config task.yaml

# Diff two such files against a tolerance policy. Exit code 1 if it regressed.
compare_MEDS_cohort_stats baseline.json stats.json

# With no data access: which stored files were extracted with an outdated task definition?
check_MEDS_cohort_stats cohort_stats/ --tasks-dir tasks/
```

All three are importable from `meds_summary_stats.cohort` (`extract_cohort_stats`,
`compare_cohort_stats`, `check_freshness`). The extractor prints only the output path. It never
prints or logs row-level data.

```python
from meds_summary_stats.cohort import extract_cohort_stats

stats = extract_cohort_stats("/path/to/labels", "/path/to/meds")
stats["splits"]["by_split"]["held_out"]
# {'n_samples': 195, 'n_subjects': 90, 'n_positive': 20, 'prevalence': 0.1026}
```

## What it emits

| Block                 | Contents                                                                                                                                               |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `counts`              | samples, subjects, positives, prevalence, subject-level prevalence; subjects with a recorded death                                                     |
| `splits.by_split`     | the same per split                                                                                                                                     |
| `age_at_prediction`   | moments, quantiles, and a table by fixed age bin (`0-17`, `18-29`, by decade, `90+`)                                                                   |
| `history`             | days from first event to prediction; measurements, events and distinct codes before each prediction                                                    |
| `time_to_label_event` | days from prediction to the label-defining event (all samples, positives, per split) and to the label window's bounds, from the labels' timing columns |
| `time.by_year`        | a table by prediction year, as recorded (shifted years on a date-shifted source)                                                                       |
| `demographics`        | a table by category for each mapped attribute; sex by default                                                                                          |
| `per_subject`         | samples per subject; and the dataset document's per-subject measures over the cohort's subjects                                                        |
| `quality`             | duplicate samples, null prediction times, predictions before birth or with no history                                                                  |
| `dataset`, `task`     | dataset name and version, ETL and MEDS versions; task name and a sha256 of the task YAML                                                               |
| `layout`, `config`    | label columns and shard count; the thresholds the file was extracted with                                                                              |

Every table has samples, subjects, positives and prevalence per cell. A sample's history is its
subject's rows at or before the prediction time, plus their static rows: nothing after the
prediction is counted.

### Time to the label event

A task's label window, as its configuration defines it, can be much longer than the time in which its
outcomes happen. A task whose window runs for a year may see every positive in its first month, and a model
that is good at the next month and poor after it looks fine on such a task. The `time_to_label_event` block
measures the realized time instead: days from each prediction to the event that settled its label.

It is read from the optional label timing columns of the MEDS label schema, durations from the prediction
time that labelers such as ACES write when they know them:

| Column                       | Meaning                                                                   |
| ---------------------------- | ------------------------------------------------------------------------- |
| `time_to_label_event`        | to the event that determined the label; null for a negative               |
| `time_to_label_window_start` | to the start of the window the label was assessed over                    |
| `time_to_label_window_end`   | to its end: for a negative, the last moment the outcome could still occur |

A sample's `days` is its label event for a positive, and the end of its label window for a negative. For a
window that ends on an event (`start -> discharge_or_death`), that is the event; for a fixed window
(`start + 30d`), the fixed end. `days.all` summarizes every sample and `days.positive` the positives alone;
`by_split` repeats both per split, so `by_split.train` describes the training distribution.
`window_start_days` and `window_end_days` summarize the label window's bounds over every sample.

Label files without the columns give `{"present": false}`. Samples without a time (a positive whose label
event is unknown, or a label file without the columns) are counted in
`quality.n_samples_without_label_timing`. `quality.n_samples_with_label_event_before_prediction` counts
samples settled before their prediction time, which is label leakage in the task.

Positives are summarized only where the outcome itself may be shown (rule 3 of the contract below): in the
cohort when its prevalence is reported, and in a split only when the split's is. A split the splits table
leaves out is left out here too. Every distribution follows rule 6.

### Demographics

MEDS has no standard code for sex. By default sex is read with the predicates
[MEDS-DEV](https://github.com/Medical-Event-Data-Standard/MEDS-DEV) tasks use,
`^(GENDER|SEX)//(F|FEMALE|Female|female)$` and its male counterpart. To use other codes, or add
attributes, pass a mapping whose categories are written like ACES predicates:

```yaml
# demographics.yaml
sex:
  female: [Gender/F]
  male: {code: {regex: ^Gender/M}}
```

```bash
extract_MEDS_cohort_stats /path/to/labels /path/to/meds -o stats.json --demographics demographics.yaml
```

Subjects with no mapped code, or with codes for two categories, are pooled under `<other>`. Only the
names you chose appear in the output, never the codes or patterns. `--no-demographics` turns the
block off.

## The privacy contract

1. **Floors count subjects, not samples.** A subject can contribute many prediction samples.
2. **No small cells or counts.** A cell with fewer than `min_cell_size` subjects (default 20) is
    dropped; only a `<suppressed>` rollup says how many were. A single count outside a table, such as
    a quality counter, is withheld when it is between 1 and 19, and named in a `<suppressed>` list.
3. **No small or one-sided outcomes.** Positives and prevalence are reported for a cell only when at
    least `min_outcome_cell_size` subjects (default 20) have a positive sample and as many have a
    negative one. That also withholds 0% and 100% prevalence, even at a floor of 1; only
    `min_outcome_cell_size` 0 turns the rule off.
4. **No recovery by subtraction.** Totals are published, so hiding continues with the next-smallest
    cell until the hidden cells number at least two and together clear the floor.
5. **Rounded counts.** Every count of samples or subjects is rounded to a multiple of `round_counts`
    (default 5) and prevalence is the ratio of rounded counts. This blurs subtraction between related
    cohorts and successive versions of a file, but does not prevent it: when two files differ by a
    few subjects, a rounded count still changes in about one case in five, and when it does it says
    which cell those subjects are in. See "Related documents" below.
6. **No extremes.** No minimum or maximum; quantiles need `min_numeric_cell_size` observations
    beyond them on each side, means are rounded to at least `std / n`, and ages are top-coded at 90.
7. **No identifiers or digests of them.** No subject ID, no timestamp, no code string, no hash over
    rows. The task config is recorded as a sha256 only, since its predicates name dataset codes.
8. **No tiny cohorts.** Fewer than `min_cohort_size` subjects (default 20) and nothing is emitted.
9. **No tiny complement.** The dataset document publishes the per-subject measures over every subject,
    so the cohort's are withheld (with its death count) when 1 to `min_cell_size - 1` subjects of the
    dataset are outside the cohort: subtracting the two would describe those few.

### Related documents

Each rule above applies to one file. It cannot see the other files published alongside it, so it
cannot stop two of them from being subtracted: two tasks whose cohorts differ by a few subjects, two
versions of a cohort, or a cohort and its dataset beyond what rule 9 covers. Rounded moments protect
one subject's value (see [`stats-surface.md`](stats-surface.md)); a group of a few subjects comes back
to roughly `std / k`, and counts and quantiles leak which cell or quantile band they fall in. Before
publishing a set of cohorts over the same dataset version, check that no two of them, and no cohort
and its dataset, differ by between 1 and `min_cell_size - 1` subjects: `check_MEDS_cohort_release` does
this where the labels are (see "Before releasing related cohorts" below).

This is statistical disclosure control. It is not differential privacy or a HIPAA expert
determination, and each data source's use agreement still decides what may be published.
[`cohort-design.md`](cohort-design.md) has the full risk assessment.

### Example: the eICU demo, with and without the protections

The cohort of the [MEDS-DEV](https://github.com/Medical-Event-Data-Standard/MEDS-DEV) task
`mortality/in_hospital/first_24h_of_icu` on the open-access
[eICU-CRD demo](https://physionet.org/content/eicu-crd-demo/2.0.1/) (about 1,900 subjects), extracted twice
from the same labels: once with the defaults, and once with the floors and the rounding turned off:

```bash
extract_MEDS_cohort_stats labels/ meds/ -o unprotected.json --task-config task.yaml \
	--min-cell-size 1 --min-outcome-cell-size 0 --min-numeric-cell-size 1 --min-cohort-size 1 --round-counts 1
```

The two outputs are in [`cohort-examples/eicu_demo`](cohort-examples/eicu_demo):
[`default.json`](cohort-examples/eicu_demo/default.json) and
[`unprotected.json`](cohort-examples/eicu_demo/unprotected.json). Each records the thresholds it was extracted
with in its `config` block. The second one can be shown because the demo is open data. Never publish such a
file from a dataset with access restrictions.

| Field                            | Defaults                           | Floors and rounding off            |
| -------------------------------- | ---------------------------------- | ---------------------------------- |
| `counts`: samples / subjects     | 2205 / 1920                        | 2206 / 1919                        |
| `counts`: positives, prevalence  | 160, 0.0724                        | 158, 0.0716                        |
| `splits`: `train`                | 1755 / 1535, 130 positives, 0.0739 | 1757 / 1534, 128 positives, 0.0729 |
| `splits`: `held_out`             | 215 / 185, outcome suppressed      | 216 / 185, 11 positives, 0.0509    |
| `splits`: `tuning`               | 235 / 200, outcome suppressed      | 233 / 200, 19 positives, 0.0815    |
| `time`: 2014                     | 1065 / 930, 80 positives, 0.0751   | 1064 / 929, 79 positives, 0.0742   |
| `age`: `30-39`                   | 140 / 125, outcome suppressed      | 142 / 127, 2 positives, 0.0141     |
| `age`: `50-59`                   | 350 / 315, outcome suppressed      | 348 / 313, 17 positives, 0.0489    |
| `age`: `70-79`                   | 525 / 445, 45 positives, 0.0865    | 524 / 445, 47 positives, 0.0897    |
| `age`: `0-17`                    | suppressed                         | 2 / 2, 0 positives, 0.0            |
| `age`: `18-29`                   | 120 / 115, outcome suppressed      | 120 / 115, 1 positive, 0.0083      |
| `age`: `90+`                     | suppressed                         | 90 / 82, 15 positives, 0.1667      |
| `sex`: `male`                    | 1310 / 1145, 85 positives, 0.0649  | 1310 / 1146, 86 positives, 0.0656  |
| `sex`: `female`                  | suppressed                         | 895 / 772, 71 positives, 0.0793    |
| `sex`: `<other>`                 | suppressed                         | 1 / 1, 1 positive, 1.0             |
| Quantiles (age, history, volume) | p5, p25, p50, p75, p95             | also p1 and p99                    |
| `quality`: samples without birth | withheld (between 1 and 19)        | 3                                  |

Cells are samples / subjects. What the protections did (numbers refer to the contract above):

- **Rounding (5).** Every count is a multiple of 5 and prevalence is the ratio of the rounded counts, so the
    headline prevalence moves from 0.0716 to 0.0724. The comparison policy below is far wider than that.
- **Small cells and counts (2).** The 2 subjects under 18 and the 1 subject with no mapped sex are
    dropped, and so is the count of samples with no birth date (3), which is named under
    `quality.<suppressed>` instead.
- **No recovery by subtraction (4).** Hiding one cell is not enough when totals are published, so the
    next-smallest cell is hidden with it. That removes `90+` (82 subjects) and `female` (772 subjects).
- **Small outcomes (3).** Positives and prevalence need 20 subjects with a positive sample and 20 with a
    negative one. `held_out` (9 subjects with a positive sample), `tuning` (17) and every age bin under 60
    (at most 17) fall short, so among the splits only `train` reports its outcome. This is the main cost of
    the protections on a cohort of this size: with a 7% outcome, a cell needs roughly 300 subjects before
    its prevalence can be shown.
- **Tails (6).** p1 and p99 need 20 observations beyond them on each side, which 2,206 samples do not give.

With the floors off, every cell reports its outcome, whether that is 0, 1 or anything between: the one
subject with no mapped sex has a prevalence of 1.0, which is that person's label. The outcome floor is
turned off with 0, not 1: at 1 an outcome that is all negative or all positive is still withheld, and the
next-smallest cell with it. Two protections have no switch: ages are top-coded at 90, and no minimum or
maximum is written.

## Comparing

Comparison uses the same engine, policy format and reports as dataset documents, with the built-in
`cohort` policy ([`policies/cohort.yaml`](../src/meds_summary_stats/policies/cohort.yaml)):

- Any movement is reported. Subject and sample counts fail at 1%, prevalence at 1 point (2 points
    inside a table), everything else at 5%.
- A different task definition (`task.config_sha256`) or dataset name always fails. A task file whose
    `metadata` alone changed is the same definition when both files record the same
    `task.definition_sha256`.
- A cell crossing a suppression floor is a warning.
- A different `dataset.dataset_version` relaxes numeric findings to informational: a new release is
    expected to move the cohort.

`--policy overrides.yaml` layers rules on top (a file without `extends` extends `cohort`); `--markdown`
and `--output` write reports. A cohort document carries `"kind": "cohort"`, and comparison refuses to
compare it with a dataset document.

## Checking a cohort against its dataset

A cohort is a subset of a dataset, so its document and the dataset's document must agree on a few things
whatever the task:

```bash
check_MEDS_cohort_against_dataset cohort.json dataset.json
```

| Check                                                                                              | Severity |
| -------------------------------------------------------------------------------------------------- | -------- |
| Same `dataset_name` and `dataset_version`                                                          | error    |
| Same `etl_name`, `etl_version`, `meds_version`                                                     | warning  |
| No more cohort subjects than dataset subjects, overall or per split                                | error    |
| Every cohort split exists in the dataset; no `<unassigned>` subjects                               | error    |
| Each split's share of the cohort within 5 points of its share of the dataset (`--share-tolerance`) | warning  |

A mismatch usually means the labels were extracted from another build of the dataset or with another
split file, or the cohort was filtered. Cohort counts are rounded, so a count may be up to half a rounding
step above the exact dataset count without being a violation. The check reads only the two documents, so
it discloses nothing they do not already publish.

On the eICU demo, the cohort example in [`cohort-examples/eicu_demo/default.json`](cohort-examples/eicu_demo/default.json)
(about 1,900 of the dataset's 2,174 subjects) passes all 12 checks against the dataset document of the same
build.

Age, history and sex are not compared. The dataset document measures age at the middle of each subject's
record instead of at prediction time, and it has no sex, so those numbers are not comparable.
Expectations that depend on the task, such as how large a share of the dataset a cohort should be, belong
to the caller. In Python: `check_cohort_against_dataset(cohort, dataset)`, which returns a report in the
format of `compare_summary_stats` (the dataset document is the baseline).

## Contrasting cohorts and datasets

`contrast_MEDS_populations` sets any number of stats files side by side as a "Table 1": a cohort
against the dataset it was selected from, cohorts of different tasks or datasets, or datasets against
each other. See [`contrast.md`](contrast.md).

```bash
contrast_MEDS_populations dataset.json cohort.json --markdown contrast.md
```

## Keeping stats files next to task definitions

`--output-root` places a file at `<root>/<dataset_name>/<dataset_version>/<task name>.json`, so a new
dataset version adds files instead of overwriting them:

```bash
extract_MEDS_cohort_stats labels/ meds/ --output-root cohort_stats \
	--task-config tasks/mortality/in_icu/first_24h.yaml --task-name mortality/in_icu/first_24h
```

`check_MEDS_cohort_stats` then compares each file's recorded task digest with the task YAML in the
repository. It reads no data, so it can run in public CI and flag the files someone with data access
needs to regenerate after a task is edited.

A file records two digests of its task YAML: `task.config_sha256`, of the file's bytes, and
`task.definition_sha256`, of the parsed YAML without its top-level `metadata` block, as canonical JSON
(so comments, formatting and key order don't count either). `metadata` describes the task (its
description, the datasets that support it) and defines no cohort, so an edit that only changes it, such
as unlisting a dataset, leaves the file fresh. Files written before `definition_sha256` existed match
only on the bytes:

```yaml
  - name: Cohort stats are up to date with the task definitions
    run: |
      uvx --from meds_summary_stats check_MEDS_cohort_stats \
        cohort_stats --tasks-dir src/MEDS_DEV/tasks
```

## Before releasing related cohorts

Each privacy rule above applies to one file, so it cannot stop two published files over almost the same
subjects from being subtracted to describe the few that differ. Two tasks whose cohorts differ by a
handful, two versions of a task, or a cohort that leaves out only a few of its dataset's subjects are such
pairs. The files do not record their subjects, so the check has to run where the labels are:

```bash
check_MEDS_cohort_release mortality/in_icu/first_24h=labels/mortality hypotension=labels/hypotension \
	--meds-dir meds/ --ledger /secure/release-ledger --record
```

It compares every pair of the cohorts given, each cohort with the dataset, and each cohort with every
cohort the ledger records as released for the same dataset. A pair that differs by 1 to
`min_cell_size - 1` subjects is a conflict, and the command exits 1. Release one of the two, or neither,
as it is. It prints only the names of conflicting cohorts, never a subject ID or the size of a small
difference. `--record` adds a clean set to the ledger, as a new file; nothing in it is ever rewritten.

The ledger holds subject IDs. Keep it with the data, under the same access rules, and never publish it.
Subject IDs are compared as they are, so a dataset version that re-keys its subjects cannot be checked
against releases before it. In Python: `check_release` and `record_release` in
`meds_summary_stats.cohort.release`.

## Publishing: what may leave the secure side

Cohort stats files are built to be published, but only under the conditions below. This is statistical
disclosure control, not differential privacy or a HIPAA expert determination: each data source's use
agreement still decides whether aggregate statistics may be published at all.

**Publishable:**

- **Files extracted with the default thresholds**, released as a batch that passed
    `check_MEDS_cohort_release`: every task for one dataset version, checked against each other, the
    dataset, and the ledger of earlier releases.
- **Anything computed only from published files**: `contrast_MEDS_populations` tables,
    `check_MEDS_cohort_against_dataset` and `compare_MEDS_cohort_stats` reports, and
    `check_MEDS_cohort_stats` freshness reports. They read nothing the files do not already publish.
- **Files from open datasets** (the MIMIC-IV and eICU demos), with any thresholds. That is the only
    reason [`unprotected.json`](cohort-examples/eicu_demo/unprotected.json) can be shown.

**Never published:**

- **The label files.** They hold subject IDs and prediction times.
- **The release ledger.** It holds subject IDs; keep it with the data, under the same access rules.
- **A file from a restricted dataset with any protection lowered**: `--min-cell-size`,
    `--min-outcome-cell-size`, `--min-numeric-cell-size` or `--min-cohort-size` below the default, or
    `--round-counts 1`. Not even for a test.
- **Both cohorts of a pair the release check flags.** Release one of them, or neither.
- **A file extracted outside the release batch**, such as a one-off extraction shared in an issue, a
    chat or a paper. Each one is a new pair to subtract from the published files, and the ledger never
    saw it.

**Known gaps.** The rules bound differencing between related files; they do not prevent it:

- Two files differing by `k` subjects give back those subjects' mean to about `std / k`, and show which
    quantile band they fall in. The release check keeps the files of one dataset at least
    `min_cell_size` subjects apart, but cannot see files published by others or across a re-keying of
    subject IDs. See [#41](https://github.com/Medical-Event-Data-Standard/meds_summary_stats/issues/41) for coarser rounding.
- A rounded count still changes in about one case in five when a few subjects differ, and then shows
    which cell they are in. See [#42](https://github.com/Medical-Event-Data-Standard/meds_summary_stats/issues/42) for perturbing counts instead.
- Dataset documents (the ETL baselines) publish exact counts, so two successive baselines that differ
    by one withdrawn subject give that subject's death status and data years back. Regenerate them once
    per ETL release, not for every pull request.

**A release, step by step:**

1. Extract every task for the dataset version with the default thresholds.
2. Run `check_MEDS_cohort_release` over all of them with `--ledger`. Hold back conflicting cohorts, then
    run it again with `--record`.
3. Run `check_MEDS_cohort_against_dataset` against the ETL's published dataset file, to confirm the
    cohorts come from that build.
4. Publish the stats files, and any contrast tables made from them. Keep the labels and the ledger on
    the secure side.

## Status

Not yet done: a run on a full dataset (so far only synthetic cohorts and the open MIMIC-IV and eICU demos),
and merging the three passes the extractor makes over the data shards with the dataset extractor's chunked
scan. Not computed for cohorts: numeric value moments, code concentration, ontology coverage, and
vocabulary digests.

The cohort rules (rounded counts, the outcome floor, small single counts, secondary suppression) apply to
cohort documents only. Whether dataset documents should adopt them is a separate decision, since it would
change every dataset document and every committed ETL baseline.
