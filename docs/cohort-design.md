# Cohort statistics — design

> This is the original plan. [`cohort-stats.md`](cohort-stats.md) describes what is built. Differences from the plan: sex
> defaults to the MEDS-DEV `patient_demographics` predicates instead of requiring a mapping; no
> vocabulary or label digest is emitted; comparison reuses `meds_summary_stats` as a dependency.

Privacy-safe summary statistics over a task cohort, from ACES or any other tool (a MEDS label set plus the MEDS dataset it was
extracted from). Sibling of [`meds_summary_stats`](https://github.com/Medical-Event-Data-Standard/meds_summary_stats):
same shape (one canonical JSON, `extract` + `compare`), same privacy contract, but the unit is a
*prediction sample* in a *task cohort*, not a dataset.

Working name: `meds_cohort_stats` (CLI: `extract_MEDS_cohort_stats`, `compare_MEDS_cohort_stats`).

## 1. Inputs

| Input                                                                                       | Required | Used for                                   |
| ------------------------------------------------------------------------------------------- | -------- | ------------------------------------------ |
| Labels directory (MEDS label schema: `subject_id`, `prediction_time`, `boolean_value`, ...) | yes      | everything                                 |
| MEDS dataset root                                                                           | yes      | splits, birth (age), history, subset stats |
| ACES task config YAML                                                                       | no       | task name, config digest                   |
| Demographics mapping (user config)                                                          | no       | sex and any other static category          |

## 2. Stats surface

### 2a. Cohort core (what you asked for)

- `counts`: `n_samples`, `n_subjects`, `n_positive_samples`, `n_subjects_with_positive`,
    `prevalence` (sample-level), `subject_prevalence`, null-label count, label type.
- `splits.by_split.<name>`: `n_samples`, `n_subjects`, `n_positive`, `prevalence`. Split names and
    subject counts are always the goal; see 4.1 for when a cell is withheld.
- `splits.mismatch`: label subjects missing from `subject_splits.parquet`, label shards whose
    subjects belong to another split.

### 2b. From the ask-meds cohort tab

| ask-meds element                                             | Included as                              | Change needed                                              |
| ------------------------------------------------------------ | ---------------------------------------- | ---------------------------------------------------------- |
| prediction samples / subjects / positives / prevalence tiles | `counts`                                 | none                                                       |
| median age (IQR)                                             | `age_at_prediction.{mean,std,quantiles}` | quantile gating, 90+ top-coded                             |
| median history before prediction                             | `history_days.{mean,std,quantiles}`      | quantile gating, no min/max                                |
| per-split table                                              | `splits.by_split`                        | outcome floor (4.1)                                        |
| age histogram with positives overlay                         | `age_at_prediction.by_bin`               | fixed bins, 90+ pooled, positives per bin often suppressed |
| sex bars                                                     | `demographics.sex`                       | needs user mapping; small categories rolled up             |
| prediction year bars                                         | `time.by_year`                           | sparse years rolled into `<suppressed>`                    |
| "extraction took N s over K shards"                          | `extracted_at`, `layout.n_label_shards`  | none                                                       |

### 2c. From meds_summary_stats, restricted to this cohort

Computed over cohort subjects only, and only rows with `time <= prediction_time` where that applies
(so the numbers describe model input, with no future leakage).

| meds_summary_stats block                                                                                 | Verdict            | Notes                                                                                                                      |
| -------------------------------------------------------------------------------------------------------- | ------------------ | -------------------------------------------------------------------------------------------------------------------------- |
| `counts` (events, measurements, unique codes, numeric moments, quality)                                  | keep               | over pre-prediction history                                                                                                |
| `per_subject` (`n_measurements`, `n_events`, `n_unique_codes`, `follow_up_days`, `measurements_per_day`) | keep, per *sample* | this is the "context length" distribution                                                                                  |
| `per_subject.age_years`                                                                                  | replace            | age at prediction time instead of mid-follow-up                                                                            |
| `per_subject.span_days`                                                                                  | drop               | dominated by birth; `history_days` replaces it                                                                             |
| `codes.digests`, `concentration`, `occurrence`                                                           | keep               | vocabulary seen by this cohort; digests only                                                                               |
| `code_metadata.ontology` (by vocabulary, coverage)                                                       | keep, opt-in       | same suppression; costs a join                                                                                             |
| `time.by_year`                                                                                           | keep               | of prediction times, not of measurements                                                                                   |
| `splits`                                                                                                 | keep, extended     | adds positives and prevalence                                                                                              |
| `layout`                                                                                                 | adapt              | label columns/dtypes/shards, not data shards                                                                               |
| `dataset_digest`                                                                                         | adapt              | `labels_digest` over label file bytes; parent's `dataset_digest.combined` copied in so a cohort is tied to a dataset build |
| `dataset` (dataset.json passthrough)                                                                     | keep               | provenance                                                                                                                 |
| `code_metadata` invariants, `dataset_parents`                                                            | drop               | dataset-level concerns, already covered upstream                                                                           |

### 2d. New, cohort-specific

- `per_subject.n_samples` and `n_positive_samples` distributions (repeat sampling per subject).
- `coverage`: fraction of dataset subjects (overall, per split) that enter the cohort.
- `quality`: duplicate `(subject_id, prediction_time)`, null prediction times, prediction before
    birth, prediction after the subject's last event, label subjects absent from data.
- `task`: name plus sha256 of the ACES config. Verbatim config is opt-in (see 4.8).
- Non-boolean labels: integer/float get moments and gated quantiles; categorical gets suppressed
    category counts. Boolean is the v1 target.

## 3. Reuse

`meds_summary_stats` exposes `flatten`, `policy`, `compare`, `report`, and `digests` publicly, and
`compare_summary_stats` works on any flattened document carrying `stats_schema_version` and
`config`. Plan: depend on it (pinned exactly, since it warns the API is unstable) for compare,
policy, report and digests, and ship our own default policy YAML.

The privacy helpers were private there at first and were vendored. Since the cohort code moved into
`meds_summary_stats`, both extractors share them from `meds_summary_stats.privacy`.

## 4. De-identification risk

Baseline: inherit the four rules (no code strings, no small cells, no extremes, no differencing on
moments). The cohort setting adds risks the dataset-level tool does not have.

| #    | Risk                                                                                                                                                                                                                                   | Severity      | Mitigation                                                                                                                                                                                                                                                                                               | Residual      |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| 4.1  | **Small outcome cells.** Positives per split or per age bin are far smaller than the cell. In the screenshot: held_out and tuning have 19 positives each, age 0-17 has 42 samples and a handful of positives.                          | high          | Two floors, both on *distinct subjects*: `min_cell_size` 20 for a cell, `min_outcome_cell_size` (default 20) for positives and for negatives. Below it, `n_positive` and `prevalence` are both withheld.                                                                                                 | low           |
| 4.2  | **Homogeneous cells.** 0% or 100% prevalence in a bin tells you every member's label (e.g. "no minor in this cohort had the outcome").                                                                                                 | high          | Same rule as 4.1: prevalence needs both positives and negatives above the outcome floor.                                                                                                                                                                                                                 | low           |
| 4.3  | **Sparse quasi-identifier cells.** Screenshot years 2019 (12) and 2020 (4), small sex categories, ages 90+.                                                                                                                            | high          | Suppress into a `<suppressed>` rollup; ages top-coded at 90; fixed bin edges only.                                                                                                                                                                                                                       | low           |
| 4.4  | **Samples are not subjects.** 1,279 samples over 600 subjects: a 25-sample cell can be 2 people.                                                                                                                                       | high          | Every floor counts distinct subjects. `per_subject.n_samples` has no max and gated quantiles.                                                                                                                                                                                                            | low           |
| 4.5  | **Recovery by subtraction inside one file.** A suppressed split equals total minus the others; positives equal samples times prevalence.                                                                                               | medium        | Secondary suppression: when exactly one cell of a partition is suppressed, the next-smallest is rolled up too. Prevalence is never emitted without its count rule passing.                                                                                                                               | low           |
| 4.6  | **Differencing across cohorts.** ACES makes nested cohorts cheap: task A and "task A plus one criterion" can differ by one subject, and exact counts give that subject's attributes back. Same for cohort versus parent dataset stats. | high          | Cannot be solved by suppression. Offer `--round-counts N` (off by default, recommended 5 or 10 for anything published), withhold the per-subject measures shared with the dataset document when the complement is below the floor, and document that sets of related cohorts need review before release. | **medium**    |
| 4.7  | **Membership is itself sensitive.** Inclusion criteria usually imply a diagnosis or event; a small cohort at a small site is a rare-condition count.                                                                                   | medium        | Refuse to emit below a whole-cohort floor (default 20 subjects) and say so in the output.                                                                                                                                                                                                                | low to medium |
| 4.8  | **Task config leaks.** Predicates contain dataset code strings, and a very narrow config describes its members.                                                                                                                        | medium        | Digest by default; verbatim config behind an explicit flag.                                                                                                                                                                                                                                              | low           |
| 4.9  | **Cross-tabs.** Age by sex by year by label isolates individuals quickly.                                                                                                                                                              | high if added | One-way marginals only, each optionally by label. No two-way demographic tables, ever.                                                                                                                                                                                                                   | low           |
| 4.10 | **Real calendar dates.** On data that is not date-shifted, the year histogram is true time.                                                                                                                                            | medium        | Year granularity only, suppressed; no first or last prediction date. Flag in the output whether the source declares date shifting, when known.                                                                                                                                                           | low           |
| 4.11 | **Identity digests.** A hash over the set of subject IDs lets someone test a guessed membership list; any published cohort digest can also be copied into a submission.                                                                | medium        | No subject-ID-set digest, ever. The label-file digest is off by default and never goes into a hosted file.                                                                                                                                                                                               | low           |
| 4.12 | **Free-form values.** Categorical labels or demographic category names can be arbitrary strings.                                                                                                                                       | medium        | Category names come only from the user's mapping; unmapped values are pooled as `other`.                                                                                                                                                                                                                 | low           |

Overall: with defaults, single-cohort output is low risk and comparable to `meds_summary_stats`.
The open item is 4.6. This is statistical disclosure control, not differential privacy and not a
HIPAA expert determination, and each source's DUA still decides whether aggregates may be published.

The ask-meds cohort tab as shown would not pass these defaults: the 2019 and 2020 year bars and
most of the per-age-bin positive overlays would be suppressed. With an outcome floor of 10 the
per-split table survives intact; with 20 it would lose positives and prevalence for held_out and
tuning.

## 5. Distribution

Public: MIT, on PyPI with trusted publishing, same layout and CI as the reference. Check the name
on PyPI before the first release.

## 6. Milestones

1. Scaffold: `src/` layout, uv, ruff, pre-commit, doctest-first pytest, CI (mirrors the reference).
2. Suppression engine (two floors, secondary suppression, optional count rounding) with hypothesis
    property tests: no subject ID, no code string, no cell under the floor, for any generated cohort.
3. Core extract: counts, splits, prevalence, layout, labels digest, quality.
4. Age, history, year, demographics mapping.
5. Subset stats from 2c (pre-prediction history, chunked by shard like upstream).
6. Compare, default policy, CLI, markdown report.
7. Adjacent-cohort differencing test (cohorts differing by one subject) to measure 4.6.
8. ask-meds reads this JSON instead of computing its own aggregates.

Tests use synthetic cohorts and the public MIMIC-IV demo only.

## 7. MEDS-DEV integration

Today a MEDS-DEV result is `{dataset, task, model, timestamp, result, version}`, submitted as a
GitHub issue. Validation checks types, known names, and a 1.5 KB size limit. Nothing checks that
the model was evaluated on the right cohort, and nothing records what a task's cohort looks like.

### 7a. Cohort stats files in the MEDS-DEV repo

One privacy-protected stats file per (dataset, task), committed next to the task definitions.

- Tracks task changes: each file records the sha256 of the task YAML it was extracted with. CI
    recomputes that from the repo, with no data access, and flags any file that is stale after a
    task edit. Someone with access regenerates it; the diff in the PR shows what the edit did to
    the cohort (size, prevalence, age, history). Public demo datasets can be regenerated in CI.
- Records the dataset version: every file has a required `provenance` block with `dataset_name`,
    `dataset_version`, `etl_name`, `etl_version` and `meds_version` (from `metadata/dataset.json`),
    plus the MEDS-DEV and ACES versions and the task YAML digest. Extraction fails in MEDS-DEV mode
    when `dataset_version` is missing, unless it is given on the command line.
- Files are stored per version, `<dataset>/<dataset_version>/<task>.json`, so a new dataset
    release adds files instead of overwriting them. Same version, different stats means the task or
    ETL changed; a new version is compared against the previous one with volume drift relaxed.
- A submission states its `dataset_version` and is compared against the file for that version;
    no file for that version means flagged, not rejected.
- Contains no row or file digest (see 7b), and counts are rounded (`--round-counts`), because the
    repo holds many nested tasks per dataset and a history of versions of each: risk 4.6 twice over.

### 7b. Submissions

- No cohort digest is published anywhere. A public reference digest could be pasted into a
    submission, and a digest inside a public issue is exposed the moment the first correct
    submission arrives. `labels_digest` is therefore off by default in every output.
- `pack_result` runs the extractor on the held_out labels actually evaluated, compares against the
    committed stats file under a tolerance policy, and fails locally on a mismatch. The submission
    carries the compact stats block; CI repeats the comparison.
- Optional audit commitment: sha256 over the predictions rows, salted with the submission's own
    model name and timestamp. It is unique per submission, so there is nothing to copy, and CI
    cannot check it; someone with data access can, if a result is ever questioned.

Limits: everything CI can check is public and so can be copied. This catches honest mistakes
(wrong split, stale task config, filtered cohort, different dataset build), not fabrication. A
tolerance check is also looser than a digest: a cohort that is off by a few samples passes.

## 8. Decisions needed

1. Outcome floor: decided, 20, the same floor as every other count (it was 10). Single counts
    outside a table, such as quality counters, are withheld from 1 to 19 as well.
2. Count rounding: on by default (recommended now that files are hosted publicly per task), or off with a flag.
3. Package name: decided. It was developed as `aces_cohort_stats`, then `meds_cohort_stats` (any labels in
    the MEDS label schema work, not only ACES output), and now lives in `meds_summary_stats.cohort`.
4. Sex: user-supplied code mapping (recommended) or a built-in guess at common conventions.
