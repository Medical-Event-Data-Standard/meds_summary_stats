# Contrasting populations

Every stats file describes a population. A dataset file describes every subject of a dataset; a cohort
file describes the subjects and prediction samples of a task. `contrast_MEDS_populations` sets any
number of them side by side as a "Table 1", the standard way to show how a selected population differs
from the one it was selected from:

```bash
# A cohort against the dataset it was selected from.
contrast_MEDS_populations dataset.json cohort.json

# Any mix: datasets against each other, cohorts of other tasks or other datasets.
contrast_MEDS_populations eicu.json mimic.json eicu_task.json mimic_task.json \
	--label eICU --label MIMIC-IV --label "eICU task" --label "MIMIC-IV task" --reference 0

# Write the table for a web page or a CI summary, and the values as JSON.
contrast_MEDS_populations dataset.json cohort.json --markdown contrast.md -o contrast.json --quiet
```

In Python, `contrast_populations(documents, labels=None, reference=0)` from
`meds_summary_stats.contrast` returns the same table. `render_text`, `render_markdown` and `to_dict()`
format it.

## Reading the table

Each column is a file and each row a measure. A distribution is shown as median \[first quartile,
third quartile\], or as mean (SD) when the file withholds the quartiles because the sample is too small.
A share is shown as a percentage. `—` means the file does not have the measure: a dataset has no
prevalence, and an older file may lack a newer field. `suppressed` means the file withheld it under
its privacy rules.

The last columns give each file's **standardized mean difference** (SMD) from the reference column (the
first, or `--reference`):

- for a distribution, the difference of the means over the pooled standard deviation,
    `(m - m_ref) / sqrt((s² + s_ref²) / 2)`;
- for a share, the same with binomial standard deviations,
    `(p - p_ref) / sqrt((p(1 - p) + p_ref(1 - p_ref)) / 2)`.

An SMD of at least 0.1 in either direction is the usual mark of a meaningful imbalance and is flagged
(`--smd-threshold` changes it). There are no p-values: with thousands of subjects every difference is
"significant", while an SMD means the same at any size. The command always exits 0, because a cohort
is meant to differ from its dataset. To check that a cohort comes from the dataset build it claims to,
use `check_MEDS_cohort_against_dataset`.

## Only like with like

A row lines up only quantities defined the same way in every file that has them:

| Section       | Measures                                                                       | In                                            |
| ------------- | ------------------------------------------------------------------------------ | --------------------------------------------- |
| Population    | subjects, samples                                                              | both; samples in cohorts                      |
| Whole record  | age at mid-follow-up, follow-up, record span, volume per subject, rate, deaths | datasets, and cohorts over their own subjects |
| At prediction | age at prediction, history before prediction, samples per subject              | cohorts                                       |
| Outcome       | prevalence over samples and over subjects                                      | cohorts                                       |
| Split, Sex    | each category's share of the subjects                                          | splits in both; demographics in cohorts       |

The whole-record measures of a cohort are computed by the dataset extractor's own code over the
cohort's subjects, so a cohort of every subject gives exactly the dataset's numbers. Age therefore
appears twice, at the middle of each subject's follow-up and at prediction time, and the two are never
compared with each other. The reference column decides which SMDs exist: against a dataset, the
prediction-time rows have none, so compare cohorts with a cohort as the reference.

Cohort counts are rounded (to 5 by default), so a cohort's shares are ratios of rounded counts and in
a small cohort can be off by a point or two. Their sum can exceed 100%.

## Example: the eICU demo and a hypotension cohort

The open [eICU-CRD demo](https://physionet.org/content/eicu-crd-demo/2.0.1/) (eICU_MEDS 0.5.0)
against the MEDS-DEV task `abnormal_lab/vital/hypotension/first_24h`, extracted from it with ACES:

| Measure                         | eICU demo               | Hypotension cohort      | SMD        |
| ------------------------------- | ----------------------- | ----------------------- | ---------- |
| **Population**                  |                         |                         |            |
| Subjects                        | 2,174                   | 500                     |            |
| Samples                         | —                       | 500                     |            |
| **Whole record**                |                         |                         |            |
| Age at mid-follow-up, years     | 66.5 [52.5, 77.5]       | 64.5 [51.5, 75.5]       | -0.076     |
| Follow-up, days                 | 4.67 [2.44, 9.18]       | 5.25 [3.58, 9.09]       | 0.035      |
| Record span, days               | 24,144 [19,185, 28,310] | 23,564 [18,815, 27,581] | -0.078     |
| Measurements per subject        | 2,884 [1,540, 5,712]    | 3,714 [2,276, 5,858]    | 0.053      |
| Events per subject              | 622 [344, 1,155]        | 769 [540, 1,178]        | 0.078      |
| Distinct codes per subject      | 202 [163, 251]          | 208 [170, 256]          | **0.102**  |
| Measurements per day            | 695 [398, 1,093]        | 695 [462, 1,030]        | -0.043     |
| Subjects with a recorded death  | 8.4%                    | 5.0%                    | **-0.135** |
| **At prediction**               |                         |                         |            |
| Age at prediction, years        | —                       | 64.5 [51.5, 75.5]       |            |
| History before prediction, days | —                       | 1.03 [1, 1.12]          |            |
| Measurements before prediction  | —                       | 1,250 [698, 1,826]      |            |
| Samples per subject             | —                       | 1 [1, 1]                |            |
| **Outcome**                     |                         |                         |            |
| Positive samples                | —                       | 31.0%                   |            |
| Subjects with a positive sample | —                       | 31.0%                   |            |
| **Split**                       |                         |                         |            |
| Split: held_out                 | 10.0%                   | 11.0%                   | 0.032      |
| Split: train                    | 80.0%                   | 78.0%                   | -0.049     |
| Split: tuning                   | 10.0%                   | 11.0%                   | 0.033      |
| **Sex**                         |                         |                         |            |
| sex: female                     | —                       | 38.0%                   |            |
| sex: male                       | —                       | 62.0%                   |            |

SMD against eICU demo; **bold** marks |SMD| ≥ 0.1.

The cohort is one ICU stay per subject, so its subjects look much like the dataset's on the
whole-record measures. It has fewer recorded deaths (SMD -0.135), as its definition predicts: the
task excludes subjects who die or are discharged within 48 hours of admission, and those whose mean
arterial pressure is already low in the first 24 hours.

## Privacy

The contrast reads only the stats files, which are privacy-safe on their own, so it discloses nothing
they do not already publish. Publishing many overlapping files is another matter: two files over almost
the same subjects can be subtracted. A cohort withholds its whole-record measures when 1 to
`min_cell_size - 1` dataset subjects are outside it, but that rule sees one cohort and its dataset,
not two cohorts or two versions; see "Related documents" in [`cohort-stats.md`](cohort-stats.md).
