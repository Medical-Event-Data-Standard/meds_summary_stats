"""Privacy-safe summary statistics over task cohorts: MEDS label sets and the dataset they came from.

The labels can come from ACES or any other tool that writes the MEDS label schema (``subject_id``,
``prediction_time``, ``boolean_value``). See ``docs/cohort-stats.md``.
"""

from ..config import CohortConfig
from .compare import compare_cohort_stats, load_cohort_policy
from .consistency import check_cohort_against_dataset
from .extract import extract_cohort_stats, read_cohort_stats, write_cohort_stats
from .store import check_freshness, stats_path

__all__ = [
    "CohortConfig",
    "check_cohort_against_dataset",
    "check_freshness",
    "compare_cohort_stats",
    "extract_cohort_stats",
    "load_cohort_policy",
    "read_cohort_stats",
    "stats_path",
    "write_cohort_stats",
]
