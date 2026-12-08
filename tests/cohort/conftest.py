"""Fixtures for the cohort tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from cohort_helpers import build_cohort

if TYPE_CHECKING:
    from pathlib import Path

    import polars as pl


@pytest.fixture
def cohort(tmp_path: Path) -> tuple[Path, Path, pl.DataFrame]:
    """A 600-subject cohort with roughly 10% prevalence, shaped like a typical task."""
    return build_cohort(tmp_path)
