"""Unit tests for the Coursera data preprocessing and validation pipeline.

Uses small, self-contained synthetic DataFrames so tests run in milliseconds
without depending on the full raw dataset.
"""

from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from src.preprocessing import (
    clean_courses,
    merge_comma_values,
    normalize_whitespace,
    run_preprocessing,
    validate_courses,
)


def _sample_raw_df() -> pd.DataFrame:
    """Build a minimal 2-row DataFrame representing a duplicate multi-subject course."""
    return pd.DataFrame(
        [
            {
                "Subject": "Data Science",
                "Title": "Python  for   Data Science",  # intentional extra spaces
                "Institution": "IBM",
                "Learning Product": "Course",
                "Level": "Beginner",
                "Duration": "1 - 3 Months",
                "Gained Skills": "Python, Pandas, SQL",
                "Rate": 4.6,
                "Reviews": 1000,
            },
            {
                "Subject": "Information Technology",
                "Title": "Python for Data Science",
                "Institution": "IBM",
                "Learning Product": "Course",
                "Level": "Beginner",
                "Duration": "1 - 3 Months",
                "Gained Skills": "python, Data Analysis",  # case-insensitive duplicate
                "Rate": 4.7,
                "Reviews": 1200,
            },
        ]
    )


def test_normalize_whitespace() -> None:
    """Verify internal spaces, tabs, and newlines collapse to single spaces."""
    raw = "  Machine\t Learning \n  Basics  "
    assert normalize_whitespace(raw) == "Machine Learning Basics"


def test_merge_comma_values() -> None:
    """Verify comma-separated values merge without case-insensitive duplicates."""
    series = pd.Series(["Python, SQL", "python,  Machine Learning, sql"])
    assert merge_comma_values(series) == "Python, SQL, Machine Learning"


def test_clean_courses_deduplicates_and_merges() -> None:
    """Verify duplicate courses merge subjects/skills and generate IDs and search_text."""
    cleaned = clean_courses(_sample_raw_df())

    # Two rows representing the same course must collapse into one
    assert len(cleaned) == 1

    row = cleaned.iloc[0]
    assert row["course_id"] == "course_0000"
    assert row["title"] == "Python for Data Science"
    assert row["subjects"] == "Data Science, Information Technology"
    assert row["skills"] == "Python, Pandas, SQL, Data Analysis"
    assert row["rating"] == 4.7
    assert row["reviews"] == 1200
    assert "Title: Python for Data Science" in row["search_text"]
    assert "Subjects: Data Science, Information Technology" in row["search_text"]


def test_clean_courses_missing_columns_raises() -> None:
    """Verify pipeline fails fast if required raw CSV headers are missing."""
    bad_df = pd.DataFrame([{"Title": "Only One Column"}])
    with pytest.raises(ValueError, match="Missing expected columns"):
        clean_courses(bad_df)


def test_validate_courses_rejects_invalid_data() -> None:
    """Verify Pydantic catches out-of-range ratings or invalid categorical values."""
    cleaned = clean_courses(_sample_raw_df())
    cleaned.loc[0, "rating"] = 5.5  # invalid: exceeds max 5.0

    with pytest.raises(ValidationError):
        validate_courses(cleaned)


def test_run_preprocessing_end_to_end(tmp_path: Path) -> None:
    """Verify full CSV read -> clean -> validate -> CSV write using a temp folder."""
    # tmp_path is a built-in pytest fixture that creates and auto-deletes a temp dir
    input_csv = tmp_path / "raw.csv"
    output_csv = tmp_path / "clean.csv"
    _sample_raw_df().to_csv(input_csv, index=False)

    result_df = run_preprocessing(input_csv, output_csv)

    assert output_csv.exists()
    assert len(result_df) == 1
