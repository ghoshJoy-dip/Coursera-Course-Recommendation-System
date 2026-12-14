"""Data preprocessing and schema validation pipeline for Coursera courses.

Reads the raw Coursera CSV, normalizes whitespace, deduplicates multi-subject
entries by merging their subjects and skills, builds a structured `search_text`
field for downstream NLP retrieval, validates every row against a Pydantic
schema, and writes the cleaned dataset to disk.

Usage:
    python -m src.preprocessing
    python -m src.preprocessing --input data/raw/Coursera.csv --output data/processed/courses_clean.csv
"""

import argparse
import re
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

# Mapping from raw CSV headers to standardized snake_case column names
RAW_COLUMN_MAP = {
    "Title": "title",
    "Subject": "subjects",
    "Institution": "institution",
    "Learning Product": "learning_product",
    "Level": "level",
    "Duration": "duration",
    "Gained Skills": "skills",
    "Rate": "rating",
    "Reviews": "reviews",
}


class CourseRecord(BaseModel):
    """Pydantic data contract enforced on every cleaned course row."""

    course_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    institution: str = Field(min_length=1)
    learning_product: Literal[
        "Course",
        "Specialization",
        "Guided Project",
        "Professional Certificate",
        "Project",
    ]
    subjects: str = Field(min_length=1)
    level: Literal["Beginner", "Intermediate", "Mixed", "Advanced"]
    duration: Literal[
        "Less Than 2 Hours",
        "1 - 4 Weeks",
        "1 - 3 Months",
        "3 - 6 Months",
    ]
    skills: str = Field(min_length=1)
    rating: float = Field(ge=0.0, le=5.0)
    reviews: int = Field(ge=0)
    search_text: str = Field(min_length=1)


def normalize_whitespace(text: str) -> str:
    """Collapse repeated internal whitespace and strip leading/trailing spaces."""
    return re.sub(r"\s+", " ", str(text)).strip()


def merge_comma_values(series: pd.Series) -> str:
    """Combine comma-separated strings across duplicate rows without repeats.

    Preserves original casing and first-seen order while deduplicating
    case-insensitively.
    """
    items: list[str] = []
    seen: set[str] = set()
    for val in series:
        for part in str(val).split(","):
            cleaned = normalize_whitespace(part)
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                items.append(cleaned)
    return ", ".join(items)


def clean_courses(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, deduplicate, and engineer NLP features from raw course data.

    Args:
        df: Raw DataFrame loaded from Coursera.csv.

    Returns:
        Deduplicated DataFrame with `course_id` and `search_text` columns.

    Raises:
        ValueError: If any required raw columns are missing.
    """
    # Fail fast if the raw CSV schema has changed
    missing_cols = set(RAW_COLUMN_MAP) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing expected columns: {sorted(missing_cols)}")

    clean_df = df.rename(columns=RAW_COLUMN_MAP).copy()

    # Clean whitespace before grouping so space-only differences still deduplicate
    for col in clean_df.select_dtypes(include="str").columns:
        clean_df[col] = clean_df[col].map(normalize_whitespace)

    # Merge courses listed under multiple subjects while keeping original row order
    clean_df = clean_df.groupby(
        ["title", "institution", "learning_product"],
        as_index=False,
        sort=False,
    ).agg(
        {
            "subjects": merge_comma_values,
            "level": "first",
            "duration": "first",
            "skills": merge_comma_values,
            "rating": "max",
            "reviews": "max",
        }
    )

    # Deterministic string IDs for downstream vector store indexing (ChromaDB)
    clean_df.insert(0, "course_id", [f"course_{i:04d}" for i in range(len(clean_df))])

    # Preserve natural casing/punctuation for Sentence-Transformers; BM25 tokenizes later
    clean_df["search_text"] = (
        "Title: "
        + clean_df["title"]
        + " | Subjects: "
        + clean_df["subjects"]
        + " | Skills: "
        + clean_df["skills"]
    )
    return clean_df


def validate_courses(df: pd.DataFrame) -> pd.DataFrame:
    """Validate every row against `CourseRecord` and return a clean DataFrame."""
    validated = [
        CourseRecord.model_validate(row).model_dump()
        for row in df.to_dict(orient="records")
    ]
    return pd.DataFrame(validated)


def run_preprocessing(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Execute the full load -> clean -> validate -> save preprocessing pipeline."""
    raw_df = pd.read_csv(input_path)
    clean_df = clean_courses(raw_df)
    validated_df = validate_courses(clean_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    validated_df.to_csv(output_path, index=False)
    return validated_df


def main() -> None:
    """CLI entry point for running preprocessing from the terminal or DVC."""
    parser = argparse.ArgumentParser(description="Clean and validate Coursera dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/Coursera.csv"),
        help="Path to raw Coursera CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/courses_clean.csv"),
        help="Path to save cleaned CSV.",
    )
    args = parser.parse_args()

    result_df = run_preprocessing(args.input, args.output)
    print(f"Saved {len(result_df)} validated courses to {args.output}")


if __name__ == "__main__":
    main()
