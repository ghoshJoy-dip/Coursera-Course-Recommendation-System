"""Unit tests for the v1 Okapi BM25 course retriever.

Uses a small in-memory DataFrame so tests execute in milliseconds without
reading the full processed CSV.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.retriever_bm25 import BM25CourseRetriever, tokenize


def _sample_clean_df() -> pd.DataFrame:
    """Build a minimal 3-course DataFrame matching the cleaned schema."""
    return pd.DataFrame(
        [
            {
                "course_id": "course_0000",
                "title": "Python for Data Science",
                "institution": "IBM",
                "learning_product": "Course",
                "subjects": "Data Science",
                "level": "Beginner",
                "duration": "1 - 3 Months",
                "skills": "Python, Pandas, NumPy",
                "rating": 4.7,
                "reviews": 5000,
                "search_text": (
                    "Title: Python for Data Science | Subjects: Data Science | "
                    "Skills: Python, Pandas, NumPy"
                ),
            },
            {
                "course_id": "course_0001",
                "title": "Deep Learning Specialization",
                "institution": "DeepLearning.AI",
                "learning_product": "Specialization",
                "subjects": "Computer Science, Data Science",
                "level": "Intermediate",
                "duration": "3 - 6 Months",
                "skills": "Neural Networks, Python, TensorFlow",
                "rating": 4.9,
                "reviews": 12000,
                "search_text": (
                    "Title: Deep Learning Specialization | "
                    "Subjects: Computer Science, Data Science | "
                    "Skills: Neural Networks, Python, TensorFlow"
                ),
            },
            {
                "course_id": "course_0002",
                "title": "Financial Accounting Fundamentals",
                "institution": "University of Virginia",
                "learning_product": "Course",
                "subjects": "Business",
                "level": "Beginner",
                "duration": "1 - 4 Weeks",
                "skills": "Accounting, Balance Sheet, Finance",
                "rating": 4.8,
                "reviews": 3200,
                "search_text": (
                    "Title: Financial Accounting Fundamentals | Subjects: Business | "
                    "Skills: Accounting, Balance Sheet, Finance"
                ),
            },
        ]
    )


def test_tokenize_strips_prefixes_and_keeps_tech_tokens() -> None:
    """Verify boilerplate labels are removed while C++/C# tokens survive."""
    text = "Title: Intro to C++ & C# | Subjects: Computer Science | Skills: Python"
    assert tokenize(text) == [
        "intro",
        "to",
        "c++",
        "c#",
        "computer",
        "science",
        "python",
    ]


def test_search_ranks_matches_and_excludes_zero_overlap() -> None:
    """Verify matching courses rank first and zero-score courses are dropped."""
    retriever = BM25CourseRetriever(_sample_clean_df())
    results = retriever.search("deep learning tensorflow", top_k=5)

    assert len(results) == 1
    assert results.iloc[0]["course_id"] == "course_0001"
    assert results.iloc[0]["bm25_score"] > 0


def test_search_applies_metadata_filters() -> None:
    """Verify level, duration, learning_product, and min_rating filters work together."""
    retriever = BM25CourseRetriever(_sample_clean_df())
    results = retriever.search(
        query="python",
        level="Beginner",
        duration="1 - 3 Months",
        learning_product="Course",
        min_rating=4.5,
    )

    assert len(results) == 1
    assert results.iloc[0]["course_id"] == "course_0000"


def test_search_unmatched_or_blank_query_returns_empty() -> None:
    """Verify queries with no valid tokens or zero hits return an empty DataFrame."""
    retriever = BM25CourseRetriever(_sample_clean_df())

    empty_tokens = retriever.search("Title:   ")
    no_hits = retriever.search("blockchain solidity")

    assert empty_tokens.empty
    assert "bm25_score" in empty_tokens.columns
    assert no_hits.empty


def test_retriever_invalid_inputs_raise() -> None:
    """Verify missing columns or non-positive top_k raise clear ValueErrors."""
    with pytest.raises(ValueError, match="Missing required columns"):
        BM25CourseRetriever(pd.DataFrame([{"title": "Incomplete"}]))

    retriever = BM25CourseRetriever(_sample_clean_df())
    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        retriever.search("python", top_k=0)


def test_from_csv_loads_and_searches(tmp_path: Path) -> None:
    """Verify BM25CourseRetriever.from_csv reads a CSV file and serves queries."""
    csv_path = tmp_path / "clean.csv"
    _sample_clean_df().to_csv(csv_path, index=False)

    retriever = BM25CourseRetriever.from_csv(csv_path)
    results = retriever.search("accounting")

    assert len(results) == 1
    assert results.iloc[0]["course_id"] == "course_0002"
