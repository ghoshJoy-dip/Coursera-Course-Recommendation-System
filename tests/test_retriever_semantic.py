"""Unit tests for the v2 Sentence-Transformers + ChromaDB semantic retriever.

Uses a small 3-course synthetic CSV inside pytest's temporary `tmp_path`
directory to test index creation, cosine similarity ranking, ChromaDB metadata
filtering, and error handling without modifying `data/chroma_db/`.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.retriever_semantic import (
    OUTPUT_COLUMNS,
    SemanticCourseRetriever,
    build_index,
)


def _sample_clean_df() -> pd.DataFrame:
    """Build a minimal 3-course DataFrame matching the cleaned schema."""
    return pd.DataFrame(
        [
            {
                "course_id": "course_0000",
                "title": "Convolutional Neural Networks for Visual Recognition",
                "institution": "DeepLearning.AI",
                "learning_product": "Course",
                "subjects": "Computer Science, Data Science",
                "level": "Intermediate",
                "duration": "1 - 3 Months",
                "skills": "Computer Vision, Deep Learning, Image Classification",
                "rating": 4.9,
                "reviews": 8500,
                "search_text": (
                    "Title: Convolutional Neural Networks for Visual Recognition | "
                    "Subjects: Computer Science, Data Science | "
                    "Skills: Computer Vision, Deep Learning, Image Classification"
                ),
            },
            {
                "course_id": "course_0001",
                "title": "Python Basics for Beginners",
                "institution": "University of Michigan",
                "learning_product": "Course",
                "subjects": "Computer Science",
                "level": "Beginner",
                "duration": "1 - 4 Weeks",
                "skills": "Python Programming, Variables, Loops",
                "rating": 4.7,
                "reviews": 15000,
                "search_text": (
                    "Title: Python Basics for Beginners | "
                    "Subjects: Computer Science | "
                    "Skills: Python Programming, Variables, Loops"
                ),
            },
            {
                "course_id": "course_0002",
                "title": "Corporate Finance and Valuation",
                "institution": "Wharton",
                "learning_product": "Specialization",
                "subjects": "Business",
                "level": "Advanced",
                "duration": "3 - 6 Months",
                "skills": "Valuation, Cash Flow, Corporate Finance",
                "rating": 4.6,
                "reviews": 4100,
                "search_text": (
                    "Title: Corporate Finance and Valuation | "
                    "Subjects: Business | "
                    "Skills: Valuation, Cash Flow, Corporate Finance"
                ),
            },
        ]
    )


def test_build_index_and_semantic_search(tmp_path: Path) -> None:
    """Verify conceptual queries rank semantically matching courses #1."""
    csv_path = tmp_path / "courses_clean.csv"
    chroma_dir = tmp_path / "chroma_test"
    _sample_clean_df().to_csv(csv_path, index=False)

    indexed_count = build_index(csv_path=csv_path, persist_dir=chroma_dir)
    assert indexed_count == 3

    retriever = SemanticCourseRetriever(persist_dir=chroma_dir)
    # Query shares zero exact title words with "Convolutional Neural Networks..."
    results = retriever.search(
        "teaching computers to recognize objects in photos", top_k=2
    )

    assert len(results) == 2
    assert list(results.columns) == OUTPUT_COLUMNS
    assert results.iloc[0]["course_id"] == "course_0000"
    assert 0.0 < results.iloc[0]["semantic_score"] <= 1.0


def test_search_applies_chromadb_metadata_filters(tmp_path: Path) -> None:
    """Verify level, duration, learning_product, and min_rating filter accurately."""
    csv_path = tmp_path / "courses_clean.csv"
    chroma_dir = tmp_path / "chroma_test"
    _sample_clean_df().to_csv(csv_path, index=False)

    build_index(csv_path=csv_path, persist_dir=chroma_dir)
    retriever = SemanticCourseRetriever(persist_dir=chroma_dir)

    results = retriever.search(
        query="programming and technology",
        top_k=5,
        level="Beginner",
        duration="1 - 4 Weeks",
        learning_product="Course",
        min_rating=4.5,
    )

    assert len(results) == 1
    assert results.iloc[0]["course_id"] == "course_0001"


def test_search_blank_query_and_validation_errors(tmp_path: Path) -> None:
    """Verify blank queries return empty DataFrames and invalid inputs raise errors."""
    # Non-existent persist directory must fail fast
    with pytest.raises(FileNotFoundError, match="ChromaDB directory not found"):
        SemanticCourseRetriever(persist_dir=tmp_path / "does_not_exist")

    csv_path = tmp_path / "courses_clean.csv"
    chroma_dir = tmp_path / "chroma_test"
    _sample_clean_df().to_csv(csv_path, index=False)
    build_index(csv_path=csv_path, persist_dir=chroma_dir)

    retriever = SemanticCourseRetriever(persist_dir=chroma_dir)

    blank_results = retriever.search("   ")
    assert blank_results.empty
    assert list(blank_results.columns) == OUTPUT_COLUMNS

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        retriever.search("python", top_k=0)


def test_build_index_missing_columns_raises(tmp_path: Path) -> None:
    """Verify build_index rejects CSV files missing required schema columns."""
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame([{"title": "Missing other columns"}]).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        build_index(csv_path=bad_csv, persist_dir=tmp_path / "chroma_bad")


def test_search_min_score_cutoff(tmp_path: Path) -> None:
    """Verify min_score filters out low-similarity matches cleanly."""
    csv_path = tmp_path / "courses_clean.csv"
    chroma_dir = tmp_path / "chroma_test"
    _sample_clean_df().to_csv(csv_path, index=False)

    build_index(csv_path=csv_path, persist_dir=chroma_dir)
    retriever = SemanticCourseRetriever(persist_dir=chroma_dir)

    # An unreachable threshold should drop all rows and return the standard schema
    results = retriever.search(
        query="teaching computers to recognize objects in photos",
        top_k=5,
        min_score=0.99,
    )
    assert results.empty
    assert list(results.columns) == OUTPUT_COLUMNS

def test_search_min_score_keeps_results_above_threshold(tmp_path: Path) -> None:
    """Verify min_score drops only rows below the threshold and keeps the rest."""
    csv_path = tmp_path / "courses_clean.csv"
    chroma_dir = tmp_path / "chroma_test"
    _sample_clean_df().to_csv(csv_path, index=False)

    build_index(csv_path=csv_path, persist_dir=chroma_dir)
    retriever = SemanticCourseRetriever(persist_dir=chroma_dir)
    query = "teaching computers to recognize objects in photos"

    baseline = retriever.search(query=query, top_k=5)
    assert len(baseline) >= 2

    scores = sorted(baseline["semantic_score"].tolist())
    threshold = (scores[0] + scores[1]) / 2

    filtered = retriever.search(query=query, top_k=5, min_score=threshold)

    assert 0 < len(filtered) < len(baseline)
    assert (filtered["semantic_score"] >= threshold).all()