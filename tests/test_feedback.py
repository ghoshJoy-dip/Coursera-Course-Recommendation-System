"""Unit tests for the local JSONL feedback logger and summary aggregator.

Uses pytest's temporary `tmp_path` directory so live telemetry in
`logs/feedback.jsonl` is never touched during test runs.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.feedback import load_feedback, log_feedback, summarize_feedback


def test_log_and_load_feedback(tmp_path: Path) -> None:
    """Verify valid votes are persisted as JSONL and deserialized cleanly."""
    log_file = tmp_path / "logs" / "feedback.jsonl"

    first = log_feedback(
        query="python for data analysis",
        retriever_version="v2_semantic_chromadb",
        course_id="course_0001",
        course_title="Python Basics for Beginners",
        rank=1,
        score=0.81234,
        vote="up",
        filters={"level": "Beginner", "min_rating": 4.5},
        latency_ms=24.567,
        log_path=log_file,
    )
    second = log_feedback(
        query="python for data analysis",
        retriever_version="v1_bm25_baseline",
        course_id="course_0042",
        course_title="Unrelated Course",
        rank=2,
        score=9.4,
        vote="down",
        log_path=log_file,
    )

    assert log_file.exists()
    assert first.score == 0.8123
    assert first.latency_ms == 24.57
    assert second.filters == {}

    events = load_feedback(log_path=log_file)
    assert len(events) == 2
    assert events[0].course_id == "course_0001"
    assert events[0].vote == "up"
    assert events[1].course_id == "course_0042"
    assert events[1].vote == "down"


def test_summarize_feedback_empty_and_grouped(tmp_path: Path) -> None:
    """Verify summary stats handle missing files and group accurately by retriever."""
    log_file = tmp_path / "feedback.jsonl"

    # Empty / non-existent log file returns zeroed metrics
    empty_summary = summarize_feedback(log_path=log_file)
    assert empty_summary == {
        "total_votes": 0,
        "thumbs_up": 0,
        "thumbs_down": 0,
        "approval_rate": 0.0,
        "by_retriever": {},
    }

    # Log 2 thumbs-up for v2 and 1 thumbs-down for v1
    for cid in ("course_0001", "course_0002"):
        log_feedback(
            query="machine learning",
            retriever_version="v2_semantic_chromadb",
            course_id=cid,
            course_title=f"Course {cid}",
            rank=1,
            score=0.75,
            vote="up",
            log_path=log_file,
        )

    log_feedback(
        query="machine learning",
        retriever_version="v1_bm25_baseline",
        course_id="course_0099",
        course_title="Course 99",
        rank=1,
        score=11.2,
        vote="down",
        log_path=log_file,
    )

    summary = summarize_feedback(log_path=log_file)
    assert summary["total_votes"] == 3
    assert summary["thumbs_up"] == 2
    assert summary["thumbs_down"] == 1
    assert summary["approval_rate"] == 66.7

    assert summary["by_retriever"]["v2_semantic_chromadb"] == {
        "total_votes": 2,
        "thumbs_up": 2,
        "thumbs_down": 0,
        "approval_rate": 100.0,
    }
    assert summary["by_retriever"]["v1_bm25_baseline"] == {
        "total_votes": 1,
        "thumbs_up": 0,
        "thumbs_down": 1,
        "approval_rate": 0.0,
    }


def test_log_feedback_validation_errors(tmp_path: Path) -> None:
    """Verify Pydantic rejects invalid vote labels, ranks, blank queries, or latencies."""
    log_file = tmp_path / "feedback.jsonl"

    with pytest.raises(ValidationError):
        log_feedback(
            query="python",
            retriever_version="v2_semantic_chromadb",
            course_id="course_0001",
            course_title="Python Basics",
            rank=1,
            score=0.5,
            vote="invalid",  # type: ignore[arg-type]
            log_path=log_file,
        )

    with pytest.raises(ValidationError):
        log_feedback(
            query="python",
            retriever_version="v2_semantic_chromadb",
            course_id="course_0001",
            course_title="Python Basics",
            rank=0,
            score=0.5,
            vote="up",
            log_path=log_file,
        )

    with pytest.raises(ValidationError):
        log_feedback(
            query="   ",
            retriever_version="v2_semantic_chromadb",
            course_id="course_0001",
            course_title="Python Basics",
            rank=1,
            score=0.5,
            vote="up",
            latency_ms=-1.0,
            log_path=log_file,
        )
