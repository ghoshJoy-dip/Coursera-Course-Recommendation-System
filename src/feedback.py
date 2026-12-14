"""Local JSONL feedback logger and aggregator for the Coursera recommender UI.

Validates user relevance feedback (thumbs up / thumbs down) with Pydantic v2
and appends each interaction as a structured JSON line to `logs/feedback.jsonl`.
Also provides summary helpers used by the Streamlit monitoring dashboard.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_LOG_PATH = Path("logs/feedback.jsonl")


class FeedbackEvent(BaseModel):
    """Schema for a single user relevance feedback interaction."""

    model_config = ConfigDict(str_strip_whitespace=True)

    timestamp: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    retriever_version: str = Field(..., min_length=1)
    course_id: str = Field(..., min_length=1)
    course_title: str = Field(..., min_length=1)
    rank: int = Field(..., ge=1)
    score: float
    vote: Literal["up", "down"]
    filters: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float | None = Field(default=None, ge=0.0)


def log_feedback(
    query: str,
    retriever_version: str,
    course_id: str,
    course_title: str,
    rank: int,
    score: float,
    vote: Literal["up", "down"],
    filters: dict[str, Any] | None = None,
    latency_ms: float | None = None,
    log_path: Path | str = DEFAULT_LOG_PATH,
) -> FeedbackEvent:
    """Validate and append a single feedback event to a JSONL log file.

    Args:
        query: Search query entered by the user.
        retriever_version: Identifier of the active retriever (e.g., "v2_semantic").
        course_id: Unique ID of the rated course.
        course_title: Display title of the rated course.
        rank: 1-based position of the course in the returned list.
        score: Similarity or BM25 relevance score assigned to the course.
        vote: Either `"up"` (relevant) or `"down"` (not relevant).
        filters: Optional dictionary of active sidebar filter values.
        latency_ms: Optional search execution time in milliseconds.
        log_path: Destination `.jsonl` file path.

    Returns:
        The validated `FeedbackEvent` written to disk.
    """
    event = FeedbackEvent(
        timestamp=datetime.now(UTC).isoformat(),
        query=query,
        retriever_version=retriever_version,
        course_id=course_id,
        course_title=course_title,
        rank=rank,
        score=round(float(score), 4),
        vote=vote,
        filters=filters or {},
        latency_ms=round(float(latency_ms), 2) if latency_ms is not None else None,
    )

    destination = Path(log_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(event.model_dump_json() + "\n")

    return event


def load_feedback(log_path: Path | str = DEFAULT_LOG_PATH) -> list[FeedbackEvent]:
    """Read all recorded feedback events from a JSONL file."""
    source = Path(log_path)
    if not source.exists():
        return []

    events: list[FeedbackEvent] = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                events.append(FeedbackEvent.model_validate_json(stripped))
    return events


def summarize_feedback(log_path: Path | str = DEFAULT_LOG_PATH) -> dict[str, Any]:
    """Aggregate vote counts and approval rates overall and per retriever version."""
    events = load_feedback(log_path=log_path)
    total = len(events)
    thumbs_up = sum(1 for e in events if e.vote == "up")
    thumbs_down = total - thumbs_up
    approval_rate = round((thumbs_up / total) * 100.0, 1) if total > 0 else 0.0

    grouped: dict[str, dict[str, int]] = {}
    for event in events:
        bucket = grouped.setdefault(event.retriever_version, {"up": 0, "down": 0})
        bucket[event.vote] += 1

    by_retriever: dict[str, dict[str, float | int]] = {}
    for version, counts in sorted(grouped.items()):
        ver_total = counts["up"] + counts["down"]
        by_retriever[version] = {
            "total_votes": ver_total,
            "thumbs_up": counts["up"],
            "thumbs_down": counts["down"],
            "approval_rate": (
                round((counts["up"] / ver_total) * 100.0, 1) if ver_total > 0 else 0.0
            ),
        }

    return {
        "total_votes": total,
        "thumbs_up": thumbs_up,
        "thumbs_down": thumbs_down,
        "approval_rate": approval_rate,
        "by_retriever": by_retriever,
    }
