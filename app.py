"""Streamlit web interface for the Coursera Course Recommendation System.

Features:
1. Live switcher between v2 Semantic Search (Sentence-Transformers + ChromaDB)
   and v1 Baseline Search (Okapi BM25).
2. Metadata filtering by difficulty level, chronological duration, learning
   product, and minimum course rating.
3. One-click relevance feedback (thumbs up / thumbs down) persisted via
   `src/feedback.py` to `logs/feedback.jsonl`.
4. Monitoring dashboard displaying offline MLflow/DVC benchmark metrics
   alongside live user approval rates.

Usage:
    streamlit run app.py
"""

import json
import time
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import streamlit as st

from src.feedback import (
    DEFAULT_LOG_PATH,
    load_feedback,
    log_feedback,
    summarize_feedback,
)
from src.retriever_bm25 import BM25CourseRetriever
from src.retriever_semantic import (
    DEFAULT_DATA_PATH,
    DEFAULT_PERSIST_DIR,
    SemanticCourseRetriever,
)

METRICS_PATH = Path("reports/eval_metrics.json")
EVAL_QUERIES_PATH = Path("tests/eval_queries.json")
SEMANTIC_MIN_SCORE = 0.30

DURATION_ORDER = [
    "Less Than 2 Hours",
    "1 - 4 Weeks",
    "1 - 3 Months",
    "3 - 6 Months",
]

SAMPLE_QUERIES = [
    "building intelligent chatbots and understanding human language",
    "protecting company networks from hackers",
    "telling stories with charts and dashboards for executives",
    "sql database querying for data analysis",
]

st.set_page_config(
    page_title="Coursera Course Recommender",
    page_icon="🎓",
    layout="wide",
)


def _sort_durations(values: list[str]) -> list[str]:
    """Sort duration buckets chronologically rather than alphabetically."""
    order_map = {label: idx for idx, label in enumerate(DURATION_ORDER)}
    return sorted(
        values, key=lambda val: (order_map.get(val, len(DURATION_ORDER)), val)
    )


@st.cache_data(show_spinner=False)
def load_catalog_metadata(csv_path: Path = DEFAULT_DATA_PATH) -> dict[str, list[str]]:
    """Load unique filter values from the cleaned course catalog."""
    df = pd.read_csv(csv_path)
    raw_durations = [str(d) for d in df["duration"].dropna().unique().tolist()]
    return {
        "levels": sorted(str(x) for x in df["level"].dropna().unique().tolist()),
        "durations": _sort_durations(raw_durations),
        "products": sorted(
            str(x) for x in df["learning_product"].dropna().unique().tolist()
        ),
    }


def load_eval_metrics(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    """Load offline retrieval evaluation metrics without caching stale files."""
    if not metrics_path.exists():
        return {}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _describe_eval_dataset(eval_path: Path = EVAL_QUERIES_PATH) -> str:
    """Summarize benchmark query count and category split for transparency."""
    if not eval_path.exists():
        return "Treat benchmark deltas as indicative."

    entries: list[dict[str, Any]] = json.loads(eval_path.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for entry in entries:
        cat = str(entry.get("category", "uncategorized"))
        counts[cat] = counts.get(cat, 0) + 1

    split_desc = ", ".join(f"{n} {cat}" for cat, n in sorted(counts.items()))
    return (
        f"Based on {len(entries)} labeled queries ({split_desc}); "
        "treat deltas as indicative."
    )


@st.cache_resource(show_spinner="Loading retrieval models and ChromaDB index...")
def load_retrievers(
    csv_path: Path = DEFAULT_DATA_PATH,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
) -> tuple[SemanticCourseRetriever, BM25CourseRetriever]:
    """Initialize and cache both retrievers once across user sessions."""
    semantic = SemanticCourseRetriever(persist_dir=persist_dir)
    bm25 = BM25CourseRetriever.from_csv(csv_path=csv_path)
    return semantic, bm25


def _record_vote(
    vote_key: str,
    query: str,
    retriever_version: str,
    course_id: str,
    course_title: str,
    rank: int,
    score: float,
    vote: Literal["up", "down"],
    filters: dict[str, Any],
    latency_ms: float,
) -> None:
    """Callback triggered when a user clicks thumbs up or thumbs down."""
    log_feedback(
        query=query,
        retriever_version=retriever_version,
        course_id=course_id,
        course_title=course_title,
        rank=rank,
        score=score,
        vote=vote,
        filters=filters,
        latency_ms=latency_ms,
        log_path=DEFAULT_LOG_PATH,
    )
    voted: dict[str, str] = st.session_state["voted_items"]
    voted[vote_key] = vote


def _render_course_card(
    row: dict[str, Any],
    rank: int,
    score_col: str,
    score_label: str,
    query: str,
    retriever_version: str,
    filters: dict[str, Any],
    latency_ms: float,
) -> None:
    """Render a single recommended course card with relevance feedback buttons."""
    course_id = str(row["course_id"])
    title = str(row["title"])
    score = float(row[score_col])
    vote_key = f"{retriever_version}::{query.strip().lower()}::{course_id}"
    voted_items: dict[str, str] = st.session_state["voted_items"]
    existing_vote = voted_items.get(vote_key)

    with st.container(border=True):
        info_col, action_col = st.columns([5, 1])

        with info_col:
            st.markdown(f"### {rank}. {title}")
            st.caption(
                f"**{row['institution']}** · {row['learning_product']} · "
                f"Level: **{row['level']}** · Duration: **{row['duration']}** · "
                f"Rating: **{float(row['rating']):.1f}★** ({int(row['reviews']):,} reviews)"
            )
            st.markdown(f"**Subjects:** {row['subjects']}")
            st.markdown(f"**Skills:** {row['skills']}")

        with action_col:
            st.metric(label=score_label, value=f"{score:.4f}")

            if existing_vote == "up":
                st.success("Marked relevant")
            elif existing_vote == "down":
                st.warning("Marked off-topic")
            else:
                up_col, down_col = st.columns(2)
                up_col.button(
                    "👍",
                    key=f"up_{vote_key}",
                    help="Relevant recommendation",
                    on_click=_record_vote,
                    args=(
                        vote_key,
                        query,
                        retriever_version,
                        course_id,
                        title,
                        rank,
                        score,
                        "up",
                        filters,
                        latency_ms,
                    ),
                )
                down_col.button(
                    "👎",
                    key=f"down_{vote_key}",
                    help="Not relevant to my query",
                    on_click=_record_vote,
                    args=(
                        vote_key,
                        query,
                        retriever_version,
                        course_id,
                        title,
                        rank,
                        score,
                        "down",
                        filters,
                        latency_ms,
                    ),
                )


def _render_monitoring_tab() -> None:
    """Render offline benchmark results and live user feedback telemetry."""
    st.subheader("Offline Retrieval Benchmark (`reports/eval_metrics.json`)")
    st.caption(_describe_eval_dataset())
    metrics = load_eval_metrics()

    if metrics and "v1_bm25_baseline" in metrics and "v2_semantic_chromadb" in metrics:
        v1 = metrics["v1_bm25_baseline"]
        v2 = metrics["v2_semantic_chromadb"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "HitRate@5 (v2 Semantic)",
            f"{v2['hit_rate_at_5']:.2f}",
            delta=f"{v2['hit_rate_at_5'] - v1['hit_rate_at_5']:+.2f} vs BM25",
        )
        m2.metric(
            "MRR@5 (v2 Semantic)",
            f"{v2['mrr_at_5']:.4f}",
            delta=f"{v2['mrr_at_5'] - v1['mrr_at_5']:+.4f} vs BM25",
        )
        m3.metric(
            "Conceptual HitRate@5",
            f"{v2['conceptual_hit_rate_at_5']:.2f}",
            delta=(
                f"{v2['conceptual_hit_rate_at_5'] - v1['conceptual_hit_rate_at_5']:+.2f} "
                "vs BM25"
            ),
        )
        m4.metric(
            "Avg Query Latency",
            f"{v2['avg_latency_ms']:.1f} ms",
            delta=f"{v2['avg_latency_ms'] - v1['avg_latency_ms']:+.1f} ms vs BM25",
            delta_color="inverse",
        )

        comparison_df = pd.DataFrame(metrics).T
        st.dataframe(comparison_df, width="stretch")
    else:
        st.info(
            "Run `dvc repro` or `python -m src.evaluate` to populate benchmark metrics."
        )

    st.divider()
    st.subheader("Live User Feedback (`logs/feedback.jsonl`)")
    summary = summarize_feedback(DEFAULT_LOG_PATH)

    if summary["total_votes"] == 0:
        st.info(
            "No feedback recorded yet. Rate a recommendation with 👍 or 👎 in the Search tab."
        )
        return

    f1, f2, f3 = st.columns(3)
    f1.metric("Total Votes Recorded", summary["total_votes"])
    f2.metric("Overall Approval Rate", f"{summary['approval_rate']}%")
    f3.metric(
        "Thumbs Up / Down",
        f"{summary['thumbs_up']} 👍 / {summary['thumbs_down']} 👎",
    )

    if summary["by_retriever"]:
        st.markdown("**Approval Breakdown by Retriever Version**")
        st.dataframe(pd.DataFrame(summary["by_retriever"]).T, width="stretch")

    events = load_feedback(DEFAULT_LOG_PATH)
    recent_rows = [
        {
            "Timestamp (UTC)": e.timestamp,
            "Retriever": e.retriever_version,
            "Query": e.query,
            "Rank": e.rank,
            "Course": e.course_title,
            "Score": e.score,
            "Vote": "👍" if e.vote == "up" else "👎",
        }
        for e in reversed(events[-20:])
    ]
    st.markdown("**Recent Feedback Events (Last 20)**")
    st.dataframe(pd.DataFrame(recent_rows), width="stretch")


def main() -> None:
    """Main Streamlit application entry point."""
    st.session_state.setdefault("voted_items", {})
    st.session_state.setdefault("search_query", SAMPLE_QUERIES[0])

    st.title("🎓 Coursera Course Recommendation System")
    st.caption(
        "Local-first NLP retrieval pipeline powered by Sentence-Transformers, "
        "ChromaDB, Okapi BM25, DVC, and MLflow."
    )

    try:
        catalog_meta = load_catalog_metadata()
        semantic_retriever, bm25_retriever = load_retrievers()
    except (OSError, ValueError, KeyError, pd.errors.EmptyDataError) as exc:
        st.error(
            f"Setup incomplete: {exc}\n\n"
            "Run `dvc pull` or `dvc repro` from your project root first."
        )
        st.stop()

    # Sidebar: Retriever switcher and metadata filters
    with st.sidebar:
        st.header("Retrieval Settings")
        engine_choice = st.radio(
            "Search Engine",
            options=[
                "v2 Semantic (ChromaDB + MiniLM)",
                "v1 Baseline (Okapi BM25)",
            ],
            index=0,
        )
        is_semantic = engine_choice.startswith("v2")
        retriever_version = (
            "v2_semantic_chromadb" if is_semantic else "v1_bm25_baseline"
        )

        top_k = st.slider(
            "Number of Recommendations", min_value=1, max_value=15, value=5
        )

        st.divider()
        st.header("Course Filters")
        selected_level = st.selectbox(
            "Difficulty Level", ["All", *catalog_meta["levels"]]
        )
        selected_duration = st.selectbox(
            "Duration", ["All", *catalog_meta["durations"]]
        )
        selected_product = st.selectbox(
            "Learning Product", ["All", *catalog_meta["products"]]
        )
        min_rating = st.slider(
            "Minimum Rating", min_value=0.0, max_value=5.0, value=0.0, step=0.1
        )

    level_filter = None if selected_level == "All" else selected_level
    duration_filter = None if selected_duration == "All" else selected_duration
    product_filter = None if selected_product == "All" else selected_product
    rating_filter = None if min_rating == 0.0 else float(min_rating)

    active_filters = {
        "level": level_filter,
        "duration": duration_filter,
        "learning_product": product_filter,
        "min_rating": rating_filter,
    }

    search_tab, monitor_tab = st.tabs(
        ["🔍 Course Search", "📊 Evaluation & Feedback Monitor"]
    )

    with search_tab:
        st.markdown("**Try a sample query:**")
        sample_cols = st.columns(len(SAMPLE_QUERIES))
        for col, sample in zip(sample_cols, SAMPLE_QUERIES):
            if col.button(sample, width="stretch"):
                st.session_state["search_query"] = sample

        with st.form(key="course_search_form"):
            query_input = st.text_input(
                "Describe what you want to learn or the skills you want to build:",
                key="search_query",
                placeholder="e.g., building intelligent chatbots and understanding human language",
            )
            submitted = st.form_submit_button("Search Courses", type="primary")

        if query_input.strip():
            start_time = time.perf_counter()
            if is_semantic:
                results_df = semantic_retriever.search(
                    query=query_input,
                    top_k=top_k,
                    level=level_filter,
                    duration=duration_filter,
                    learning_product=product_filter,
                    min_rating=rating_filter,
                )
                if (
                    not results_df.empty
                    and float(results_df["semantic_score"].iloc[0]) < SEMANTIC_MIN_SCORE
                ):
                    results_df = results_df.iloc[0:0]
                score_col = "semantic_score"
                score_label = "Cosine Similarity"
            else:
                results_df = bm25_retriever.search(
                    query=query_input,
                    top_k=top_k,
                    level=level_filter,
                    duration=duration_filter,
                    learning_product=product_filter,
                    min_rating=rating_filter,
                )
                score_col = "bm25_score"
                score_label = "BM25 Score"

            latency_ms = (time.perf_counter() - start_time) * 1000.0

            st.caption(
                f"Showing **{len(results_df)}** results using **{engine_choice}** "
                f"in **{latency_ms:.1f} ms**"
            )

            if results_df.empty:
                st.warning(
                    "No courses matched your query and filter combination. "
                    "Try broadening your filters or rephrasing your query."
                )
            else:
                records: list[dict[str, Any]] = [
                    {str(k): v for k, v in rec.items()}
                    for rec in results_df.to_dict(orient="records")
                ]
                for rank, row in enumerate(records, start=1):
                    _render_course_card(
                        row=row,
                        rank=rank,
                        score_col=score_col,
                        score_label=score_label,
                        query=query_input,
                        retriever_version=retriever_version,
                        filters=active_filters,
                        latency_ms=latency_ms,
                    )
        elif submitted:
            st.info("Enter a query to search.")

    with monitor_tab:
        _render_monitoring_tab()


if __name__ == "__main__":
    main()
