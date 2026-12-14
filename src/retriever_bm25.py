"""Baseline keyword retriever using Okapi BM25 for Coursera courses.

Builds an in-memory BM25 index over the cleaned `search_text` corpus and
supports optional metadata filtering (level, duration, learning product,
minimum rating) so the interface matches our upcoming v2 semantic retriever.

Usage:
    python -m src.retriever_bm25 --query "machine learning python"
    python -m src.retriever_bm25 --query "sql data analysis" --level Beginner --top-k 5
"""

import argparse
import re
from pathlib import Path

import pandas as pd
from rank_bm25 import BM25Okapi

# Structural prefixes added during preprocessing that carry no topic signal
_PREFIX_PATTERN = re.compile(r"\b(?:Title|Subjects|Skills):\s*", re.IGNORECASE)

# Match lowercase words/numbers plus common tech symbols like C++ and C#
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[+#]+)?")

REQUIRED_COLUMNS = {
    "course_id",
    "title",
    "institution",
    "learning_product",
    "subjects",
    "level",
    "duration",
    "skills",
    "rating",
    "reviews",
    "search_text",
}


def tokenize(text: str) -> list[str]:
    """Normalize text and split it into searchable lowercase tokens."""
    cleaned = _PREFIX_PATTERN.sub(" ", str(text)).lower()
    return _TOKEN_PATTERN.findall(cleaned)


class BM25CourseRetriever:
    """Keyword-based course recommender backed by Okapi BM25."""

    def __init__(self, courses_df: pd.DataFrame) -> None:
        """Validate schema and index the course corpus with BM25."""
        missing_cols = REQUIRED_COLUMNS - set(courses_df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

        # Reset index to 0..N-1 so DataFrame positions align 1:1 with BM25 score arrays
        self.courses_df = courses_df.reset_index(drop=True).copy()
        tokenized_corpus = [tokenize(text) for text in self.courses_df["search_text"]]
        self.bm25 = BM25Okapi(tokenized_corpus)

    @classmethod
    def from_csv(
        cls, csv_path: Path | str = Path("data/processed/courses_clean.csv")
    ) -> "BM25CourseRetriever":
        """Load cleaned courses from CSV and initialize the retriever."""
        df = pd.read_csv(csv_path)
        return cls(df)

    def search(
        self,
        query: str,
        top_k: int = 5,
        level: str | None = None,
        duration: str | None = None,
        learning_product: str | None = None,
        min_rating: float | None = None,
    ) -> pd.DataFrame:
        """Retrieve top-k courses matching a query and optional metadata filters.

        Args:
            query: User search phrase (e.g., "deep learning with pytorch").
            top_k: Maximum number of courses to return.
            level: Optional difficulty filter (e.g., "Beginner").
            duration: Optional duration filter (e.g., "1 - 4 Weeks").
            learning_product: Optional format filter (e.g., "Course").
            min_rating: Optional minimum course rating threshold (0.0 to 5.0).

        Returns:
            Ranked DataFrame of matching courses with a `bm25_score` column.
        """
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        query_tokens = tokenize(query)
        if not query_tokens:
            return self.courses_df.iloc[0:0].assign(bm25_score=dtype_float_series())

        results = self.courses_df.copy()
        results["bm25_score"] = self.bm25.get_scores(query_tokens)

        # Exclude documents with zero keyword overlap
        results = results[results["bm25_score"] > 0]

        # Apply optional structured metadata filters
        if level is not None:
            results = results[results["level"] == level]
        if duration is not None:
            results = results[results["duration"] == duration]
        if learning_product is not None:
            results = results[results["learning_product"] == learning_product]
        if min_rating is not None:
            results = results[results["rating"] >= min_rating]

        # Rank by BM25 relevance first, breaking ties using course rating and popularity
        results = results.sort_values(
            by=["bm25_score", "rating", "reviews"],
            ascending=[False, False, False],
        )
        return results.head(top_k).reset_index(drop=True)


def dtype_float_series() -> pd.Series:
    """Return an empty float64 Series for consistent empty search results."""
    return pd.Series(dtype="float64")


def main() -> None:
    """CLI entry point to test BM25 course recommendations from the terminal."""
    parser = argparse.ArgumentParser(description="Search Coursera courses with BM25.")
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Search query (e.g., 'python machine learning').",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/courses_clean.csv"),
        help="Path to cleaned courses CSV.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of results.")
    parser.add_argument("--level", type=str, default=None, help="Filter by level.")
    parser.add_argument(
        "--duration", type=str, default=None, help="Filter by duration."
    )
    parser.add_argument(
        "--product", type=str, default=None, help="Filter by learning product."
    )
    parser.add_argument(
        "--min-rating", type=float, default=None, help="Minimum course rating."
    )
    args = parser.parse_args()

    retriever = BM25CourseRetriever.from_csv(args.data)
    matches = retriever.search(
        query=args.query,
        top_k=args.top_k,
        level=args.level,
        duration=args.duration,
        learning_product=args.product,
        min_rating=args.min_rating,
    )

    if matches.empty:
        print("No matching courses found.")
        return

    for rank, (_, row) in enumerate(matches.iterrows(), start=1):
        print(
            f"{rank}. [{row['bm25_score']:.2f}] {row['title']} "
            f"({row['institution']} | {row['level']} | {row['rating']}★)"
        )


if __name__ == "__main__":
    main()
