"""Semantic course retriever backed by Sentence-Transformers and ChromaDB.

Provides two capabilities:
1. Offline index building (`build_index`): Encodes cleaned course `search_text`
   into 384-dimensional L2-normalized embeddings using `all-MiniLM-L6-v2` and
   persists vectors + filterable metadata to a local ChromaDB directory.
2. Online semantic search (`SemanticCourseRetriever`): Encodes incoming user
   queries, applies metadata `where` filters in ChromaDB, and returns a ranked
   DataFrame matching the exact interface of `BM25CourseRetriever`.

Usage:
    python -m src.retriever_semantic --build
    python -m src.retriever_semantic --query "protecting company networks from hackers"
    python -m src.retriever_semantic --query "python data science" --level Beginner --top-k 5
"""

import argparse
from pathlib import Path
from typing import Any

import chromadb
import pandas as pd
from chromadb.api.types import Metadata
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_COLLECTION_NAME = "coursera_courses"
DEFAULT_PERSIST_DIR = Path("data/chroma_db")
DEFAULT_DATA_PATH = Path("data/processed/courses_clean.csv")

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

OUTPUT_COLUMNS = [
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
    "semantic_score",
]


def _build_where_filter(
    level: str | None = None,
    duration: str | None = None,
    learning_product: str | None = None,
    min_rating: float | None = None,
) -> dict[str, Any] | None:
    """Translate optional search filters into a ChromaDB `where` clause."""
    clauses: list[dict[str, Any]] = []
    if level is not None:
        clauses.append({"level": {"$eq": level}})
    if duration is not None:
        clauses.append({"duration": {"$eq": duration}})
    if learning_product is not None:
        clauses.append({"learning_product": {"$eq": learning_product}})
    if min_rating is not None:
        clauses.append({"rating": {"$gte": float(min_rating)}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def build_index(
    csv_path: Path | str = DEFAULT_DATA_PATH,
    persist_dir: Path | str = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 256,
) -> int:
    """Build (or rebuild) a persistent ChromaDB vector index from cleaned courses.

    Args:
        csv_path: Path to validated `courses_clean.csv`.
        persist_dir: Directory where ChromaDB stores SQLite + HNSW index files.
        collection_name: Name of the ChromaDB collection.
        model_name: HuggingFace Sentence-Transformers model identifier.
        batch_size: Number of records inserted per ChromaDB batch.

    Returns:
        Total number of indexed courses.

    Raises:
        ValueError: If required columns are missing from the CSV.
    """
    df = pd.read_csv(csv_path)
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)

    # Encode all course search_text entries into unit-length embeddings
    encoder = SentenceTransformer(model_name)
    embeddings = encoder.encode(
        df["search_text"].tolist(),
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    # Recreate the collection from scratch so DVC rebuilds remain idempotent
    client = chromadb.PersistentClient(path=str(persist_path))
    existing_names = [col.name for col in client.list_collections()]
    if collection_name in existing_names:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine", "embedding_model": model_name},
    )

    # Cast every field explicitly to native Python str/float/int for ChromaDB Metadata
    metadatas: list[Metadata] = [
        {
            "title": str(row["title"]),
            "institution": str(row["institution"]),
            "learning_product": str(row["learning_product"]),
            "subjects": str(row["subjects"]),
            "level": str(row["level"]),
            "duration": str(row["duration"]),
            "skills": str(row["skills"]),
            "rating": float(row["rating"]),
            "reviews": int(row["reviews"]),
        }
        for row in df.to_dict(orient="records")
    ]

    ids = df["course_id"].astype(str).tolist()
    documents = df["search_text"].astype(str).tolist()

    for start in range(0, len(df), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    return collection.count()


class SemanticCourseRetriever:
    """Meaning-based course recommender backed by ChromaDB and Sentence-Transformers."""

    def __init__(
        self,
        persist_dir: Path | str = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        """Connect to an existing persistent ChromaDB collection and load the encoder."""
        persist_path = Path(persist_dir)
        if not persist_path.exists():
            raise FileNotFoundError(
                f"ChromaDB directory not found at '{persist_path}'. "
                "Run `python -m src.retriever_semantic --build` first."
            )

        self.client = chromadb.PersistentClient(path=str(persist_path))
        self.collection = self.client.get_collection(name=collection_name)
        self.encoder = SentenceTransformer(model_name)

    def search(
        self,
        query: str,
        top_k: int = 5,
        level: str | None = None,
        duration: str | None = None,
        learning_product: str | None = None,
        min_rating: float | None = None,
        min_score: float | None = None,
    ) -> pd.DataFrame:
        """Retrieve top-k semantically similar courses with optional metadata filters.

        Args:
            query: Natural-language search phrase.
            top_k: Maximum number of courses to return.
            level: Optional difficulty filter (e.g., "Beginner").
            duration: Optional duration filter (e.g., "1 - 4 Weeks").
            learning_product: Optional format filter (e.g., "Course").
            min_rating: Optional minimum course rating threshold (0.0 to 5.0).
            min_score: Optional minimum cosine similarity threshold (-1.0 to 1.0).

        Returns:
            Ranked DataFrame of matching courses with a `semantic_score` column.
        """
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        cleaned_query = str(query).strip()
        total_docs = self.collection.count()
        if not cleaned_query or total_docs == 0:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)

        query_embedding = self.encoder.encode(
            [cleaned_query], normalize_embeddings=True
        ).tolist()
        where_filter = _build_where_filter(
            level=level,
            duration=duration,
            learning_product=learning_product,
            min_rating=min_rating,
        )

        raw = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, total_docs),
            where=where_filter,
            include=["metadatas", "documents", "distances"],
        )

        ids = (raw["ids"] or [[]])[0]
        metadatas = (raw["metadatas"] or [[]])[0]
        documents = (raw["documents"] or [[]])[0]
        distances = (raw["distances"] or [[]])[0]

        if not ids:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)

        rows: list[dict[str, Any]] = []
        for cid, meta, doc, dist in zip(ids, metadatas, documents, distances):
            # ChromaDB cosine distance = 1 - cosine_similarity
            similarity = round(float(1.0 - dist), 4)
            if min_score is not None and similarity < min_score:
                continue
            rows.append(
                {
                    "course_id": cid,
                    "title": meta["title"],
                    "institution": meta["institution"],
                    "learning_product": meta["learning_product"],
                    "subjects": meta["subjects"],
                    "level": meta["level"],
                    "duration": meta["duration"],
                    "skills": meta["skills"],
                    "rating": meta["rating"],
                    "reviews": meta["reviews"],
                    "search_text": doc,
                    "semantic_score": similarity,
                }
            )

        if not rows:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)

        results = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
        results = results.sort_values(
            by=["semantic_score", "rating", "reviews"],
            ascending=[False, False, False],
        )
        return results.head(top_k).reset_index(drop=True)


def main() -> None:
    """CLI entry point to build the ChromaDB index or query courses from the terminal."""
    parser = argparse.ArgumentParser(
        description="Build or query the semantic Coursera course index."
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build or rebuild the persistent ChromaDB index from cleaned CSV.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Search query (e.g., 'protecting company networks from hackers').",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to cleaned courses CSV (used with --build).",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=DEFAULT_PERSIST_DIR,
        help="Directory for persistent ChromaDB storage.",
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

    if not args.build and not args.query:
        parser.error("Provide --build to create the index, --query to search, or both.")

    if args.build:
        count = build_index(csv_path=args.data, persist_dir=args.persist_dir)
        print(f"Indexed {count} courses into {args.persist_dir}")

    if args.query:
        retriever = SemanticCourseRetriever(persist_dir=args.persist_dir)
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
                f"{rank}. [{row['semantic_score']:.4f}] {row['title']} "
                f"({row['institution']} | {row['level']} | {row['rating']}★)"
            )


if __name__ == "__main__":
    main()
