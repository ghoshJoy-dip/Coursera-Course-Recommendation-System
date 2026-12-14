"""Offline retrieval benchmark and MLflow experiment logger.

Evaluates both the v1 Okapi BM25 retriever and the v2 Sentence-Transformers +
ChromaDB semantic retriever against `tests/eval_queries.json`. Computes
HitRate@K, MRR@K, Recall@K (overall and split by query category), and average
query latency, logging each model as a separate MLflow run under `mlruns/`.

Usage:
    python -m src.evaluate
    python -m src.evaluate --top-k 5 --eval-file tests/eval_queries.json
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Protocol

import mlflow

from src.retriever_bm25 import BM25CourseRetriever
from src.retriever_semantic import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_NAME,
    DEFAULT_PERSIST_DIR,
    SemanticCourseRetriever,
)

DEFAULT_EVAL_PATH = Path("tests/eval_queries.json")
DEFAULT_MLRUNS_DIR = Path("mlruns")
DEFAULT_METRICS_PATH = Path("reports/eval_metrics.json")
EXPERIMENT_NAME = "coursera-course-retrieval"


class CourseRetriever(Protocol):
    """Structural interface shared by v1 BM25 and v2 Semantic retrievers."""

    def search(self, query: str, top_k: int = 5) -> Any:
        """Return a DataFrame containing a `course_id` column."""
        ...


def compute_ir_metrics(
    predictions: list[list[str]],
    ground_truth: list[set[str]],
    k: int,
) -> dict[str, float]:
    """Compute HitRate@K, MRR@K, and Recall@K across a list of queries.

    Args:
        predictions: Ranked lists of predicted `course_id` strings per query.
        ground_truth: Sets of relevant `course_id` strings per query.
        k: Cutoff rank K.

    Returns:
        Dictionary of rounded metric scores.
    """
    if not ground_truth:
        return {
            f"hit_rate_at_{k}": 0.0,
            f"mrr_at_{k}": 0.0,
            f"recall_at_{k}": 0.0,
        }

    hits = 0
    reciprocal_ranks: list[float] = []
    recalls: list[float] = []

    for preds, relevant in zip(predictions, ground_truth):
        top_preds = preds[:k]
        matched = [cid for cid in top_preds if cid in relevant]

        # HitRate@K: 1 if at least one relevant course appears in top K
        if matched:
            hits += 1

        # MRR@K: Reciprocal of the 1-based rank of the first relevant course
        first_rank = next(
            (idx for idx, cid in enumerate(top_preds, start=1) if cid in relevant),
            None,
        )
        reciprocal_ranks.append(1.0 / first_rank if first_rank is not None else 0.0)

        # Recall@K: Fraction of all known relevant courses captured in top K
        recalls.append(len(set(matched)) / len(relevant) if relevant else 0.0)

    n = len(ground_truth)
    return {
        f"hit_rate_at_{k}": round(hits / n, 4),
        f"mrr_at_{k}": round(sum(reciprocal_ranks) / n, 4),
        f"recall_at_{k}": round(sum(recalls) / n, 4),
    }


def evaluate_retriever(
    retriever: CourseRetriever,
    eval_entries: list[dict[str, Any]],
    top_k: int = 5,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Run all benchmark queries through a retriever and collect metrics + traces."""
    all_preds: list[list[str]] = []
    all_gt: list[set[str]] = []
    latencies_ms: list[float] = []
    per_query_logs: list[dict[str, Any]] = []

    # Group indices by query category ("conceptual" vs. "keyword") for slice metrics
    category_indices: dict[str, list[int]] = {}

    for idx, entry in enumerate(eval_entries):
        query = str(entry["query"])
        category = str(entry.get("category", "uncategorized"))
        relevant_ids = set(entry["relevant_course_ids"])

        start = time.perf_counter()
        results_df = retriever.search(query=query, top_k=top_k)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        pred_ids = results_df["course_id"].astype(str).tolist()
        all_preds.append(pred_ids)
        all_gt.append(relevant_ids)
        latencies_ms.append(elapsed_ms)
        category_indices.setdefault(category, []).append(idx)

        hits_in_top_k = [cid for cid in pred_ids if cid in relevant_ids]
        per_query_logs.append(
            {
                "query": query,
                "category": category,
                "hit": len(hits_in_top_k) > 0,
                "matched_ids": hits_in_top_k,
                "predicted_ids": pred_ids,
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    # Overall metrics across all queries
    metrics = compute_ir_metrics(all_preds, all_gt, k=top_k)
    metrics["avg_latency_ms"] = round(sum(latencies_ms) / len(latencies_ms), 2)

    # Category-specific HitRate@K and MRR@K (conceptual vs. keyword)
    for category, indices in sorted(category_indices.items()):
        cat_preds = [all_preds[i] for i in indices]
        cat_gt = [all_gt[i] for i in indices]
        cat_metrics = compute_ir_metrics(cat_preds, cat_gt, k=top_k)
        metrics[f"{category}_hit_rate_at_{top_k}"] = cat_metrics[f"hit_rate_at_{top_k}"]
        metrics[f"{category}_mrr_at_{top_k}"] = cat_metrics[f"mrr_at_{top_k}"]

    return metrics, per_query_logs


def run_benchmark(
    eval_path: Path = DEFAULT_EVAL_PATH,
    data_path: Path = DEFAULT_DATA_PATH,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    metrics_output_path: Path = DEFAULT_METRICS_PATH,
    top_k: int = 5,
) -> dict[str, dict[str, float]]:
    """Evaluate v1 BM25 and v2 Semantic retrievers and log both runs to MLflow."""
    eval_entries: list[dict[str, Any]] = json.loads(
        eval_path.read_text(encoding="utf-8")
    )

    # Store both the SQLite tracking DB and run artifacts inside `mlruns/`
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    db_path = (mlruns_dir / "mlflow.db").resolve()
    artifacts_dir = (mlruns_dir / "artifacts").resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(
            name=EXPERIMENT_NAME,
            artifact_location=artifacts_dir.as_uri(),
        )
    mlflow.set_experiment(EXPERIMENT_NAME)

    models_to_evaluate: list[tuple[str, CourseRetriever, dict[str, Any]]] = [
        (
            "v1_bm25_baseline",
            BM25CourseRetriever.from_csv(data_path),
            {
                "retriever_type": "bm25",
                "algorithm": "BM25Okapi",
                "top_k": top_k,
                "num_eval_queries": len(eval_entries),
            },
        ),
        (
            "v2_semantic_chromadb",
            SemanticCourseRetriever(persist_dir=persist_dir),
            {
                "retriever_type": "semantic",
                "embedding_model": DEFAULT_MODEL_NAME,
                "vector_store": "chromadb",
                "collection_name": DEFAULT_COLLECTION_NAME,
                "distance_metric": "cosine",
                "top_k": top_k,
                "num_eval_queries": len(eval_entries),
            },
        ),
    ]

    summary: dict[str, dict[str, float]] = {}

    for run_name, retriever, params in models_to_evaluate:
        metrics, per_query_logs = evaluate_retriever(
            retriever=retriever,
            eval_entries=eval_entries,
            top_k=top_k,
        )
        summary[run_name] = metrics

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.log_dict(
                {"queries": per_query_logs},
                artifact_file="per_query_results.json",
            )

    # Save a compact JSON summary for DVC metrics tracking
    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    """CLI entry point to run offline evaluation and print a comparison table."""
    parser = argparse.ArgumentParser(
        description="Benchmark BM25 vs. Semantic retrievers and log to MLflow."
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=DEFAULT_EVAL_PATH,
        help="Path to ground-truth evaluation JSON.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to cleaned courses CSV.",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=DEFAULT_PERSIST_DIR,
        help="Path to persistent ChromaDB directory.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Cutoff rank K for HitRate@K, MRR@K, and Recall@K.",
    )
    args = parser.parse_args()

    summary = run_benchmark(
        eval_path=args.eval_file,
        data_path=args.data,
        persist_dir=args.persist_dir,
        top_k=args.top_k,
    )

    print("\n=== Offline Retrieval Benchmark (MLflow Logged) ===")
    for model_name, metrics in summary.items():
        print(f"\n[{model_name}]")
        for key, value in metrics.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
