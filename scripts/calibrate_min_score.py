"""Calibrate the semantic top-1 confidence gate (`SEMANTIC_MIN_SCORE`).

Evaluates cosine similarity distributions across:
1. The 30 benchmark queries (`tests/eval_queries.json`) at ranks 1, 5, and 15.
2. Short and under-specified valid queries at ranks 1 and 5.
3. Negative/out-of-domain queries at rank 1.

Usage:
    python scripts/calibrate_min_score.py
"""

import json
from pathlib import Path



from src.retriever_semantic import SemanticCourseRetriever

EVAL_PATH = Path("tests/eval_queries.json")
THRESHOLD = 0.30

SHORT_QUERIES = [
    "python",
    "marketing",
    "learn to code",
    "something with data",
    "excel",
    "finance",
    "data science",
    "leadership",
    "ux design",
    "sql",
    "ai",
]

NEGATIVE_QUERIES = [
    "asdfghjkl",
    "zxqvbnm 12345",
    "qwertyuiop",
    "how to bake sourdough bread",
    "best plumber near me",
    "live football scores today",
    "weather forecast tomorrow",
    "how to fix a leaking faucet",
    "chocolate chip cookie recipe",
    "cheap flights to tokyo",
    "symptoms of common cold",
    "car oil change tutorial",
    "gardening tips for tomatoes",
    "nba playoff standings",
    "dog training basics",
]


def main() -> None:
    """Run score distribution checks and print gate summary counts."""
    retriever = SemanticCourseRetriever()
    eval_queries = [
        item["query"] for item in json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    ]

    eval_r1, eval_r5, eval_r15 = [], [], []
    for q in eval_queries:
        scores = retriever.search(q, top_k=15)["semantic_score"].tolist()
        eval_r1.append(scores[0])
        eval_r5.append(scores[4])
        eval_r15.append(scores[14])

    short_r1, short_r5 = [], []
    for q in SHORT_QUERIES:
        scores = retriever.search(q, top_k=5)["semantic_score"].tolist()
        short_r1.append(scores[0])
        short_r5.append(scores[4])

    neg_r1 = [
        float(retriever.search(q, top_k=1)["semantic_score"].iloc[0])
        for q in NEGATIVE_QUERIES
    ]

    valid_r1 = eval_r1 + short_r1
    rejected_valid = sum(s < THRESHOLD for s in valid_r1)
    rejected_neg = sum(s < THRESHOLD for s in neg_r1)

    print(f"Operating threshold: {THRESHOLD:.2f}")
    print(
        f"30-Eval   min top1/r5/r15: {min(eval_r1):.4f} / {min(eval_r5):.4f} / "
        f"{min(eval_r15):.4f} | r5<{THRESHOLD}: {sum(s < THRESHOLD for s in eval_r5)} "
        f"| r15<{THRESHOLD}: {sum(s < THRESHOLD for s in eval_r15)}"
    )
    print(
        f"11-Short  min top1/r5:     {min(short_r1):.4f} / {min(short_r5):.4f} "
        f"| top1<{THRESHOLD}: {sum(s < THRESHOLD for s in short_r1)}"
    )
    print(
        f"15-Neg    max top1:        {max(neg_r1):.4f} "
        f"| rejected (<{THRESHOLD}): {rejected_neg} of {len(neg_r1)}"
    )
    print(
        f"Gate summary: {rejected_valid} of {len(valid_r1)} valid rejected, "
        f"{rejected_neg} of {len(neg_r1)} negative rejected"
    )


if __name__ == "__main__":
    main()