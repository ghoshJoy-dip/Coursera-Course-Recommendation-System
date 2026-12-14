"""Generate the 30-query retrieval benchmark (`tests/eval_queries.json`).

Resolves ground-truth `course_id` lists by matching curated title keyword
patterns against `data/processed/courses_clean.csv` so every benchmark entry
is grounded in existing catalog IDs.

Usage:
    python scripts/build_eval_set.py
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

DATA_PATH = Path("data/processed/courses_clean.csv")
OUTPUT_PATH = Path("tests/eval_queries.json")

RAW_BENCHMARK: list[dict[str, Any]] = [
    # --- 15 Conceptual Queries (intent/synonym phrasing, minimal exact title overlap) ---
    {
        "query": "building intelligent chatbots and understanding human language",
        "category": "conceptual",
        "expected_title_keywords": ["Chatbot"],
    },
    {
        "query": "protecting company networks from hackers",
        "category": "conceptual",
        "expected_title_keywords": ["Network Security", "Securing Linux", "Cybersecurity"],
    },
    {
        "query": "telling stories with charts and dashboards for executives",
        "category": "conceptual",
        "expected_title_keywords": ["Storytelling with Tableau", "Dashboards and Reports"],
    },
    {
        "query": "teaching machines to recognize objects in photos and video",
        "category": "conceptual",
        "expected_title_keywords": ["Computer Vision", "Convolutional Neural Networks"],
    },
    {
        "query": "managing stress and improving daily mental wellbeing",
        "category": "conceptual",
        "expected_title_keywords": ["Well-Being", "Mindfulness", "Stress"],
    },
    {
        "query": "building websites and interactive user interfaces for the browser",
        "category": "conceptual",
        "expected_title_keywords": ["Web Development", "HTML, CSS", "Front-End", "React"],
    },
    {
        "query": "leading remote teams and motivating employees in organizations",
        "category": "conceptual",
        "expected_title_keywords": [
            "Leadership",
            "Leading Teams",
            "Managing People",
            "Organizational Behavior",
        ],
    },
    {
        "query": "understanding human behavior, memory, and how the brain works",
        "category": "conceptual",
        "expected_title_keywords": ["Psychology", "Neuroscience", "Cognitive"],
    },
    {
        "query": "negotiating salaries, business deals, and resolving workplace conflict",
        "category": "conceptual",
        "expected_title_keywords": ["Negotiation", "Conflict Resolution"],
    },
    {
        "query": "managing software releases, timelines, and agile delivery teams",
        "category": "conceptual",
        "expected_title_keywords": ["Project Management", "Agile", "Scrum"],
    },
    {
        "query": "diagnosing illnesses and understanding human anatomy and clinical care",
        "category": "conceptual",
        "expected_title_keywords": ["Anatomy", "Clinical", "Medical", "Healthcare"],
    },
    {
        "query": "designing user-friendly mobile apps and wireframes",
        "category": "conceptual",
        "expected_title_keywords": ["UX Design", "User Experience", "User Interface"],
    },
    {
        "query": "moving company servers and storage to online cloud infrastructure",
        "category": "conceptual",
        "expected_title_keywords": ["Cloud Computing", "AWS", "Google Cloud", "Azure"],
    },
    {
        "query": "reducing carbon emissions and tackling climate change sustainability",
        "category": "conceptual",
        "expected_title_keywords": ["Climate Change", "Sustainability", "Renewable Energy"],
    },
    {
        "query": "speaking persuasively in front of an audience and writing clearly",
        "category": "conceptual",
        "expected_title_keywords": [
            "Public Speaking",
            "Business Writing",
            "Communication Skills",
        ],
    },
    # --- 15 Keyword Queries (explicit tool, framework, or domain terms) ---
    {
        "query": "sql database querying for data analysis",
        "category": "keyword",
        "expected_title_keywords": ["SQL for Data Science", "Databases and SQL"],
    },
    {
        "query": "deep learning neural networks with tensorflow",
        "category": "keyword",
        "expected_title_keywords": ["Deep Learning", "TensorFlow"],
    },
    {
        "query": "docker and kubernetes container deployment",
        "category": "keyword",
        "expected_title_keywords": ["Docker", "Kubernetes"],
    },
    {
        "query": "financial accounting and reading balance sheets",
        "category": "keyword",
        "expected_title_keywords": ["Financial Accounting"],
    },
    {
        "query": "excel spreadsheets and pivot tables for business",
        "category": "keyword",
        "expected_title_keywords": ["Excel"],
    },
    {
        "query": "python programming for beginners",
        "category": "keyword",
        "expected_title_keywords": [
            "Python for Everybody",
            "Python Basics",
            "Programming for Everybody",
        ],
    },
    {
        "query": "power bi data visualization and business intelligence",
        "category": "keyword",
        "expected_title_keywords": ["Power BI"],
    },
    {
        "query": "git and github version control for software developers",
        "category": "keyword",
        "expected_title_keywords": ["Git and GitHub", "Version Control with Git"],
    },
    {
        "query": "linux command line and bash shell scripting",
        "category": "keyword",
        "expected_title_keywords": ["Linux"],
    },
    {
        "query": "search engine optimization and digital marketing strategy",
        "category": "keyword",
        "expected_title_keywords": [
            "Digital Marketing",
            "Search Engine Optimization",
            "SEO",
        ],
    },
    {
        "query": "supply chain logistics and inventory operations",
        "category": "keyword",
        "expected_title_keywords": ["Supply Chain"],
    },
    {
        "query": "natural language processing and transformer models",
        "category": "keyword",
        "expected_title_keywords": ["Natural Language Processing"],
    },
    {
        "query": "r programming and statistical data analysis",
        "category": "keyword",
        "expected_title_keywords": ["R Programming", "Statistics with R"],
    },
    {
        "query": "blockchain smart contracts and cryptocurrency",
        "category": "keyword",
        "expected_title_keywords": ["Blockchain"],
    },
    {
        "query": "corporate finance valuation and investment portfolio management",
        "category": "keyword",
        "expected_title_keywords": [
            "Corporate Finance",
            "Investment Management",
            "Financial Markets",
        ],
    },
]


def build_eval_queries(
    data_path: Path = DATA_PATH,
    output_path: Path = OUTPUT_PATH,
) -> list[dict[str, Any]]:
    """Resolve title keyword patterns into ground-truth course IDs and save JSON."""
    df = pd.read_csv(data_path)
    eval_dataset: list[dict[str, Any]] = []

    for item in RAW_BENCHMARK:
        pattern = "|".join(item["expected_title_keywords"])
        matched_ids = (
            df[df["title"].str.contains(pattern, case=False, regex=True)]["course_id"]
            .astype(str)
            .tolist()
        )
        if not matched_ids:
            raise ValueError(f"No courses matched query: {item['query']!r}")

        eval_dataset.append(
            {
                "query": item["query"],
                "category": item["category"],
                "relevant_course_ids": matched_ids,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(eval_dataset, indent=2), encoding="utf-8")
    return eval_dataset


def main() -> None:
    """CLI entry point to rebuild `tests/eval_queries.json` and print match counts."""
    dataset = build_eval_queries()
    conceptual_count = sum(1 for d in dataset if d["category"] == "conceptual")
    keyword_count = sum(1 for d in dataset if d["category"] == "keyword")

    print(
        f"Saved {len(dataset)} queries ({conceptual_count} conceptual, "
        f"{keyword_count} keyword) to {OUTPUT_PATH}"
    )
    for idx, entry in enumerate(dataset, start=1):
        print(
            f"  {idx:02d}. [{entry['category']:10s}] "
            f"({len(entry['relevant_course_ids']):3d} matches) {entry['query']}"
        )


if __name__ == "__main__":
    main()