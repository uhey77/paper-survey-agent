from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from survey_agent.graph import build_graph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="arXiv papers survey agent backed by SQLite and ChromaDB.",
    )
    parser.add_argument("query", help="arXiv search query")
    parser.add_argument(
        "--max",
        dest="max_results",
        type=int,
        default=5,
        help="maximum number of papers to fetch",
    )
    parser.add_argument(
        "--kb-dir",
        type=Path,
        default=Path("data"),
        help="directory for SQLite and ChromaDB files",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    if args.max_results < 1:
        raise SystemExit("--max は 1 以上を指定してください。")

    if not os.getenv("GOOGLE_API_KEY"):
        raise SystemExit(
            "GOOGLE_API_KEY が未設定です。`.env` に GOOGLE_API_KEY=... を設定してください。"
        )

    graph = build_graph()
    result = graph.invoke(
        {
            "query": args.query,
            "max_results": args.max_results,
            "kb_dir": str(args.kb_dir),
        }
    )

    papers = result.get("papers", [])
    summaries = result.get("summaries", [])
    errors = result.get("errors", [])

    print(f"query: {args.query}")
    print(f"papers: {len(papers)}")
    print(f"summarized: {len(summaries)}")
    print(f"saved: {result.get('saved_count', 0)}")
    print(f"knowledge_base: {args.kb_dir.resolve()}")

    if errors:
        print("\nerrors:")
        for error in errors:
            print(f"- {error}")

    if summaries:
        print("\nsummary preview:")
        for item in summaries:
            print(f"- {item.paper.title} ({item.paper.arxiv_id})")


if __name__ == "__main__":
    main()
