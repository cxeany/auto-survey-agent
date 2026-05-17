"""Run a single deep-research query (prints final report and optional JSON metrics)."""

from __future__ import annotations

import argparse
import json
import sys

from survey_agent.logutil import configure_logging
from survey_agent.runner import invoke_deep_research_graph
from survey_agent.local_eval import local_eval_graph_result


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Single-query DeepResearch survey agent")
    parser.add_argument(
        "--query",
        default="目前降低大模型幻觉的主流方法与工程实践",
        help="Research question",
    )
    parser.add_argument("--max-round", type=int, default=2, help="Max retrieval rounds")
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Print only local JSON metrics (no full report on stdout)",
    )
    args = parser.parse_args(argv)

    print("🚀 启动 DeepResearch（单测）…\n", file=sys.stderr)

    result = invoke_deep_research_graph(query=args.query, max_round=args.max_round)
    report = result.get("final_report") or ""

    if not args.metrics_only:
        print(report)
        print()

    metrics = local_eval_graph_result(result)
    print("--- 本地测评（无 RAGAS / 无裁判 API） ---")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
