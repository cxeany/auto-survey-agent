"""
单次跑通 DeepResearch 并打印**本地测评**（不调用 RAGAS、不调用裁判 LLM，零额外 API）。
整条链路仍依赖你已配置的 Tavily / DeepSeek / Qdrant（与平时运行 agent 相同）。
"""

from __future__ import annotations

import argparse
import json
import sys

from agent_core import invoke_deep_research_graph
from survey_agent.local_eval import local_eval_graph_result


def main() -> None:
    parser = argparse.ArgumentParser(description="单条 query 跑调研 + 本地结构/检索测评")
    parser.add_argument(
        "--query",
        default="目前降低大模型幻觉的主流方法与工程实践",
        help="调研问题",
    )
    parser.add_argument("--max-round", type=int, default=2, help="最大检索轮次")
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="仅打印 JSON 测评结果，不打印全文报告（便于管道处理）",
    )
    args = parser.parse_args()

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
