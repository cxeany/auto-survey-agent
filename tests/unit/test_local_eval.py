from __future__ import annotations

from survey_agent.local_eval import local_eval_graph_result, score_report_structure


def test_score_report_structure_detects_headings() -> None:
    report = """
# TL;DR (执行摘要)
1. a
# 正文分析
## x
body
# 证据引用列表
- clue
# 争议点与信息盲区
1. y
# 后续研究建议
1. z
[S1] cite
"""
    m = score_report_structure(report)
    assert m["required_sections_all_present"] is True
    assert m["citation_bracket_count"] >= 1


def test_local_eval_graph_result_minimal() -> None:
    result = {
        "final_report": "# TL;DR (执行摘要)\n1. ok\n",
        "retrieval_stats_by_round": [],
        "scored_sources": [],
        "evidence_items": [],
        "rag_chunks_for_session": [],
        "budget_round": 0,
        "max_round": 2,
    }
    out = local_eval_graph_result(result)
    assert "retrieval_stats" in out
    assert "report_structure" in out
