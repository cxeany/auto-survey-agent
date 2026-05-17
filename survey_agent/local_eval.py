"""
离线 / 本地测评：仅从图谱终态与终稿字符串统计指标，**不调用 RAGAS、不调用裁判 LLM**。
适合在 test_week2 或 CI 里做单次冒烟；忠实度类「金标准」指标仍需带参考答案的 evaluate.py 流水线。
"""

from __future__ import annotations

import re
from typing import Any, Dict

from survey_agent.runner import build_retrieval_stats

# 与 report_writer 当前模板一致的一级标题前缀
EXPECTED_H1_MARKERS = (
    "# TL;DR (执行摘要)",
    "# 正文分析",
    "# 证据引用列表",
    "# 争议点与信息盲区",
    "# 后续研究建议",
)


def score_report_structure(report: str) -> dict[str, Any]:
    """检查一级章节是否齐全、[Sx] 引用数量、明显的重复来源写法。"""
    text = report or ""
    sections = {m: (m in text) for m in EXPECTED_H1_MARKERS}
    tags = re.findall(r"\[S(\d+)\]", text)
    # 易与「证据编号」混淆的重复表述 / 排版元话语（用于回归观测）
    noisy = len(re.findall(r"来源：草稿|草稿\s*[\d\.]+|（来源：", text))
    meta_ref_lines = len(
        re.findall(
            r"正文中实际引用过的来源列表|保留自任务要求|证据对照表（保留",
            text,
        )
    )
    return {
        "required_sections_all_present": all(sections.values()),
        "sections": sections,
        "citation_bracket_count": len(tags),
        "citation_unique_s_ids": len(set(tags)),
        "report_chars": len(text),
        "suspicious_duplicate_source_phrases": noisy,
        "meta_phrase_hits_in_report": meta_ref_lines,
    }


def local_eval_graph_result(result: dict[str, Any]) -> dict[str, Any]:
    """
    输入 `invoke_deep_research_graph` 的终态 dict，返回可 JSON 序列化的本地指标。
    """
    report = str(result.get("final_report") or "")
    return {
        "retrieval_stats": build_retrieval_stats(result),
        "report_structure": score_report_structure(report),
    }
