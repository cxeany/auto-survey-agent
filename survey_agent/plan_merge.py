"""Merge planner / fact-checker search plans (dedupe, priority)."""

from typing import Dict, List


def merge_search_plan_with_supplement(
    current_plan: Dict[str, List[str]], supplement_plan: Dict[str, List[str]]
) -> Dict[str, List[str]]:
    """
    Merge new search queries into current search plan.
    New queries are placed first so next retriever round can prioritize them.
    """
    merged: Dict[str, List[str]] = {}

    for sub_q, queries in current_plan.items():
        key = str(sub_q).strip()
        if not key:
            continue
        safe_queries = [str(q).strip() for q in (queries or []) if str(q).strip()]
        merged[key] = safe_queries

    for sub_q, new_queries in supplement_plan.items():
        key = str(sub_q).strip()
        if not key:
            continue
        if key not in merged:
            merged[key] = []

        existing = merged[key]
        existing_set = {q.lower() for q in existing}
        incoming = [str(q).strip() for q in (new_queries or []) if str(q).strip()]

        prioritized: List[str] = []
        for q in incoming:
            if q.lower() not in existing_set and q.lower() not in {x.lower() for x in prioritized}:
                prioritized.append(q)

        merged[key] = prioritized + existing

    return merged


def build_fallback_supplement_plan(
    query: str, current_plan: Dict[str, List[str]], gaps: List[str]
) -> Dict[str, List[str]]:
    """
    Build fallback search queries from fact-check gaps when LLM does not provide
    supplement_search_plan.
    """
    fallback: Dict[str, List[str]] = {}
    primary_key = next(iter(current_plan.keys()), query)
    primary_key = str(primary_key).strip() or query

    safe_gaps = [str(g).strip() for g in (gaps or []) if str(g).strip()]
    if not safe_gaps:
        safe_gaps = [query]

    queries: List[str] = []
    for gap in safe_gaps[:3]:
        queries.extend(
            [
                f"{query} {gap}",
                f"{gap} 权威来源",
                f"{gap} 数据 统计 报告",
            ]
        )

    deduped: List[str] = []
    seen = set()
    for q in queries:
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(q)

    fallback[primary_key] = deduped[:6]
    return fallback
