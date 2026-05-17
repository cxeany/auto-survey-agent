"""High-level invoke helpers and evaluation metrics."""

from typing import Any, Dict, List

from survey_agent.graph import app
from survey_agent.state import AgentState, build_initial_state


def evidence_to_ragas_contexts(
    result: Dict, *, max_chunks: int = 24, max_chars: int = 1800
) -> List[str]:
    """从图谱终态抽取用于 RAGAS faithfulness 的检索上下文片段（去重、截断）。"""
    chunks: List[str] = []
    seen: set[str] = set()
    for e in (result.get("rag_chunks_for_session") or [])[:30]:
        parts = [
            str(e.get("sub_question", "") or "").strip(),
            str(e.get("text", "") or "").strip(),
            str(e.get("source", "") or "").strip(),
        ]
        txt = "\n".join(p for p in parts if p).strip()
        if not txt:
            continue
        txt = txt[:max_chars]
        key = txt[:200]
        if key in seen:
            continue
        seen.add(key)
        chunks.append(txt)
        if len(chunks) >= max_chunks:
            return chunks
    for e in (result.get("evidence_items") or [])[:30]:
        parts = [
            str(e.get("sub_question", "") or "").strip(),
            str(e.get("title", "") or "").strip(),
            str(e.get("source", "") or "").strip(),
        ]
        txt = "\n".join(p for p in parts if p).strip()
        if not txt:
            continue
        txt = txt[:max_chars]
        key = txt[:200]
        if key in seen:
            continue
        seen.add(key)
        chunks.append(txt)
        if len(chunks) >= max_chunks:
            return chunks
    for s in (result.get("scored_sources") or [])[:25]:
        c = str(s.get("content", "") or "").strip()
        if not c:
            continue
        c = c[:max_chars]
        key = c[:200]
        if key in seen:
            continue
        seen.add(key)
        chunks.append(c)
        if len(chunks) >= max_chunks:
            break
    return chunks


def build_retrieval_stats(result: Dict[str, Any]) -> dict[str, Any]:
    """
    从 LangGraph 终态汇总检索侧指标，供评测 CSV 的 retrieval_stats 列（JSON）使用。
    """
    rounds = list(result.get("retrieval_stats_by_round") or [])
    scored = result.get("scored_sources") or []
    evid = result.get("evidence_items") or []
    chunks = result.get("rag_chunks_for_session") or []
    out: dict[str, Any] = {
        "rounds": rounds,
        "pipeline_final": {
            "scored_sources": len(scored),
            "evidence_items": len(evid),
            "rag_chunks_for_session": len(chunks),
        },
        "budget_rounds_executed": int(result.get("budget_round") or 0),
        "max_round": int(result.get("max_round") or 0),
    }
    if rounds:
        out["aggregate"] = {
            "sum_unique_urls": int(sum(int(r.get("unique_urls") or 0) for r in rounds)),
            "sum_tavily_hit_rows": int(sum(int(r.get("tavily_hit_rows") or 0) for r in rounds)),
            "last_round_unique_urls": int(rounds[-1].get("unique_urls") or 0),
            "last_round_raw_sources": int(rounds[-1].get("raw_sources_built") or 0),
        }
    return out


def invoke_deep_research_graph(query: str, max_round: int = 2) -> dict[str, Any]:
    """执行完整 DeepResearch 工作流，返回 LangGraph 合并后的终态 dict。"""
    from survey_agent.logutil import configure_logging

    configure_logging()
    state: AgentState = build_initial_state(query=query, max_round=max_round)
    return app.invoke(state)


def run_deep_research(query: str, max_round: int = 2) -> str:
    """对外统一入口：输入问题，返回最终研究报告文本。"""
    result = invoke_deep_research_graph(query, max_round=max_round)
    return result.get("final_report", "")


def run_deep_research_with_contexts(
    query: str, max_round: int = 2
) -> tuple[str, List[str], dict[str, Any]]:
    """与 run_deep_research 相同流程；额外返回 RAGAS 上下文列表与 retrieval_stats 字典。"""
    result = invoke_deep_research_graph(query, max_round=max_round)
    report = result.get("final_report", "")
    contexts = evidence_to_ragas_contexts(result)
    stats = build_retrieval_stats(result)
    return report, contexts, stats
