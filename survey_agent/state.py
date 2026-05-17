"""Workflow state for the deep-research LangGraph.

`AgentState` 在运行时是**单层 dict**（与 LangGraph 默认归约一致），类型上通过多个
`TypedDict` 多继承划分职责域，便于阅读、补全与后续演进（例如按域做校验或文档）。
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Literal, TypedDict

# ---------------------------------------------------------------------------
# 域切片（多继承合并为 AgentState 的键空间；运行时无嵌套）
# ---------------------------------------------------------------------------

AgentStatus = Literal["running", "need_more_evidence", "done"]

SearchPlan = Dict[str, List[str]]
"""sub_question -> search queries"""


class SessionState(TypedDict):
    """任务标识、轮次预算与流程闸门。"""

    query: str
    task_id: str
    max_round: int
    budget_round: int
    revision_count: int
    status: AgentStatus


class PlanState(TypedDict):
    """Planner 输出：可验证子问题与检索式。"""

    sub_questions: List[str]
    search_plan: SearchPlan


class CorpusState(TypedDict):
    """检索结果、评分、RAG 片段与按轮统计（列表元素为松散 dict，与管线一致）。"""

    raw_sources: List[Dict[str, Any]]
    scored_sources: List[Dict[str, Any]]
    evidence_items: List[Dict[str, Any]]
    rag_chunks_for_session: List[Dict[str, Any]]
    retrieval_stats_by_round: List[Dict[str, Any]]
    # 本轮调研 task 内已成功写入 Qdrant 的 URL（归一化），避免多轮重复嵌入同一页导致内存暴涨
    rag_indexed_urls: List[str]


class ReportState(TypedDict):
    """分析草稿、核查 JSON 文本与终稿。"""

    draft_report: str
    factcheck_report: str
    final_report: str


class AgentState(SessionState, PlanState, CorpusState, ReportState):
    """全图状态：LangGraph 节点读写同一扁平命名空间。"""

    pass


# ---------------------------------------------------------------------------
# 初始构造（按域组装，避免遗漏字段）
# ---------------------------------------------------------------------------


def _initial_session(query: str, task_id: str, max_round: int) -> SessionState:
    return {
        "query": query,
        "task_id": task_id,
        "max_round": max_round,
        "budget_round": 0,
        "revision_count": 0,
        "status": "running",
    }


def _initial_plan() -> PlanState:
    return {
        "sub_questions": [],
        "search_plan": {},
    }


def _initial_corpus() -> CorpusState:
    return {
        "raw_sources": [],
        "scored_sources": [],
        "evidence_items": [],
        "rag_chunks_for_session": [],
        "retrieval_stats_by_round": [],
        "rag_indexed_urls": [],
    }


def _initial_report() -> ReportState:
    return {
        "draft_report": "",
        "factcheck_report": "",
        "final_report": "",
    }


def build_initial_state(query: str, max_round: int = 2) -> AgentState:
    task_id = str(uuid.uuid4())
    return {
        **_initial_session(query, task_id, max_round),
        **_initial_plan(),
        **_initial_corpus(),
        **_initial_report(),
    }


__all__ = [
    "AgentState",
    "AgentStatus",
    "CorpusState",
    "PlanState",
    "ReportState",
    "SearchPlan",
    "SessionState",
    "build_initial_state",
]
