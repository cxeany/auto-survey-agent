"""
Deep-research survey agent: LangGraph pipeline with web search, RAG, and fact-check loop.

Implementation is split into `state`, `llm`, `nodes`, `graph`, and `runner`.
Importing this package does not connect to Qdrant until the workflow uses RAG.
"""

from survey_agent.graph import app, build_app
from survey_agent.llm import call_llm, extract_json_payload
from survey_agent.runner import (
    build_retrieval_stats,
    evidence_to_ragas_contexts,
    invoke_deep_research_graph,
    run_deep_research,
    run_deep_research_with_contexts,
)
from survey_agent.state import (
    AgentState,
    AgentStatus,
    CorpusState,
    PlanState,
    ReportState,
    SearchPlan,
    SessionState,
    build_initial_state,
)

__all__ = [
    "AgentState",
    "AgentStatus",
    "CorpusState",
    "PlanState",
    "ReportState",
    "SearchPlan",
    "SessionState",
    "app",
    "build_app",
    "build_initial_state",
    "build_retrieval_stats",
    "call_llm",
    "evidence_to_ragas_contexts",
    "extract_json_payload",
    "invoke_deep_research_graph",
    "run_deep_research",
    "run_deep_research_with_contexts",
]
