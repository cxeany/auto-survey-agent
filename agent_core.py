"""
Backward-compatible entrypoint for the deep-research agent.

New code should import from the `survey_agent` package (`state`, `nodes`, `graph`, `runner`, etc.).
"""

from survey_agent import (
    AgentState,
    AgentStatus,
    CorpusState,
    PlanState,
    ReportState,
    SearchPlan,
    SessionState,
    app,
    build_app,
    build_initial_state,
    build_retrieval_stats,
    call_llm,
    evidence_to_ragas_contexts,
    extract_json_payload,
    invoke_deep_research_graph,
    run_deep_research,
    run_deep_research_with_contexts,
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
