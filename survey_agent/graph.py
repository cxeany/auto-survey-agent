"""Assemble and compile the LangGraph workflow."""

from langgraph.graph import END, StateGraph

from survey_agent.nodes import (
    analyst_node,
    evidence_builder_node,
    fact_checker_node,
    planner_node,
    report_writer_node,
    retriever_node,
    route_after_factcheck,
    source_evaluator_node,
)
from survey_agent.state import AgentState


def build_app():
    """Return a fresh compiled graph (useful for tests that patch nodes)."""
    workflow = StateGraph(AgentState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("source_evaluator", source_evaluator_node)
    workflow.add_node("evidence_builder", evidence_builder_node)
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("fact_checker", fact_checker_node)
    workflow.add_node("report_writer", report_writer_node)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "retriever")
    workflow.add_edge("retriever", "source_evaluator")
    workflow.add_edge("source_evaluator", "evidence_builder")
    workflow.add_edge("evidence_builder", "analyst")
    workflow.add_edge("analyst", "fact_checker")

    workflow.add_conditional_edges(
        "fact_checker",
        route_after_factcheck,
        {
            "to_retrieve": "retriever",
            "to_writer": "report_writer",
        },
    )

    workflow.add_edge("report_writer", END)
    return workflow.compile()


app = build_app()
