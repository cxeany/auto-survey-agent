# Architecture

## LangGraph pipeline

The compiled graph lives in `survey_agent/graph.py`. Nodes are implemented in `survey_agent/nodes.py`; shared state is the flat `AgentState` typed dict in `survey_agent/state.py` (session, plan, corpus, report fields in one namespace).

```mermaid
flowchart LR
  planner[planner] --> retriever[retriever]
  retriever --> source_eval[source_evaluator]
  source_eval --> evidence[evidence_builder]
  evidence --> analyst[analyst]
  analyst --> factcheck[fact_checker]
  factcheck -->|need_more| retriever
  factcheck -->|done| writer[report_writer]
  writer --> endNode([END])
```

## External systems

- **Tavily**: search API (`survey_agent/tools/web_tools.py`).
- **Jina Reader**: HTML-to-text for `read_webpage` (same module).
- **Qdrant + fastembed**: chunk embedding and task-scoped retrieval (`survey_agent/tools/rag_tools.py`), accessed via lazy singleton `survey_agent/rag_store.py`.

## Entry points

- `survey_agent.runner.invoke_deep_research_graph` — full graph, returns final state dict.
- `agent_core` — thin re-exports for backward compatibility (`agent_core.py`).
- CLIs: `survey-agent` (`survey_agent/cli/survey.py`), `survey-eval` (`survey_agent/cli/evaluate_cli.py` → `survey_agent/eval_suite.py`).

## Evaluation

- Offline structure / retrieval stats: `survey_agent/local_eval.py`.
- Full suite: `survey_agent/eval_suite.py` (also `evaluate.py` at repo root).
