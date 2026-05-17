# Contributing

Thanks for helping improve auto-survey-agent.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Fill in API keys locally; never commit `.env`.

## Checks before a PR

```bash
ruff check survey_agent tests
pytest
mypy
```

Integration tests (`pytest -m integration`) need `TAVILY_API_KEY`, Qdrant, and LLM credentials; they are **not** run in CI by default.

## PR guidelines

- Keep changes focused on one concern when possible.
- Do not commit secrets, local `.env`, or `qdrant_storage/` data.
- Avoid checking in large evaluation CSVs unless they are clearly anonymized samples and justified in the PR description.

## Adding evaluation queries

Edit or extend `survey_agent/datasets/default_zh.jsonl` (one JSON object per line: `{"query": "..."}`) or pass `--dataset` to `survey-eval`.
