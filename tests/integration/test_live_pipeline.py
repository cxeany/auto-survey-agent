"""Integration tests: skipped in default pytest run (need API keys and network)."""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.skipif(not os.getenv("TAVILY_API_KEY"), reason="TAVILY_API_KEY not set")
def test_tavily_search_returns_results() -> None:
    from survey_agent.tools.web_tools import search_web

    rows = search_web("Python asyncio tutorial", max_results=1)
    assert isinstance(rows, list)
