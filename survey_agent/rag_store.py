"""Lazy singleton for Qdrant + embedding (avoids import-time side effects)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from survey_agent.tools.rag_tools import RAGManager

_rag: RAGManager | None = None


def get_rag_manager() -> RAGManager:
    """First pipeline use (e.g. evidence_builder) loads model and connects to Qdrant."""
    global _rag
    if _rag is None:
        from survey_agent.tools.rag_tools import RAGManager as _RM

        _rag = _RM()
    return _rag


def reset_rag_manager_for_tests() -> None:
    """Clear cached instance (unit tests only)."""
    global _rag
    _rag = None
