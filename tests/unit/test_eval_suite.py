"""Unit tests for evaluation helpers (no API calls)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from survey_agent.eval_suite import (
    _coerce_judge_score,
    _extract_json,
    default_evaluation_dataset_path,
    load_evaluation_queries,
)


def test_extract_json_from_fence() -> None:
    text = 'Some text\n```json\n{"accuracy_score": 8, "depth_score": 7}\n```'
    got = _extract_json(text)
    assert got.get("accuracy_score") == 8
    assert got.get("depth_score") == 7


def test_extract_json_raw_object() -> None:
    got = _extract_json('{"structure_score": 3}')
    assert got.get("structure_score") == 3


def test_coerce_judge_score_clamps() -> None:
    raw = {
        "accuracy_score": 99,
        "depth_score": -1,
        "structure_score": 5,
        "hallucination_penalty": -99,
    }
    got = _coerce_judge_score(raw)
    assert got["accuracy_score"] == 10
    assert got["depth_score"] == 1
    assert got["hallucination_penalty"] == -5


def test_load_evaluation_queries_builtin() -> None:
    path = default_evaluation_dataset_path()
    assert path.is_file()
    qs = load_evaluation_queries(path)
    assert len(qs) >= 3
    assert all(isinstance(q, str) and q.strip() for q in qs)


def test_load_evaluation_queries_custom_tmp(tmp_path: Path) -> None:
    p = tmp_path / "q.jsonl"
    p.write_text(
        "\n".join(
            [
                json.dumps({"query": "  hello  "}, ensure_ascii=False),
                "",
                json.dumps({"query": "world"}, ensure_ascii=False),
            ]
        ),
        encoding="utf-8",
    )
    qs = load_evaluation_queries(p)
    assert qs == ["hello", "world"]


def test_load_evaluation_queries_empty_file(tmp_path: Path) -> None:
    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_evaluation_queries(p)
