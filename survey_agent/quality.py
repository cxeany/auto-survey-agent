"""
Quality-first preset for DeepResearch.

Set DEEPRESEARCH_QUALITY_FIRST=1 (或 SURVEY_QUALITY_FIRST=1) 时：
  - 未单独指定的检索/RAG/草稿节选等环境变量会采用更偏「召回与覆盖面」的默认值；
  - 仍可通过显式设置各变量覆盖（显式值优先）。

设为 0 或未设置则沿用原先的「较快、较省」默认。
"""

from __future__ import annotations

import os


def quality_first_enabled() -> bool:
    v = os.getenv("DEEPRESEARCH_QUALITY_FIRST", os.getenv("SURVEY_QUALITY_FIRST", ""))
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def env_int(name: str, fast_default: int, quality_default: int) -> int:
    raw = os.getenv(name)
    if raw is not None and str(raw).strip() != "":
        return int(str(raw).strip())
    return quality_default if quality_first_enabled() else fast_default


def env_float(name: str, fast_default: float, quality_default: float) -> float:
    raw = os.getenv(name)
    if raw is not None and str(raw).strip() != "":
        return float(str(raw).strip())
    return quality_default if quality_first_enabled() else fast_default
