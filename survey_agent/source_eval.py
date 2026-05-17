"""Lightweight lexical relevance and source-quality heuristics for web pages."""

import os
import re
from typing import Set
from urllib.parse import urlparse, urlunparse


def normalize_url_for_dedupe(url: str) -> str:
    """用于跨 query 去重：忽略 fragment，host 小写。"""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        p = urlparse(raw)
        return urlunparse(
            (p.scheme.lower(), p.netloc.lower(), p.path or "", p.params, p.query, "")
        )
    except Exception:
        return raw.lower()


def extract_lexical_terms(text: str) -> Set[str]:
    """
    从用户问题/网页元数据中抽词：英文词根（>=2）+ 中文词/二字片段，用于轻量相关性。
    """
    if not text:
        return set()
    s = str(text).lower()
    terms: Set[str] = set()
    for w in re.findall(r"[a-z0-9]{2,}", s):
        terms.add(w)
    for block in re.findall(r"[\u4e00-\u9fff]+", s):
        if len(block) >= 2:
            terms.add(block)
        if len(block) >= 3:
            for i in range(len(block) - 1):
                terms.add(block[i : i + 2])
    return terms


def relevance_ratio(
    query_terms: Set[str], doc_terms: Set[str], *, min_doc_terms: int = 2
) -> float:
    if not query_terms or not doc_terms:
        return 0.0
    inter = len(query_terms & doc_terms)
    if inter == 0:
        return 0.0
    union = len(query_terms | doc_terms)
    jacc = inter / max(union, 1)
    recall_on_query = inter / max(len(query_terms), 1)
    if len(doc_terms) < min_doc_terms and recall_on_query < 0.25:
        return jacc * 0.5
    return max(jacc, recall_on_query * 0.85)


def source_blacklist_hit(url: str, title: str, snippet: str) -> str | None:
    """
    返回拒绝原因字符串表示命中黑名单；否则 None。
    覆盖明显噪声：消歧义页、词典、常见占位页。
    """
    u = (url or "").lower()
    t = (title or "").lower()
    blob = f"{t} {(snippet or '').lower()}"

    if "wiktionary.org" in u:
        return "blacklist:wiktionary"
    if "disambiguation" in t or "消歧义" in (title or "") or "(disambiguation)" in t:
        return "blacklist:disambiguation"
    if "captcha" in blob or "access denied" in blob or "403 forbidden" in blob:
        return "blacklist:access_wall"
    extra = os.getenv("SOURCE_EVAL_URL_SUBSTRING_BLACKLIST", "")
    for part in [p.strip().lower() for p in extra.split(",") if p.strip()]:
        if part and part in u:
            return f"blacklist:custom:{part[:40]}"
    return None


def authority_domain_bonus(url: str) -> float:
    u = (url or "").lower()
    bonus = 0.0
    if "arxiv.org" in u:
        bonus += 0.22
    if ".gov" in u or ".edu" in u:
        bonus += 0.2
    if "sec.gov" in u or "investor." in u or "ir." in u:
        bonus += 0.08
    return min(bonus, 0.35)
