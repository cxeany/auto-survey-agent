from __future__ import annotations

from survey_agent.source_eval import (
    extract_lexical_terms,
    normalize_url_for_dedupe,
    relevance_ratio,
    source_blacklist_hit,
)


def test_normalize_url_strips_fragment_and_lowercases_host() -> None:
    a = normalize_url_for_dedupe("HTTPS://Example.COM/path?q=1#frag")
    b = normalize_url_for_dedupe("https://example.com/path?q=1")
    assert a == b


def test_blacklist_wiktionary() -> None:
    hit = source_blacklist_hit("https://en.wiktionary.org/wiki/foo", "title", "")
    assert hit is not None and "wiktionary" in hit


def test_relevance_ratio_basic() -> None:
    q = extract_lexical_terms("LLM hallucination research")
    d = extract_lexical_terms("paper on LLM hallucination mitigation")
    r = relevance_ratio(q, d)
    assert r > 0.1


def test_relevance_ratio_empty() -> None:
    assert relevance_ratio(set(), {"a"}) == 0.0
