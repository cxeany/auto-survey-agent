"""LangGraph node implementations: planning, retrieval, scoring, RAG, analysis, fact-check, report."""
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Set, Tuple

from survey_agent.llm import call_llm, extract_json_payload
from survey_agent.plan_merge import build_fallback_supplement_plan, merge_search_plan_with_supplement
from survey_agent.rag_store import get_rag_manager
from survey_agent.source_eval import (
    authority_domain_bonus,
    extract_lexical_terms,
    normalize_url_for_dedupe,
    relevance_ratio,
    source_blacklist_hit,
)
from survey_agent.quality import env_float, env_int, quality_first_enabled
from survey_agent.state import AgentState
from survey_agent.tools.web_tools import read_webpage, search_web

logger = logging.getLogger(__name__)


def _refs_mapping_from_rag_chunks(chunks: List[Dict]) -> tuple[str, str]:
    """
    按归一化 URL 合并片段：同一网页多向量块合并为一行 `[S1][S2]… 标题 — URL`，避免对照表刷屏重复。
    返回 (对照表正文, 唯一 URL 列表 markdown)。
    """
    if not chunks:
        return "", ""
    groups: dict[str, Dict[str, Any]] = {}
    order_key: dict[str, int] = {}
    for c in chunks:
        src = str(c.get("source") or "").strip()
        nu = normalize_url_for_dedupe(src) or src or "__missing__"
        idx = int(c.get("s_index", 0))
        title = str(c.get("title") or "").strip() or "来源"
        if nu not in groups:
            groups[nu] = {"indices": [], "title": title, "url": src or nu}
            order_key[nu] = idx
        groups[nu]["indices"].append(idx)
        if title and title != "来源":
            groups[nu]["title"] = title
    lines: List[str] = []
    bullets: List[str] = []
    for nu in sorted(groups.keys(), key=lambda k: order_key.get(k, 9999)):
        g = groups[nu]
        ids = sorted(set(g["indices"]))
        tag_run = "".join(f"[S{i}]" for i in ids)
        u = str(g["url"])
        lines.append(f"{tag_run} {g['title']} — {u}")
        bullets.append(f"- {u}")
    return "\n".join(lines), "\n".join(bullets)


def _refs_mapping_from_evidence(evidence: List[Dict]) -> tuple[str, str]:
    """无向量片段时按发票 URL 合并。"""
    if not evidence:
        return "", ""
    groups: dict[str, Dict[str, Any]] = {}
    order_key: dict[str, int] = {}
    for i, e in enumerate(evidence, start=1):
        url = str(e.get("url") or e.get("source") or "").strip()
        nu = normalize_url_for_dedupe(url) or url or "__missing__"
        title = str(e.get("title") or "").strip() or "来源"
        if nu not in groups:
            groups[nu] = {"indices": [], "title": title, "url": url or nu}
            order_key[nu] = i
        groups[nu]["indices"].append(i)
        if title and title != "来源":
            groups[nu]["title"] = title
    lines = []
    bullets = []
    for nu in sorted(groups.keys(), key=lambda k: order_key.get(k, 9999)):
        g = groups[nu]
        ids = sorted(set(g["indices"]))
        tag_run = "".join(f"[S{i}]" for i in ids)
        u = str(g["url"])
        lines.append(f"{tag_run} {g['title']} — {u}")
        bullets.append(f"- {u}")
    return "\n".join(lines), "\n".join(bullets)


def _planner_json_incomplete(parsed: Dict) -> bool:
    """首包无法解析出有效子问题与检索计划时，触发一次补推。"""
    if not parsed:
        return True
    sq = parsed.get("sub_questions")
    sp = parsed.get("search_plan")
    has_sq = isinstance(sq, list) and any(str(x).strip() for x in sq)
    has_sp = isinstance(sp, dict) and bool(sp)
    return not has_sq and not has_sp


def _draft_excerpt_for_factcheck(draft: str) -> str:
    """
    长草稿只截前部会漏检中间/尾段幻觉；拼接头+中+尾三段节选，总长度受环境变量限制。
    """
    d = (draft or "").strip()
    max_total = max(4000, env_int("FACT_CHECK_DRAFT_MAX_CHARS", 12000, 16000))
    if len(d) <= max_total:
        return d
    head_n = env_int("FACT_CHECK_DRAFT_HEAD_CHARS", 4000, 4800)
    mid_n = env_int("FACT_CHECK_DRAFT_MID_CHARS", 2400, 3000)
    tail_n = env_int("FACT_CHECK_DRAFT_TAIL_CHARS", 3600, 4200)
    n = len(d)
    mid_start = max(head_n, (n - mid_n) // 2)
    latest = n - tail_n - mid_n
    if latest < head_n:
        mid_start = head_n
    else:
        mid_start = min(mid_start, latest)
    parts = [
        "【草稿·开头节选】\n" + d[:head_n],
        "【草稿·中部节选】\n" + d[mid_start : mid_start + mid_n],
        "【草稿·结尾节选】\n" + d[-tail_n:],
    ]
    out = "\n\n---\n\n".join(parts)
    return out if len(out) <= max_total else out[:max_total]


def _analyst_lexical_rerank_enabled() -> bool:
    v = os.getenv("RAG_ANALYST_LEXICAL_RERANK")
    if v is not None and str(v).strip() != "":
        return str(v).strip().lower() in ("1", "true", "yes", "on")
    return quality_first_enabled()


def _rerank_analyst_hits(
    hits: List[Dict[str, Any]], query: str, sub_q: str
) -> List[Dict[str, Any]]:
    """
    在向量分之上融合轻量词面重合，提升与当前子问题相关的片段排序（无额外模型推理）。
    """
    if not _analyst_lexical_rerank_enabled() or len(hits) < 2:
        return hits
    qt = extract_lexical_terms(f"{query}\n{sub_q}")
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for h in hits:
        base = float(h.get("score") or 0.0)
        txt = str(h.get("text") or "")[:4500]
        dt = extract_lexical_terms(txt)
        lex = relevance_ratio(qt, dt, min_doc_terms=1)
        blended = base + 0.15 * min(lex, 1.0)
        scored.append((blended, h))
    scored.sort(key=lambda x: -x[0])
    return [h for _, h in scored]


def planner_node(state: AgentState):
    """把用户问题拆成可研究的子问题 + 检索式"""
    logger.info("🧭 [Planner] 生成调研计划...")
    query = state["query"]
    current_date = datetime.now().strftime("%Y-%m")
    prompt = f"""
你是资深研究规划师，目标是为「可网页核验」的调研检索服务制定计划。后续所有的分析必须且只能基于检索到的原文。

【待调研主题】
{query}
(当前时间背景: {current_date})

【任务目标】
1) 降维拆解：将主题拆解为 4-6 个具体、可独立验证的子问题。避免主观比较，必须是能查到客观事实的维度。
2) 检索式设计：为每个子问题生成 2-3 个正交（差异化）的检索式。
   - 拒绝自然语言问句（禁用"什么是..."），必须提取核心关键词串。
   - 强制包含至少1个英文检索式，以获取一手高质量信息。
   - 若涉及数据/辟谣，必须显式携带限定词（如 "官方发布/Official", "白皮书/Whitepaper", "财报/Financial", "arxiv"）。
3) **列举项全覆盖**：若用户题目用顿号/逗号/括号/「与」「和」「对比」「以及」等显式列出多个专名（算法名、方法缩写、模型名、版本号、公司名等），
   你必须为**每一个**这类专名安排可核验的检索落点：要么单独子问题，要么在某个子问题的检索式中出现该专名（英文优先），禁止只做其中一个而忽略同级其它名词。
4) **禁止臆测网页内容**：不得假定尚未抓取到的网页正文；计划中的检索式必须能让后续步骤用公开网页核验，不要依赖「模型常识」补全事实。

【输出格式约束】
你必须只输出纯 JSON，绝对不要包含 Markdown 代码块（如```json）、不要多余字符。
请严格遵守以下示例的数据结构，并确保 `search_plan` 的键名与 `sub_questions` 里的内容**完全一致**（逐字匹配）：

{{
  "reasoning": "简短思考：分析该主题的核实难点与最关键的权威信息源（50字以内）",
  "sub_questions": [
    "OpenAI Sora 模型的底层架构与技术原理是什么？",
    "权威机构对 Sora 视频生成长度与分辨率的官方测试指标是什么？"
  ],
  "search_plan": {{
    "OpenAI Sora 模型的底层架构与技术原理是什么？": [
      "OpenAI Sora architecture diffusion transformer technical report",
      "Sora 底层架构 技术原理解析 官方"
    ],
    "权威机构对 Sora 视频生成长度与分辨率的官方测试指标是什么？": [
      "Sora maximum video length resolution official specifications",
      "Sora 视频生成最长时长 分辨率 限制 site:openai.com"
    ]
  }}
}}
"""
    repair_prompt = f"""
上一次输出无法被解析为合法 JSON，或缺少 sub_questions / search_plan。
请**仅输出一个 JSON 对象**（不要 Markdown、不要代码围栏、不要解释），字段如下：
- reasoning: 字符串，50 字以内
- sub_questions: 字符串数组，4～6 条可独立核验的子问题
- search_plan: 对象，键必须为 sub_questions 中**逐字相同**的字符串，值为 2～3 条检索关键词串（中英混合，禁止整句口语问句）

【待调研主题】
{query}
"""
    role = (
        "你是一个顶级的深度研究规划师（Deep Research Planner）。"
        "你的目标是将复杂的用户主题拆解为结构化、可独立验证的子问题，并生成专业搜索引擎友好的查询语句。"
        "你只输出合法的、可解析的纯 JSON，绝对不包含Markdown代码块（如```json）或任何解释性文字。"
    )

    parsed: Dict = {}
    text = ""
    for attempt in range(2):
        text = call_llm(
            prompt if attempt == 0 else repair_prompt,
            role_system=role,
        )
        parsed = extract_json_payload(text)
        if attempt == 0 and _planner_json_incomplete(parsed):
            logger.info("🧭 [Planner] 首次 JSON 不完整，重试一次…")
            continue
        break

    sub_questions = state.get("sub_questions", []) or [query]
    search_plan = state.get("search_plan", {}) or {query: [query]}

    parsed_sub_questions = parsed.get("sub_questions")
    if isinstance(parsed_sub_questions, list):
        cleaned_sub_questions = [str(x).strip() for x in parsed_sub_questions if str(x).strip()]
        if cleaned_sub_questions:
            sub_questions = cleaned_sub_questions[:6]

    parsed_search_plan = parsed.get("search_plan")
    if isinstance(parsed_search_plan, dict):
        cleaned_plan: Dict[str, List[str]] = {}
        for k, v in parsed_search_plan.items():
            key = str(k).strip()
            if not key:
                continue
            if isinstance(v, list):
                queries = [str(item).strip() for item in v if str(item).strip()]
            else:
                item = str(v).strip()
                queries = [item] if item else []
            if queries:
                max_per_sub = env_int("PLANNER_MAX_QUERIES_PER_SUBQUESTION", 3, 4)
                cleaned_plan[key] = queries[:max_per_sub]
        if cleaned_plan:
            search_plan = cleaned_plan

    if not sub_questions and search_plan:
        sub_questions = list(search_plan.keys())[:6]

    return {
        "sub_questions": sub_questions,
        "search_plan": search_plan,
    }


def retriever_node(state: AgentState):
    """按 search_plan 并行检索 + 并行抓取正文；URL 去重；在单轮时间预算内尽量多抓。"""
    logger.info("🔎 [Retriever] 并行检索与抓取资料...")
    plan = state.get("search_plan", {})
    round_budget_s = env_float("RETRIEVER_ROUND_BUDGET_SECONDS", 35.0, 52.0)
    max_queries_per_subq = env_int("RETRIEVER_MAX_QUERIES_PER_SUBQ", 1, 2)
    max_results_per_query = env_int("RETRIEVER_MAX_RESULTS_PER_QUERY", 2, 3)
    max_unique_urls = env_int("RETRIEVER_MAX_UNIQUE_URLS", 14, 20)
    search_workers = int(os.getenv("RETRIEVER_SEARCH_WORKERS", "6"))
    fetch_workers = int(os.getenv("RETRIEVER_FETCH_WORKERS", "8"))

    started_at = time.perf_counter()
    deadline = started_at + round_budget_s

    def _remaining() -> float:
        return max(0.0, deadline - time.perf_counter())

    search_jobs: List[Tuple[str, str]] = []
    for sub_q, queries in plan.items():
        sq = str(sub_q).strip()
        if not sq:
            continue
        for q in (queries or [])[:max_queries_per_subq]:
            qq = str(q).strip()
            if qq:
                search_jobs.append((sq, qq))

    if quality_first_enabled():
        search_phase_cap = min(34.0, round_budget_s * 0.48)
    else:
        search_phase_cap = min(25.0, round_budget_s * 0.45)
    search_results: List[Tuple[str, str, List[Dict[str, str]]]] = []

    def _one_search(job: Tuple[str, str]) -> Tuple[str, str, List[Dict[str, str]]]:
        sub_q, q = job
        return sub_q, q, search_web(q, max_results=max_results_per_query)

    if search_jobs:
        sw = max(1, min(search_workers, len(search_jobs)))
        search_deadline = min(deadline, started_at + search_phase_cap)
        with ThreadPoolExecutor(max_workers=sw) as ex:
            futures = [ex.submit(_one_search, j) for j in search_jobs]
            for fut in as_completed(futures):
                if time.perf_counter() >= search_deadline:
                    break
                try:
                    search_results.append(fut.result())
                except Exception as exc:  # noqa: BLE001
                    logger.warning("⚠️ [Retriever] 单次搜索异常（已跳过）: %s", exc)

    # URL 去重，保留首次出现的子问题/检索式绑定
    seen_norm: Set[str] = set()
    fetch_queue: List[Dict] = []
    for sub_q, q, results in search_results:
        if time.perf_counter() >= deadline:
            break
        for item in results or []:
            url = str(item.get("url", "") or "").strip()
            if not url:
                continue
            norm = normalize_url_for_dedupe(url)
            if not norm or norm in seen_norm:
                continue
            seen_norm.add(norm)
            fetch_queue.append(
                {
                    "sub_question": sub_q,
                    "query": q,
                    "title": item.get("title", ""),
                    "url": url,
                    "snippet": item.get("content", ""),
                }
            )
            if len(fetch_queue) >= max_unique_urls:
                break
        if len(fetch_queue) >= max_unique_urls:
            break

    contents_by_norm: Dict[str, str] = {}
    if fetch_queue and _remaining() > 0.5:
        fw = max(1, min(fetch_workers, len(fetch_queue)))

        def _fetch_one(meta: Dict) -> Tuple[str, str]:
            nu = normalize_url_for_dedupe(meta["url"])
            return nu, read_webpage(meta["url"])

        with ThreadPoolExecutor(max_workers=fw) as ex:
            future_map = {ex.submit(_fetch_one, m): m for m in fetch_queue}
            for fut in as_completed(future_map.keys()):
                if time.perf_counter() >= deadline:
                    break
                wait_budget = _remaining()
                if wait_budget <= 0:
                    break
                try:
                    nu, text = fut.result(timeout=min(wait_budget, 120.0))
                    contents_by_norm[nu] = text
                except Exception as exc:  # noqa: BLE001
                    m = future_map.get(fut)
                    nu = normalize_url_for_dedupe(m["url"]) if m else ""
                    if nu:
                        contents_by_norm[nu] = f"读取网页 {m['url']} 失败: {exc}"

    raw_sources: List[Dict] = []
    for meta in fetch_queue:
        nu = normalize_url_for_dedupe(meta["url"])
        content = contents_by_norm.get(nu, "")
        if not content:
            content = f"读取网页 {meta['url']} 失败: 预算内未完成下载"
        raw_sources.append(
            {
                "sub_question": meta["sub_question"],
                "query": meta["query"],
                "title": meta.get("title", ""),
                "url": meta["url"],
                "snippet": meta.get("snippet", ""),
                "content": content,
            }
        )

    elapsed = time.perf_counter() - started_at
    logger.info(
        "📦 [Retriever] 本轮完成，unique_urls=%s，sources=%s，elapsed=%.1fs，budget=%ss",
        len(fetch_queue),
        len(raw_sources),
        elapsed,
        round_budget_s,
    )

    tavily_hit_rows = sum(len(results or []) for _, _, results in search_results)
    fetch_ok = 0
    fetch_fail = 0
    for meta in fetch_queue:
        nu = normalize_url_for_dedupe(meta["url"])
        c = str(contents_by_norm.get(nu, "") or "")
        if not c.strip() or c.startswith("读取网页 "):
            fetch_fail += 1
        else:
            fetch_ok += 1

    round_idx = int(state.get("budget_round", 0) or 0) + 1
    round_stat: Dict[str, Any] = {
        "round": round_idx,
        "search_jobs_planned": len(search_jobs),
        "search_jobs_completed": len(search_results),
        "tavily_hit_rows": tavily_hit_rows,
        "unique_urls": len(fetch_queue),
        "raw_sources_built": len(raw_sources),
        "fetch_ok": fetch_ok,
        "fetch_fail": fetch_fail,
        "elapsed_s": round(elapsed, 3),
        "round_budget_s": round_budget_s,
    }
    prev_rounds = list(state.get("retrieval_stats_by_round") or [])

    return {
        "raw_sources": raw_sources,
        "budget_round": state.get("budget_round", 0) + 1,
        "retrieval_stats_by_round": prev_rounds + [round_stat],
    }


def source_evaluator_node(state: AgentState):
    """域名/长度 + 词项相关性 + 黑白名单，过滤偏离主题的冗长噪声页。"""
    logger.info("🧪 [SourceEvaluator] 评估来源质量（相关性+黑白名单）...")
    scored: List[Dict] = []
    user_q = str(state.get("query", "") or "")
    min_chars = int(os.getenv("SOURCE_EVAL_MIN_CHARS", "300"))
    min_rel = float(os.getenv("SOURCE_EVAL_MIN_RELEVANCE", "0.08"))
    wiki_rel_floor = float(os.getenv("SOURCE_EVAL_WIKIPEDIA_MIN_RELEVANCE", "0.12"))
    pass_threshold = float(os.getenv("SOURCE_EVAL_PASS_SCORE", "0.55"))

    base_terms = extract_lexical_terms(user_q)

    for s in state.get("raw_sources", []):
        content = s.get("content", "")
        if content.startswith("读取网页 ") and " 失败:" in content:
            continue
        if len(content) < min_chars:
            continue

        url = str(s.get("url", "") or "")
        title = str(s.get("title", "") or "")
        snippet = str(s.get("snippet", "") or "")
        sub_q = str(s.get("sub_question", "") or "")
        search_q = str(s.get("query", "") or "")

        bl = source_blacklist_hit(url, title, snippet)
        if bl:
            continue

        query_terms = set(base_terms)
        query_terms |= extract_lexical_terms(sub_q)
        query_terms |= extract_lexical_terms(search_q)

        doc_head = (title + " " + snippet + " " + content[:2400]).lower()
        doc_terms = extract_lexical_terms(doc_head)
        rel = relevance_ratio(query_terms, doc_terms)

        u_low = url.lower()
        if "wikipedia.org" in u_low or "wikipedia.org/wiki" in u_low:
            if rel < wiki_rel_floor:
                continue

        authority = authority_domain_bonus(url)
        length_bonus = min(0.12, max(0.0, (len(content) - 900) / 12000))

        # 相关性主导，权威域名与长度微调
        score = 0.28 + 0.62 * min(rel * 1.15, 1.0) + authority + length_bonus
        score = float(min(max(score, 0.0), 1.0))

        if rel < min_rel and authority < 0.12:
            continue

        s["source_score"] = score
        if score >= pass_threshold:
            scored.append(s)

    return {"scored_sources": scored}


def evidence_builder_node(state: AgentState):
    """
    进货入库：全文切块写入 Qdrant（带 task_id）；State 只保留「发票」级 evidence_items，
    并剥离 scored_sources/raw_sources 中的长正文，避免把数万字塞进后续 LLM 上下文。
    """
    logger.info("🧱 [EvidenceBuilder] 切块入库 Qdrant + 写入发票级 evidence_items...")
    task_id = str(state.get("task_id") or "")
    evidence_items: List[Dict] = list(state.get("evidence_items") or [])
    seen_inv: Set[str] = {str(e.get("source") or "") for e in evidence_items if e.get("source")}
    indexed_norm: Set[str] = set(state.get("rag_indexed_urls") or [])
    light_scored: List[Dict] = []

    for s in state.get("scored_sources", []):
        text = str(s.get("content") or "")
        url = str(s.get("url") or "").strip()
        title = str(s.get("title") or "").strip()
        snippet = str(s.get("snippet") or "")

        light_scored.append(
            {
                "sub_question": s.get("sub_question"),
                "query": s.get("query"),
                "title": s.get("title", ""),
                "url": s.get("url"),
                "snippet": snippet[:500],
                "source_score": s.get("source_score"),
            }
        )

        if not url:
            continue

        nu = normalize_url_for_dedupe(url)
        if text and not text.startswith("读取网页 "):
            if nu and nu not in indexed_norm:
                get_rag_manager().add_document(
                    text,
                    url,
                    task_id=task_id or None,
                    title=title,
                )
                indexed_norm.add(nu)

        if url not in seen_inv:
            seen_inv.add(url)
            evidence_items.append(
                {
                    "source": url,
                    "title": title or snippet[:200],
                    "sub_question": str(s.get("sub_question") or ""),
                    "source_score": s.get("source_score"),
                }
            )

    return {
        "evidence_items": evidence_items,
        "scored_sources": light_scored,
        "raw_sources": [],
        "rag_indexed_urls": sorted(indexed_norm),
    }


def analyst_node(state: AgentState):
    """
    针对性抽取：按子问题对 Qdrant(task_id) 检索 top_k 片段，仅把少量文本与 prompt 送给模型写草稿。
    """
    logger.info("🧠 [Analyst] 从向量库检索片段并生成分析草稿...")
    query = state["query"]
    task_id = str(state.get("task_id") or "")

    subqs_ordered: List[str] = []
    for sq in state.get("sub_questions") or []:
        s = str(sq).strip()
        if s and s not in subqs_ordered:
            subqs_ordered.append(s)
    for inv in state.get("evidence_items", []):
        s = str(inv.get("sub_question") or "").strip()
        if s and s not in subqs_ordered:
            subqs_ordered.append(s)
    if not subqs_ordered:
        subqs_ordered = [query]

    top_k = max(1, env_int("RAG_ANALYST_TOP_K", 4, 6))
    max_chunks = max(3, env_int("RAG_ANALYST_MAX_CHUNKS", 20, 28))
    per_sub_cap = max(top_k, env_int("RAG_ANALYST_MAX_PER_SUBQ", 6, 8))
    chunk_clip = max(400, env_int("RAG_ANALYST_CHUNK_CLIP_CHARS", 1400, 1800))

    seen_keys: Set[Tuple[str, str]] = set()
    rag_chunks_for_session: List[Dict] = []
    s_idx = 0

    for sub_q in subqs_ordered[:10]:
        qtext = f"{query}\n{sub_q}"
        hits: List[Dict] = []
        if task_id:
            try:
                hits = get_rag_manager().search(qtext, top_k=top_k, task_id=task_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("⚠️ [Analyst] RAG 检索异常（已跳过该子问题部分）: %s", exc)
                hits = []
            if not hits:
                for alt_q in (sub_q.strip(), query):
                    if not alt_q:
                        continue
                    try:
                        alt_hits = get_rag_manager().search(alt_q, top_k=top_k, task_id=task_id)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("⚠️ [Analyst] RAG 备用检索异常: %s", exc)
                        alt_hits = []
                    if alt_hits:
                        hits = alt_hits
                        break
        hits = _rerank_analyst_hits(hits, query, sub_q)
        n_sub = 0
        for hit in hits:
            src = str(hit.get("source") or "")
            chunk_t = str(hit.get("text") or "")
            key = (src, chunk_t[:160])
            if not chunk_t.strip() or key in seen_keys:
                continue
            seen_keys.add(key)
            s_idx += 1
            rag_chunks_for_session.append(
                {
                    "s_index": s_idx,
                    "source": src,
                    "title": str(hit.get("title") or ""),
                    "text": chunk_t,
                    "sub_question": sub_q,
                    "score": float(hit.get("score") or 0.0),
                }
            )
            n_sub += 1
            if len(rag_chunks_for_session) >= max_chunks or n_sub >= per_sub_cap:
                break
        if len(rag_chunks_for_session) >= max_chunks:
            break

    # 用发票补全标题
    inv_by_url = {
        str(inv.get("source") or ""): inv for inv in state.get("evidence_items", []) if inv.get("source")
    }
    for c in rag_chunks_for_session:
        inv = inv_by_url.get(c.get("source") or "")
        if inv and not c.get("title"):
            c["title"] = str(inv.get("title") or "")

    def _clip(s: str, n: int) -> str:
        t = str(s or "")
        return t if len(t) <= n else t[:n] + "…(截断)"

    context_blocks: List[str] = []
    for c in rag_chunks_for_session:
        idx = int(c["s_index"])
        source_url = c.get("source") or "未提供链接"
        block = (
            f"--- 证据 [S{idx}] ---\n"
            f"【来源/URL】{source_url}\n"
            f"【针对子问题】{_clip(c.get('sub_question'), 300)}\n"
            f"【向量检索片段】{_clip(c.get('text'), chunk_clip)}"
        )
        context_blocks.append(block)

    context = "\n\n".join(context_blocks)

    evidence_meta = (
        f"（共 {len(rag_chunks_for_session)} 条检索片段；语言可能中英混合，仅以片段字面为准，勿凭语感补译或补事实。）"
        if rag_chunks_for_session
        else ""
    )

    prompt = f"""
【待分析主题】
{query}

【证据包说明】
{evidence_meta}
- 下列【证据包】每条以 `--- 证据 [Sn] ---` 分隔；**只允许**使用片段内可见表述；不得推断「业界通常」「一般认为」等无片段支撑的结论。
- **具体数字、日期、版本号、市场份额、统计结论**：句末必须挂对应的 `[Sn]`；若任一编号片段均未出现该数据，必须写「现有证据未提及」或「需公开来源核实」，**禁止**编造近似数值。
- 引用规则：**每一条含事实、数据、日期、专有名、因果断定的陈述**句末只保留 **`[Sn]`**（可多枚如 `[S1][S3]`），**禁止**再写「（来源：…）」「来源：URL」「来源：草稿」等与 `[Sn]` 重复的来源字样。
  纯过渡句、小节标题可不标；`[Sx]` 只能标注该编号证据片段中**确实出现**的信息，禁止张冠李戴。
- 矛盾处理：如果不同证据对同一数据有冲突（如S1说增长20%，S2说下降5%），**绝对不要替用户做判断**，必须如实并列写出冲突的双方。
- **列举项对齐**：若【待分析主题】用顿号/逗号/括号或「与」「和」「对比」等显式列出多个专名/方法/模型，在「证据缺口与后续核实建议」中**逐条点名**哪些列举项在证据片段中未出现或证据不足；不得只用一句「信息不足」笼统带过。

【输出格式】
请严格按照以下 Markdown 模板输出你的报告（不要改变标题结构）：

### 一、 要点摘要
*基于证据总结 2-4 条最核心的发现；每条末仅跟 `[Sn]`，勿重复写来源说明。*
- …… [S1][S3]
- …… [S2]

### 二、 事实与数据支撑
*将证据按照逻辑分类，提炼客观事实、数据指标或权威言论。**本条下所有事实句末仅保留 `[Sn]`，禁止再写「来源：URL」类字样。***
- **[分类维度 A]**：
  - 事实描述... [S1][S3]
  - 事实描述... [S2]
- **[分类维度 B]**：
  - …… [Sn]

### 三、 证据缺口与后续核实建议
*冷静指出当前证据包无法回答的盲区。*
- 缺失的关键信息：...
- 建议的补充检索方向：（给出可复制的关键词串，避免整句口语问句）

---
【证据包】
{context if context else "（当前向量库未返回可用片段；可能尚未入库或检索失败。请在报告中直接说明「未能从向量库取回有效证据片段」。）"}
"""
    draft = call_llm(
        prompt,
        role_system=(
            "你是一个极端严谨的深度研究数据分析师，处于「零内部知识」状态：所有论断必须锚定在下方【证据包】的字面内容上。"
            "措辞保守：无片段则不明说、不推测；绝不编造数字或专有细节。"
        ),
    )
    return {"draft_report": draft, "rag_chunks_for_session": rag_chunks_for_session}


def fact_checker_node(state: AgentState):
    """核查结论是否有足够证据支持"""
    logger.info("✅ [FactChecker] 核查证据充分性...")
    draft = state.get("draft_report", "")
    current_plan = state.get("search_plan", {}) or {}
    query = state.get("query", "")

    draft_for_check = _draft_excerpt_for_factcheck(draft)

    chunks = sorted(
        state.get("rag_chunks_for_session") or [],
        key=lambda x: int(x.get("s_index", 999)),
    )[:20]
    ev_excerpt_n = max(200, env_int("FACT_CHECKER_EVIDENCE_EXCERPT_CHARS", 640, 900))
    ev_lines: List[str] = []
    for c in chunks:
        i = int(c.get("s_index", 0))
        ex = str(c.get("text") or "")[:ev_excerpt_n].replace("\n", " ")
        sub = str(c.get("sub_question", ""))[:120]
        ev_lines.append(
            f"- [S{i}] {c.get('source', '')} | 子问题: {sub} | excerpt: {ex}"
        )
    if not ev_lines:
        # 回退：无向量片段时仅用发票级元数据（无正文摘录）
        for i, e in enumerate(state.get("evidence_items", [])[:12], start=1):
            ev_lines.append(
                f"- [S{i}] {e.get('source', '')} | title: {(e.get('title') or '')[:200]} | (无向量片段摘录)"
            )
    evidence_brief = "\n".join(ev_lines)

    prompt = f"""
【用户原始调研主题】
{query}

【任务目标】
请对照下方的【证据摘录】，对【草稿】进行严格的事实核查。
若【草稿】较长，可能已分为「开头/中部/结尾」节选，须将三部分一并核查。

请按下列**三类问题**审视（命中任一类且影响结论可信度 → 倾向 NEED_MORE_EVIDENCE；轻微措辞问题且草稿已自我限定则可 PASS）：
**A. 证据矛盾**：草稿将多条证据捏合成单一结论，而摘录中数据/表述彼此冲突且草稿未并列展示冲突。
**B. 证据不足**：草稿含具体数字、日期、专有名、因果断言，但对应 `[Sn]` 摘录中不存在或无理由推出。
**C. 断言过强**：草稿使用「已证实」「无疑」「全局首次」等高强度措辞，而摘录仅为片面或间接信息。

另须单独检查：
**D. 列举项未齐**：用户主题用顿号/逗号/括号等显式列出多个专名/方法/模型，而证据摘录明显只覆盖其中一部分；须判 NEED_MORE_EVIDENCE，并在 supplement_search_plan 为**尚未被证据支撑的每一项**各写至少一条可检索的英文关键词串（可含 arxiv/github/official）。

【输出格式约束】
必须且只能输出如下结构的 JSON 字符串（不要附带任何 Markdown 代码块，不要额外文字）：
{{
  "reasoning": "简短核查逻辑：标明命中 A/B/C/D 哪类（可组合），指出具体句段与 `[Sn]` 对应关系（100字以内）。",
  "status": "PASS", 
  "gaps": ["缺口描述1"],
  "supplement_search_plan": {{
    "需要补充的子问题": ["专业检索词A", "专业检索词B 限定词"]
  }}
}}

【判定规则与后续动作】
- 若草稿中关键结论均有对应证据支撑，无 A/B/C 类硬伤，列举项已合理覆盖或草稿已明确标注缺口，判定 status="PASS"。此时 gaps 必须为空数组 []，supplement_search_plan 必须为空字典 {{}}。
- 若存在 A/B/C/D 之一且影响可信度，判定 status="NEED_MORE_EVIDENCE"。
- 此时 gaps 须具体（缺哪条数据、哪句断言无摘录）。
- supplement_search_plan 中检索词**严禁整句口语问句**，须为关键词串（如 "产品名 2024 营收 财报 official"）。

---
【草稿】
{draft_for_check}

【证据摘录与索引】
{evidence_brief}
"""
    factcheck_timeout_s = float(os.getenv("FACT_CHECKER_TIMEOUT_SECONDS", "50"))
    factcheck_retries = int(os.getenv("FACT_CHECKER_MAX_RETRIES", "1"))
    report = call_llm(
        prompt,
        role_system="你是一个极其严苛的事实核查员（Fact-Checker / Red Teamer）。"
        "只输出合法 JSON。对照【证据摘录】区分：证据矛盾(A)、证据不足(B)、断言过强(C)、列举未齐(D)；"
        "虚构数字与引用错位一律从严；对用户未要求的细枝末节不必苛求。",
        timeout_override_s=factcheck_timeout_s,
        max_retries_override=factcheck_retries,
    )
    parsed = extract_json_payload(report)
    if not parsed:
        logger.warning(
            "Fact-check JSON 解析失败，将据文本推断 status；raw_excerpt=%s",
            (report or "").replace("\n", " ")[:480],
        )

    llm_status = str(parsed.get("status", "")).upper()
    if llm_status == "PASS":
        status = "done"
    elif llm_status == "NEED_MORE_EVIDENCE":
        status = "need_more_evidence"
    else:
        # Fallback for non-JSON/invalid format outputs
        status = "done" if "PASS" in report.upper() else "need_more_evidence"

    supplement_plan_raw = parsed.get("supplement_search_plan", {})
    gaps_raw = parsed.get("gaps", [])
    gaps: List[str] = []
    if isinstance(gaps_raw, list):
        gaps = [str(x).strip() for x in gaps_raw if str(x).strip()]
    elif isinstance(gaps_raw, str) and gaps_raw.strip():
        gaps = [gaps_raw.strip()]

    supplement_plan: Dict[str, List[str]] = {}
    if isinstance(supplement_plan_raw, dict):
        for sub_q, query_list in supplement_plan_raw.items():
            key = str(sub_q).strip()
            if not key:
                continue
            if isinstance(query_list, list):
                cleaned_queries = [str(x).strip() for x in query_list if str(x).strip()]
            else:
                cleaned_q = str(query_list).strip()
                cleaned_queries = [cleaned_q] if cleaned_q else []
            if cleaned_queries:
                supplement_plan[key] = cleaned_queries[:4]

    updated_plan = current_plan
    if status == "need_more_evidence":
        if not supplement_plan:
            supplement_plan = build_fallback_supplement_plan(
                query=query,
                current_plan=current_plan,
                gaps=gaps,
            )
        updated_plan = merge_search_plan_with_supplement(current_plan, supplement_plan)
        logger.info(
            "Fact-check NEED_MORE_EVIDENCE: gaps=%s supplement_subqs=%s",
            gaps[:5],
            list(supplement_plan.keys())[:8],
        )

    return {
        "factcheck_report": report,
        "status": status,
        "search_plan": updated_plan,
        "revision_count": state.get("revision_count", 0) + 1,
    }


def report_writer_node(state: AgentState):
    """输出最终报告（执行摘要 + 正文 + 引用与盲区）"""
    logger.info("📝 [ReportWriter] 输出最终报告...")
    query = state["query"]
    draft = state.get("draft_report", "")
    check = state.get("factcheck_report", "")
    chunks = sorted(
        state.get("rag_chunks_for_session") or [],
        key=lambda x: int(x.get("s_index", 999)),
    )[:20]
    if chunks:
        refs_mapping, _ = _refs_mapping_from_rag_chunks(chunks)
    else:
        evidence = (state.get("evidence_items") or [])[:20]
        refs_mapping, _ = _refs_mapping_from_evidence(evidence)
    prompt = f"""
【调研主题】
{query}

【任务要求】
请基于下方的 <分析草稿> 和 <事实核查结果>，撰写最终版的 Deep Research 深度报告。
- 绝不幻觉：如果某项数据在草稿中没有，绝对不要使用你的内部知识库去补全。
- 引用规范：凡含事实、数据的陈述，句末**只保留 [Sn]**（可多枚）；**禁止**「来源：草稿」「（来源：…）」「草稿 x.x」等与 `[Sn]` 叠用的写法。
- 核查闭环：如果 <事实核查结果> 指出了某些数据“证据不足 (NEED_MORE_EVIDENCE)”，你必须在报告的最后一部分「争议点与信息盲区」中明确曝光这些缺口。
- **对比类题目（C）**：若主题含「对比/综述多个对象/多项技术」，在「正文分析」中须有一个 `## …` 小节，用**表格或清单**逐条对齐用户显式列出的每个对象/方法：每项标注「证据已覆盖（附 [Sx]）」或「证据不足—缺何种材料」；对证据不足的项禁止展开无 [Sx] 支撑的具体技术细节。

【结构硬性要求】
- 一级标题（# …）必须且只能使用下方模板中的 **5** 个标题，顺序不可调换，禁止增删一级标题。
- 「TL;DR (执行摘要)」内用有序列表写清要点，每条必须带 [Sx]；**不要再单独设「核心结论」章节**（已在摘要中覆盖）。
- 「正文分析」必须拆成 **4～6 个二级小节**，每个小节标题为 `## 小节标题`（标题自拟，须与主题相关）；每个小节内**至少两段**：首段概括要点，次段结合证据展开并保留 [Sx]。
- 「证据引用列表」：**禁止**任何说明性套话或小标题行，包括但不限于「证据对照表（保留自任务要求）」「保留自任务要求」「正文中实际引用过的来源列表」「正文中实际引用过的来源」「实际引用列表」及带冒号的同类句子；对照表下方**直接**用无序列表 `- [Sx] …` 列出正文用到的编号（可子集于对照表，编号须一致），列表前**不要**再单独起一行解释。
- 「争议点与信息盲区」「后续研究建议」各至少两个有序列表项或两段话，避免单句敷衍。

【强制输出模板】
请**严格按照以下 Markdown 格式和一级标题（# 开头）**输出，不要修改标题名称：

# TL;DR (执行摘要)
（3-5 条有序列表；每条一句要点 + 句末 [Sx]，勿与下文重复罗列「核心结论」版块）

# 正文分析
（4-6 个 `## 小节标题`；每小节至少两段，段内论述须与证据及 [Sx] 对齐。）

# 证据引用列表
（**直接将下方对照表粘贴在 `# 证据引用列表` 标题下一行起**；勿加「证据对照表」「保留自任务要求」「正文中实际引用过的来源列表」等任何前缀句。同一 URL 已合并为一行、多个 [Sx] 表同页片段。**紧接着**用 `- [Sx] …` 列出正文实际用到的编号，列表第一行必须是 `-`，中间不得插入说明标题行。）
{refs_mapping}

# 争议点与信息盲区
（至少两条：矛盾点、证据缺口或核查中标出的 NEED_MORE_EVIDENCE）

# 后续研究建议
（至少两条可执行的检索方向或待验证问题）

---
<事实核查结果>
{check}

<分析草稿>
{draft}

<可用引用源对照表·已按 URL 去重合并>
{refs_mapping}
"""
    final_report = call_llm(
        prompt,
        role_system=(
            "你是资深行业研究员，行文客观、克制、数据驱动。"
            "断言强度不得超过下方分析草稿与 `[Sx]` 证据所能支撑的范围；无编号证据支撑的具体数字、日期、专有名一律不写。"
            "遇到冲突数据须并列展示，不做无证据的主观裁决。"
            "严格遵循给定 Markdown 模板；「证据引用列表」中禁止「正文中实际引用过的来源列表」「保留自任务要求」等排版说明句。"
        ),
    )

    # 兜底：若模型偷懒只给摘要，或缺章节，则强制补写完整正文
    required_sections = [
        "# TL;DR (执行摘要)",
        "# 正文分析",
        "# 证据引用列表",
        "# 争议点与信息盲区",
        "# 后续研究建议",
    ]
    missing_required = any(section not in final_report for section in required_sections)
    # 过短多为未完成；阈值与「宁可短」的提示一致，避免为凑长度反复 repair 诱发臆造
    if missing_required or (len(final_report) < 1100):
        repair_prompt = f"""
你上一版生成的报告不完整，或者未能严格遵守 Markdown 模板的标题格式。
请基于你刚刚写的内容，**重新输出一份完整的最终报告**。

【修复要求】
1. 必须包含以下完整的一级标题（请严格一字不差地使用 `# 标题名`），顺序固定、不得增删：
# TL;DR (执行摘要)
# 正文分析
# 证据引用列表
# 争议点与信息盲区
# 后续研究建议

2. 不要为凑字数而捏造数据；**不要**增加「核心结论」「关键案例与量化数据」等模板外一级标题。
3. 结构须与主模板一致：TL;DR 为有序列表且带 [Sx]；正文分析含 4～6 个 `##` 小节且每小节至少两段；
   证据引用列表：勿写「保留自任务要求」「正文中实际引用过的来源列表」等套话；对照表后**直接**跟 `- [Sx]` 列表；争议点与盲区、后续建议各至少两条。

【上一版残缺的报告】
{final_report}
"""
        final_report = call_llm(
            repair_prompt,
            role_system="你是严谨的研报排版编辑，你的任务是补全缺失的章节结构，但绝不捏造没有来源的数据。",
        )

    return {"final_report": final_report}


# =========================
# 4) Conditional Routers
# =========================
def route_after_factcheck(state: AgentState):
    """核查后去向：结束 or 回补证据 or 达到预算结束"""
    status = state.get("status", "running")
    rounds = state.get("budget_round", 0)
    max_round = state.get("max_round", 2)

    if status == "done":
        return "to_writer"
    if rounds >= max_round:
        return "to_writer"   # 达预算也收敛输出，但要在报告写明不确定性
    return "to_retrieve"
