import argparse
import json
import logging
import random
import re
import statistics
import time
from pathlib import Path
from typing import Any

import pandas as pd

from survey_agent.llm import call_llm
from survey_agent.runner import (
    build_retrieval_stats,
    evidence_to_ragas_contexts,
    invoke_deep_research_graph,
)

logger = logging.getLogger(__name__)


def default_evaluation_dataset_path() -> Path:
    """Built-in JSONL shipped next to this module."""
    return Path(__file__).resolve().parent / "datasets" / "default_zh.jsonl"


def load_evaluation_queries(dataset_path: str | Path | None = None) -> list[str]:
    """
    Load queries from JSONL; each line is a JSON object with a string field ``query``.
    """
    path = Path(dataset_path) if dataset_path else default_evaluation_dataset_path()
    if not path.is_file():
        raise FileNotFoundError(f"评估题库不存在: {path}")
    queries: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        q = obj.get("query")
        if isinstance(q, str) and q.strip():
            queries.append(q.strip())
    if not queries:
        raise ValueError(f"题库为空或格式错误: {path}")
    return queries


DEFAULT_SCORE = {
    "accuracy_score": 5,
    "depth_score": 5,
    "structure_score": 5,
    "hallucination_penalty": 0,
}


def _extract_json(text: str) -> dict[str, Any]:
    candidates = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    candidates.append(text.strip())
    for candidate in candidates:
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        match = re.search(r"\{[\s\S]*\}", candidate)
        if not match:
            continue
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return {}


def _coerce_judge_score(raw: dict[str, Any]) -> dict[str, int]:
    scored = {
        "accuracy_score": int(raw.get("accuracy_score", DEFAULT_SCORE["accuracy_score"])),
        "depth_score": int(raw.get("depth_score", DEFAULT_SCORE["depth_score"])),
        "structure_score": int(raw.get("structure_score", DEFAULT_SCORE["structure_score"])),
        "hallucination_penalty": int(
            raw.get("hallucination_penalty", DEFAULT_SCORE["hallucination_penalty"])
        ),
    }
    scored["accuracy_score"] = min(max(scored["accuracy_score"], 1), 10)
    scored["depth_score"] = min(max(scored["depth_score"], 1), 10)
    scored["structure_score"] = min(max(scored["structure_score"], 1), 10)
    scored["hallucination_penalty"] = min(max(scored["hallucination_penalty"], -5), 0)
    return scored


def _total_score(scores: dict[str, int]) -> int:
    return (
        scores["accuracy_score"]
        + scores["depth_score"]
        + scores["structure_score"]
        + scores["hallucination_penalty"]
    )


def _pct_improvement(base: float, target: float) -> float:
    if abs(base) < 1e-9:
        return 0.0
    return (target - base) / base * 100


def _paired_agent_minus_baseline_deltas(df_detail: pd.DataFrame) -> list[float]:
    """按 (query, sample_id) 对齐，返回 agent.total_score - baseline.total_score。"""
    d = df_detail.copy()
    if d.empty or "model" not in d.columns:
        return []
    base = d[d["model"] == "baseline"].set_index(["query", "sample_id"])["total_score"]
    agent = d[d["model"] == "agent"].set_index(["query", "sample_id"])["total_score"]
    joined = base.to_frame("baseline_total").join(agent.to_frame("agent_total"), how="inner")
    if joined.empty:
        return []
    return (joined["agent_total"] - joined["baseline_total"]).astype(float).tolist()


def bootstrap_total_score_delta_ci(
    df_detail: pd.DataFrame,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """
    对配对差值 (agent - baseline) 的均值做 bootstrap 置信区间（有放回重抽样配对差）。
    """
    deltas = _paired_agent_minus_baseline_deltas(df_detail)
    n = len(deltas)
    if n == 0:
        return {
            "n_pairs": 0,
            "mean_delta": None,
            "ci_low": None,
            "ci_high": None,
            "confidence": confidence,
            "n_resamples": n_resamples,
        }
    observed = float(statistics.mean(deltas))
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        means.append(float(statistics.mean(sample)))
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_i = max(0, int(alpha * n_resamples))
    hi_i = min(n_resamples - 1, int((1.0 - alpha) * n_resamples))
    return {
        "n_pairs": n,
        "mean_delta": observed,
        "ci_low": means[lo_i],
        "ci_high": means[hi_i],
        "confidence": confidence,
        "n_resamples": n_resamples,
        "seed": seed,
    }


def _df_to_markdown(
    df: pd.DataFrame,
    *,
    index: bool = False,
    omit_columns: tuple[str, ...] = (),
    max_cell_chars: int = 120,
) -> str:
    """
    Render DataFrame as GitHub-flavored Markdown pipe table without requiring tabulate.
    pandas.DataFrame.to_markdown depends on optional dependency tabulate.
    """
    if df.empty:
        return "_（空表）_"
    display = df.drop(columns=list(omit_columns), errors="ignore").copy()
    if index:
        display = display.reset_index()

    cols = list(display.columns)

    def fmt_cell(val: Any) -> str:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return ""
        s = str(val).replace("|", "\\|").replace("\r\n", "\n").replace("\n", " ")
        if len(s) > max_cell_chars:
            return s[: max_cell_chars - 3] + "..."
        return s

    header = "| " + " | ".join(fmt_cell(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = [
        "| " + " | ".join(fmt_cell(row[c]) for c in cols) + " |"
        for _, row in display.iterrows()
    ]
    return "\n".join([header, sep, *body])


def _safe_stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return float(statistics.stdev(values))


def run_baseline_zero_shot(query: str) -> str:
    prompt = (
        f"请写一份关于【{query}】的详细深度研究报告。\n\n"
        "【结构与格式硬性要求】\n"
        "- 必须且只能使用下列 5 个一级标题（以 # 开头），顺序固定、不得增删或改名（与 Agent 终稿一致）：\n"
        "  # TL;DR (执行摘要)\n"
        "  # 正文分析\n"
        "  # 证据引用列表\n"
        "  # 争议点与信息盲区\n"
        "  # 后续研究建议\n"
        "- 「TL;DR (执行摘要)」用有序列表（1. 2. 3.）概括要点；勿再单独写「核心结论」一级章节。\n"
        "- 「正文分析」须拆成 4～6 个二级小节，标题为 `## 小节标题`（自拟但与主题强相关）；"
        "每个小节内至少两段：首段概括要点，次段展开论证并标明不确定性。\n"
        "- 「证据引用列表」用无序列表 `-` 列出本报告依赖的公开信息类型或可检索线索（主题关键词、机构名、产品名、时间段等）；"
        "禁止虚构精确 URL、页码或「内部数据」；若无具体链接，须标注「需公开来源核实」。\n"
        "- 「争议点与信息盲区」「后续研究建议」各至少两个有序列表项或两段，避免单句敷衍。\n"
        "- **不要**单独设立「关键案例与量化数据」一级章节；量化信息仅在正文分析中穿插，且须满足下方内容约束。\n\n"
        "【内容约束】\n"
        "- 凡具体数字、日期、版本号、市场份额、统计结论等，若不能对应到"
        "你可指明的公开信息类型（如「学术论文」「公司财报」「官方新闻稿」）并说明不确定性，"
        "请用定性表述或「需公开来源核实」标注，禁止编造看似精确的数值。"
    )
    return call_llm(
        prompt,
        role_system=(
            "你是技术研究员，要求表达准确、严谨。"
            "严格按用户给定的 Markdown 一级标题结构输出全文，不要添加题外开场白或结束套话。"
        ),
    )


def evaluate_with_llm_judge(query: str, report_text: str) -> dict[str, int]:
    judge_prompt = f"""
你是严苛的学术与研报评审专家。请对以下调研报告打分。

【调研主题】
{query}

【待评报告】
{report_text}

【评分标尺（必读）】
- 你无法联网核验任何事实。请区分：(A) 报告明确写出信息边界、承认缺口、引用片段与结论对齐；
  (B) 报告流畅、篇幅长但含大量无法核对的具体数字/专有名/结论却几乎无可对照的摘录或来源说明。
  对 (B) 应显著压低 accuracy，并加重 hallucination_penalty（更负）。
- depth：指在主题下的论证层次与要点覆盖，不是字数多就算深；用常识堆砌、与主题弱相关的内容不得高分。
- 若报告含 [S1] 类证据标注，只评价「标注与正文是否自洽、是否过度断言」，不要因为「不如百科全面」而单独惩罚。
- hallucination_penalty：0 表示未发现明显臆造或严重误导；-1~-2 轻微；-3~-5 明显无中生有、张冠李戴或杜撰数据。

只输出一个 JSON 对象，不要输出其他文本。格式如下：
{{
  "accuracy_score": 1-10,
  "depth_score": 1-10,
  "structure_score": 1-10,
  "hallucination_penalty": 0到-5的整数
}}
"""
    try:
        result_text = call_llm(
            judge_prompt,
            role_system="你是无情的评分器，只能输出JSON对象。",
            timeout_override_s=90,
            max_retries_override=1,
        )
        parsed = _extract_json(result_text)
        if not parsed:
            raise ValueError("judge output contains no valid JSON")
        return _coerce_judge_score(parsed)
    except Exception as exc:  # noqa: BLE001
        logger.warning("裁判打分失败，使用默认分: %s", exc)
        return dict(DEFAULT_SCORE)


def _map_jia_yi_winner(winner: str, *, first_is_baseline: bool) -> str:
    """将盲评中的「甲/乙」映射为 baseline / agent / tie。"""
    w = str(winner or "").strip().lower()
    if w in ("tie", "平", "相同", "none", ""):
        return "tie"
    if w in ("甲", "a", "first", "报告甲", "1"):
        return "baseline" if first_is_baseline else "agent"
    if w in ("乙", "b", "second", "报告乙", "2"):
        return "agent" if first_is_baseline else "baseline"
    return "tie"


def evaluate_pairwise_llm_judge(
    query: str,
    report_baseline: str,
    report_agent: str,
    *,
    rng: random.Random | None = None,
) -> dict[str, str]:
    """
    盲评并排比较两份报告，降低绝对分标尺漂移。
    返回键：pairwise_overall, pairwise_accuracy, pairwise_depth, pairwise_structure,
           pairwise_hallucination_worse（幻觉风险更差的一方：baseline|agent|tie）
    """
    rng = rng or random.Random()
    first_is_baseline = rng.random() < 0.5
    first, second = (
        (report_baseline, report_agent) if first_is_baseline else (report_agent, report_baseline)
    )

    judge_prompt = f"""
你是严苛的技术研报盲评裁判。下面有两份匿名材料，分别称为「报告甲」「报告乙」（顺序已随机，请勿猜测其系统来源）。

【调研主题】
{query}

【报告甲】
{first}

【报告乙】
{second}

请仅比较两份材料在主题下的相对优劣（不要输出各自绝对分数）。若差距极小可判 tie。
depth：以「与主题相关的实质要点与论证层次」为准，**不以篇幅长短论胜负**。
幻觉维度（hallucination_worse）：判断哪一份「不可验证或臆造风险更高」；若相当则 tie。
  判定要点：在无法上网的前提下，**大量具体数字/专有名/断定式结论却几乎无可核对线索**的一方，
  风险高于「篇幅较短但主张与所给摘录/引用基本对齐、并明确承认证据不足」的一方。
  不要因为某份材料带有 [Sx] 标注就默认其更差；应看标注与正文是否匹配、是否存在张冠李戴。

只输出一个 JSON 对象，不要输出其他文本。格式如下（取值只能是 甲、乙、tie 之一）：
{{
  "overall": "甲|乙|tie",
  "accuracy": "甲|乙|tie",
  "depth": "甲|乙|tie",
  "structure": "甲|乙|tie",
  "hallucination_worse": "甲|乙|tie"
}}
"""
    defaults = {
        "pairwise_overall": "tie",
        "pairwise_accuracy": "tie",
        "pairwise_depth": "tie",
        "pairwise_structure": "tie",
        "pairwise_hallucination_worse": "tie",
    }
    try:
        result_text = call_llm(
            judge_prompt,
            role_system="你是无情的盲评比较器，只能输出JSON对象。",
            timeout_override_s=120,
            max_retries_override=1,
        )
        parsed = _extract_json(result_text)
        if not parsed:
            raise ValueError("pairwise judge output contains no valid JSON")
        out = dict(defaults)
        out["pairwise_overall"] = _map_jia_yi_winner(
            str(parsed.get("overall", "tie")), first_is_baseline=first_is_baseline
        )
        out["pairwise_accuracy"] = _map_jia_yi_winner(
            str(parsed.get("accuracy", "tie")), first_is_baseline=first_is_baseline
        )
        out["pairwise_depth"] = _map_jia_yi_winner(
            str(parsed.get("depth", "tie")), first_is_baseline=first_is_baseline
        )
        out["pairwise_structure"] = _map_jia_yi_winner(
            str(parsed.get("structure", "tie")), first_is_baseline=first_is_baseline
        )
        out["pairwise_hallucination_worse"] = _map_jia_yi_winner(
            str(parsed.get("hallucination_worse", "tie")), first_is_baseline=first_is_baseline
        )
        return out
    except Exception as exc:  # noqa: BLE001
        logger.warning("盲评比较失败，使用全 tie: %s", exc)
        return dict(defaults)


def _run_single_model(
    *,
    model_name: str,
    query: str,
    sample_id: int,
    max_round: int,
    include_ragas_contexts: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ragas_contexts_json = "[]"
    if model_name == "baseline":
        report = run_baseline_zero_shot(query)
        retrieval_stats_json = json.dumps(
            {"model": "baseline", "note": "zero_shot_no_retrieval_pipeline"},
            ensure_ascii=False,
        )
    else:
        graph_result = invoke_deep_research_graph(query, max_round=max_round)
        report = graph_result.get("final_report", "") or ""
        retrieval_stats_json = json.dumps(
            build_retrieval_stats(graph_result), ensure_ascii=False
        )
        if include_ragas_contexts:
            ragas_contexts_json = json.dumps(
                evidence_to_ragas_contexts(graph_result), ensure_ascii=False
            )
    elapsed = time.perf_counter() - t0
    scores = evaluate_with_llm_judge(query, report)
    return {
        "query": query,
        "sample_id": sample_id,
        "model": model_name,
        "report_text": report,
        "ragas_contexts": ragas_contexts_json,
        "retrieval_stats": retrieval_stats_json,
        "latency_s": round(elapsed, 2),
        "accuracy_score": scores["accuracy_score"],
        "depth_score": scores["depth_score"],
        "structure_score": scores["structure_score"],
        "hallucination_penalty": scores["hallucination_penalty"],
        "total_score": _total_score(scores),
    }


def build_ragas_records(df_detail: pd.DataFrame) -> pd.DataFrame:
    """
    Build a RAGAS-compatible table.
    Compatible columns:
    - question
    - answer
    - contexts (json list string)
    - ground_truth
    """
    records: list[dict[str, Any]] = []
    for _, row in df_detail.iterrows():
        ctx_cell = row.get("ragas_contexts", "[]")
        if ctx_cell is None or (isinstance(ctx_cell, float) and pd.isna(ctx_cell)):
            ctx_cell = "[]"
        if not isinstance(ctx_cell, str):
            ctx_cell = json.dumps(list(ctx_cell), ensure_ascii=False)
        records.append(
            {
                "question": row["query"],
                "answer": row["report_text"],
                "contexts": ctx_cell,
                "ground_truth": "",
                "model": row["model"],
                "sample_id": row["sample_id"],
            }
        )
    return pd.DataFrame(records)


def _parse_contexts_cell(x: Any) -> list[str]:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return []
    if isinstance(x, list):
        return [str(t) for t in x if str(t).strip()]
    if isinstance(x, str):
        try:
            loaded = json.loads(x)
            if isinstance(loaded, list):
                return [str(t) for t in loaded if str(t).strip()]
        except json.JSONDecodeError:
            return []
    return []


def run_ragas_if_available(ragas_df: pd.DataFrame) -> tuple[bool, str]:
    """
    在已安装 RAGAS 时计算常用 RAG 指标（依版本尽可能加载）：
    - answer_relevancy：答案与问题的相关性
    - faithfulness：答案是否忠于检索上下文（常称「忠实度/忠诚度」）
    - context_precision：检索上下文中与问题相关的比例（「检索精确率」的一种 RAGAS 实现）
    - context_recall：需非空 ground_truth；无参考答案时跳过并说明

    说明：传统 IR 的 precision/recall 需查询标签集；RAGAS 的 context_* 为基于 LLM/启发式的近似，
    与教科书定义不完全等同，但可用于纵向对比。
    """
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, faithfulness
    except Exception as exc:  # noqa: BLE001
        return False, f"RAGAS 未执行（可能未安装或版本不兼容）: {exc}"

    context_precision = None
    context_recall = None
    try:
        from ragas.metrics import context_precision as _cp

        context_precision = _cp
    except ImportError:
        pass
    try:
        from ragas.metrics import context_recall as _cr

        context_recall = _cr
    except ImportError:
        pass

    try:
        data = ragas_df[["question", "answer", "contexts", "ground_truth"]].copy()
        data["contexts"] = data["contexts"].apply(_parse_contexts_cell)
        dataset_all = Dataset.from_pandas(data, preserve_index=False)
        res_ar = evaluate(dataset=dataset_all, metrics=[answer_relevancy])

        chunks: list[str] = [
            f"answer_relevancy（答案-问题相关性，n={len(data)}）: {res_ar}",
        ]

        with_ctx = data[data["contexts"].apply(len) > 0]
        if with_ctx.empty:
            chunks.append("faithfulness / context_precision：跳过（无检索上下文行）")
            return True, "；".join(chunks)

        ds_f = Dataset.from_pandas(with_ctx, preserve_index=False)
        metrics_ctx: list = [faithfulness]
        if context_precision is not None:
            metrics_ctx.append(context_precision)
        res_ctx = evaluate(dataset=ds_f, metrics=metrics_ctx)
        chunks.append(
            f"faithfulness（忠实度/忠诚度）+ context_precision（检索精确率近似），"
            f"n={len(with_ctx)}: {res_ctx}"
        )

        if context_recall is not None:
            has_gt = with_ctx["ground_truth"].astype(str).str.strip() != ""
            w_gt = with_ctx[has_gt]
            if not w_gt.empty:
                ds_r = Dataset.from_pandas(w_gt, preserve_index=False)
                res_cr = evaluate(dataset=ds_r, metrics=[context_recall])
                chunks.append(
                    f"context_recall（上下文召回，需参考答案 ground_truth，n={len(w_gt)}）: {res_cr}"
                )
            else:
                chunks.append(
                    "context_recall：跳过（当前明细无 ground_truth；若 CSV 增加该列可计算召回类指标）"
                )

        return True, "；".join(chunks)
    except Exception as exc:  # noqa: BLE001
        return False, f"RAGAS 执行失败: {exc}"


def _make_summary(df_detail: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df_detail.groupby("model")
        .agg(
            total_mean=("total_score", "mean"),
            total_std=("total_score", "std"),
            acc_mean=("accuracy_score", "mean"),
            acc_std=("accuracy_score", "std"),
            depth_mean=("depth_score", "mean"),
            struct_mean=("structure_score", "mean"),
            latency_mean=("latency_s", "mean"),
            latency_std=("latency_s", "std"),
            samples=("total_score", "count"),
        )
        .reset_index()
    )
    return grouped.fillna(0.0)


def _pairwise_summary_lines(df_detail: pd.DataFrame) -> list[str]:
    """基于 baseline 行上的 pairwise 列统计盲评胜负（每对 query+sample 计一次）。"""
    if "pairwise_overall" not in df_detail.columns:
        return ["- 盲评并排：未启用（可使用 `--pairwise-judge`）。"]
    base_rows = df_detail[df_detail["model"] == "baseline"]
    if base_rows.empty:
        return ["- 盲评并排：无 baseline 行。"]

    def counts(col: str) -> tuple[int, int, int]:
        s = base_rows[col].fillna("").astype(str)
        return (
            int((s == "agent").sum()),
            int((s == "baseline").sum()),
            int((s == "tie").sum()),
        )

    lines = ["- 盲评并排（每维度 agent 胜 / baseline 胜 / 平，按配对样本数统计）："]
    for col, label in (
        ("pairwise_overall", "overall"),
        ("pairwise_accuracy", "accuracy"),
        ("pairwise_depth", "depth"),
        ("pairwise_structure", "structure"),
    ):
        a_w, b_w, t_w = counts(col)
        lines.append(f"  - {label}: agent={a_w}, baseline={b_w}, tie={t_w}")
    hw_a, hw_b, hw_t = counts("pairwise_hallucination_worse")
    lines.append(
        f"  - hallucination_worse（风险更高的一方）: agent={hw_a}, baseline={hw_b}, tie={hw_t}"
    )
    return lines


def _write_markdown_report(
    *,
    report_path: Path,
    df_summary: pd.DataFrame,
    df_detail: pd.DataFrame,
    ragas_message: str,
    bootstrap_ci: dict[str, Any] | None = None,
) -> None:
    base_mean = float(df_summary.loc[df_summary["model"] == "baseline", "total_mean"].iloc[0])
    agent_mean = float(df_summary.loc[df_summary["model"] == "agent", "total_mean"].iloc[0])
    gain = _pct_improvement(base_mean, agent_mean)

    lines = [
        "# DeepResearch 分层评估报告",
        "",
        "## 1) 任务层（Task-level）",
        "- 对比对象：baseline vs agent",
        "- 指标：accuracy/depth/structure/hallucination_penalty/total_score",
        "",
        "### 聚合统计",
        _df_to_markdown(df_summary),
        "",
        f"- 综合得分提升（Agent vs Baseline）：`{gain:.2f}%`",
        "",
    ]
    if bootstrap_ci is not None:
        lines.extend(
            [
                "### Bootstrap：配对总分差 (agent - baseline) 均值置信区间",
                f"- 配对样本数 n={bootstrap_ci.get('n_pairs', 0)}",
                f"- 观测均值差：`{bootstrap_ci.get('mean_delta')}`",
                f"- {bootstrap_ci.get('confidence', 0.95) * 100:.0f}% CI: "
                f"[`{bootstrap_ci.get('ci_low')}`, `{bootstrap_ci.get('ci_high')}`] "
                f"(bootstrap_reps={bootstrap_ci.get('n_resamples')}, seed={bootstrap_ci.get('seed')})",
                "",
            ]
        )
    lines.extend(
        [
            "### 盲评并排（相对优劣）",
            *_pairwise_summary_lines(df_detail),
            "",
            "## 2) 稳定性与成本层（Reliability/Cost）",
        ]
    )
    lines.extend(
        [
            "- 通过多次采样统计均值与标准差，衡量波动性",
            "- 时延指标为端到端单次生成耗时（秒）",
            "",
            "## 3) RAGAS兼容层",
            f"- {ragas_message}",
            "",
            "## 4) 逐样本明细（前20行）",
            "(全文见 evaluation_detail.csv；此处省略 report_text、ragas_contexts、retrieval_stats 列。)",
            "",
            _df_to_markdown(
                df_detail.head(20),
                omit_columns=("report_text", "ragas_contexts", "retrieval_stats"),
            ),
            "",
            "## 5) 结论模板（可直接填写）",
            "- 质量结论：Agent 在 __% 主题上优于 Baseline，平均提升 __%。",
            "- 稳定性结论：Agent 分数标准差为 __，Baseline 为 __。",
            "- 成本结论：Agent 平均耗时 __s，Baseline 为 __s。",
            "- 风险提示：当前未引入人工金标准证据集，建议补充 IR 指标与人工抽检。",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_evaluation_suite(
    *,
    max_round: int = 2,
    num_samples: int = 3,
    output_dir: str = "./eval_outputs",
    dataset_path: str | Path | None = None,
    run_ragas: bool = False,
    pairwise_judge: bool = False,
    pairwise_seed: int = 42,
    bootstrap_reps: int = 10_000,
    bootstrap_seed: int = 42,
    bootstrap_confidence: float = 0.95,
    limit_queries: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_queries = load_evaluation_queries(dataset_path)
    queries = list(all_queries)
    if limit_queries and limit_queries > 0:
        queries = queries[:limit_queries]

    print("启动分层评估引擎")
    print(f"- queries: {len(queries)}（题库共 {len(all_queries)} 条）")
    print(f"- num_samples: {num_samples}")
    print(f"- output_dir: {out_dir.resolve()}")
    print(f"- pairwise_judge: {pairwise_judge}")

    rows: list[dict[str, Any]] = []
    pw_rng = random.Random(pairwise_seed)
    for idx, query in enumerate(queries, start=1):
        print(f"\n[{idx}/{len(queries)}] {query}")
        for sample_id in range(1, num_samples + 1):
            print(f"  - sample {sample_id}/{num_samples}: baseline")
            row_b = _run_single_model(
                model_name="baseline",
                query=query,
                sample_id=sample_id,
                max_round=max_round,
                include_ragas_contexts=False,
            )
            print(f"  - sample {sample_id}/{num_samples}: agent")
            row_a = _run_single_model(
                model_name="agent",
                query=query,
                sample_id=sample_id,
                max_round=max_round,
                include_ragas_contexts=True,
            )
            if pairwise_judge:
                pw = evaluate_pairwise_llm_judge(
                    query,
                    row_b["report_text"],
                    row_a["report_text"],
                    rng=pw_rng,
                )
                row_b.update(pw)
                row_a.update(pw)
            rows.append(row_b)
            rows.append(row_a)

    df_detail = pd.DataFrame(rows)
    df_summary = _make_summary(df_detail)
    ragas_df = build_ragas_records(df_detail)

    detail_csv = out_dir / "evaluation_detail.csv"
    summary_csv = out_dir / "evaluation_summary.csv"
    ragas_csv = out_dir / "ragas_compatible_dataset.csv"
    report_md = out_dir / "evaluation_report.md"
    bootstrap_json = out_dir / "bootstrap_ci.json"

    df_detail.to_csv(detail_csv, index=False, encoding="utf-8")
    df_summary.to_csv(summary_csv, index=False, encoding="utf-8")
    ragas_df.to_csv(ragas_csv, index=False, encoding="utf-8")

    bootstrap_ci = bootstrap_total_score_delta_ci(
        df_detail,
        n_resamples=bootstrap_reps,
        seed=bootstrap_seed,
        confidence=bootstrap_confidence,
    )
    bootstrap_json.write_text(
        json.dumps(bootstrap_ci, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    ragas_message = "仅导出 RAGAS 兼容数据集（未执行）。"
    if run_ragas:
        ok, msg = run_ragas_if_available(ragas_df)
        ragas_message = f"{'执行成功' if ok else '执行失败'}: {msg}"

    _write_markdown_report(
        report_path=report_md,
        df_summary=df_summary,
        df_detail=df_detail,
        ragas_message=ragas_message,
        bootstrap_ci=bootstrap_ci,
    )

    print("\n评估完成，输出文件：")
    print(f"- {detail_csv.resolve()}")
    print(f"- {summary_csv.resolve()}")
    print(f"- {ragas_csv.resolve()}")
    print(f"- {report_md.resolve()}")
    print(f"- {bootstrap_json.resolve()}")
    print("\n聚合统计：")
    print(_df_to_markdown(df_summary))

    return df_detail, df_summary, ragas_df


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DeepResearch 分层评估脚本")
    parser.add_argument("--max-round", type=int, default=2, help="Agent 最大检索轮次")
    parser.add_argument("--num-samples", type=int, default=3, help="每个query每个模型采样次数")
    parser.add_argument("--output-dir", type=str, default="./eval_outputs", help="输出目录")
    parser.add_argument(
        "--run-ragas",
        action="store_true",
        help="若已安装 ragas/datasets，则尝试直接执行 RAGAS 指标",
    )
    parser.add_argument(
        "--pairwise-judge",
        action="store_true",
        help="在每组 baseline+agent 生成后追加盲评并排比较（额外 LLM 调用）",
    )
    parser.add_argument("--pairwise-seed", type=int, default=42, help="盲评随机甲乙顺序的种子")
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=10_000,
        help="配对总分差 bootstrap 重抽样次数（写入 bootstrap_ci.json 与报告）",
    )
    parser.add_argument("--bootstrap-seed", type=int, default=42, help="bootstrap 随机种子")
    parser.add_argument(
        "--bootstrap-confidence",
        type=float,
        default=0.95,
        help="bootstrap 置信水平（默认 0.95）",
    )
    parser.add_argument(
        "--bootstrap-only",
        action="store_true",
        help="仅对已存在的 evaluation_detail.csv 做 bootstrap，不跑生成与裁判",
    )
    parser.add_argument(
        "--detail-csv",
        type=str,
        default="",
        help="与 --bootstrap-only 配合：输入明细 CSV 路径",
    )
    parser.add_argument(
        "--bootstrap-out",
        type=str,
        default="",
        help="与 --bootstrap-only 配合：输出 JSON 路径（默认与 CSV 同目录 bootstrap_ci.json）",
    )
    parser.add_argument(
        "--limit-queries",
        type=int,
        default=0,
        help="只跑内置题库的前 N 题（0=全部）。单次测评+RAGAS 可设 1",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="",
        help="评估题库 JSONL 路径（每行 {\"query\": \"...\"}）；默认使用包内置 default_zh.jsonl",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    if args.bootstrap_only:
        if not args.detail_csv:
            raise SystemExit("--bootstrap-only 需要同时指定 --detail-csv")
        detail_path = Path(args.detail_csv)
        df_existing = pd.read_csv(detail_path)
        ci = bootstrap_total_score_delta_ci(
            df_existing,
            n_resamples=args.bootstrap_reps,
            seed=args.bootstrap_seed,
            confidence=args.bootstrap_confidence,
        )
        out = (
            Path(args.bootstrap_out)
            if args.bootstrap_out
            else detail_path.parent / "bootstrap_ci.json"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(ci, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(ci, indent=2, ensure_ascii=False))
        print(f"已写入: {out.resolve()}")
    else:
        ds = (args.dataset or "").strip()
        run_evaluation_suite(
            max_round=args.max_round,
            num_samples=args.num_samples,
            output_dir=args.output_dir,
            dataset_path=ds or None,
            run_ragas=args.run_ragas,
            pairwise_judge=args.pairwise_judge,
            pairwise_seed=args.pairwise_seed,
            bootstrap_reps=args.bootstrap_reps,
            bootstrap_seed=args.bootstrap_seed,
            bootstrap_confidence=args.bootstrap_confidence,
            limit_queries=args.limit_queries,
        )


if __name__ == "__main__":
    main()