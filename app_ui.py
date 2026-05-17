import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from queue import Empty, Queue

import requests
import streamlit as st

st.set_page_config(page_title="DeepResearch Agent", page_icon="🕵️‍♂️", layout="wide")

API_BASE = os.getenv("API_BASE", "http://localhost:8000").rstrip("/")
STREAM_URL = f"{API_BASE}/chat/stream"
CANCEL_URL = f"{API_BASE}/chat/stream/cancel"
HISTORY_FILE = Path(os.getenv("CHAT_HISTORY_FILE", "./chat_history.json"))
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "200"))
# 展开报告时的可视高度（像素）；Streamlit 旧版本不支持 container(height=) 时会自动降级为普通 Markdown
REPORT_VIEW_HEIGHT = int(os.getenv("REPORT_VIEW_HEIGHT", "620"))
NODE_META = {
    "bootstrap": ("🚀", "系统启动"),
    "planner": ("🧭", "Planner (任务规划)"),
    "retriever": ("🔎", "Retriever (信息检索)"),
    "source_evaluator": ("🧪", "Source Evaluator (信源评估)"),
    "evidence_builder": ("🧱", "Evidence Builder (证据构建)"),
    "analyst": ("🧠", "Analyst (深度分析)"),
    "fact_checker": ("✅", "Fact Checker (事实核查)"),
    "report_writer": ("📝", "Report Writer (报告撰写)"),
}


def _sanitize_report_text(text: str) -> str:
    """
    Remove common assistant boilerplate preambles before the actual report.
    Also trims any leading chatter before the first likely report heading.
    """
    cleaned = text.strip()
    boilerplate_patterns = [
        r"^好的[，,。！! ]*遵照您的指示[，,。！! ]*",
        r"^好的[，,。！! ]*我将(?:以|按).*?(?:输出|生成).{0,80}?(?:报告|内容)[：: ]*",
        r"^下面(?:是|将)[:： ]*",
        r"^作为.*?(?:分析师|助手)[，,。！! ]*",
        r"^[\"“”']*好的[，,。！! ]*作为.*?(?:研究报告作者|研究员|分析师).*?[。！!]\s*",
        r"^[\"“”']*现根据要求[，,。！! ]*",
    ]
    for pattern in boilerplate_patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.lstrip()

    # If the model adds a preface before the actual markdown title, keep content
    # starting from the first likely heading.
    lines = cleaned.splitlines()
    heading_re = re.compile(
        r"^\s*(#{1,6}\s+\S+|第[一二三四五六七八九十0-9]+[章节部分篇]\s*\S*|[一二三四五六七八九十]+[、.．]\s*\S+|\d+[、.．]\s*\S+)"
    )
    first_heading_idx = -1
    for i, line in enumerate(lines):
        if heading_re.match(line.strip()):
            first_heading_idx = i
            break

    if first_heading_idx > 0:
        prefix = "\n".join(lines[:first_heading_idx]).strip()
        # Only trim prefix when it looks like conversational preamble.
        if len(prefix) < 220 or ("报告" in prefix and "如下" in prefix):
            cleaned = "\n".join(lines[first_heading_idx:]).lstrip()

    return cleaned


def load_history() -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    try:
        raw = HISTORY_FILE.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        if not isinstance(data, list):
            return []
        cleaned: list[dict] = []
        for item in data:
            if isinstance(item, dict) and "role" in item and "content" in item:
                entry: dict = {"role": str(item["role"]), "content": str(item["content"])}
                if "fold" in item:
                    entry["fold"] = bool(item["fold"])
                if "expand_title" in item:
                    entry["expand_title"] = str(item["expand_title"])
                if "awaiting_reply" in item:
                    entry["awaiting_reply"] = bool(item["awaiting_reply"])
                cleaned.append(entry)
        # 兼容旧版：末尾仅有一条 user 且未标 awaiting_reply，视为“未完成”（刷新后不自动跑）
        if cleaned and cleaned[-1]["role"] == "user" and "awaiting_reply" not in cleaned[-1]:
            cleaned[-1]["awaiting_reply"] = True
        return cleaned[-MAX_HISTORY_MESSAGES:]
    except Exception:
        return []


def persist_history(messages: list[dict]) -> None:
    try:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        HISTORY_FILE.write_text(
            json.dumps(messages[-MAX_HISTORY_MESSAGES:], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:  # noqa: BLE001
        st.warning(f"历史记录保存失败: {exc}")


def delete_message_at(index: int) -> None:
    msgs = list(st.session_state.messages)
    if 0 <= index < len(msgs):
        msgs.pop(index)
        st.session_state.messages = msgs
        persist_history(msgs)


def _strip_last_user_awaiting_reply(messages: list[dict]) -> None:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            messages[i].pop("awaiting_reply", None)
            break


def _cancel_streaming_job(job: dict | None) -> None:
    if not job:
        return
    try:
        requests.post(
            CANCEL_URL,
            json={"client_request_id": job["rid"]},
            timeout=5,
        )
    except Exception:
        pass
    try:
        job["stop_http"].set()
    except Exception:
        pass


def _sse_reader(payload: dict, out_q: Queue, stop_http: threading.Event) -> None:
    cur_evt = "unknown"
    try:
        with requests.post(STREAM_URL, json=payload, stream=True, timeout=240) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if stop_http.is_set():
                    try:
                        resp.close()
                    except Exception:
                        pass
                    out_q.put(("__stop__", None))
                    return
                if not line:
                    continue
                if line.startswith("event: "):
                    cur_evt = line[7:].strip()
                    continue
                if line.startswith("data: "):
                    body = line[6:].strip()
                    try:
                        data = json.loads(body)
                    except json.JSONDecodeError:
                        continue
                    out_q.put(("evt", cur_evt, data))
    except Exception as exc:  # noqa: BLE001
        out_q.put(("http_err", str(exc)))
    out_q.put(("__done__", None))


def _render_current_action(
    box: st.delta_generator.DeltaGenerator,
    node_name: str,
    elapsed_ms: int,
    progress_pct: int,
    message: str,
) -> None:
    icon, name = NODE_META.get(node_name, ("⚙️", node_name))
    text = f"### {icon} {name} 正在工作...\n\n"
    text += f"进度: **{progress_pct}%** ｜ 耗时: **{elapsed_ms / 1000:.1f}s**"
    if message:
        text += f"\n\n> {message}"
    box.markdown(text)


def _render_message_content(msg: dict, msg_idx: int) -> None:
    if msg["role"] == "assistant" and msg.get("fold", True):
        label = msg.get("expand_title", "📄 查看完整报告")
        is_latest_assistant = msg_idx == st.session_state.get("latest_assistant_idx", -1)
        # Popover 默认区域窄小；改用 expander 占满对话栏宽度 + 固定高度滚动区，阅读体验更接近正文页
        with st.expander(label, expanded=is_latest_assistant):
            try:
                with st.container(height=REPORT_VIEW_HEIGHT):
                    st.markdown(msg["content"])
            except TypeError:
                st.markdown(msg["content"])
    else:
        st.markdown(msg["content"])


def _apply_sse_event(job: dict, event_name: str, data: dict) -> None:
    progress_pct = int(data.get("progress_pct", job.get("progress_pct", 0)))
    message = data.get("message", "")
    active_node = data.get("active_node", data.get("node", job.get("active_node", "bootstrap")))
    elapsed_ms = int(data.get("elapsed_ms", job.get("elapsed_ms", 0)))

    if event_name == "start":
        job["progress_pct"] = max(progress_pct, 3)

    elif event_name in {"progress", "thinking", "heartbeat"}:
        job["active_node"] = active_node
        job["elapsed_ms"] = elapsed_ms
        job["progress_pct"] = progress_pct
        if message:
            job["last_hint"] = message

    elif event_name == "step":
        node_name = data.get("node", active_node)
        job["active_node"] = node_name
        job["elapsed_ms"] = elapsed_ms
        job["progress_pct"] = progress_pct
        step_icon, step_name = NODE_META.get(node_name, ("🔧", node_name))
        marker = f"✅ {step_icon} **{step_name}** 处理完毕"
        steps: list[str] = job.setdefault("completed_steps", [])
        if not steps or steps[-1] != marker:
            steps.append(marker)

    elif event_name == "complete":
        job["final_report"] = data.get("final_report", "")
        job["elapsed_ms"] = elapsed_ms
        job["progress_pct"] = 100

    elif event_name == "error":
        job["stream_error"] = str(data.get("message", "unknown error"))

    elif event_name == "cancelled":
        job["cancelled"] = True


def _finalize_streaming_job(job: dict) -> None:
    msgs = st.session_state.messages
    _strip_last_user_awaiting_reply(msgs)

    if job.get("http_err"):
        msgs.append(
            {
                "role": "assistant",
                "content": f"❌ 请求失败（网络或服务不可用）：{job['http_err']}",
                "fold": False,
            }
        )
    elif job.get("cancelled"):
        msgs.append(
            {
                "role": "assistant",
                "content": "⏹️ 已终止生成（后端任务将在当前节点结束后尽快停下）。",
                "fold": False,
            }
        )
    elif job.get("stream_error"):
        msgs.append(
            {"role": "assistant", "content": f"❌ 执行失败：{job['stream_error']}", "fold": False}
        )
    elif str(job.get("final_report", "")).strip():
        cleaned_report = _sanitize_report_text(job["final_report"])
        msgs.append(
            {
                "role": "assistant",
                "content": cleaned_report,
                "fold": True,
                "expand_title": "📄 查看完整报告",
            }
        )
    else:
        msgs.append(
            {
                "role": "assistant",
                "content": "本次未生成最终报告，请检查日志或重试。",
                "fold": False,
            }
        )

    persist_history(msgs)
    st.session_state.streaming_job = None
    st.session_state.trigger_generation = False


with st.sidebar:
    st.title("⚙️ 系统配置")
    max_round = st.slider(
        "最大检索轮次",
        min_value=1,
        max_value=5,
        value=2,
        step=1,
        help="轮次越多，调研越深入，但耗时更长",
    )
    st.divider()
    st.markdown("### 🕵️‍♂️ DeepResearch Agent")
    st.caption("基于 LangGraph 构建的多智能体自动调研系统。")
    with st.expander("🤖 查看完整智能体角色分工", expanded=False):
        st.markdown(
            """
            - 🧭 Planner（规划）
            - 🔎 Retriever（检索）
            - 🧪 Source Evaluator（评估）
            - 🧱 Evidence Builder（构建）
            - 🧠 Analyst（分析）
            - ✅ Fact Checker（核查）
            - 📝 Report Writer（撰写）
            """
        )
    st.divider()
    st.caption(
        "刷新页面不会自动重新跑任务：未完成的项目会提示「继续生成」。"
        "终止按钮会请求后端取消当前请求。"
    )
    if st.button("🗑️ 清空全部历史", use_container_width=True):
        _cancel_streaming_job(st.session_state.get("streaming_job"))
        st.session_state.messages = []
        st.session_state.streaming_job = None
        st.session_state.trigger_generation = False
        persist_history(st.session_state.messages)
        st.success("已全部清空")
        st.rerun()
    st.caption("⚡ Powered by FastAPI & Streamlit")

st.title("🕵️‍♂️ DeepResearch 深度调研系统")
st.caption("输入复杂问题，系统会自动检索、分析、核查并输出研究报告。")

if "messages" not in st.session_state:
    st.session_state.messages = load_history()
if "trigger_generation" not in st.session_state:
    st.session_state.trigger_generation = False
if "latest_assistant_idx" not in st.session_state:
    st.session_state.latest_assistant_idx = -1

msgs_state = st.session_state.messages
st.session_state.latest_assistant_idx = -1
for _idx in range(len(msgs_state) - 1, -1, -1):
    if msgs_state[_idx]["role"] == "assistant" and msgs_state[_idx].get("fold", True):
        st.session_state.latest_assistant_idx = _idx
        break

pending_user = (
    bool(msgs_state)
    and msgs_state[-1]["role"] == "user"
    and msgs_state[-1].get("awaiting_reply", False)
)
streaming_job = st.session_state.get("streaming_job")

if pending_user and (not st.session_state.trigger_generation) and (streaming_job is None):
    st.info("检测到未完成的上一条提问（例如刷新页面中断了生成）。可选择继续生成或放弃本条。")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("▶️ 继续生成"):
            st.session_state.trigger_generation = True
            st.rerun()
    with c2:
        if st.button("✖️ 放弃本条"):
            msgs_state.pop()
            persist_history(msgs_state)
            st.rerun()

for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        # 先全宽渲染消息，再把删除按钮放在下一行右侧，避免把报告正文挤窄
        _render_message_content(msg, idx)
        btn_spacer, btn_col = st.columns([9, 1])
        with btn_col:
            if st.button(
                "删除",
                key=f"del_msg_{idx}",
                help="删除本条消息（问题或报告）",
                type="secondary",
            ):
                delete_message_at(idx)
                st.rerun()

if prompt := st.chat_input("请输入调研主题，例如：2025年解决大模型幻觉的主流方案"):
    _cancel_streaming_job(st.session_state.get("streaming_job"))
    st.session_state.streaming_job = None
    st.session_state.messages.append(
        {"role": "user", "content": prompt, "awaiting_reply": True},
    )
    st.session_state.trigger_generation = True
    persist_history(st.session_state.messages)
    st.rerun()

needs_generation = pending_user and st.session_state.trigger_generation

if needs_generation:
    user_query = st.session_state.messages[-1]["content"]

    job = st.session_state.get("streaming_job")
    if job is None:
        rid = str(uuid.uuid4())
        stop_http = threading.Event()
        out_q: Queue = Queue()
        payload = {"query": user_query, "max_round": max_round, "client_request_id": rid}
        thread = threading.Thread(
            target=_sse_reader,
            args=(payload, out_q, stop_http),
            daemon=True,
        )
        thread.start()
        st.session_state.streaming_job = {
            "rid": rid,
            "stop_http": stop_http,
            "queue": out_q,
            "thread": thread,
            "reader_done": False,
            "progress_pct": 0,
            "active_node": "bootstrap",
            "elapsed_ms": 0,
            "last_hint": "",
            "completed_steps": [],
            "final_report": "",
            "stream_error": None,
            "http_err": None,
            "cancelled": False,
        }
        job = st.session_state.streaming_job

    assert job is not None

    drained = 0
    q = job["queue"]
    while drained < 120:
        try:
            item = q.get_nowait()
        except Empty:
            break
        drained += 1

        kind = item[0]
        if kind == "__done__":
            job["reader_done"] = True
            break
        if kind == "__stop__":
            job["reader_done"] = True
            job["cancelled"] = True
            break
        if kind == "http_err":
            job["http_err"] = str(item[1])
            job["reader_done"] = True
            break
        if kind == "evt":
            _, ev_name, data = item
            _apply_sse_event(job, ev_name, data)

    with st.chat_message("assistant"):
        row_l, row_r = st.columns([5, 1])
        with row_r:
            if not job["reader_done"]:
                if st.button("⏹️ 终止", key="terminate_stream_btn", help="取消本次生成"):
                    try:
                        requests.post(
                            CANCEL_URL,
                            json={"client_request_id": job["rid"]},
                            timeout=5,
                        )
                    except Exception:
                        pass
                    job["stop_http"].set()
                    st.rerun()

        status_title = (
            "✅ 调研完成"
            if job["reader_done"]
            else "🚀 Agent 正在执行调研..."
        )
        with st.status(status_title, expanded=not job["reader_done"]) as status_box:
            progress_bar = st.progress(
                min(max(job["progress_pct"], 0), 100) / 100.0,
                text=f"总体进度: {job['progress_pct']}%",
            )
            st.divider()
            current_action_box = st.empty()
            history_box = st.empty()

            _render_current_action(
                current_action_box,
                node_name=str(job["active_node"]),
                elapsed_ms=int(job["elapsed_ms"]),
                progress_pct=int(job["progress_pct"]),
                message=str(job.get("last_hint", "") or ""),
            )
            steps = job.get("completed_steps") or []
            if steps:
                history_box.markdown("\n\n".join(steps[-8:]))

            if job["reader_done"]:
                status_box.update(label="✅ 本轮已结束", state="complete", expanded=False)
                progress_bar.progress(1.0, text="已完成")

        if job["reader_done"]:
            _finalize_streaming_job(job)
            st.rerun()

        time.sleep(0.15)
        st.rerun()
