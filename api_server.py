import asyncio
import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from queue import Empty, Queue
from threading import Thread
from typing import Any, Dict, Iterator, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent_core import app as agent_workflow
from agent_core import build_initial_state

logger = logging.getLogger("auto_survey_api")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

STREAM_CANCEL_EVENTS: Dict[str, threading.Event] = {}
_STREAM_CANCEL_LOCK = threading.Lock()


def _register_cancel_event(request_id: str) -> threading.Event:
    evt = threading.Event()
    with _STREAM_CANCEL_LOCK:
        STREAM_CANCEL_EVENTS[request_id] = evt
    return evt


def _unregister_cancel_event(request_id: str) -> None:
    with _STREAM_CANCEL_LOCK:
        STREAM_CANCEL_EVENTS.pop(request_id, None)


app = FastAPI(
    title="Auto-Survey Agent API",
    version="1.0.0",
    description="Enterprise-grade FastAPI backend with SSE streaming for Auto Survey Agent.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ALLOW_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Research query")
    max_round: int = Field(2, ge=1, le=5, description="Max retrieve/fact-check rounds")
    client_request_id: Optional[str] = Field(None, description="Client-side id for traceability")


class ChatResponse(BaseModel):
    request_id: str
    status: str
    final_report: str
    elapsed_ms: int


class StreamCancelRequest(BaseModel):
    client_request_id: str = Field(..., min_length=1)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sse_encode(event: str, data: Dict[str, Any], event_id: Optional[str] = None) -> str:
    lines = []
    if event_id:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append("retry: 3000")
    payload = json.dumps(data, ensure_ascii=False)
    lines.append(f"data: {payload}")
    return "\n".join(lines) + "\n\n"


def _node_human_message(node_name: str) -> str:
    node_messages = {
        "planner": "正在拆解研究问题并生成检索计划",
        "retriever": "正在检索网页与抓取关键信息",
        "source_evaluator": "正在评估来源可信度与相关性",
        "evidence_builder": "正在构建证据单元并写入知识库",
        "analyst": "正在基于证据生成分析草稿",
        "fact_checker": "正在做事实核查与证据充分性检查",
        "report_writer": "正在整理最终报告并生成结论",
    }
    return node_messages.get(node_name, f"正在执行节点: {node_name}")


def _estimate_progress(step_count: int, has_final_report: bool) -> int:
    if has_final_report:
        return 98
    # 通过非线性进度估算让用户更早感知“在推进”
    progress_curve = [8, 22, 38, 52, 66, 78, 88, 94]
    if step_count <= 0:
        return 3
    return progress_curve[min(step_count - 1, len(progress_curve) - 1)]


def _build_state_preview(node_state: Dict[str, Any]) -> Dict[str, Any]:
    preview: Dict[str, Any] = {}
    if node_state.get("sub_questions"):
        preview["sub_questions_count"] = len(node_state["sub_questions"])
    if node_state.get("raw_sources"):
        preview["raw_sources_count"] = len(node_state["raw_sources"])
    if node_state.get("scored_sources"):
        preview["scored_sources_count"] = len(node_state["scored_sources"])
    if node_state.get("evidence_items"):
        preview["evidence_items_count"] = len(node_state["evidence_items"])
    if node_state.get("revision_count") is not None:
        preview["revision_count"] = node_state.get("revision_count")
    if node_state.get("status"):
        preview["agent_status"] = node_state.get("status")
    if node_state.get("draft_report"):
        preview["draft_preview"] = str(node_state["draft_report"])[:180]
    if node_state.get("factcheck_report"):
        preview["factcheck_preview"] = str(node_state["factcheck_report"])[:120]
    if node_state.get("final_report"):
        preview["final_report_preview"] = str(node_state["final_report"])[:200]
    return preview


def _run_stream_worker(
    initial_state: Dict[str, Any],
    queue: Queue,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    try:
        final_state: Dict[str, Any] = {}
        for step_output in agent_workflow.stream(initial_state):
            if cancel_event is not None and cancel_event.is_set():
                queue.put(("cancelled", {}))
                return
            queue.put(("step", step_output))
            if isinstance(step_output, dict):
                for value in step_output.values():
                    if isinstance(value, dict):
                        final_state.update(value)

        queue.put(("done", final_state))
    except Exception as exc:  # noqa: BLE001
        err_msg = str(exc)
        err_type = "internal_error"
        if "timeout" in err_msg.lower():
            err_type = "upstream_timeout"
        queue.put(("error", {"message": err_msg, "error_type": err_type}))
    finally:
        queue.put(("end", {}))


@app.get("/healthz")
async def healthz() -> Dict[str, str]:
    return {"status": "ok", "time": _utc_iso()}


@app.get("/readyz")
async def readyz() -> Dict[str, str]:
    return {"status": "ready", "time": _utc_iso()}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    request_id = request.client_request_id or str(uuid.uuid4())
    started_at = time.perf_counter()

    try:
        initial_state = build_initial_state(query=request.query, max_round=request.max_round)
        result = await asyncio.to_thread(agent_workflow.invoke, initial_state)
        final_report = result.get("final_report", "")
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        return ChatResponse(
            request_id=request_id,
            status="success",
            final_report=final_report,
            elapsed_ms=elapsed_ms,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("chat invoke failed request_id=%s", request_id)
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc


@app.post("/chat/stream/cancel")
async def cancel_chat_stream(body: StreamCancelRequest) -> Dict[str, str]:
    with _STREAM_CANCEL_LOCK:
        evt = STREAM_CANCEL_EVENTS.get(body.client_request_id)
    if evt is None:
        return {"status": "not_found"}
    evt.set()
    return {"status": "ok"}


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest, http_request: Request) -> StreamingResponse:
    request_id = request.client_request_id or str(uuid.uuid4())
    started_at = time.perf_counter()
    cancel_event = _register_cancel_event(request_id)

    async def event_generator() -> Iterator[str]:
        try:
            queue: Queue = Queue()
            initial_state = build_initial_state(query=request.query, max_round=request.max_round)
            worker = Thread(
                target=_run_stream_worker,
                args=(initial_state, queue, cancel_event),
                daemon=True,
            )
            worker.start()

            yield _sse_encode(
                event="start",
                event_id=request_id,
                data={
                    "request_id": request_id,
                    "status": "started",
                    "query": request.query,
                    "max_round": request.max_round,
                    "timestamp": _utc_iso(),
                },
            )

            final_report = ""
            step_count = 0
            active_node = "bootstrap"
            last_heartbeat_at = time.perf_counter()

            while True:
                if cancel_event.is_set():
                    logger.info("cancel_event set request_id=%s", request_id)
                    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
                    yield _sse_encode(
                        event="cancelled",
                        event_id=request_id,
                        data={
                            "request_id": request_id,
                            "status": "cancelled",
                            "elapsed_ms": elapsed_ms,
                            "timestamp": _utc_iso(),
                        },
                    )
                    break

                if await http_request.is_disconnected():
                    logger.info("client disconnected request_id=%s", request_id)
                    cancel_event.set()
                    break

                try:
                    item_type, payload = queue.get(timeout=0.8)
                except Empty:
                    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
                    if time.perf_counter() - last_heartbeat_at >= 0.8:
                        yield _sse_encode(
                            event="progress",
                            event_id=request_id,
                            data={
                                "request_id": request_id,
                                "status": "running",
                                "active_node": active_node,
                                "message": f"{_node_human_message(active_node)}...",
                                "progress_pct": _estimate_progress(step_count, bool(final_report)),
                                "elapsed_ms": elapsed_ms,
                                "timestamp": _utc_iso(),
                            },
                        )
                        last_heartbeat_at = time.perf_counter()
                    yield _sse_encode(
                        event="heartbeat",
                        event_id=request_id,
                        data={
                            "request_id": request_id,
                            "status": "running",
                            "active_node": active_node,
                            "progress_pct": _estimate_progress(step_count, bool(final_report)),
                            "elapsed_ms": elapsed_ms,
                            "timestamp": _utc_iso(),
                        },
                    )
                    await asyncio.sleep(0)
                    continue

                if item_type == "step":
                    step_count += 1
                    node_name = "unknown"
                    node_state: Dict[str, Any] = {}
                    if isinstance(payload, dict) and payload:
                        node_name = next(iter(payload.keys()))
                        active_node = node_name
                        value = payload.get(node_name, {})
                        if isinstance(value, dict):
                            node_state = value
                            if node_state.get("final_report"):
                                final_report = node_state["final_report"]
                    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
                    preview = _build_state_preview(node_state)
                    yield _sse_encode(
                        event="step",
                        event_id=request_id,
                        data={
                            "request_id": request_id,
                            "step": step_count,
                            "node": node_name,
                            "message": _node_human_message(node_name),
                            "status": "running",
                            "progress_pct": _estimate_progress(step_count, bool(final_report)),
                            "elapsed_ms": elapsed_ms,
                            "state_preview": preview,
                            "state": node_state,
                            "timestamp": _utc_iso(),
                        },
                    )
                    yield _sse_encode(
                        event="thinking",
                        event_id=request_id,
                        data={
                            "request_id": request_id,
                            "status": "running",
                            "node": node_name,
                            "message": _node_human_message(node_name),
                            "progress_pct": _estimate_progress(step_count, bool(final_report)),
                            "elapsed_ms": elapsed_ms,
                            "state_preview": preview,
                            "timestamp": _utc_iso(),
                        },
                    )
                elif item_type == "cancelled":
                    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
                    yield _sse_encode(
                        event="cancelled",
                        event_id=request_id,
                        data={
                            "request_id": request_id,
                            "status": "cancelled",
                            "elapsed_ms": elapsed_ms,
                            "timestamp": _utc_iso(),
                        },
                    )
                elif item_type == "done":
                    if isinstance(payload, dict):
                        final_report = payload.get("final_report", final_report)
                    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
                    yield _sse_encode(
                        event="complete",
                        event_id=request_id,
                        data={
                            "request_id": request_id,
                            "status": "success",
                            "steps": step_count,
                            "progress_pct": 100,
                            "elapsed_ms": elapsed_ms,
                            "final_report": final_report,
                            "timestamp": _utc_iso(),
                        },
                    )
                elif item_type == "error":
                    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
                    error_type = payload.get("error_type", "internal_error")
                    user_friendly = payload.get("message", "unknown error")
                    if error_type == "upstream_timeout":
                        user_friendly = (
                            "上游大模型响应超时。建议缩小问题范围、降低 max_round，"
                            "或稍后重试。"
                        )
                    yield _sse_encode(
                        event="error",
                        event_id=request_id,
                        data={
                            "request_id": request_id,
                            "status": "error",
                            "message": user_friendly,
                            "error_type": error_type,
                            "raw_error": payload.get("message", "unknown error"),
                            "elapsed_ms": elapsed_ms,
                            "timestamp": _utc_iso(),
                        },
                    )
                elif item_type == "end":
                    yield _sse_encode(
                        event="end",
                        event_id=request_id,
                        data={"request_id": request_id, "status": "closed", "timestamp": _utc_iso()},
                    )
                    break

                await asyncio.sleep(0)
        finally:
            _unregister_cancel_event(request_id)

    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(event_generator(), media_type="text/event-stream", headers=headers)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled exception: %s", str(exc))
    return JSONResponse(
        status_code=500,
        content={"status": "error", "message": "Internal server error", "detail": str(exc)},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api_server:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )