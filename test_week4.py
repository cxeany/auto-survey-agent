import json
import time
from typing import Dict, Tuple

import requests


API_BASE = "http://localhost:8000"


def _read_sse_event(lines) -> Tuple[str, Dict]:
    current_event = ""
    data_payload = {}
    for raw_line in lines:
        if raw_line.startswith("event: "):
            current_event = raw_line[7:].strip()
        elif raw_line.startswith("data: "):
            body = raw_line[6:].strip()
            if body:
                data_payload = json.loads(body)
    return current_event, data_payload


def test_week4_stream_experience():
    url = f"{API_BASE}/chat/stream"
    payload = {"query": "2024年人形机器人的视觉导航技术现状", "max_round": 2}

    print("=== Week4 SSE 体验测试 ===")
    print("目标: 首包 <= 2s, 且存在实时进度事件\n")

    started = time.perf_counter()
    first_packet_ms = None
    event_counter = {}
    got_realtime_feedback = False

    with requests.post(url, json=payload, stream=True, timeout=180) as response:
        response.raise_for_status()

        chunk_lines = []
        for line in response.iter_lines(decode_unicode=True):
            if line is None:
                continue

            if first_packet_ms is None:
                first_packet_ms = int((time.perf_counter() - started) * 1000)
                print(f"[METRIC] 首包耗时: {first_packet_ms}ms")

            if line == "":
                if chunk_lines:
                    event_name, data = _read_sse_event(chunk_lines)
                    if event_name:
                        event_counter[event_name] = event_counter.get(event_name, 0) + 1
                        print(f"[{event_name}] status={data.get('status')} progress={data.get('progress_pct')}")

                        if event_name in {"progress", "thinking", "heartbeat", "step"}:
                            got_realtime_feedback = True

                        if event_name == "complete":
                            final_preview = (data.get("final_report", "") or "")[:120]
                            print(f"\n[RESULT] final_report 预览: {final_preview}...")
                            break
                        if event_name == "error":
                            raise RuntimeError(f"SSE error event: {data.get('message')}")
                chunk_lines = []
            else:
                chunk_lines.append(line)

    print("\n=== 断言结果 ===")
    assert first_packet_ms is not None, "未收到任何 SSE 数据"
    assert first_packet_ms <= 2000, f"首包耗时过长: {first_packet_ms}ms (>2000ms)"
    assert got_realtime_feedback, "未收到实时反馈事件(progress/thinking/heartbeat/step)"
    assert event_counter.get("complete", 0) >= 1, "未收到 complete 事件"

    print("✅ 通过: 首包 <= 2s，且实时反馈正常。")


if __name__ == "__main__":
    test_week4_stream_experience()
