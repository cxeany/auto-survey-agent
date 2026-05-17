# test_week3_client.py
import requests
import json

def test_stream_api():
    url = "http://localhost:8000/chat/stream"
    payload = {
        "query": "2024年人形机器人的视觉导航技术现状",
        "max_round": 2,
    }
    
    print("等待服务器响应 (SSE 流模式)...\n")
    
    # 设置 stream=True 开启流式接收
    with requests.post(url, json=payload, stream=True) as response:
        response.raise_for_status()
        current_event = None

        # 按行读取服务器推过来的数据
        for line in response.iter_lines():
            if line:
                decoded_line = line.decode("utf-8")

                # SSE 事件类型
                if decoded_line.startswith("event: "):
                    current_event = decoded_line[7:]
                    continue

                # SSE 数据体
                if decoded_line.startswith("data: "):
                    json_str = decoded_line[6:].strip()
                    try:
                        data = json.loads(json_str)

                        if current_event == "start":
                            print(f"[start] request_id={data.get('request_id')} query={data.get('query')}")
                        elif current_event == "progress":
                            print(
                                f"[progress] {data.get('progress_pct', 0)}% | "
                                f"{data.get('message', '')} | "
                                f"elapsed={data.get('elapsed_ms', 0)}ms"
                            )
                        elif current_event == "thinking":
                            preview = data.get("state_preview", {})
                            print(
                                f"[thinking] {data.get('node')} -> {data.get('message')} "
                                f"| preview={preview}"
                            )
                        elif current_event == "heartbeat":
                            print("[heartbeat] 服务仍在执行中...")
                        elif current_event == "step":
                            print(
                                f"[step] #{data.get('step')} node={data.get('node')} "
                                f"progress={data.get('progress_pct')}%"
                            )
                        elif current_event == "complete":
                            print("\n" + "="*40)
                            print("🎉 最终报告接收完毕！")
                            print("="*40)
                            final_report = data.get("final_report", "")
                            print(final_report[:200] + "...\n(截断显示)")
                        elif current_event == "error":
                            print(f"❌ 发生错误: {data.get('message')}")
                        elif current_event == "end":
                            print("[end] SSE 流关闭")

                    except json.JSONDecodeError:
                        print("JSON解析失败:", json_str)

if __name__ == "__main__":
    test_stream_api()