import os
import urllib.request
from litellm import completion

def is_ollama_reachable(base_url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def get_windows_host_ip() -> str:
    try:
        with open("/etc/resolv.conf", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("nameserver "):
                    return line.split()[1].strip()
    except OSError:
        pass
    return ""


# 1) 测试调用本地 Ollama（自动探测可用地址）
# 优先使用手动指定：export OLLAMA_BASE_URL="http://<host-ip>:11434"
manual_base = os.getenv("OLLAMA_BASE_URL")
windows_host_ip = get_windows_host_ip()
candidates = [manual_base, "http://127.0.0.1:11434", "http://localhost:11434"]
if windows_host_ip:
    candidates.append(f"http://{windows_host_ip}:11434")
candidates = [c for c in candidates if c]

ollama_base_url = next((c for c in candidates if is_ollama_reachable(c)), None)
if ollama_base_url:
    print(f"本地 Ollama 地址: {ollama_base_url}")
    response_local = completion(
        model="ollama/qwen3.5:4b",
        messages=[{"role": "user", "content": "你好，请自我介绍"}],
        api_base=ollama_base_url,
    )
    print("本地模型回复:", response_local.choices[0].message.content)
else:
    print("本地 Ollama 不可达，跳过本地测试。请检查 Windows 防火墙/11434 端口。")

# 2) 从环境变量读取 DeepSeek API Key，避免硬编码泄露
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
if not deepseek_api_key:
    raise RuntimeError("请先设置环境变量 DEEPSEEK_API_KEY")

# 3) 测试调用云端模型
response_cloud = completion(
    model="deepseek/deepseek-chat",
    messages=[{"role": "user", "content": "用Python写一个冒泡排序"}],
    api_key=deepseek_api_key,
    api_base="https://api.deepseek.com",
)
print("云端大脑回复:", response_cloud.choices[0].message.content)