# auto-survey-agent

多轮网络检索、信源筛选、Qdrant 向量 RAG、事实核查回路与固定结构研报输出的 **Deep Research** 实验项目。工作流基于 [LangGraph](https://github.com/langchain-ai/langgraph)，LLM 调用通过 [LiteLLM](https://github.com/BerriAI/litellm)（支持 DeepSeek、OpenAI 兼容端点等）。

**安全提示**：不要在 Issue、日志或 PR 中粘贴 API Key；仅使用本地 `.env`（勿提交），详见 [SECURITY.md](SECURITY.md)。

## 功能概览

- Planner → Retriever（Tavily）→ Source evaluator → Evidence builder（网页正文 + Qdrant）→ Analyst → Fact-check 循环 → Report writer  
- 本地结构体检与检索统计（`local_eval`），可选分层评估与 RAGAS 导出（`eval_suite`）  
- 可选 FastAPI 流式服务（`api_server.py`）与 Streamlit 前端（`app_ui.py`，需额外依赖）

架构说明见 [docs/architecture.md](docs/architecture.md)。

## 环境要求

- Python **3.10+**  
- 运行中的 **Qdrant**（默认 `http://localhost:6333`）  
- **TavILY** API Key；任意 LiteLLM 支持的 **LLM** Key（示例配置为 DeepSeek）

## Quickstart

```bash
cd auto-survey-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[eval]"
cp .env.example .env
# 编辑 .env：填入 TAVILY_API_KEY 与 LLM 相关变量

# 启动 Qdrant（示例）
docker compose up -d qdrant

# 单次调研 + 本地指标（安装后也可用命令 survey-agent）
survey-agent --query "你的调研问题" --max-round 2
```

评估套件（需已配置 LLM 与管线依赖）：

```bash
survey-eval --limit-queries 1 --num-samples 1 --output-dir ./eval_outputs
# 或指定题库：survey-eval --dataset ./path/to/queries.jsonl
```

题库格式：每行一个 JSON 对象，包含字段 `"query"`。默认内置：[survey_agent/datasets/default_zh.jsonl](survey_agent/datasets/default_zh.jsonl)。

## 主要环境变量

| 变量 | 说明 | 默认 |
|------|------|------|
| `TAVILY_API_KEY` | Tavily 搜索 | （必填） |
| `LLM_MODEL` | LiteLLM 模型 id | `deepseek/deepseek-chat` |
| `QDRANT_URL` | Qdrant HTTP API | `http://localhost:6333` |
| `DEEPRESEARCH_QUALITY_FIRST` / `SURVEY_QUALITY_FIRST` | 设为 `1` 时启用偏质量默认（见 `survey_agent/quality.py`） | 未设置 |
| `TAVILY_SEARCH_DEPTH` | `basic` 或 `advanced` | 见 `quality` 预设 |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | 切块与重叠 | 见代码 |
| `RAG_DISABLE_INDEXING` | `1` 跳过写入向量库 | `0` |
| `LOG_LEVEL` | 日志级别 | `INFO` |

完整示例见 [.env.example](.env.example)。

## 评估说明

- `survey-eval` / `python evaluate.py` 会对比 **baseline**（零检索长文）与 **agent**（完整图），并可选 LLM 裁判分、配对盲评、bootstrap 置信区间；输出 CSV 与 Markdown 报告。  
- **LLM-as-judge** 存在标尺漂移与偏见，结论需结合人工抽检；RAGAS 指标为可选近似（需 `pip install -e ".[eval]"`）。

## 可选：API 与 UI

```bash
pip install -e ".[api]"
uvicorn api_server:app --host 0.0.0.0 --port 8000

pip install -e ".[ui]"
streamlit run app_ui.py
```

## WSL / 代理

若需在 WSL2 下走 Windows 代理访问外网，见 [docs/wsl-proxy.md](docs/wsl-proxy.md)。

## 开发

```bash
pip install -e ".[dev]"
ruff check survey_agent tests
pytest
mypy
```

贡献流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

MIT，见 [LICENSE](LICENSE)。
