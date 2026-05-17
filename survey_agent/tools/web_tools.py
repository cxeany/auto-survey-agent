import logging
import os
import time
from typing import Dict, List

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 20
MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = 1.5


def tavily_default_search_depth() -> str:
    """
    环境变量 TAVILY_SEARCH_DEPTH：basic | advanced（非法值回退 basic）。
    未设置且 DEEPRESEARCH_QUALITY_FIRST=1 时默认 advanced（更深、更慢、更贵）。
    """
    raw = os.getenv("TAVILY_SEARCH_DEPTH")
    if raw is not None and str(raw).strip() != "":
        d = str(raw).strip().lower()
        return d if d in ("basic", "advanced") else "basic"
    try:
        from survey_agent.quality import quality_first_enabled

        if quality_first_enabled():
            return "advanced"
    except ImportError:
        pass
    return "basic"


def _tavily_http_detail(response: requests.Response | None) -> str:
    """Parse Tavily JSON error body: { \"detail\": { \"error\": \"...\" } }."""
    if response is None:
        return ""
    try:
        body = response.json()
        detail = body.get("detail")
        if isinstance(detail, dict):
            err = detail.get("error")
            if isinstance(err, str) and err.strip():
                return err.strip()
    except (ValueError, TypeError):
        pass
    return ""


def _request_with_retry(method: str, url: str, **kwargs) -> requests.Response:
    """统一请求重试：只对网络层错误与超时重试。"""
    last_exception: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return requests.request(
                method=method, url=url, timeout=REQUEST_TIMEOUT_SECONDS, **kwargs
            )
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            last_exception = exc
            if attempt == MAX_RETRIES:
                break
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)
    if last_exception is not None:
        raise last_exception
    raise RuntimeError("请求失败：未知网络错误")


def search_web(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """
    调用 Tavily API 进行深度搜索。
    相比于普通 Google 搜索，它直接返回核心摘要，非常适合 Agent。
    深度由环境变量 TAVILY_SEARCH_DEPTH（basic|advanced）控制，默认 basic。
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("请设置环境变量 TAVILY_API_KEY（或写入 .env）")

    url = "https://api.tavily.com/search"
    payload = {
        "api_key": api_key,
        "query": query,
        "search_depth": tavily_default_search_depth(),
        "max_results": max_results,
    }

    try:
        response = _request_with_retry("POST", url, json=payload)
        response.raise_for_status()
        data = response.json()

        results = [
            {
                "title": item["title"],
                "url": item["url"],
                "content": item["content"],
            }
            for item in data.get("results", [])
        ]
        return results
    except requests.exceptions.Timeout:
        logger.warning("搜索失败: 请求超时，请检查代理或网络连通性。")
        return []
    except requests.exceptions.ConnectionError as e:
        logger.warning("搜索失败: 无法连接到 Tavily（代理/网络异常）: %s", e)
        return []
    except requests.exceptions.HTTPError as e:
        resp = e.response
        status_code = resp.status_code if resp is not None else "unknown"
        detail = _tavily_http_detail(resp)
        if detail:
            logger.warning("搜索失败: Tavily 返回 HTTP %s — %s", status_code, detail)
        elif status_code == 432:
            logger.warning(
                "搜索失败: Tavily 返回 HTTP 432（套餐或 API 用量已达上限，"
                "需在 Tavily 控制台升级计划、提高限额或等待周期重置）。"
            )
        elif status_code == 433:
            logger.warning(
                "搜索失败: Tavily 返回 HTTP 433（按量付费额度已满，"
                "可在 Tavily 控制台提高 Pay-as-you-go 限额）。"
            )
        else:
            logger.warning("搜索失败: Tavily 返回 HTTP %s", status_code)
        return []
    except Exception as e:
        logger.warning("搜索失败: 未知异常: %s", e)
        return []


def read_webpage(url: str) -> str:
    """通过 Jina Reader 拉取网页正文，失败时返回错误描述。"""
    jina_url = f"https://r.jina.ai/{url}"

    try:
        response = _request_with_retry("GET", jina_url)
        response.raise_for_status()
        return response.text
    except requests.exceptions.Timeout:
        return f"读取网页 {url} 失败: 请求超时，请检查代理或网络。"
    except requests.exceptions.ConnectionError as e:
        return f"读取网页 {url} 失败: 连接异常（代理/网络）: {str(e)}"
    except requests.exceptions.HTTPError as e:
        status_code = e.response.status_code if e.response is not None else "unknown"
        return f"读取网页 {url} 失败: HTTP {status_code}"
    except Exception as e:
        return f"读取网页 {url} 失败: 未知异常: {str(e)}"
