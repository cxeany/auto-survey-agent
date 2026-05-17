"""LLM calls (LiteLLM) and JSON extraction from model output."""
import json
import logging
import os
import re
import time
from typing import Dict

from litellm import completion

logger = logging.getLogger(__name__)


def call_llm(
    prompt: str,
    role_system: str = "你是一个AI助手",
    timeout_override_s: float | None = None,
    max_retries_override: int | None = None,
) -> str:
    """
    LLM call with timeout + retry + fallback models.
    """
    timeout_s = (
        float(timeout_override_s)
        if timeout_override_s is not None
        else float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))
    )
    max_retries = (
        int(max_retries_override)
        if max_retries_override is not None
        else int(os.getenv("LLM_MAX_RETRIES", "2"))
    )
    retry_delay_s = float(os.getenv("LLM_RETRY_DELAY_SECONDS", "1.5"))
    primary_model = os.getenv("LLM_MODEL", "deepseek/deepseek-chat")
    fallback_models_raw = os.getenv("LLM_FALLBACK_MODELS", "")
    fallback_models = [m.strip() for m in fallback_models_raw.split(",") if m.strip()]
    model_candidates = [primary_model] + fallback_models

    last_error = None
    for model_name in model_candidates:
        for attempt in range(1, max_retries + 2):
            try:
                resp = completion(
                    model=model_name,
                    timeout=timeout_s,
                    messages=[
                        {"role": "system", "content": role_system},
                        {"role": "user", "content": prompt},
                    ],
                )
                return resp.choices[0].message.content
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt <= max_retries:
                    sleep_for = retry_delay_s * attempt
                    logger.warning(
                        "LLM调用失败，模型=%s，重试(%s/%s)，%.1fs后继续：%s",
                        model_name,
                        attempt,
                        max_retries,
                        sleep_for,
                        exc,
                    )
                    time.sleep(sleep_for)
                else:
                    logger.warning(
                        "模型=%s 已重试耗尽，准备切换备用模型。错误：%s", model_name, exc
                    )

    raise RuntimeError(
        "LLM调用失败：主模型和备用模型均不可用。"
        f"models={model_candidates}, timeout={timeout_s}s, last_error={last_error}"
    )


def extract_json_payload(text: str) -> Dict:
    """
    Safely extract JSON object from LLM output.
    Supports raw JSON and markdown fenced blocks like ```json ... ```.
    """
    candidates = []
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    candidates.extend(fenced)
    candidates.append(text.strip())

    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate:
            continue

        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

        match = re.search(r"\{[\s\S]*\}", candidate)
        if not match:
            continue
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue

    return {}
